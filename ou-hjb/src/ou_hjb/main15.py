"""Controlled Main9 replay with post-close GARCH filtering."""
from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from . import main9 as old

BASE = Path(__file__).resolve().parents[2]/"results"/"main9"
OUT = BASE.parent/"main15_daily_garch"


def read(name):
    return pd.read_csv(BASE/name, parse_dates=["date"], float_precision="round_trip")


def filtered(r, parameters, rf):
    omega, alpha, beta, mean, vol = parameters.T
    v = vol**2/252
    for ret in r:
        v = np.maximum(omega + alpha*(ret-rf/252-mean)**2 + beta*v, 1e-12)
        yield np.sqrt(252*v)


def states(returns, markets, diagnostics, cfg):
    names = list(cfg.tickers)
    cols = ["garch_omega_daily2", "garch_alpha1", "garch_beta1",
            "garch_mean_daily", "garch_next_vol_annual"]
    covcols = [f"cov_{a}_{b}" for a in names for b in names]
    corrcols = [f"corr_{a}_{b}" for a in names for b in names]
    rows = []
    grouped = diagnostics.groupby("date")
    for _, m in markets.iterrows():
        start = returns.index.get_loc(m.date)
        sample = returns.iloc[start-cfg.estimation_window:start]
        par = grouped.get_group(m.date).set_index("ticker").loc[names]
        corr = m[corrcols].to_numpy(float).reshape(len(names), -1)
        np.testing.assert_allclose(sample.corr(), corr, atol=1e-11)
        np.testing.assert_allclose(par.historical_mean_annual, sample.mean()*252, atol=1e-11)
        np.testing.assert_allclose(par.posterior_mean_total_annual,
                                   m[["mu_"+a for a in names]].to_numpy(float))
        np.testing.assert_allclose(par.garch_next_vol_annual,
                                   m[["garch_vol_"+a for a in names]].to_numpy(float))
        month = returns.loc[m.date:].loc[lambda x: x.index.to_period("M") == m.date.to_period("M")]
        path = filtered(month.values, par[cols].to_numpy(), cfg.effective_cash_return)
        for i, (date, vol) in enumerate(zip(month.index, path, strict=True)):
            if i % cfg.weekly_interval_days:
                continue
            cov = np.diag(vol) @ corr @ np.diag(vol)
            if np.linalg.eigvalsh(cov).min() <= 0:
                raise ValueError(date)
            rows.append(dict(date=date, **{"mu_"+a: m["mu_"+a] for a in names},
                             **dict(zip(covcols, cov.ravel())),
                             **{"vol_"+a: v for a, v in zip(names, vol)}))
    return pd.DataFrame(rows)


class Policy:
    """Change covariance only. Measure sensitivity holding drifted weights fixed."""
    def __init__(self, net, frame, cfg):
        self.net = net
        self.covs = old.engine._market_arrays(frame, cfg)[1]
        self.responses = []

    def policy(self, t, w, mu, frozen, cfg):
        cov = torch.as_tensor(self.covs[len(self.responses)], dtype=frozen.dtype)[None]
        base = self.net.policy(t, w, mu, frozen, cfg)
        value = self.net.policy(t, w, mu, cov, cfg)
        dt = cfg.weekly_interval_days/252
        before, after = [old._simplex_projection(w[0].numpy().astype(float)+u[0].numpy().astype(float)*dt)
                         for u in (base, value)]
        self.responses.append(dict(relative_cov=float(torch.norm(cov-frozen)/torch.norm(frozen)),
                                   projected_l1=np.abs(after-before).sum(),
                                   risky_change=after.sum()-before.sum()))
        return value


def summarize(result, cfg):
    d = result["daily"]
    weights = d.filter(regex="^weight_").values
    initial = old._initial_weights(cfg)
    prev = np.vstack([np.r_[initial, 1-initial.sum()], weights[:-1]])
    drift = prev*(1+d.filter(regex="^return_").values)/(1+d.portfolio_return.values[:, None])
    traded = np.abs(weights-drift)
    np.testing.assert_allclose(traded[:, :-1].sum(1), d.turnover, atol=1e-12)
    assert weights.min() >= -1e-10 and np.allclose(weights.sum(1), 1)
    info = result["summary"]
    metrics = dict(info["strategy_metrics"], final=info["final_wealth"],
                   updates=info["weekly_policy_updates"], risky_L1=d.turnover.sum(),
                   all_L1=traded.sum(), trade_days=int((d.turnover > 1e-10).sum()),
                   risky_legs=int((traded[:, :-1] > 1e-10).sum()))
    for bps in (5, 10):
        net = (1+d.portfolio_return)*(1-bps*1e-4*traded.sum(1))-1
        final = cfg.initial_wealth*(1+net).prod()
        metrics[f"net_{bps}bp"] = dict(old._performance_metrics(
            net, cfg.initial_wealth, final, cfg.effective_cash_return), final=final)
    return metrics


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    raw = json.loads((BASE/"config.json").read_text())
    opts = {f.name: raw[f.name] for f in fields(old.Main9Config) if f.init and f.name in raw}
    opts["output_dir"] = OUT
    cfg = old.Main9Config(**opts)
    old._validate_config(cfg)
    torch.set_num_threads(cfg.torch_threads)
    ck = torch.load(BASE/"value_network.pt", map_location="cpu", weights_only=True)
    net = old.engine.BoxxValueNetwork(cfg, ck["center"], ck["scale"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    markets = read("market_scenarios.csv")
    diag = read("monthly_bayesian_garch.csv")
    returns = read("adjusted_prices.csv").set_index("date")[list(cfg.tickers)].pct_change().dropna()
    saved = read("daily_portfolio.csv")
    test = returns.loc[cfg.backtest_start:]
    np.testing.assert_array_equal(test.index.values, saved.date.values)
    np.testing.assert_allclose(test.values, saved.filter(regex="^return_").values[:, :-1], atol=1e-14)
    frozen = old._backtest(net, returns, markets, cfg)
    replay = frozen["daily"]
    cols = ["wealth", "turnover", *saved.filter(regex="^weight_").columns]
    np.testing.assert_allclose(replay[cols], saved[cols], rtol=1e-8, atol=1e-9)
    error = float((replay.wealth-saved.wealth).abs().max())
    print("Maximum wealth error", error, flush=True)
    weekly = states(returns, markets, diag, cfg)
    weekly.to_csv(OUT/"weekly_states.csv", index=False)
    active = weekly[weekly.date >= pd.Timestamp(cfg.backtest_start)]
    np.testing.assert_array_equal(active.date.values, frozen["weekly"].date.values)
    results = {"frozen": frozen}
    responses = {}

    def evaluate(name, model):
        policy = Policy(model, active, cfg)
        results[name] = old._backtest(policy, returns, markets, cfg)
        response = pd.DataFrame(policy.responses, index=pd.DatetimeIndex(active.date))
        response.to_csv(OUT/f"{name}_response.csv")
        responses[name] = response.mean().to_dict()

    evaluate("daily", net)
    train = weekly[(weekly.date >= pd.Timestamp(cfg.train_start)) &
                   (weekly.date < pd.Timestamp(cfg.train_end))]
    valid = weekly[(weekly.date >= pd.Timestamp(cfg.train_end)) &
                   (weekly.date < pd.Timestamp(cfg.validation_end))]
    model, hist, info = old.engine._train(train, valid, cfg)
    pd.DataFrame(hist).to_csv(OUT/"training.csv", index=False)
    torch.save(model.state_dict(), OUT/"weekly_network.pt")
    evaluate("retrained", model)
    metrics, crises = {}, []
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for name, result in results.items():
        metrics[name] = summarize(result, cfg)
        d = result["daily"].set_index("date")
        d.to_csv(OUT/f"{name}_daily.csv")
        result["weekly"].to_csv(OUT/f"{name}_weekly.csv", index=False)
        for ax, series in zip(axes, (d.wealth, d.wealth/d.wealth.cummax()-1, d.weight_BOXX)):
            ax.plot(series.index, series, label=name, lw=1.2)
        for period in ("2020-02:2020-04", "2022:2022"):
            start, end = period.split(":")
            sub = d.loc[start:end]
            path = np.r_[1, (1+sub.portfolio_return).cumprod()]
            crises.append(dict(model=name, period=period, total=path[-1]-1,
                               mdd=(path/np.maximum.accumulate(path)-1).min(),
                               mean_boxx=sub.weight_BOXX.mean(), L1=sub.turnover.sum()))
    for ax, label in zip(axes, ("Wealth (USD)", "Drawdown", "BOXX weight")):
        ax.set_ylabel(label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/"comparison.png")
    plt.close(fig)
    crisis = pd.DataFrame(crises)
    crisis.to_csv(OUT/"crisis.csv", index=False)
    config = dict(main9=raw, sources=[str(BASE/x) for x in (
        "adjusted_prices.csv", "daily_portfolio.csv", "market_scenarios.csv",
        "monthly_bayesian_garch.csv", "value_network.pt", "config.json")],
        retraining=info, nonconverged=int((diag.garch_converged != 1).sum()),
        max_replay_error=error, responses=responses)
    for key, obj in (("config", config), ("metrics", metrics)):
        (OUT/f"{key}.json").write_text(json.dumps(obj, indent=2, default=str))
    cols = "cagr sharpe_ratio maximum_drawdown annualized_volatility final updates risky_L1 all_L1 trade_days risky_legs".split()
    table = pd.DataFrame(metrics).T[cols].astype(float)
    win = all(table.loc["daily", k] > table.loc["frozen", k] for k in cols[:2])
    costs = pd.DataFrame({k: {b: v[f"net_{b}bp"]["cagr"] for b in (5, 10)}
                          for k, v in metrics.items()})
    report = f"""# Main15 | Main9 daily volatility filter

Joint CAGR and Sharpe improvement with fixed checkpoint = {win}.
Historical replay, previously inspected 2019-01-02 through 2026-12-24.
No tuning on these dates. Maximum absolute baseline wealth error USD {error:.10f}.

```
{table.to_string()}
```

Same-state sensitivity on filtered paths (mean relative Frobenius covariance
change, projected risky weight L1 difference and signed risky sum difference).
```
{pd.DataFrame(responses).T.to_string()}
{crisis.to_string(index=False)}
```

Net CAGR sensitivity by bps per absolute weight traded including BOXX,
proportional wealth haircut after each decision without changing weights.
```
{costs.to_string()}
```

Use saved Main9 monthly Bayesian means, correlations and GARCH estimates
from 252 preceding observations. Original nonconverged asset fits retained
for comparability = {config['nonconverged']}. Each month initialize daily
variance from squared annual forecast divided by 252. After earning each
return on prior holdings, update using excess return less fitted daily mean
(rf/252 for estimation, expm1(rf/252) for synthetic BOXX). Annualize next
variance by 252. Main9 resets its five-session schedule and policy clock
each month. Decisions affect subsequent returns only. Trade days and risky
legs count changes above 1e-10 after drift, without terminal liquidation.

Daily uses the original checkpoint. Retrained changes training distribution
and normalization too, with {len(train)} training and {len(valid)} validation
weekly states (training metadata month counts denote rows), seed 817 and
same Main9 budget. HJB still conditions on static input scenarios. Filters
do not create a dynamic variance HJB. No live orders.
"""
    (OUT/"report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

