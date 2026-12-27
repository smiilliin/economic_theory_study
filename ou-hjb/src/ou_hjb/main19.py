"""Offline Merton targets and turnover-matched adjustment rules."""
from dataclasses import fields, replace
from functools import lru_cache
import json

import numpy as np
import pandas as pd
import torch

from . import main9 as old, main15 as prev, main17, main18

OUT = prev.OUT.parent/"main19_qp_baseline"
GRID = {"partial": np.geomspace(.0001, .1, 61), "prox": np.geomspace(1, 10000, 81)}


@lru_cache(None)
def masks(n):
    return ((np.arange(1, 2**n)[:, None] >> np.arange(n)) & 1).astype(float)


def qp(H, m):
    """Minimize x'Hx/2-m'x. Enumerate faces with and without binding budget."""
    n = len(m)
    if max(m) <= 0:
        return np.zeros(n), 0., 0.
    # Mask inactive coordinates with an independent identity block.
    S = masks(n)
    blocks = H*S[:, :, None]*S[:, None, :]+np.eye(n)*(1-S[:, :, None])
    rhs = np.stack([S*m, S], axis=2)
    sol = np.linalg.solve(blocks, rhs)
    y, v = sol[:, :, 0], sol[:, :, 1]
    lam = np.maximum(0., (y.sum(1)-1)/v.sum(1))
    X = y-v*lam[:, None]
    g = X@H.T-m+lam[:, None]
    err = np.max(np.where(S > 0, abs(g), np.maximum(-g, 0)), axis=1)
    err = np.maximum.reduce([err, -X.min(1), X.sum(1)-1, abs(lam*(1-X.sum(1)))])
    i = err.argmin()
    if not err[i] < 1e-9:
        raise ArithmeticError(err[i])
    x = X[i].clip(min=0)
    return x/max(1., x.sum()), float(lam[i]), float(err[i])


def adjust(w, x, k, dt, cfg, instant=False):
    v = k*(x-w)/dt
    if instant or k == 0:
        return v
    # Same tangent cone, plus finite-step feasibility. Joint projection prevents
    # subsequent simplex correction from exceeding the speed cap.
    lower = np.where(w <= 1e-6, 0., np.maximum(-cfg.u_max, -w/dt))
    budget = 0. if w.sum() >= 1-1e-6 else (1-w.sum())/dt
    u = np.clip(v, lower, cfg.u_max)
    if u.sum() > budget:
        lo, hi = 0., float(max(v-lower))
        for _ in range(45):
            mid = (lo+hi)/2
            if np.clip(v-mid, lower, cfg.u_max).sum() > budget:
                lo = mid
            else:
                hi = mid
        u = np.clip(v-hi, lower, cfg.u_max)
    return u


class Rule:
    def __init__(self, frame, cfg, kind, param, monthly=False, instant=False):
        self.mu, self.cov = old.engine._market_arrays(frame, cfg)
        self.kind, self.param = kind, param
        self.monthly, self.instant = monthly, instant
        self.rows = []

    def policy(self, t, w, mu, frozen, cfg):
        i = len(self.rows)
        w = w[0].numpy().astype(float)
        cov = frozen[0].numpy().astype(float) if self.monthly else self.cov[i]
        m = self.mu[i]-cfg.effective_cash_return
        if np.max(abs(mu.numpy()[0]-self.mu[i])) > 1e-6:
            raise ValueError("Misaligned means")
        penalty = self.param if self.kind == "prox" else 0.
        H = cfg.gamma*cov+penalty*np.eye(len(w))
        if np.linalg.eigvalsh(H).min() <= 0:
            raise ArithmeticError("Nonpositive Hessian")
        x, multiplier, error = qp(H, m+penalty*w)
        dt = cfg.weekly_interval_days/252
        k = 1. if self.kind == "prox" else self.param
        v = adjust(w, x, k, dt, cfg, self.instant)
        self.rows.append(dict(kkt=error, multiplier=multiplier, max_speed=max(abs(v)),
                              **dict(zip(cfg.tickers, x)), cash=1-x.sum()))
        return torch.from_numpy(v[None])


def replay(rule, returns, markets, active, cfg):
    result = old._backtest(rule, returns, markets, cfg)
    d = result["daily"]
    np.testing.assert_array_equal(result["weekly"].date.values, active.date.values)
    w = d.filter(regex="^weight_").values
    assert w.min() > -1e-9 and abs(w.sum(1)-1).max() < 1e-9
    if isinstance(rule, Rule) and not rule.instant:
        u = result["weekly"][["control_"+a for a in cfg.tickers]].values
        assert np.max(abs(u)) <= cfg.u_max+1e-5
    return d


def checkpoint(path, cfg):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    net = old.engine.BoxxValueNetwork(cfg, state["center"], state["scale"])
    net.load_state_dict(state)
    return net.eval()


def select(returns, markets, frame, cfg, nets):
    # Slice before any model evaluations. No test path or test turnover as input.
    cfg = replace(cfg, backtest_start=cfg.train_end)
    val = returns.loc[(returns.index >= cfg.train_end) & (returns.index < cfg.validation_end)]
    active = frame[(frame.date >= cfg.train_end) & (frame.date < cfg.validation_end)]
    market = markets[markets.date < cfg.validation_end]
    assert val.index.year.unique().tolist() == [2018]
    targets = {}
    for name, net in nets.items():
        rule = net if name == "Main9" else prev.Policy(net, active, cfg)
        d = replay(rule, val, market, active, cfg)
        targets[name] = float(d.turnover.sum())
        d.to_csv(OUT/f"validation_{name}.csv", index=False)
    target = float(np.median(list(targets.values())))
    rows, choice = [], {}
    for kind, grid in GRID.items():
        for value in grid:
            rule = Rule(active, cfg, kind, value)
            d = replay(rule, val, market, active, cfg)
            rows.append(dict(kind=kind, value=value, L1=d.turnover.sum(),
                             error=abs(d.turnover.sum()-target),
                             **old._performance_metrics(d.portfolio_return, cfg.initial_wealth,
                                                       d.wealth.iloc[-1], cfg.effective_cash_return)))
        choice[kind] = nearest(rows, kind)
    pd.DataFrame(rows).to_csv(OUT/"validation_selection.csv", index=False)
    return targets, target, choice


def nearest(rows, kind):
    return min((r for r in rows if r["kind"] == kind), key=lambda r: r["error"])["value"]


def performance(d, cfg, bp):
    w = d.filter(regex="^weight_").values
    ret = d.filter(regex="^return_").values
    initial = old._initial_weights(cfg)
    prevw = np.vstack([np.r_[initial, 1-initial.sum()], w[:-1]])
    drift = prevw*(1+ret)/(1+d.portfolio_return.values[:, None])
    trade = abs(w-drift)
    np.testing.assert_allclose(trade[:, :-1].sum(1), d.turnover, atol=1e-10)
    net = (1+d.portfolio_return)*(1-bp*1e-4*trade.sum(1))-1
    wealth = cfg.initial_wealth*(1+net).cumprod()
    if not bp:
        np.testing.assert_allclose(wealth, d.wealth)
    perf = old._performance_metrics(net, cfg.initial_wealth, wealth.iloc[-1], cfg.effective_cash_return)
    cash = d.set_index("date").weight_BOXX
    return dict(perf, bp=bp, final=wealth.iloc[-1], L1=d.turnover.sum(),
                all_L1=trade.sum(), trade_days=int((d.turnover > 1e-10).sum()),
                cash=cash.mean(), cash2020=cash.loc["2020-02":"2020-04"].mean(),
                cash2022=cash.loc["2022"].mean())


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    raw = json.loads((prev.BASE/"config.json").read_text())
    opts = {f.name: raw[f.name] for f in fields(old.Main9Config) if f.init and f.name in raw}
    opts["output_dir"] = OUT
    cfg = old.Main9Config(**opts)
    torch.set_num_threads(cfg.torch_threads)
    frame = pd.read_csv(prev.OUT/"weekly_states.csv", parse_dates=["date"], float_precision="round_trip")
    markets = prev.read("market_scenarios.csv")
    returns = prev.read("adjusted_prices.csv").set_index("date")[cfg.tickers].pct_change().dropna()
    original = checkpoint(prev.BASE/"value_network.pt", cfg)
    nets = dict(Main9=original, Main15_daily=original,
                Main15_retrained=checkpoint(prev.OUT/"weekly_network.pt", cfg),
                Main17=checkpoint(main17.OUT/"full.pt", cfg))
    targets, target, choice = select(returns, markets, frame, cfg, nets)
    print(targets, target, choice, flush=True)
    config = dict(main9=raw, validation_targets=targets, median=target, selected=choice,
                  grids={k: v.tolist() for k, v in GRID.items()}, costs_bp=[0, 10])
    (OUT/"config.json").write_text(json.dumps(config, indent=2))
    active = frame[frame.date >= cfg.backtest_start]
    paths = {"Main9": replay(original, returns, markets, active, cfg)}
    np.testing.assert_array_equal(paths["Main9"].wealth, prev.read("daily_portfolio.csv").wealth)
    for name, file in [("Main15_daily", prev.OUT/"daily_daily.csv"),
                       ("Main15_retrained", prev.OUT/"retrained_daily.csv"),
                       ("Main17", main17.OUT/"full_daily.csv"),
                       ("Main18_frozen", main18.OUT/"frozen_daily.csv"),
                       ("Main18_dynamic", main18.OUT/"dynamic_daily.csv")]:
        paths[name] = pd.read_csv(file, parse_dates=["date"], float_precision="round_trip")
    errors = {}
    for name, kind, value, monthly, instant in [
        ("hold", "partial", 0., False, False),
        ("matched", "partial", choice["partial"], False, False),
        ("monthly", "partial", choice["partial"], True, False),
        ("prox", "prox", choice["prox"], False, False),
        ("speed_cap", "partial", 1., False, False),
        ("instant", "partial", 1., False, True)]:
        policy = Rule(active, cfg, kind, value, monthly, instant)
        d = replay(policy, returns, markets, active, cfg)
        paths[name] = d
        detail = pd.DataFrame(policy.rows, index=active.date)
        detail.to_csv(OUT/f"{name}_targets.csv")
        errors[name] = detail.kkt.max()
    np.testing.assert_allclose(paths["hold"].wealth, paths["Main9"].benchmark_wealth, atol=1e-7)
    rows, segments = [], []
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for name, d in paths.items():
        assert len(d) == 2007
        np.testing.assert_array_equal(d.date, paths["Main9"].date)
        np.testing.assert_array_equal(d.weekly_policy_applied, paths["Main9"].weekly_policy_applied)
        np.testing.assert_array_equal(d.filter(regex="^return_"), paths["Main9"].filter(regex="^return_"))
        d.to_csv(OUT/f"{name}_daily.csv", index=False)
        for bp in (0, 10):
            rows.append(dict(model=name, **performance(d, cfg, bp)))
        for year, group in d.groupby(d.date.dt.year):
            segments.append(dict(model=name, year=year, L1=group.turnover.sum(),
                                 total=(1+group.portfolio_return).prod()-1, cash=group.weight_BOXX.mean()))
        if name in ("Main9", "Main17", "matched", "prox", "speed_cap", "hold"):
            for ax, series in zip(axes, (d.wealth, d.wealth/d.wealth.cummax()-1, d.weight_BOXX)):
                ax.plot(d.date, series, label=name, lw=1)
    for ax, label in zip(axes, ("Wealth USD", "Drawdown", "BOXX")):
        ax.set_ylabel(label)
        ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(OUT/"comparison.png")
    plt.close(fig)
    pd.DataFrame(segments).to_csv(OUT/"annual.csv", index=False)
    table = pd.DataFrame(rows)
    for ref in ("Main9", "Main17"):
        baseline = table[table.model == ref].set_index("bp")
        table["beats_"+ref] = ((table.cagr > table.bp.map(baseline.cagr)) &
                               (table.sharpe_ratio > table.bp.map(baseline.sharpe_ratio)))
    table.to_csv(OUT/"metrics.csv", index=False)
    (OUT/"kkt.json").write_text(json.dumps(errors, indent=2))
    cols = "model cagr sharpe_ratio maximum_drawdown annualized_volatility final L1 trade_days cash cash2020 beats_Main9 beats_Main17".split()
    gross = table[table.bp == 0]
    net = table[table.bp == 10]
    fig, ax = plt.subplots(figsize=(10, 5))
    for row in gross.itertuples():
        ax.scatter(row.L1, row.cagr)
        ax.annotate(row.model, (row.L1, row.cagr), fontsize=8)
    ax.set_xscale("symlog", linthresh=.1)
    ax.set_xlabel("Risky turnover L1")
    ax.set_ylabel("CAGR")
    fig.tight_layout()
    fig.savefig(OUT/"turnover.png")
    plt.close(fig)
    report = f"""# Main19 | Constrained QP versus learned policies

Primary policy = matched daily partial adjustment. Victory requires both CAGR
and Sharpe strictly higher than the named reference at equal cost assumptions.
Previously inspected 2019-01-02 through 2026-12-24 history. No test tuning.

## Gross
```
{gross[cols].to_string(index=False)}
```
## Ten basis points on each leg including BOXX
```
{net[cols].to_string(index=False)}
```

Apply a proportional wealth haircut after each close without changing relative
weights. No initial setup charge or terminal liquidation. Trade days require
risky L1 above 1e-10 after natural drift. Cash2020 covers February-April.

## Pre-test rule

Replay the four saved 2010-17 training / 2018 validation policies from the
original initial weights in 2018. Their cumulative risky L1 values are
{targets}. The median target is {target:.8f}. Choose nearest absolute
turnover on fixed log grids, first grid value breaks ties. Validation returns
are exploratory only. Selected parameters {choice}. No test turnover matching.

## Computation

Annual posterior excess m, conditional covariance S, gamma=2. Minimize
gamma x'Sx/2 - m'x over x>=0 and sum x<=1. Enumerate supports, solve
restricted linear systems with budget multiplier, and require KKT feasibility.
Maximum target KKT residual {max(errors.values()):.3g}. Unused funds earn
synthetic BOXX at exp(.03/252) daily gross. No learned target or forecasts
from future returns. Main9 saved monthly estimates use prior 252 sessions.
Daily risk uses Main15 filtered variance through decision close. Monthly uses
the same partial coefficient with frozen month-start covariance.

Move kappa times the target gap. Prox adds lambda ||x-w||^2/2 to the objective
then requests the entire proximal gap. Project requested speeds on the Main9
tangent restrictions intersected with finite-step feasibility and +/-0.5
per year. Main9 applies final simplex repair. Control interval 5/252 with
monthly clock reset. Speed_cap requests kappa=1 under those limits. Instant
waives the speed limit and is a reference only. Hold never trades.
All QP policies share the original realized return loop. Neural paths are
saved runs except Main9 re-executed and checked exactly. Risk exposures and
out-of-period trading differ even after validation matching. No causal or
independent future performance inference.
"""
    (OUT/"report.md").write_text(report, encoding="utf-8")
    print(report.split("## Pre-test")[0])


if __name__ == "__main__":
    main()

