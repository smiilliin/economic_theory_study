"""Main16. Matched Main15 training with log-volatility residual derivatives."""
from copy import deepcopy
from dataclasses import fields
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from . import main15 as prev
from . import main9 as old

engine = old.engine
OUT = prev.OUT.parent / "main16_risk_sensitivity"
GRID = (0., .01, .1, 1.)


def perturb(c, x):
    d = torch.exp(x)
    return d[:, :, None]*c*d[:, None, :]


def interior(w):
    return (w.min(1).values > 1e-5) & (w.sum(1) < 1-1e-5)


def derivatives(net, batch, cfg, graph=False):
    t, w, mu, c = batch
    x = torch.zeros_like(w, requires_grad=True)
    r = engine._residual(net, t, w, mu, perturb(c, x), cfg, True)[2]
    g = torch.autograd.grad(r.sum(), x, create_graph=graph)[0]
    return g[interior(w)]


def sample(pair, n, gen, cfg):
    mu, c = pair
    ix = torch.randint(len(mu), (n,), generator=gen)
    t = torch.rand(n, generator=gen)*cfg.horizon
    w = engine._states(n, cfg, gen)
    return t, w, mu[ix], c[ix]


def tensor_pair(frame, cfg):
    return tuple(torch.tensor(x, dtype=torch.float32) for x in engine._market_arrays(frame, cfg))


def diagnostic(net, batch, cfg):
    r = engine._residual(net, *batch, cfg, False)[2].detach()
    g = derivatives(net, batch, cfg)
    return dict(residual=float(r.square().mean().sqrt()),
                derivative=float(g.square().sum(1).mean().sqrt()), internal=len(g))


def train(cfg, norm, train_pair, val_pair, fraction):
    torch.manual_seed(cfg.random_seed)
    net = engine.BoxxValueNetwork(cfg, *norm)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate)
    gen = torch.Generator().manual_seed(cfg.random_seed+1)
    valgen = torch.Generator().manual_seed(cfg.random_seed+2)
    best, rows = np.inf, []
    start = perf_counter()
    for i in range(1, cfg.max_iterations+1):
        batch = sample(train_pair, cfg.collocation_batch_size, gen, cfg)
        t, w, mu, c = batch
        r = engine._residual(net, *batch, cfg, True)[2]
        mse = r.square().mean()
        penalty = derivatives(net, batch, cfg, bool(fraction)).square().sum(1).mean()
        if i == 1:
            balance = float(mse.detach()/penalty.detach().clamp_min(1e-12))
        weight = balance*fraction
        terminal = net(torch.full_like(t, cfg.horizon), w, mu, c).square().mean()
        loss = mse + 10*terminal + weight*penalty
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
        opt.step()
        val = np.nan
        if i == 1 or i % cfg.validation_interval == 0 or i == cfg.max_iterations:
            vb = sample(val_pair, cfg.validation_collocation_points, valgen, cfg)
            val = float(engine._residual(net, *vb, cfg, False)[2].detach().square().mean())
            if val < best-1e-7:
                best, it, state = val, i, deepcopy(net.state_dict())
        rows.append(dict(iteration=i, fraction=fraction, weight=weight,
                         mse=float(mse.detach()), derivative_mse=float(penalty.detach()),
                         loss=float(loss.detach()), validation_mse=val))
    net.load_state_dict(state)
    net.eval()
    return net, rows, dict(fraction=fraction, weight=weight, balance=balance,
                           checkpoint=it, seconds=perf_counter()-start)


def outputs(net, batch, cfg):
    t, w, mu, c = batch
    w = w.clone().requires_grad_(True)
    v = net(t, w, mu, c)
    grad = torch.autograd.grad(v.sum(), w)[0]
    raw = -grad/(2*cfg.control_cost)
    projected = engine._project_controls(raw, w.detach(), cfg)
    return v.detach()[:, None], grad, raw, projected


def sensitivity(net, batch, cfg):
    t, w, mu, c = batch
    ref = outputs(net, batch, cfg)
    for change in (-.2, -.1, 0., .1, .2):
        out = outputs(net, (t, w, mu, c*(1+change)**2), cfg)
        delta = [float((x-y).abs().sum(1).mean()) for x, y in zip(out, ref)]
        active = (out[2]-out[3]).abs().amax(1) > 1e-7
        yield dict(shift=change, value=delta[0], grad=delta[1], raw=delta[2],
                   projected=delta[3], active=float(active.float().mean()),
                   weekly_step=delta[3]*cfg.weekly_interval_days/252)


def finite_check(net, batch, cfg):
    model = deepcopy(net).double()
    t, w, m, c = [a.double() for a in batch]
    g = derivatives(model, (t, w, m, c), cfg)
    for eps in (.01, .001, .0001):
        cols = []
        for axis in torch.eye(w.size(1), dtype=w.dtype):
            def residual(sign):
                cov = perturb(c, sign*eps*axis.expand_as(w))
                return engine._residual(model, t, w, m, cov, cfg, False)[2].detach()
            cols.append((residual(1)-residual(-1))/(2*eps))
        err = torch.stack(cols, 1)[interior(w)]-g
        yield dict(eps=eps, rms=float(err.square().mean().sqrt()),
                   relative=float(err.norm()/g.norm()))


def fixed_solution(t, w, mu, cov, cfg):
    # With u=0, F_t + 1 + a F = 0 and F(T)=0.
    rf = cfg.effective_cash_return
    growth = rf + (w*(mu-rf)).sum(1)
    var = torch.einsum("bi,bij,bj->b", w, cov, w)
    a = (1-cfg.gamma)*(growth-.5*cfg.gamma*var)-cfg.rho
    dt = cfg.horizon-t
    small = a.abs() < 1e-8
    return torch.where(small, dt+.5*a*dt**2,
                       torch.expm1(a*dt)/torch.where(small, torch.ones_like(a), a))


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
    frame = pd.read_csv(prev.OUT/"weekly_states.csv", parse_dates=["date"],
                        float_precision="round_trip")
    train_frame = frame[(frame.date >= cfg.train_start) & (frame.date < cfg.train_end)]
    valid_frame = frame[(frame.date >= cfg.train_end) & (frame.date < cfg.validation_end)]
    mu, cov = engine._market_arrays(train_frame, cfg)
    features = np.concatenate((mu, np.stack([engine._cov_features_np(c) for c in cov])), 1)
    norm = features.mean(0), np.maximum(features.std(0), cfg.market_input_scale_floor)
    pairs = [tensor_pair(f, cfg) for f in (train_frame, valid_frame)]
    batches = {name: sample(pair, 2048, torch.Generator().manual_seed(1610+i), cfg)
               for i, (name, pair) in enumerate(zip(("train", "validation"), pairs))}
    nets, logs, stats, shifts, checks = {}, [], [], [], []
    for k in GRID:
        model, history, meta = train(cfg, norm, *pairs, k)
        nets[k] = model
        logs.extend(history)
        for split, batch in batches.items():
            d = diagnostic(model, batch, cfg)
            stats.append(dict(**meta, split=split, **d,
                              criterion=d["residual"]**2+meta["balance"]*d["derivative"]**2))
            shifts.extend(dict(fraction=k, split=split, **row)
                          for row in sensitivity(model, batch, cfg))
        checks.extend(dict(fraction=k, **row) for row in finite_check(
            model, tuple(a[:256] for a in batches["validation"]), cfg))
        print(stats[-1], flush=True)
    diag = pd.DataFrame(stats)
    val = diag[diag.split == "validation"].set_index("fraction")
    chosen = float(val.loc[list(GRID[1:]), "criterion"].idxmin())
    pd.DataFrame(logs).to_csv(OUT/"loss.csv", index=False)
    diag.to_csv(OUT/"diagnostics.csv", index=False)
    shifts = pd.DataFrame(shifts)
    shifts.to_csv(OUT/"sensitivity.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT/"finite_difference.csv", index=False)
    ref = torch.load(prev.OUT/"weekly_network.pt", map_location="cpu", weights_only=True)
    for key, value in nets[0].state_dict().items():
        torch.testing.assert_close(value, ref[key], rtol=0, atol=0)
    for name, k in (("control", 0), ("enhanced", chosen)):
        torch.save(nets[k].state_dict(), OUT/f"{name}.pt")
    config = dict(main9=raw, fractions=GRID, chosen=chosen, weight=val.loc[chosen, "weight"],
                  seeds=[1610, 1611], weekly_source=str(prev.OUT/"weekly_states.csv"),
                  exact_control=True, control_cost=cfg.control_cost)
    (OUT/"config.json").write_text(json.dumps(config, indent=2))
    # Historical paths enter only after selection.
    returns = prev.read("adjusted_prices.csv").set_index("date")[cfg.tickers].pct_change().dropna()
    markets = prev.read("market_scenarios.csv")
    active = frame[frame.date >= cfg.backtest_start]
    paths = {}
    for label, name in (("Main9", "frozen"), ("Main15_daily", "daily"),
                        ("Main15_retrained", "retrained")):
        paths[label] = pd.read_csv(prev.OUT/f"{name}_daily.csv", parse_dates=["date"],
                                   float_precision="round_trip")
    for label, k in (("control", 0), ("Main16", chosen)):
        policy = prev.Policy(nets[k], active, cfg)
        result = old._backtest(policy, returns, markets, cfg)
        paths[label] = result["daily"]
        np.testing.assert_array_equal(result["weekly"].date.values, active.date.values)
        result["weekly"].to_csv(OUT/f"{label}_weekly.csv", index=False)
        pd.DataFrame(policy.responses, index=active.date).to_csv(OUT/f"{label}_responses.csv")
    np.testing.assert_array_equal(paths["control"].wealth, paths["Main15_retrained"].wealth)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    metrics = {}
    for label, d in paths.items():
        np.testing.assert_array_equal(d.date, paths["Main9"].date)
        np.testing.assert_array_equal(d.filter(regex="^return_"), paths["Main9"].filter(regex="^return_"))
        d.to_csv(OUT/f"{label}_daily.csv", index=False)
        cash = d.set_index("date").weight_BOXX
        perf = old._performance_metrics(d.portfolio_return, cfg.initial_wealth,
                                        float(d.wealth.iloc[-1]), cfg.effective_cash_return)
        metrics[label] = dict(perf, final=d.wealth.iloc[-1], L1=d.turnover.sum(),
                              cash2020=cash.loc["2020-02":"2020-04"].mean(),
                              cash2022=cash.loc["2022"].mean(),
                              updates=int(d.weekly_policy_applied.sum()))
        if label != "control":
            for ax, y in zip(axes, (d.wealth, d.wealth/d.wealth.cummax()-1, d.weight_BOXX)):
                ax.plot(d.date, y, label=label, lw=1)
    for ax, label in zip(axes, ("Wealth USD", "Drawdown", "BOXX weight")):
        ax.set_ylabel(label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/"paths.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    val[["residual", "derivative"]].plot.bar(ax=axes[0], title="Validation RMS")
    shifts[shifts.split == "validation"].pivot(index="shift", columns="fraction",
        values="projected").plot(ax=axes[1], title="Mean projected control L1 change")
    fig.tight_layout()
    fig.savefig(OUT/"validation.png")
    plt.close(fig)
    (OUT/"metrics.json").write_text(json.dumps(metrics, indent=2))
    table = pd.DataFrame(metrics).T
    cols = "cagr sharpe_ratio maximum_drawdown annualized_volatility final L1 cash2020 cash2022".split()
    win = (table.loc["Main16", cols[:2]] > table.loc["control", cols[:2]]).all()
    report = f"""# Main16 | Log volatility derivatives of the Main9 residual

Selected positive fraction {chosen}, lambda {config['weight']:.8g}.
Joint CAGR and Sharpe improvement over Main15 retrained = {win}.
Control matches the saved Main15 retrained parameters and wealth exactly.
Main15_daily retains the original Main9 checkpoint. Historical replay
2019-01-02 to 2026-12-24 has been inspected repeatedly. No test tuning.
L1 counts risky trades after drift. Cash windows are Feb-Apr 2020 and 2022.

```
{table[cols].to_string()}
```

## Validation, independent draws within the 2018 validation period
```
{val.to_string()}
{shifts[(shifts.split=="validation") & shifts.fraction.isin([0.,chosen])].to_string(index=False)}
```

All candidates use the same 391 train and 57 validation market rows,
training normalization, 96x96 network, seed 817, Adam, 240 steps and
original validation residual checkpoint rule. Lambda equals fraction
times first training batch R MSE divided by mean squared gradient norm.
Rank positive fractions by validation R MSE plus that same initial ratio
times mean squared gradient norm on 2048 matched samples. Zero is the
separate comparator. Runtime includes derivative logging for control.

Autograd differentiates R at fixed time, weights and means through
diag(exp x) Sigma diag(exp x) including network normalization. Derivative
loss uses interior weights and cash above 1e-5, with original box projection.
R uses all states. Double precision central differences check all five axes.
Sensitivity is mean absolute change (vector L1) under common volatility
shifts. Active indicates a changed raw control. Control cost {cfg.control_cost}
scales gradient by -1/(2 cost) before projection and 5/252 integration.
Weekly step precedes final simplex repair. No objective rewards larger trades.

For frozen weights with u=0, F_t+1+aF=0, a=(1-gamma)(growth-gamma*variance/2)-rho,
F(T)=0 gives expm1(a(T-t))/a with continuous zero limit. This sign check
does not identify the exact finite-cost policy. Smaller PDE errors alone
cannot establish policy accuracy or out-of-sample improvement.
"""
    (OUT/"report.md").write_text(report, encoding="utf-8")
    print(report.split("##")[0])


if __name__ == "__main__":
    main()

