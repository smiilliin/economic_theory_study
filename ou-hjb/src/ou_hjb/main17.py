"""Main17. Market-driven risky weight dynamics in the conditional Main9 HJB."""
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

from .main16 import sample, tensor_pair, sensitivity

OUT = prev.OUT.parent / "main17_weight_dynamics"
MODES = ("control", "drift_cross", "full")


def moments(w, m, cov):
    # B maps risky return shocks to weight shocks. G = B L.
    B = torch.diag_embed(w) - w.unsqueeze(2)*w.unsqueeze(1)
    bc = B @ cov
    cross = (bc @ w.unsqueeze(2)).squeeze(2)
    drift = (B @ m.unsqueeze(2)).squeeze(2) - cross
    return drift, bc @ B.transpose(1, 2), cross


def trace_term(g, w, A, graph):
    rows = [torch.autograd.grad(x.sum(), w, create_graph=graph, retain_graph=True)[0]
            for x in g.unbind(1)]
    return .5*(A*torch.stack(rows, 1)).sum((1, 2))


def residual(net, batch, cfg, mode, graph):
    if mode == "control":
        return engine._residual(net, *batch, cfg, graph)[2]
    if mode not in MODES:
        raise ValueError(mode)
    t, w, mu, cov = batch
    t = t.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    value = net(t, w, mu, cov)
    ft, g = torch.autograd.grad(value.sum(), (t, w), create_graph=True)
    u = engine._project_controls(-g/(2*cfg.control_cost), w, cfg)
    p = 1-cfg.gamma
    rf = cfg.effective_cash_return
    m = mu-rf
    q = torch.einsum("bi,bij,bj->b", w, cov, w)
    a = p*(rf+(w*m).sum(-1))-.5*cfg.gamma*p*q-cfg.rho
    r = ft+1+a*value+(u*g).sum(-1)+cfg.control_cost*u.square().sum(-1)
    b, A, c = moments(w, m, cov)
    r = r+((b+p*c)*g).sum(-1)
    if mode == "full":
        r = r+trace_term(g, w, A, graph)
    return r


def quadrature(cfg):
    # One risky asset, fixed shares, integrated discounted wealth power.
    z, prob = np.polynomial.hermite.hermgauss(48)
    x, wt = np.polynomial.legendre.leggauss(40)
    t = torch.tensor(.25, dtype=torch.double, requires_grad=True)
    w = torch.tensor(.55, dtype=torch.double, requires_grad=True)
    tau = cfg.horizon-t
    h = tau*torch.tensor((1+x)/2)[:, None]
    rf, m, var, p = cfg.effective_cash_return, .09, .16, 1-cfg.gamma
    risky = torch.exp((rf+m-.5*var)*h+torch.sqrt(2*var*h)*torch.tensor(z))
    wealth = (1-w)*torch.exp(rf*h)+w*risky
    f = tau/2*(torch.tensor(np.outer(wt, prob/np.sqrt(np.pi)))*
               torch.exp(-cfg.rho*h)*wealth.pow(p)).sum()
    ft, g = torch.autograd.grad(f, (t, w), create_graph=True)
    hess = torch.autograd.grad(g, w)[0]
    base = ft+1+(p*(rf+w*m)-.5*cfg.gamma*p*var*w*w-cfg.rho)*f
    b, A, c = moments(w.reshape(1, 1), w.new_tensor([[m]]), w.new_tensor([[[var]]]))
    full = base+(b+p*c).squeeze()*g+.5*A.squeeze()*hess
    return dict(value=f.item(), original_residual=base.item(), full_residual=full.item())


def train(cfg, norm, train_pair, val_pair, mode):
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
        mse = residual(net, batch, cfg, mode, True).square().mean()
        terminal = net(torch.full_like(t, cfg.horizon), w, mu, c).square().mean()
        loss = mse + 10*terminal
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
        opt.step()
        val = np.nan
        if i == 1 or i % cfg.validation_interval == 0 or i == cfg.max_iterations:
            vb = sample(val_pair, cfg.validation_collocation_points, valgen, cfg)
            val = float(residual(net, vb, cfg, mode, False).detach().square().mean())
            if val < best-1e-7:
                best, it, state = val, i, deepcopy(net.state_dict())
        rows.append(dict(iteration=i, mode=mode, loss=loss.item(), validation_mse=val))
    net.load_state_dict(state)
    net.eval()
    return net, rows, dict(checkpoint=it, seconds=perf_counter()-start)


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
    batches = {name: sample(pair, 2048, torch.Generator().manual_seed(1710+i), cfg)
               for i, (name, pair) in enumerate(zip(("train", "validation"), pairs))}
    nets, logs, stats, shifts, timing = {}, [], [], [], {}
    ref = torch.load(prev.OUT/"weekly_network.pt", map_location="cpu", weights_only=True)
    for mode in MODES:
        net, rows, timing[mode] = train(cfg, norm, *pairs, mode)
        if mode == "control":
            for key, value in net.state_dict().items():
                torch.testing.assert_close(value, ref[key], rtol=0, atol=0)
        nets[mode] = net
        torch.save(net.state_dict(), OUT/f"{mode}.pt")
        logs.extend(rows)
        for split, batch in batches.items():
            errors = {eq: residual(net, batch, cfg, eq, False).detach().square().mean().sqrt().item()
                      for eq in MODES}
            stats.append(dict(model=mode, split=split, **errors))
            shifts.extend(dict(model=mode, split=split, **row)
                          for row in sensitivity(net, batch, cfg))
        print(mode, timing[mode], stats[-1], flush=True)
    pd.DataFrame(logs).to_csv(OUT/"loss.csv", index=False)
    diag = pd.DataFrame(stats)
    diag.to_csv(OUT/"diagnostics.csv", index=False)
    shifts = pd.DataFrame(shifts)
    shifts.to_csv(OUT/"sensitivity.csv", index=False)
    check = quadrature(cfg)
    config = dict(main9=raw, timing=timing, quadrature=check,
                  seeds=[1710, 1711], weekly_source=str(prev.OUT/"weekly_states.csv"),
                  exact_control=True, control_cost=cfg.control_cost)
    (OUT/"config.json").write_text(json.dumps(config, indent=2))
    # Historical paths enter only after all training.
    returns = prev.read("adjusted_prices.csv").set_index("date")[cfg.tickers].pct_change().dropna()
    markets = prev.read("market_scenarios.csv")
    active = frame[frame.date >= cfg.backtest_start]
    paths = {}
    for label, name in (("Main9", "frozen"), ("Main15_daily", "daily"),
                        ("Main15_retrained", "retrained")):
        paths[label] = pd.read_csv(prev.OUT/f"{name}_daily.csv", parse_dates=["date"],
                                   float_precision="round_trip")
    for label in MODES:
        policy = prev.Policy(nets[label], active, cfg)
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
        assert len(d) == 2007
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
    val = diag[diag.split == "validation"].set_index("model")[list(MODES)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    val.plot.bar(ax=axes[0], title="RMS by equation", rot=0)
    vs = shifts[shifts.split == "validation"]
    vs.pivot(index="shift", columns="model", values="projected").plot(
        ax=axes[1], title="Projected policy L1 change")
    fig.tight_layout()
    fig.savefig(OUT/"validation.png")
    plt.close(fig)
    (OUT/"metrics.json").write_text(json.dumps(metrics, indent=2))
    table = pd.DataFrame(metrics).T
    cols = "cagr sharpe_ratio maximum_drawdown annualized_volatility final L1 cash2020 cash2022".split()
    win = (table.loc["full", cols[:2]] > table.loc["control", cols[:2]]).all()
    report = f"""# Main17 | Self-financing risky weights

Full model joint CAGR and Sharpe improvement over Main15 retrained = {win}.
Control exactly reproduces Main15 retrained parameters and wealth.
Main15_daily uses the original checkpoint. Historical replay of 2007 sessions,
2019-01-02 to 2026-12-24, repeatedly inspected. No test tuning.
L1 counts risky trades after drift. Cash windows are Feb-Apr 2020 and 2022.

```
{table[cols].to_string()}
```

## 2018 validation RMS
Compare models down each column, keeping the equation fixed.
```
{val.to_string()}
{vs.to_string(index=False)}
```
Sensitivity measures mean absolute changes (vector L1) under common
volatility shifts. Active denotes a projection changing the raw control.
Weekly step is projected control change times 5/252 before simplex repair.

## Conditional equation

For p=1-gamma=-1 write discounted CRRA continuation as W^p F/p in
current time units. Dividing by the negative W^p/p turns maximization
into minimization. F(T)=0. Retain Main9's running source 1 and quadratic
penalty k=(gamma-1)eta/2=1 in the reduced objective. No wealth haircut.
With m=mu-r, q=w' Sigma w and B=diag(w)-ww', returns move weights by
b=Bm-c and G=BL where c=B Sigma w is their cross covariance with dW/W.
A=B Sigma B'. Cash equals 1-sum(w), with trading speed -sum(u).
Ito on W^p F gives the mixed coefficient p c with no extra half.

0 = F_t + 1 + [p(r+w'm)-gamma p q/2-rho] F
    + min_u [u' grad F + k u'u]
    + (b+p c)' grad F + tr(A Hess F)/2.

Control drops both added terms. Drift_cross drops only the trace for
diagnosis. Full computes all five Hessian rows by autograd including
parameter derivatives. Keep tangent cone projection of -grad F/(2k),
box limits and original post-return weekly execution. Monthly parameters
and filtered GARCH states are frozen within each PDE. No stochastic
GARCH transition. All models share training normalization, initialization,
samples, Adam, 240 updates and checkpoint rule using own validation PDE.
Timing and iterations are in config.json. Selection precedes replay.

Independent one-risky-asset fixed-share check, u=0. Integrate discounted
expected wealth power by time Legendre and Gaussian Hermite quadrature.
Initial w=.55, excess drift=.09, volatility=.4, remaining time=1.75.
{check}
This verifies the market generator for a fixed-share benchmark only.
"""
    (OUT/"report.md").write_text(report, encoding="utf-8")
    print(report.split("##")[0])


if __name__ == "__main__":
    main()

