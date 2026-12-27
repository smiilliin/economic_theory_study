"""Matched five-session Bellman residuals for conditional and evolving GARCH risk."""
from copy import deepcopy
from dataclasses import fields
import json
import math
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import main9 as old, main15 as prev, main17 as prior

OUT = prev.OUT.parent/"main18_garch_bellman"
RUNS = ((817, 8), (817, 16), (818, 8))
N = 5


def inputs(frame, diag, cfg):
    # Only an estimate dated on or before the close in the same month is eligible.
    _, c = old.engine._market_arrays(frame, cfg)
    mu = frame[["mu_"+s for s in cfg.tickers]].values
    sd = np.sqrt(c.diagonal(axis1=1, axis2=2))
    corr = c/sd[:, :, None]/sd[:, None, :]
    pars = []
    for col in ("garch_omega_daily2", "garch_alpha1", "garch_beta1"):
        tab = diag.pivot(index="date", columns="ticker", values=col)[cfg.tickers]
        pos = tab.index.get_indexer(frame.date, method="pad")
        assert (pos >= 0).all() and (tab.index[pos].to_period("M") ==
                                      pd.DatetimeIndex(frame.date).to_period("M")).all()
        pars.append(tab.values[pos])
    return tuple(torch.tensor(a, dtype=torch.float32)
                 for a in (mu, sd**2/252, corr, *pars))


def features(s):
    mu, h, corr, omega, a, b = s
    i, j = torch.triu_indices(N, N, 1)
    return torch.cat([mu, h.log(), corr[..., i, j], torch.log1p(omega*1e6), a, b], -1)


class Value(nn.Module):
    def __init__(self, train):
        super().__init__()
        x = features(train)
        self.register_buffer("center", x.mean(0))
        self.register_buffer("scale", x.std(0, unbiased=False).clamp_min(.001))
        self.layers = nn.Sequential(nn.Linear(1+N+x.size(1), 96), nn.Tanh(),
                                    nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 1))

    def norm(self, s):
        return (features(s)-self.center)/self.scale

    def forward(self, tau, w, x):
        z = torch.cat([tau[..., None]-1, 2*w-1, x], -1)
        return tau + .1*tau.square()*self.layers(z).squeeze(-1)


def shocks(count, paths, gen):
    # Symmetric three-point innovations, matching Gaussian moments through order five.
    draw = torch.randint(6, (count, paths//2, 5, N), generator=gen)
    z = ((draw == 0).float()-(draw == 1).float())*math.sqrt(3)
    return torch.cat([z, -z], 1)


def simulate(s, days, z, dynamic, cfg):
    mu, h, corr, omega, a, b = s
    eps = z @ torch.linalg.cholesky(corr).transpose(-1, -2)[:, None]
    h = h[:, None].expand(-1, z.shape[1], -1)
    paths = []
    for j in range(5):
        active = (days > j)[:, None, None]
        innovation = h.sqrt()*eps[:, :, j]
        gross = 1+mu[:, None]/252+innovation
        paths.append(torch.where(active, gross, 1.))
        if dynamic:
            h = torch.where(active, omega[:, None]+a[:, None]*innovation.square()
                            + b[:, None]*h, h)
    prices = torch.stack(paths, 2).cumprod(2)
    if not (prices.min() > 0 and h.min() > 0):
        raise ArithmeticError("Outside positive gross or variance support")
    return prices, h


def prepare(net, batch, dynamic, cfg):
    left, w, s, z = batch
    days = left.clamp_max(5)
    dt = days/252
    prices, h = simulate(s, days, z, dynamic, cfg)
    future = [v[:, None].expand(-1, z.shape[1], *v.shape[1:]) for v in s]
    future[1] = h
    j = torch.arange(1, 6)[None, :]
    cash = torch.exp(cfg.effective_cash_return*torch.minimum(days[:, None], j)/252)
    # Daily left-endpoint running flow, k=0 through days-1.
    discount = torch.exp(-cfg.rho*j/252)*(j < days[:, None])
    return (w, dt, prices, cash, discount, (left-days)/252, net.norm(future))


def objective(net, data, u, cfg):
    w, dt, prices, cash, discount, tau, x = data
    y = w+dt[:, None]*u
    risky = prices*y[:, None, None, :]
    G = risky.sum(-1)+cash[:, None]*(1-y.sum(1))[:, None, None]
    end = risky[:, :, -1]/G[:, :, -1, None]
    power = G.pow(1-cfg.gamma)
    flow = (1+(power*discount[:, None]).sum(-1))/252
    flow = flow*(1+cfg.control_cost*u.square().sum(1))[:, None]
    cont = torch.exp(-cfg.rho*dt)[:, None]*power[:, :, -1]*net(
        tau[:, None].expand_as(power[:, :, -1]), end, x)
    return (flow+cont).mean(1)


def project(v, w, dt, cap):
    lower = (-w/dt[:, None]).clamp_min(-cap)
    budget = ((1-w.sum(1))/dt).clamp_min(0)
    def clip(x):
        return torch.maximum(x.clamp_max(cap), lower)
    u = clip(v)
    if (u.sum(1) <= budget).all():
        return u
    lo, hi = torch.zeros_like(budget), (v-lower).amax(1).clamp_min(0)
    for _ in range(22):
        mid = (lo+hi)/2
        over = clip(v-mid[:, None]).sum(1) > budget
        lo, hi = torch.where(over, mid, lo), torch.where(over, hi, mid)
    return torch.where((u.sum(1) > budget)[:, None], clip(v-hi[:, None]), u)


def solve(net, data, cfg, steps=3, start=None):
    w, dt = data[:2]
    u = torch.zeros_like(w) if start is None else start.detach()
    for _ in range(steps):
        u = u.detach().requires_grad_()
        g = torch.autograd.grad(objective(net, data, u, cfg).sum(), u)[0]
        u = project(u.detach()-g/(2*cfg.control_cost*dt[:, None]), w, dt, cfg.u_max)
    return u.detach()


def sample(s, size, paths, gen, cfg):
    ix = torch.randint(len(s[0]), (size,), generator=gen)
    left = torch.randint(1, round(252*cfg.horizon)+1, (size,), generator=gen)
    w = old.engine._states(size, cfg, gen)
    return left, w, tuple(v[ix] for v in s), shocks(size, paths, gen)


def residual(net, batch, dynamic, cfg, audit=False):
    left, w, s, _ = batch
    data = prepare(net, batch, dynamic, cfg)
    u = solve(net, data, cfg)
    q = objective(net, data, u, cfg)
    r = (net(left/252, w, net.norm(s))-q)/data[1]
    if not audit:
        return r
    more = solve(net, data, cfg, 5, u)
    gap = (q-objective(net, data, more, cfg)).detach()
    return dict(rms=r.detach().square().mean().sqrt().item(),
                max_abs_gap=gap.abs().max().item(), mean_gap=gap.mean().item(),
                max_action_error=(u-more).abs().max().item(),
                mean_l1=u.abs().sum(1).mean().item())


def train(s, validation, seed, paths, dynamic, cfg):
    torch.manual_seed(seed)
    net = Value(s)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate)
    gen = torch.Generator().manual_seed(seed+1)
    best, logs = np.inf, []
    start = perf_counter()
    for i in range(1, cfg.max_iterations+1):
        batch = sample(s, 64, paths, gen, cfg)
        loss = residual(net, batch, dynamic, cfg).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        val = np.nan
        if i == 1 or i % cfg.validation_interval == 0:
            val = residual(net, validation, dynamic, cfg).detach().square().mean().item()
            if val < best:
                best, state, it = val, deepcopy(net.state_dict()), i
        logs.append(dict(seed=seed, paths=paths, dynamic=dynamic, step=i,
                         train_mse=loss.item(), validation_mse=val))
    net.load_state_dict(state)
    return net.eval(), logs, dict(seconds=perf_counter()-start, checkpoint=it, best=best)


class Policy:
    def __init__(self, net, s, dynamic):
        self.net, self.s, self.dynamic = net, s, dynamic
        self.z = shocks(1, 64, torch.Generator().manual_seed(1806))
        self.rows = []

    def policy(self, t, w, mu, frozen, cfg):
        i = len(self.rows)
        s = tuple(v[i:i+1] for v in self.s)
        torch.testing.assert_close(s[0], mu)
        left = ((cfg.horizon-t)*252).round().long()
        def action(market):
            data = prepare(self.net, (left, w, market, self.z), self.dynamic, cfg)
            return solve(self.net, data, cfg)
        u = action(s)
        monthly = frozen.diagonal(dim1=1, dim2=2)/252
        other = action((mu, monthly, *s[2:]))
        y = w+5/252*u
        assert y.min() >= -1e-6 and y.sum() <= 1+1e-6
        self.rows.append(dict(vol_response=float((u-other).abs().sum()*5/252),
                              cash=float(1-y.sum()), avg_vol=float((s[1]*252).sqrt().mean())))
        return u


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
    diag = prev.read("monthly_bayesian_garch.csv")
    s = inputs(train_frame, diag, cfg)
    vs = inputs(valid_frame, diag, cfg)
    validation = sample(vs, 128, 32, torch.Generator().manual_seed(1803), cfg)
    audit = sample(vs, 192, 128, torch.Generator().manual_seed(1804), cfg)
    models, logs, timings, diagnostics = {}, [], {}, []
    for seed, count in RUNS:
        for dynamic in (False, True):
            label = "dynamic" if dynamic else "frozen"
            if (seed, count) != RUNS[0]:
                label += f"_{seed}_{count}"
            net, history, timings[label] = train(s, validation, seed, count, dynamic, cfg)
            logs.extend(history)
            torch.save(net.state_dict(), OUT/f"{label}.pt")
            models[label] = net, dynamic
            for transition in (False, True):
                for mc in (16, 128):
                    z = audit[-1][:, :mc//2]
                    batch = (*audit[:-1], torch.cat((z, -z), 1))
                    diagnostics.append(dict(model=label, transition=transition, paths=mc,
                        **residual(net, batch, transition, cfg, True)))
            print(label, timings[label], diagnostics[-1], flush=True)
    pd.DataFrame(logs).to_csv(OUT/"loss.csv", index=False)
    audit_table = pd.DataFrame(diagnostics)
    audit_table.to_csv(OUT/"validation.csv", index=False)
    config = dict(main9=raw, runs=RUNS, timings=timings, batch=64, selection_paths=32,
                  audit_paths=[16, 128], execution_paths=64, seeds=[1803, 1804, 1806],
                  source=str(prev.OUT/"weekly_states.csv"), action_steps=3)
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
    paths["Main17"] = pd.read_csv(prior.OUT/"full_daily.csv", parse_dates=["date"],
                                   float_precision="round_trip")
    test_s = inputs(active, diag, cfg)
    mu, h, corr, omega, a, b = test_s
    mean = h
    for _ in range(5):
        mean = omega+(a+b)*mean
    pd.DataFrame(dict(date=active.date, h=h.mean(1).numpy(), expected_day5=mean.mean(1).numpy(),
                      persistence=(a+b).mean(1).numpy(),
                      nonstationary=((a+b) >= 1).sum(1).numpy())).to_csv(OUT/"persistence.csv", index=False)
    responses = {}
    for label, (net, dynamic) in models.items():
        policy = Policy(net, test_s, dynamic)
        result = old._backtest(policy, returns, markets, cfg)
        paths[label] = result["daily"]
        np.testing.assert_array_equal(result["weekly"].date.values, active.date.values)
        result["weekly"].to_csv(OUT/f"{label}_weekly.csv", index=False)
        response = pd.DataFrame(policy.rows, index=active.date)
        response.to_csv(OUT/f"{label}_responses.csv")
        responses[label] = response.vol_response.mean()
        print(label, result["summary"]["final_wealth"], flush=True)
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
        if label not in models or label in ("dynamic", "frozen"):
            for ax, y in zip(axes, (d.wealth, d.wealth/d.wealth.cummax()-1, d.weight_BOXX)):
                ax.plot(d.date, y, label=label, lw=1)
    for ax, label in zip(axes, ("Wealth USD", "Drawdown", "BOXX weight")):
        ax.set_ylabel(label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/"paths.png")
    plt.close(fig)

    (OUT/"metrics.json").write_text(json.dumps(metrics, indent=2))
    table = pd.DataFrame(metrics).T
    cols = "cagr sharpe_ratio maximum_drawdown annualized_volatility final L1 cash2020 cash2022".split()
    validation_table = audit_table[audit_table.paths == 128]
    validation_table.pivot(index="model", columns="transition", values="rms").plot.bar(
        figsize=(10, 5), rot=25, title="2018 Bellman RMS by transition (True = dynamic)")
    plt.tight_layout()
    plt.savefig(OUT/"validation.png")
    plt.close()
    win = (table.loc["dynamic", cols[:2]] > table.loc["frozen", cols[:2]]).all()
    report = f"""# Main18 | Weekly Bellman experiment

Primary seed 817, eight training paths. Joint CAGR and Sharpe improvement
over discrete frozen = {win}. Other runs are sensitivity checks only.
Repeatedly inspected history, no test selection. L1 is risky turnover.
Cash averages cover February-April 2020 and 2022.

```
{table[cols].to_string()}
```

## From Main17 to discrete control

Let p=1-gamma=-1 and write continuation utility as W^p F/p in current
discount units. Dividing by the negative wealth factor gives minimization.
The source is 1+k||u||^2 with k=(gamma-1)eta/2=1. This is an objective cost,
without any wealth haircut. Let d=min(5, remaining sessions), D=d/252.
Choose y=w+D u at the start with |u_i|<=.5, y>=0 and sum(y)<=1. Cash
absorbs the remaining trade. Hold shares fixed until the next decision.
For cumulative risky gross P_ij and cash exp(r j/252), define

    G_j = sum_i y_i P_ij + (1-sum y) exp(r j/252)
    w'_i = y_i P_id / G_d
    M_j = exp(-rho j/252) G_j^p
    F(t,w,s) = min_u E[sum_(j=0..d-1) M_j (1+k||u||^2)/252
                        + M_d F(t+D,w',s')], F(T)=0.

G_0=1. The small-step expansion of G^p already supplies p growth and
p(p-1) q/2. Joint changes of weights and wealth supply the Main17 cross,
drift and diffusion terms. Adding those terms explicitly would count
risk twice. Bellman RMS here is (F - mean target)/D, squared only after
conditional averaging. It includes finite-step and sampling error and
cannot be compared numerically with a differential PDE loss.

## State, transitions and information

Use saved Main15 closing variances h in daily simple-return units,
annual Bayesian means, correlation C and omega, alpha, beta known at
that month's first session from 252 prior returns. Both models condition
on the same parameters. Simulate simple return mu/252 + sqrt(h) z where
z=chol(C) times independent 0 or +/-sqrt(3) with probabilities 2/3,
1/6, 1/6. Bounded shocks match Gaussian first four moments. Require
positive realized gross on sampled paths, with no clipping. This local
model does not guarantee positivity for arbitrarily large extrapolated h.
Cash compounds at exp(r/252). Simulated innovations are centered at
Bayesian drift. Historical Main15 filtering instead subtracts r/252 and
the fitted excess mean. This deliberate recentering preserves

    h' = omega + alpha h z^2 + beta h
    E[h'|h] = omega + (alpha+beta) h.

The frozen comparison sets h'=h throughout each forecast. Reversion
toward omega/(1-alpha-beta) only applies below unit persistence.
Monthly parameters remain fixed inside scenarios. In historical replay
both refresh actual filtered h after each close, reset time and the
five-day schedule on the first session of each month as in Main9.
A month reset can interrupt a modeled five-day interval.

## Numerical design and limitations

96x96 tanh, train-only standardization of means, log variance, correlation,
log1p(1e6 omega), alpha and beta. F=tau+.1 tau^2 network, tau years left.
This imposes zero terminal value and unit terminal slope. Adam, 240 steps,
matched random streams within each pair. Differentiate both sides with
the approximate minimizer held fixed. Three projected gradient steps
from zero with step 1/(2kD), box and budget projection. No global
optimality claim. Gap compares three versus eight steps on identical paths.
Validation selection uses fixed independent 2018 draws. Held-out audit
uses new draws on the same 2018 market states. Antithetic paths with a
fixed separate execution stream. No seed chosen from historical returns.

Mean absolute risky allocation change at matched drifted weights when
substituting monthly variance for daily variance, on each policy path
{responses}

```
{validation_table.to_string(index=False)}
```
"""
    (OUT/"report.md").write_text(report, encoding="utf-8")
    print(report.split("##")[0])


if __name__ == "__main__":
    main()

