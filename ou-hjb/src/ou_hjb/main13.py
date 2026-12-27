"""Offline nested walk-forward covariance study. All matrices in daily units."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[2] / "results"
OUT = ROOT / "main13_macro_covariance"
H = (1, 5, 21)
LOW = np.tril_indices(3, -1)
D = np.arange(3)
GRID = (0., .25, .5, 1.)


def data():
    def read(name):
        frame = pd.read_csv(ROOT / name, index_col="date", parse_dates=True)
        assert frame.index.is_unique and frame.index.is_monotonic_increasing
        return frame

    r = read("main11_shrunk/actual_daily_returns.csv")[["V", "KO", "LIN"]]
    x = read("main11/fred_macro_spreads.csv")[["TS", "CS"]]
    panel = r.join(x.reindex(r.index).ffill().shift(2)).iloc[2:]
    assert np.isfinite(panel.values).all()
    return panel


def outer(y):
    return y[..., None] * y[:, None, :]


def sd(c):
    return np.sqrt(np.diagonal(c, axis1=-2, axis2=-1))


def corr(c):
    v = sd(c)
    return c / (v[..., :, None] * v[..., None, :])


def scale(c, v):
    return corr(c) * v[..., :, None] * v[..., None, :]


def score(c, s):
    return np.linalg.slogdet(c)[1] + np.trace(np.linalg.solve(c, s), axis1=-2, axis2=-1)


def factor(base, z, b):
    l = np.broadcast_to(base, (len(z), 3, 3)).copy()
    u = z @ b
    l[:, D, D] *= np.exp(u[:, :3])
    l[:, *LOW] += u[:, 3:] * base[LOW[0], LOW[0]]
    return l


def slopes(base, z, y):
    # Fixed Ledoit-Wolf intercept. Differentiate logdet + squared whitened residual.
    def objective(p):
        l = factor(base, z, p.reshape(2, 6))
        inv = np.linalg.inv(l)
        w = (inv @ y[..., None])[..., 0]
        loss = 2 * np.log(l[:, D, D]).sum() + (w*w).sum()
        g = 2 * inv.transpose(0, 2, 1) @ (np.eye(3) - outer(w))
        grad = np.column_stack((g[:, D, D]*l[:, D, D],
                                g[:, *LOW]*base[LOW[0], LOW[0]]))
        return loss/len(y) + .1*(p@p), (z.T @ grad).ravel()/len(y) + .2*p

    opt = minimize(objective, np.zeros(12), jac=True, method="L-BFGS-B",
                   bounds=[(-.35, .35)]*12)
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.reshape(2, 6)


def price_paths(y, n, c):
    # At index t only innovations strictly before t are available.
    e = c.copy()
    ew = []
    for ret in y[n:]:
        ew.append(e)
        e = .94*e + .06*np.outer(ret, ret)
    vars_ = []
    params = []
    for series in y.T:
        fit = arch_model(100*series[:n], mean="Zero", rescale=False).fit(disp="off")
        if fit.convergence_flag:
            raise RuntimeError(fit.optimization_result.message)
        omega, a, b = fit.params
        params.append([omega, a, b])
        v = fit.conditional_volatility[-1]**2 / 10000
        path = []
        for r in series[n-1:-1]:
            v = omega/10000 + a*r*r + b*v
            path.append(v)
        vars_.append(path)
    return np.array(ew), np.array(vars_).T, np.array(params)


def candidates(panel, start, end, records):
    n = panel.index.searchsorted(str(start))
    p = panel.loc[panel.index.year < end]
    r, x = p.values[:, :3], p.values[:, 3:]
    mu = r[:n].mean(0)
    y = r - mu
    center, std = x[:n].mean(0), x[:n].std(0)
    z = ((x-center)/std).clip(-3, 3)
    lw = LedoitWolf(assume_centered=True).fit(y[:n])
    c = lw.covariance_
    base = np.linalg.cholesky(c)
    b = slopes(base, z[:n], y[:n])
    ew, var, par = price_paths(y, n, c)
    records[str(start)] = dict(train_last=str(p.index[n-1].date()), n=int(n),
        mu=mu.tolist(), center=center.tolist(), std=std.tolist(), L=base.tolist(),
        slopes=b.tolist(), lw=float(lw.shrinkage_), garch=par.tolist())
    paths = {("constant", 0, 0): np.broadcast_to(c, ew.shape), ("ewma", 0, 0): ew}
    for k in GRID:
        l = factor(base, z[n:], k*b)
        full = l @ l.transpose(0, 2, 1)
        paths["full", k, 0] = full
        paths["vol", k, 0] = scale(c, sd(full))
        paths["corr", k, 0] = scale(full, sd(c))
        for weight in GRID:
            if k == 0:
                paths["price", 0, weight] = ew*(1-weight) + weight*c
            if weight or not k:
                paths["blend", k, weight] = ew*(1-weight) + weight*full

    realized = outer(y[n:])
    v = var.copy()
    total = np.zeros_like(v)
    for h in range(1, max(H)+1):
        total += v
        v = par[:, 0]/10000 + par[:, 1:].sum(1)*v
        if h in H:
            paths["garch", 0, 0] = scale(c, np.sqrt(total/h))
            s = np.lib.stride_tricks.sliding_window_view(realized, h, axis=0).mean(-1)
            yield h, p.index[n:n+len(s)], s, {key: f[:len(s)] for key, f in paths.items()}


def interval(d, h):
    # Paired circular moving blocks, at least twice the forecast horizon.
    rng = np.random.default_rng(1313)
    m = max(21, 2*h)
    n = len(d)
    sums = np.lib.stride_tricks.sliding_window_view(np.r_[d, d[:m-1]], m).mean(1)
    samples = rng.choice(sums, (3000, int(np.ceil(n/m)))).mean(1)
    return np.quantile(samples, [.025, .975])
 

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panel = data()
    OUT.mkdir(exist_ok=True)
    config = dict(first=str(panel.index[0].date()), last=str(panel.index[-1].date()),
                  lag=2, grid=GRID, horizons=H, folds=[2018, 2019], test=2020,
                  ridge=.1, bound=.35, clip=3, decay=.94, seed=1313, draws=3000)
    (OUT/"config.json").write_text(json.dumps(config, indent=2))
    records, tuning, metrics, daily = {}, [], [], []
    cache = {}
    for year in (2017, 2018, 2019, 2020):
        split = "test" if year == 2020 else "validation"
        for h, dates, s, paths in candidates(panel, year, year+1 if year < 2020 else 2100, records):
            losses = {key: score(f, s) for key, f in paths.items()}
            if year > 2017:
                chosen = {}
                for model in sorted({key[0] for key in paths}):
                    key = min((k for k in paths if k[0] == model),
                              key=lambda k: (cache[h, k], k[2], k[1]))
                    chosen[model] = key
                for model, key in chosen.items():
                    f = paths[key]
                    eig = np.linalg.eigvalsh(f)
                    assert eig.min() > 0 and np.isfinite(losses[key]).all()
                    delta = losses[key] - losses[chosen["price"]]
                    lo, hi = interval(delta, h)
                    row = dict(split=split, year=year, h=h, model=model,
                               slope=key[1], weight=key[2], n=len(s),
                               score=losses[key].mean(), mse=((f-s)**2).mean(),
                               var_ratio=(sd(s.mean(0))**2 / sd(f.mean(0))**2).mean(),
                               corr_mae=np.abs((corr(f.mean(0))-corr(s.mean(0)))[LOW]).mean(),
                               mineig=eig.min(), maxeig=eig.max(),
                               maxcond=(eig[:, -1]/eig[:, 0]).max(),
                               delta=delta.mean(), low=lo, high=hi)
                    for ref in ("ewma", "garch"):
                        diff = losses[key]-losses[chosen[ref]]
                        row[ref+"_delta"] = diff.mean()
                        row[ref+"_low"], row[ref+"_high"] = interval(diff, h)
                    metrics.append(row)
                    daily.append(pd.DataFrame(dict(date=dates, split=split, year=year,
                        h=h, model=model, score=losses[key], delta=delta,
                        mse=((f-s)**2).mean((1, 2)), mineig=eig[:, 0],
                        condition=eig[:, -1]/eig[:, 0])))
            if year < 2020:
                for key, loss in losses.items():
                    cache[h, key] = loss.mean()
                    tuning.append([year, h, *key, loss.mean()])

    (OUT/"coefficients.json").write_text(json.dumps(records, indent=2))
    pd.DataFrame(tuning, columns="year h model slope weight score".split()).to_csv(
        OUT/"tuning.csv", index=False)
    pd.concat(daily).to_csv(OUT/"rolling_scores.csv", index=False)
    df = pd.DataFrame(metrics)
    for split, rows in df.groupby("split"):
        rows.to_csv(OUT/f"{split}_metrics.csv", index=False)
    test = df[df.split == "test"]
    table = test.pivot(index="model", columns="h", values="score")
    for name, col in [("relative_score", "delta"), ("variance_ratio", "var_ratio")]:
        ax = test.pivot(index="model", columns="h", values=col).plot.bar(figsize=(9, 5), rot=25)
        ax.axhline(0 if col == "delta" else 1, color="black", lw=.8)
        ax.set_ylabel(name.replace("_", " "))
        plt.tight_layout()
        plt.savefig(OUT/f"{name}.png")
        plt.close()
    fields = "year h model slope weight delta low high ewma_delta garch_delta".split()
    blends = df[df.model == "blend"]
    primary = blends[(blends.h == 1) & (blends.year == 2020)].iloc[0]
    passed = (primary.high < 0 and primary.ewma_high < 0 and primary.garch_high < 0
              and (blends[(blends.h == 1) & (blends.year < 2020)].delta < 0).all())
    verdict = ("Daily gate passed. Further state dynamics required." if passed else
               "No robust incremental daily evidence. Stop before QP or HJB training.")
    report = f"""# Main13 | Conditional covariance

{verdict}

Primary test requires negative blend minus price scores in both validation years
and upper paired 95% bounds below zero against price, EWMA and GARCH on daily holdout.
Longer horizons are exploratory. Lower Gaussian score is better.

## Fixed holdout scores
```
{table.to_string()}
```

## Blend minus price (low/high are paired 95% limits)
```
{blends[fields].to_string(index=False)}
```

## Design

Main12 uses Main11_shrunk with zero mean and covariance slopes. Reuse its
actual_daily_returns.csv (V, KO, LIN decimal daily adjusted returns) and Main11
fred_macro_spreads.csv (T10Y2Y, BAA10Y in percentage points). Panel {config['first']}
through {config['last']} after dropping two initial rows including zero initialization.
For return t use forward-filled observations dated through t-2 trading days,
prices through t-1. Publication timestamps, revisions and real-time vintages
are unverified. This is retrospective, with the same post-2019 period seen
in prior studies. No annualization, trading, synthetic or portfolio optimization runs.

Expanding fits from 2015 through preceding December. Each horizon and family
uses only previous calendar year's forward scores for selection (2017 tunes
2018, 2018 tunes 2019, 2019 tunes 2020 onward). Refit once before each fold.
No target crosses fold end. Fixed train mean for all innovations. Average
future daily outer products over h days starting t. Frozen current macro and
EWMA forecasts, GARCH(1,1) recursive expected variances with constant correlation.
All price filters update only after observing each return.

Ledoit-Wolf intercept L. Train z scores clipped at +/-3. Rows TS, CS in
coefficients.json multiply three log diagonals then lower (21,31,32) in units
of corresponding row diagonal of L. Ridge Gaussian fit with 12 bounded slopes,
then grid multiplier. Vol and corr isolate marginal SD or correlation from
full with other component fixed. Price mixes EWMA with constant, blend replaces
constant with full at reported weight. Zero slope nests price. GARCH parameters
omega (percent squared), alpha, beta. No DCC to limit estimation in short folds.

Score = log determinant + trace(inverse forecast times target). MSE across nine
entries. var_ratio averages realized/forecast pooled variance by asset.
corr_mae compares correlations of pooled matrices, avoiding singular daily targets.
Circular paired bootstrap of score differences, 3000 draws of ceil(n/block)
blocks of max(21,2h) days. Conditional on fitted models, no multiplicity adjustment.
Regime breaks and only two validation years limit inference.

Next test vintage data with longer history and predeclared release delays.
Only macro-only covariance fits the existing OU state directly. Price filters
need extra dynamics before a constrained HJB. Post-hoc projection cannot establish
constrained optimality.
"""
    (OUT/"report.md").write_text(report, encoding="utf-8")
    print(report.split("## Design")[0])


if __name__ == "__main__":
    main()
