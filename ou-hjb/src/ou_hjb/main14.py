"""Nested fixed-parameter GARCH-X study on the Main13 panel."""
import json

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.covariance import LedoitWolf

from ou_hjb.main13 import ROOT, OUT as PRIOR, GRID, H, data, score, interval, outer, scale, corr

OUT = ROOT / "main14_garch_x"
MODELS = ("x", "multiplier", "intercept")


def baseline(y, n):
    paths, params = [], []
    for r in y.T:
        fit = arch_model(100*r[:n], mean="Zero", rescale=False).fit(disp="off")
        omega, a, b = fit.params
        if fit.convergence_flag or not (omega > 0 and min(a, b) >= 0 and a+b < 1):
            raise ValueError(str(fit.optimization_result))
        params.append([omega/10000, a, b])
        v = np.empty(len(y))
        v[:n] = fit.conditional_volatility**2 / 10000
        for t in range(n, len(y)):
            v[t] = omega/10000 + a*r[t-1]*r[t-1] + b*v[t-1]
        paths.append(v)
    return np.array(paths).T, np.array(params)


def forecast(v, par, z, coef, model):
    # Exact deviation from the null filter, initialized at zero on day one.
    omega, alpha, beta = par.T
    u = np.full(len(z), coef[0]) if model == "intercept" else z @ coef
    current = v.copy()
    drift = omega
    if model == "x":
        drift = omega * np.exp(u[:, None])
        for j, persistence in enumerate(beta):
            current[1:, j] += lfilter([1.], [1., -persistence],
                                      drift[1:, j] - omega[j])
    total = np.zeros_like(v)
    for h in range(1, max(H)+1):
        total += current
        if h in H:
            avg = total/h
            yield avg if model == "x" else avg*np.exp(u[:, None])
        current = drift + (alpha+beta)*current


def fit_coef(v, par, z, y, model):
    initial = np.zeros(1 if model == "intercept" else 2)

    def loss(b):
        var = next(forecast(v, par, z, b, model))
        if np.any(var <= 0):
            return 1e12
        return np.mean(np.log(var) + y*y/var) + .01*(b@b)

    opt = minimize(loss, initial, method="L-BFGS-B", bounds=[(-.5, .5)]*len(initial))
    ok = bool(opt.success and np.isfinite(opt.fun) and opt.fun <= loss(initial)+1e-9)
    return dict(coef=(opt.x if ok else initial).tolist(), success=ok,
                message=str(opt.message), iterations=int(opt.nit), objective=float(opt.fun))


def fold(panel, year):
    p = panel[panel.index.year < (year+1 if year < 2020 else 2027)]
    n = int((p.index.year < year).sum())
    r, x = p.values[:, :3], p.values[:, 3:]
    mu = r[:n].mean(0)
    y = r-mu
    center, std = x[:n].mean(0), x[:n].std(0)
    z = ((x-center)/std).clip(-3, 3)
    c = LedoitWolf(assume_centered=True).fit(y[:n]).covariance_
    v, par = baseline(y, n)
    meta = dict(n=n, train_end=str(p.index[n-1].date()), mu=mu.tolist(),
                center=center.tolist(), std=std.tolist(), R=corr(c).tolist(),
                garch=par.tolist(), initial=v[0].tolist())
    paths = {("garch", 0.): list(forecast(v, par, z, np.zeros(2), "x"))}
    for model in MODELS:
        fit = fit_coef(v[:n], par, z[:n], y[:n], model)
        meta[model] = fit
        for k in GRID:
            paths[model, k] = list(forecast(v, par, z, k*np.array(fit["coef"]), model))
    for i, h in enumerate(H):
        s = np.lib.stride_tricks.sliding_window_view(outer(y[n:]), h, axis=0).mean(-1)
        matrices = {key: scale(c, np.sqrt(path[i][n:n+len(s)])) for key, path in paths.items()}
        for model in MODELS:
            np.testing.assert_array_equal(matrices[model, 0], matrices["garch", 0])
        yield meta, h, p.index[n:n+len(s)], s, matrices


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    panel = data()
    ref = pd.read_csv(PRIOR/"rolling_scores.csv", parse_dates=["date"])
    ref = ref[ref.model == "garch"]
    config = dict(first=str(panel.index[0].date()), last=str(panel.index[-1].date()),
                  lag=2, clip=3, ridge=.01, bound=.5, grid=GRID, horizons=H,
                  tuning_start=2017, validation=[2018, 2019], test=[2020, 2026],
                  bootstrap_seed=1313, draws=3000, primary="x daily")
    rows, daily, tuning, previous, params = [], [], [], {}, {}
    for year in range(2017, 2021):
        for meta, h, dates, s, matrices in fold(panel, year):
            params[year] = meta
            scores = {key: score(f, s) for key, f in matrices.items()}
            null = scores["garch", 0]
            if year > 2017:
                old = ref[(ref.year == year) & (ref.h == h)]
                np.testing.assert_array_equal(old.date.values, dates.values)
                np.testing.assert_allclose(old.score, null, atol=1e-10, rtol=0)
                for model in ("garch", *MODELS):
                    k = 0 if model == "garch" else min(
                        GRID, key=lambda a: (previous[h, model, a], a))
                    loss = scores[model, k]
                    diff = loss-null
                    lo, hi = interval(diff, h)
                    f = matrices[model, k]
                    eig = np.linalg.eigvalsh(f)
                    if eig.min() <= 0 or not np.isfinite(loss).all():
                        raise ArithmeticError((year, h, model))
                    split = "test" if year == 2020 else "validation"
                    rows.append(dict(split=split, year=year, h=h, model=model, shrink=k,
                        n=len(loss), score=loss.mean(), delta=diff.mean(), low=lo, high=hi,
                        mse=((f-s)**2).mean(), mineig=eig.min(), maxeig=eig.max(),
                        maxcond=(eig[:, -1]/eig[:, 0]).max(),
                        null_error=np.abs(old.score.values-null).max()))
                    daily.append(pd.DataFrame(dict(date=dates, year=year, h=h, model=model,
                                                   score=loss, delta=diff)))
            if year < 2020:
                for (model, k), loss in scores.items():
                    previous[h, model, k] = loss.mean()
                    tuning.append([year, h, model, k, loss.mean()])
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"metrics.csv", index=False)
    pd.concat(daily).to_csv(OUT/"paired.csv", index=False)
    pd.DataFrame(tuning, columns="year h model shrink score".split()).to_csv(
        OUT/"tuning.csv", index=False)
    for name, obj in (("params", params), ("config", config)):
        (OUT/f"{name}.json").write_text(json.dumps(obj, indent=2))
    summary = df[df.model != "garch"]
    for h in H:
        a = summary[summary.h == h]
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = [f"{m} {y}" for m, y in zip(a.model, a.year)]
        ax.hlines(labels, a.low, a.high)
        ax.scatter(a.delta, labels)
        ax.axvline(0, color="black", lw=.8)
        ax.set_title(f"{h} day score minus GARCH | 2020 denotes 2020-26")
        fig.tight_layout()
        fig.savefig(OUT/f"paired_{h}.png")
        plt.close(fig)
    primary = df[(df.model == "x") & (df.h == 1)]
    failures = [(y, m) for y, p in params.items() for m in MODELS if not p[m]["success"]]
    passed = (primary.delta < 0).all() and primary.iloc[-1].high < 0 and not failures
    verdict = "Daily gate passed" if passed else "No consistent incremental daily evidence"
    table = df["split year h model shrink n score delta low high".split()]
    report = f"""# Main14 | Nested GARCH-X

{verdict}. Failed fits using zero coefficients = {failures}.
Daily X requires both validation differences negative and the test paired
95% upper limit below zero. Other models and horizons are exploratory.
Zero shrink means the models coincide, so a zero interval says nothing
about population equivalence. Maximum Main13 null score error {df.null_error.max():.3g}.

```
{table.to_string(index=False)}
```

Main13 panel {config['first']} through {config['last']}, V/KO/LIN decimal daily returns,
TS/CS percentage points lagged two trading days. Vintage and publication times
unverified. Repeatedly inspected 2020-26 test, not an independent confirmation.
Expanding training through prior December with fixed mean, z standardized on
training and clipped at +/-3. Use prior year's score for each shrink multiplier
and horizon starting with 2017 tuning. Freeze fits through the test.
No regime splits. Paired circular blocks max(21,2h), 3000 draws conditional on fits.

All models share Ledoit-Wolf correlation and fixed GARCH omega (daily decimal
variance), alpha, beta and ARCH initial variance. X adds omega*(exp(z b)-1)
to the recursion from day two. Multiplier scales null forecast variance by
exp(z b), intercept uses exp(c). Two shared slopes or one shared constant,
estimated by mean marginal Gaussian loss plus .01 squared norm, bounded +/-0.5.
Params are before shrinkage. This is a conditional extension, no joint refit.
Freeze current z and replace future squared errors by expected variance,
average variances then apply common correlation. Targets average future
train-mean-centered outer products. Lower logdet plus trace is better.
No HJB or trading. Any future HJB needs variance state dynamics, a mapping
from discrete GARCH to decision times and joint shocks with macro and returns.
"""
    (OUT/"report.md").write_text(report, encoding="utf-8")
    print(report.split("Main13 panel")[0])


if __name__ == "__main__":
    main()


