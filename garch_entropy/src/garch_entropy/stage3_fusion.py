"""Research-only probability fusion E29-E33 on a common finite grid.

Mass inputs are normalized probability vectors, not PDF ordinates. Q is a
risk-neutral pricing law, not an observed truth or an empirical outcome.
Fusion candidates do not establish any real predictive performance.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
from scipy.special import logsumexp, rel_entr

THETA_GRID = (0., .05, .10, .20, .35, .50, 1.)
FIXED_EDGES = np.array([-.15, -.05, .05, .15])


def _prob(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not len(x) or np.any(~np.isfinite(x)) or np.any(x < 0):
        raise ValueError("probability masses must be finite and nonnegative")
    if not np.isclose(x.sum(), 1., atol=1e-8, rtol=0):
        raise ValueError("probability masses must sum to one")
    return x / x.sum()


def _pair(p, q):
    p, q = _prob(p), _prob(q)
    if p.shape != q.shape:
        raise ValueError("P and Q must have the same support grid")
    return p, q


def _theta(theta):
    theta = float(theta)
    if not np.isfinite(theta) or not 0 <= theta <= 1:
        raise ValueError("theta must be in [0,1]")
    return theta


def _grid(x, n):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size != n or np.any(~np.isfinite(x)) or np.any(np.diff(x) <= 0):
        raise ValueError("grid must be finite, strictly increasing and match the masses")
    return x


def geometric_fusion(p, q, theta):
    """Reverse-KL barycenter. No hidden smoothing or pseudocounts.

    Endpoints recover P or Q on their whole supports. At 0<theta<1 only
    common support can have mass; disjoint support makes the objective
    infinite for every feasible R and the normalizer zero.
    """
    p, q = _pair(p, q)
    theta = _theta(theta)
    if theta == 0.:
        return p.copy()
    if theta == 1.:
        return q.copy()
    keep = (p > 0) & (q > 0)
    if not np.any(keep):
        raise ValueError("geometric fusion has empty common support")
    z = (1.-theta)*np.log(p[keep]) + theta*np.log(q[keep])
    out = np.zeros_like(p)
    out[keep] = np.exp(z-logsumexp(z))
    return out / out.sum()


def arithmetic_fusion(p, q, theta):
    """Forward-KL barycenter, with union support for interior theta."""
    p, q = _pair(p, q)
    theta = _theta(theta)
    return (1.-theta)*p + theta*q


def partition(s, p, scheme="fixed", edges=None, k=5):
    """Use price relatives s, bin boundaries specified in simple-return units.

    Quantile edges use P alone, with tied quantiles collapsed. The convention
    matches stage 2 (boundary belongs to the right bin); empty bins are allowed.
    """
    p = _prob(p)
    s = _grid(s, p.size)
    if np.any(s <= 0):
        raise ValueError("price relatives must be positive")
    if not isinstance(k, int) or k < 2:
        raise ValueError("k must be an integer >=2")
    if edges is None:
        if scheme == "fixed":
            edges = FIXED_EDGES.copy() if k == 5 else np.linspace(-.2,.2,k-1)
        elif scheme == "quantile":
            edges = np.unique((s-1)[np.minimum(
                np.searchsorted(np.cumsum(p), np.arange(1,k)/k, side="left"), len(p)-1)])
        elif scheme == "standardized":
            r = s-1
            mu = p@r
            sd = np.sqrt(p@((r-mu)**2))
            z = np.array([-1.5,-.5,.5,1.5]) if k == 5 else np.linspace(-2.,2.,k-1)
            edges = np.unique(mu+sd*z)
        else:
            raise ValueError("unknown macro partition scheme")
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or np.any(~np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be finite and strictly increasing")
    return edges, np.searchsorted(edges, s-1, side="right")


def macroscopic_fusion(s, p, q, theta, scheme="fixed", edges=None, k=5):
    """Geometric fusion of bin masses, disaggregated with P(.|bin).

    Theta=1 gives Q's bin probabilities, NOT necessarily Q's microscopic law.
    If a bin has positive Q but zero P, the theta=1 endpoint is undefined;
    any interior theta discards P-zero or Q-zero bins. No arbitrary allocation.
    """
    p, q = _pair(p,q)
    theta = _theta(theta)
    boundaries, idx = partition(s,p,scheme,edges,k)
    if theta == 0.:
        return p.copy()
    bins = len(boundaries)+1
    pp = np.bincount(idx, weights=p, minlength=bins)
    qq = np.bincount(idx, weights=q, minlength=bins)
    rr = geometric_fusion(pp,qq,theta)
    if np.any((rr > 0) & (pp == 0)):
        raise ValueError("P conditional unavailable in a positive fused macro bin")
    out = np.zeros_like(p)
    keep = pp[idx] > 0
    # Divide first to avoid overflow for very small macro P probabilities.
    out[keep] = (p[keep]/pp[idx[keep]]) * rr[idx[keep]]
    return out/out.sum()


def fusion_grid(s, p, q, theta_grid=THETA_GRID):
    """Snapshot candidates, not forecast results; no ranking by Q agreement."""
    p,q = _pair(p,q)
    s = _grid(s,p.size)
    out = {}
    for theta in theta_grid:
        t = _theta(theta)
        out["geometric",t] = geometric_fusion(p,q,t)
        out["arithmetic",t] = arithmetic_fusion(p,q,t)
        for scheme in ("fixed","quantile"):
            out["macro_"+scheme,t] = macroscopic_fusion(s,p,q,t,scheme)
    return out


def fusion_information(s,p,q):
    """Current-observable signals, independent of future returns."""
    p,q = _pair(p,q)
    s = _grid(s,p.size)
    _,i = partition(s,p,"quantile")
    pp = np.bincount(i,weights=p)
    qq = np.bincount(i,weights=q)
    m = (p+q)/2
    r = s-1
    return dict(cg_kl=float(rel_entr(qq,pp).sum()),
                js=float((rel_entr(p,m).sum()+rel_entr(q,m).sum())/2),
                vol=float(np.sqrt(p@((r-p@r)**2))))


def _time(t):
    # Timezone is mandatory: no comparison between ambiguous market-local and UTC dates.
    if not isinstance(t, datetime):
        t = datetime.fromisoformat(str(t).replace("Z","+00:00"))
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError("timestamps must include a timezone")
    return t.astimezone(timezone.utc)


def dynamic_theta(current, history, as_of, signal, direction="increasing",
                  low=0., high=.5, warmup=6, neutral=.2, quality=None):
    """Past-only percentile rule, fixed ex ante; not a fitted investment policy.

    current: mapping signal->number measured by as_of.
    history: mappings with 'as_of' and signal (same ticker/horizon/definition).
    Signal names may include cg_kl, js, vol, quality, numeric regime score.
    Nonfinite/missing historical signals are ignored; never inspect observations
    stamped >=as_of. Increasing and decreasing are separate rival hypotheses.
    Optional quality in [0,1] attenuates the result toward zero; a missing past
    sample does not imply validity. Returns a diagnostic including sample count.
    """
    at = _time(as_of)
    if "as_of" in current and _time(current["as_of"]) > at:
        raise ValueError("current information was not yet available")
    low, high, neutral = map(_theta,(low,high,neutral))
    if not low <= neutral <= high or warmup < 1 or direction not in ("increasing","decreasing"):
        raise ValueError("invalid mapping parameters")
    vals = []
    for row in history:
        if _time(row["as_of"]) >= at:
            continue
        try:
            value = float(row[signal])
        except (TypeError,ValueError,KeyError):
            continue
        if np.isfinite(value):
            vals.append(value)
    n = len(vals)
    try:
        x = float(current[signal])
    except (TypeError,ValueError,KeyError):
        x = np.nan
    if n < warmup or not np.isfinite(x):
        rank = np.nan
        theta = neutral
        reason = "warmup_or_missing"
    else:
        vals = np.asarray(vals)
        # Mid-rank handles ties without artificial certainty.
        rank = float((np.count_nonzero(vals < x)+.5*np.count_nonzero(vals == x))/n)
        u = rank if direction == "increasing" else 1.-rank
        theta = low+(high-low)*u
        reason = "past_rank"
    if quality is not None:
        theta *= _theta(quality)
    return dict(theta=float(theta),history_n=n,rank=rank,reason=reason,signal=signal,direction=direction)


@dataclass(frozen=True)
class MaturedScore:
    forecast_at: datetime
    maturity_at: datetime
    observed_at: datetime
    theta: float
    loss: float
    method: str = "geometric"
    series: str = ""


def performance_theta(records, as_of, theta_grid=THETA_GRID, method="geometric",
                      min_matured=6, neutral=.2):
    """Select theta on aligned matured forecast loss cohorts; strict as-of.

    Each record is a MaturedScore from an actual forecast *stored ex ante*.
    All candidate thetas must score the same (series,forecast,maturity)
    cohort. Loss must be one shared proper score and convention (e.g. CRPS).
    A missing cohort is not treated as zero loss. +inf NLPD is retained.
    Nothing here fabricates forecasts or future outcomes.
    """
    at = _time(as_of)
    grid = tuple(_theta(t) for t in theta_grid)
    if len(grid) == 0 or len(grid) != len(set(grid)) or min_matured < 1:
        raise ValueError("invalid theta grid or minimum history")
    neutral = _theta(neutral)
    if neutral not in grid:
        raise ValueError("neutral theta must be a candidate")
    cohorts = {}
    for r in records:
        if r.method != method:
            continue
        f,m,o = map(_time,(r.forecast_at,r.maturity_at,r.observed_at))
        if not f < m <= o:
            raise ValueError("require forecast < maturity <= observation")
        if not o < at:
            continue
        theta = _theta(r.theta)
        if theta not in grid:
            continue
        loss = float(r.loss)
        if np.isnan(loss) or np.isneginf(loss):
            continue
        key = (r.series,f,m)
        bucket = cohorts.setdefault(key,{})
        if theta in bucket:
            raise ValueError("duplicate score for a forecast/candidate")
        bucket[theta] = loss
    matched = [r for r in cohorts.values() if all(t in r for t in grid)]
    n = len(matched)
    means = {t:float(np.mean([r[t] for r in matched])) for t in grid} if n else {}
    eligible = [t for t in grid if np.isfinite(means.get(t,np.inf))]
    if n < min_matured or not eligible:
        theta, reason = neutral, "insufficient_matched_matured_scores"
    else:
        theta = min(eligible,key=lambda t:(means[t],abs(t-neutral),t))
        reason = "past_matured_scores"
    return dict(theta=theta,history_n=n,mean_loss=means,reason=reason)


def _bin_edges(grid, bin_edges=None):
    if bin_edges is None:
        if len(grid)<2:
            raise ValueError("one-point grid needs explicit positive-width bin edges")
        d = np.diff(grid)/2
        bin_edges = np.r_[grid[0]-d[0],grid[:-1]+d,grid[-1]+d[-1]]
    e = np.asarray(bin_edges,dtype=float)
    if e.shape != (len(grid)+1,) or np.any(~np.isfinite(e)) or np.any(np.diff(e)<=0):
        raise ValueError("need one increasing finite edge vector, length=len(grid)+1")
    if np.any(grid < e[:-1]) or np.any(grid > e[1:]):
        raise ValueError("each grid representative must be in its bin")
    return e


def _cdf_at(e,p,x):
    return float(p@np.clip((x-e[:-1])/np.diff(e),0.,1.))


def discrete_crps(grid,mass,actual):
    """Exact CRPS of a point-mass predictive law on arbitrary increasing grid."""
    p = _prob(mass)
    x = _grid(grid,p.size)
    y = float(actual)
    if not np.isfinite(y):
        raise ValueError("actual must be finite")
    F = np.cumsum(p)[:-1]
    return float(p@np.abs(x-y)-np.sum(np.diff(x)*F*(1-F)))


def randomized_discrete_pit(grid,mass,actual,u):
    """Use a reproducible independent uniform u for atomic CDF jumps."""
    p = _prob(mass)
    x = _grid(grid,p.size)
    u = _theta(u)
    actual = float(actual)
    if not np.isfinite(actual):
        raise ValueError("actual must be finite")
    return float(p[x<actual].sum()+u*p[x==actual].sum())


def _hist_crps(e,p,y):
    """Analytic integral of (F(z)-1[y<=z])^2 over uniform-density bins."""
    width = np.diff(e)
    F0 = np.r_[0.,np.cumsum(p)[:-1]]
    cut = np.clip((y-e[:-1])/width,0.,1.)
    def integral(a,b,t):
        return a*a*t+a*b*t*t+b*b*t*t*t/3
    left = integral(F0,p,cut)
    right = integral(F0-1,p,1)-integral(F0-1,p,cut)
    return float(width@(left+right)+max(e[0]-y,0.,y-e[-1]))


def _hist_tail(e,p,alpha):
    F = np.cumsum(p)
    j = min(int(np.searchsorted(F,alpha,side="left")),len(p)-1)
    if p[j] <= 0:
        j = int(np.flatnonzero(p > 0)[-1])
    remaining = alpha-(F[j-1] if j else 0.)
    frac = np.clip(remaining/p[j],0.,1.)
    var = e[j]+frac*(e[j+1]-e[j])
    moment = p[:j]@((e[:j]+e[1:j+1])/2)+remaining*(e[j]+var)/2
    return float(var),float(moment/alpha)


def distribution_summary(grid,mass,downside_threshold=-.05,alpha=.05):
    """Point-mass snapshot summary only; grid in simple returns."""
    p = _prob(mass)
    x = _grid(grid,p.size)
    alpha = float(alpha)
    if not 0<alpha<1 or not np.isfinite(downside_threshold):
        raise ValueError("invalid tail parameters")
    c = np.cumsum(p)
    j = min(int(np.searchsorted(c,alpha,side="left")),len(p)-1)
    rem = alpha-(c[j-1] if j else 0.)
    mean = float(p@x)
    return dict(mean=mean,vol=float(np.sqrt(p@((x-mean)**2))),
                p_down=float(p[x<downside_threshold].sum()),
                var_return=float(x[j]),es_return=float((p[:j]@x[:j]+rem*x[j])/alpha))


def forecast_scores(grid,mass,actual,downside_threshold=-.05,alpha=.05,
                    realized_vol=None,predicted_vol=None,bin_edges=None):
    """Proper evaluation of an ex-ante histogram once outcome is observed.

    grid, actual, edges are in the SAME return units. Explicit actual bin
    edges are preferred (e.g. exp(log_edges)-1). Otherwise use finite
    midpoint cells; report support breaches and infinite NLPD rather than
    inventing density tails. CRPS, PIT, downside Brier and VaR/ES diagnostics
    all use the very same continuous, piecewise-uniform interpretation.
    For discrete CRPS and randomized PIT, use the separate helpers.

    Terminal-return SD is not a realized path volatility forecast. Volatility
    scoring requires separate predicted and realized path vol using the same
    horizon and convention, or is left NaN. ES moment should average to zero
    jointly with VaR calibration; neither a single exceedance nor a score
    demonstrates calibration.
    """
    p = _prob(mass)
    x = _grid(grid,p.size)
    y = float(actual)
    alpha = float(alpha)
    if not np.isfinite(y) or not 0<alpha<1 or not np.isfinite(downside_threshold):
        raise ValueError("invalid realized return or tail parameters")
    e = _bin_edges(x,bin_edges)
    outside = y<e[0] or y>e[-1]
    j = max(0,min(int(np.searchsorted(e,y,side="right"))-1,len(p)-1))
    zero_density = outside or p[j]<=0
    nlp = -np.log(p[j])+np.log(e[j+1]-e[j]) if not zero_density else np.inf
    d = _cdf_at(e,p,downside_threshold)
    var,es = _hist_tail(e,p,alpha)
    exceed = float(y<var)
    mean = float(p@((e[:-1]+e[1:])/2))
    var_terminal = float(p@(((e[:-1]+e[1:])/2-mean)**2+np.diff(e)**2/12))
    if (predicted_vol is None)!=(realized_vol is None):
        raise ValueError("provide both predicted and realized path volatility, or neither")
    vol_error = np.nan
    if predicted_vol is not None:
        v,w = map(float,(predicted_vol,realized_vol))
        if not all(np.isfinite([v,w])) or min(v,w)<0:
            raise ValueError("path volatility values must be finite nonnegative")
        vol_error = v-w
    return dict(nlpd=float(nlp),crps=_hist_crps(e,p,y),
                pit=_cdf_at(e,p,y),p_down=d,brier=float((d-float(y<downside_threshold))**2),
                downside_observed=float(y<downside_threshold),var_return=var,es_return=es,
                var_exceedance=exceed,var_calibration_error=exceed-alpha,
                es_calibration_error=float((y-var)*exceed/alpha-(es-var)),
                support_breach=bool(outside),zero_density=bool(zero_density),
                terminal_mean=mean,terminal_sd=float(np.sqrt(var_terminal)),
                volatility_error=float(vol_error),volatility_squared_error=float(vol_error**2))


def score_matured_forecast(grid,mass,actual,*,forecast_at,maturity_at,observed_at,as_of,**kwargs):
    """Gate scoring on stored forecast and observed maturity timestamps.

    The caller must independently verify ex-ante storage/data provenance.
    This gate is not permission to invent an outcome, or evidence of maturity.
    """
    f,m,o,at = map(_time,(forecast_at,maturity_at,observed_at,as_of))
    if not f < m <= o <= at:
        raise ValueError("score only observed completed forecasts as of evaluation time")
    return forecast_scores(grid,mass,actual,**kwargs)


def score_summary(scores):
    """Aggregate scores for one model on a common matured evaluation sample.

    No significance claim from these numbers alone: overlapping horizons
    require HAC/block-bootstrap uncertainty and held-out model selection.
    """
    scores = list(scores)
    if not scores:
        return dict(n=0,status="no_matured_forecasts")
    means = {}
    for k in ("nlpd","crps","brier","var_exceedance","var_calibration_error",
              "es_calibration_error","support_breach","zero_density"):
        means[k] = float(np.mean([s[k] for s in scores]))
    errors = np.array([s["volatility_squared_error"] for s in scores])
    finite = np.isfinite(errors)
    means["volatility_rmse"] = float(np.sqrt(np.mean(errors[finite]))) if finite.any() else np.nan
    means["volatility_n"] = int(finite.sum())
    means["pit_histogram"],_ = np.histogram([s["pit"] for s in scores],bins=np.linspace(0.,1.,11))
    return dict(n=len(scores),status="observed_scores_only",**means)

