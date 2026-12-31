"""Finite-support Student-t GARCH forecasts and bid/ask constrained I-projections.

All prices are normalized by current spot; masses (not density values) sum to one.
The log-Student-t model has no positive exponential moment on unbounded support.
Our regularization explicitly conditions on a finite terminal log-return interval.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize, brentq
from scipy.ndimage import gaussian_filter1d
from arch import arch_model

@dataclass(frozen=True)
class Garch:
    mu: float
    omega: float
    alpha: float
    beta: float
    nu: float
    next_var: float

def fit_garch(history):
    # daily log returns in decimal units; ARCH estimates in percent units
    fit = arch_model(np.asarray(history)*100, mean="Constant", vol="GARCH",
                     p=1, q=1, dist="StudentsT", rescale=False).fit(disp="off")
    if fit.convergence_flag or fit.params["nu"] <= 2:
        raise RuntimeError("Student-t GARCH failed to converge")
    a = fit.params
    variance = a["omega"] + a["alpha[1]"]*fit.resid[-1]**2 + a["beta[1]"]*fit.conditional_volatility[-1]**2
    return Garch(float(a["mu"])/100, float(a["omega"])/10000,
                 float(a["alpha[1]"]), float(a["beta[1]"]), float(a["nu"]), float(variance)/10000)

def simulate_terminal(model, horizon, n, rng):
    variance = np.full(n, model.next_var)
    x = np.zeros(n)
    for _ in range(horizon):
        eps = np.sqrt(variance)*rng.standard_t(model.nu, n)*np.sqrt((model.nu-2)/model.nu)
        x += model.mu + eps
        variance = model.omega+model.alpha*eps**2+model.beta*variance
    return x

def discretize(log_returns, cutoff=.001, n_states=401, bounds=None):
    """Truncate, do not clip outliers into boundary bins. Smooth in log space."""
    lo, hi = np.quantile(log_returns, [cutoff, 1-cutoff]) if bounds is None else bounds
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError("Invalid support")
    edges = np.linspace(lo, hi, n_states+1)
    counts, _ = np.histogram(log_returns, bins=edges)
    if counts.sum() == 0:
        raise ValueError("Empty support")
    p = gaussian_filter1d(counts.astype(float), .8) + 1e-6
    p /= p.sum()
    return np.exp((edges[1:]+edges[:-1])/2), p, counts.sum()/len(log_returns)

def payoffs(states, strikes, kinds):
    s = np.asarray(states)[:, None]
    k = np.asarray(strikes)[None, :]
    return np.where(np.asarray(kinds)[None,:]=="call", np.maximum(s-k,0), np.maximum(k-s,0))

def kl(q,p):
    q, p = np.asarray(q), np.asarray(p)
    mask = q > 0
    return float(np.sum(q[mask]*(np.log(q[mask])-np.log(p[mask]))))

def tilted_q(states, p, forward, downside):
    """Synthetic oracle Q: nonconstant downside loading plus forward constraint."""
    logp = np.log(p) + downside*np.maximum(1-states,0)
    def measure(lam):
        z = logp + lam*(states-forward)
        return np.exp(z-logsumexp(z))
    lam = brentq(lambda a: measure(a)@states-forward, -10000, 10000)
    return measure(lam)

def synth_quotes(s,p,forward,discount,downside=5.,spread=.01):
    q = tilted_q(s,p,forward,downside)
    # OTM strikes within oracle support; avoids zero-valued quotes.
    strikes = np.unique(np.quantile(s,[.22,.30,.38,.45,.52,.60,.68,.76]).round(4))
    kinds = np.where(strikes<forward,"put","call")
    mid = discount*(payoffs(s,strikes,kinds).T@q)
    half = np.maximum(spread*mid, .00005)
    return strikes,kinds,np.maximum(mid-half,0),mid+half,mid,q

@dataclass
class Projection:
    q: np.ndarray
    prices: np.ndarray
    diagnostics: dict

def project(s, p, strikes, kinds, bid, ask, forward, discount, tol=2e-7):
    """Min KL(Q||P), exact forward, European bid <= price(Q) <= ask.

    Convex dual: one free multiplier and nonnegative upper and lower multipliers.
    Objective log E_P exp(-G lambda); G columns are signed, scaled residuals.
    No infeasible calibration is silently treated as valid.
    """
    s,p,bid,ask = map(lambda x:np.asarray(x,dtype=float),(s,p,bid,ask))
    if not (np.all(p>0) and np.isclose(p.sum(),1) and s.min()<forward<s.max()
            and np.all(bid>=0) and np.all(ask>=bid) and discount>0):
        raise ValueError("Invalid inputs for projection")
    h = discount*payoffs(s,strikes,kinds)
    sf = max(np.std(s),1e-5)
    sh = np.maximum(np.std(h,axis=0),1e-5)
    G = np.column_stack(((s-forward)/sf, (h-ask)/sh, (bid-h)/sh))
    logp = np.log(p)
    def fun(lam):
        z = logp-G@lam
        lz = logsumexp(z)
        q = np.exp(z-lz)
        return float(lz), -G.T@q
    m = len(bid)
    opt = minimize(fun,np.zeros(1+2*m),jac=True,method="L-BFGS-B",
                   bounds=[(None,None)]+[(0,None)]*(2*m),
                   options={"maxiter":3000,"ftol":1e-14,"gtol":1e-9,"maxcor":20,"maxls":100})
    def unpack(sol):
        z = logp-G@sol.x
        q = np.exp(z-logsumexp(z))
        prices = h.T@q
        err = max(abs(q@s-forward), 0., np.max(bid-prices), np.max(prices-ask))
        return q,prices,err
    q,prices,err = unpack(opt)
    method = "L-BFGS-B"
    if err>tol:
        # Relative objective reduction can stop L-BFGS-B before feasibility,
        # especially with near-redundant strikes. Retry using a distinct solver.
        alt=minimize(fun,np.zeros(1+2*m),jac=True,method="SLSQP",
                     bounds=[(None,None)]+[(0,None)]*(2*m),
                     options={"maxiter":2500,"ftol":1e-14})
        qa,pa,ea=unpack(alt)
        if ea<err:
            opt,q,prices,err=alt,qa,pa,ea
            method="SLSQP"
    ferror = float(q@s-forward)
    violation = float(max(0,np.max(bid-prices),np.max(prices-ask)))
    grad = fun(opt.x)[1]
    projected_grad = np.where((np.arange(len(grad))>0)&(opt.x<1e-10)&(grad>0),0,grad)
    kernel = discount*q/p
    d = dict(solver=method, optimizer_success=bool(opt.success), feasible=bool(abs(ferror)<=tol and violation<=tol),
             iterations=opt.nit, forward_error=ferror, max_spread_violation=violation,
             rmse=float(np.sqrt(np.mean((prices-(bid+ask)/2)**2))),
             inside_spread=float(np.mean((prices>=bid-tol)&(prices<=ask+tol))),
             kl=kl(q,p), ep_m=float(p@kernel), discount=discount,
             projected_grad_inf=float(np.max(np.abs(projected_grad))),
             p_mean=float(p@s),q_mean=float(q@s))
    return Projection(q,prices,d)

def tail_stats(s,p,q,threshold=.95):
    mask = s<threshold
    pd,qd = p[mask].sum(),q[mask].sum()
    if not 0<pd<1 or not 0<qd<1:
        raise ValueError("Tail threshold must have positive mass on both sides")
    # KL chain rule: Bernoulli divergence + within-tail and within-nontail components
    coarse = qd*np.log(qd/pd)+(1-qd)*np.log((1-qd)/(1-pd))
    down = qd*kl(q[mask]/qd,p[mask]/pd)
    up = (1-qd)*kl(q[~mask]/(1-qd),p[~mask]/(1-pd))
    return dict(p_down=float(pd),q_down=float(qd),down_ratio=float(qd/pd),
                kl_binary=float(coarse),kl_down_cond=float(down),kl_up_cond=float(up),
                kl_down_contribution=float(coarse+down))


