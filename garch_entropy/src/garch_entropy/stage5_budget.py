"""Stage 5 Exp49/50: information-controlled risk budget and two-layer allocation.

Read only Stage4 saved distributions, no API or trade instructions. SGOV last.
Unavailable Q is None; no signal is manufactured. R is the common joint
simple-return scenario matrix, p is its mass; monthly horizon is caller's.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import minimize,lsq_linear
from .stage2_divergence import information,decompose,partition_edges

TICKERS=("MSFT","JPM","XOM","KO","JNJ","CAT")
SIGNAL_METRICS=("cg_kl_quantile","js","wasserstein_std","down_kl","macro_kernel_down","down_prob_diff","fusion_cvar_delta")
MIN_PRIOR_DATES=3

def _es(loss,p,alpha=.05):
    """Exact worst-alpha probability integral; split boundary atoms."""
    loss=np.asarray(loss,float); p=np.asarray(p,float)
    order=np.argsort(-loss,kind="stable")
    weights=np.minimum(p[order],np.maximum(alpha-np.r_[0.,np.cumsum(p[order])[:-1]],0.))/alpha
    v=np.zeros_like(p);v[order]=weights
    return float(v@loss),v

def _signal_from_frame(f,discount):
    if not {"state","P","Q"}<=set(f.columns):return None
    s=f.state.to_numpy(float);p=f.P.to_numpy(float);q=f.Q.to_numpy(float)
    if np.any(~np.isfinite(p)) or np.any(~np.isfinite(q)) or np.any(p<0) or np.any(q<0) or min(p.sum(),q.sum())<=0:return None
    p=p/p.sum();q=q/q.sum()
    base=information(s,p,q)
    part=decompose(s,p,q,partition_edges(s,p,"quantile",5))
    mask=s<.95; pd=float(p[mask].sum());qd=float(q[mask].sum())
    cvar_p,_=_es(1-s,p)
    fusion_delta=np.nan
    # Same pre-existing Geometric20 fusion; unavailable fusion stays missing.
    if "Geometric20" in f:
        g=f.Geometric20.to_numpy(float)
        if np.isfinite(g).all() and np.all(g>=0) and g.sum()>0:
            fusion_delta=_es(1-s,g/g.sum())[0]-cvar_p
    return dict(cg_kl_quantile=part["macro"],js=base["js"],wasserstein_std=base["wasserstein_std"],
                down_kl=base["down_kl"],macro_kernel_down=float(discount*qd/pd) if pd>0 and np.isfinite(discount) else np.nan,
                down_prob_diff=qd-pd,fusion_cvar_delta=fusion_delta,p_down=pd,q_down=qd,
                p_cvar05=cvar_p,hard_q=True)

@lru_cache(maxsize=6)
def _load_panel(path):
    folder=Path(path)
    dist=folder/"distributions" if (folder/"distributions").is_dir() else folder
    cal=(dist.parent/"calibration.csv")
    table=pd.read_csv(cal) if cal.exists() else pd.DataFrame()
    if len(table):
        table["date"]=pd.to_datetime(table.date).dt.strftime("%Y-%m-%d")
        table=table.set_index(["date","ticker"])
    panel={}
    for directory in sorted(dist.iterdir()):
        if not directory.is_dir():continue
        try:key=pd.Timestamp(directory.name).strftime("%Y-%m-%d")
        except (ValueError,TypeError):continue
        entries=[]
        for ticker in TICKERS:
            file=directory/f"{ticker}.csv";row=None
            if file.exists():
                f=pd.read_csv(file)
                if "Q" in f:
                    discount=np.nan
                    if len(table) and (key,ticker) in table.index:
                        c=table.loc[(key,ticker)]
                        # Only recorded hard Q. Never treat exploratory/soft as signal.
                        if isinstance(c,pd.DataFrame) or str(c.get("status",""))!="hard_Q":
                            entries.append(None);continue
                        discount=float(np.exp(-float(c["rate_cc"])*float(c["T"]))) if np.isfinite([c["rate_cc"],c["T"]]).all() else np.nan
                    # Legacy standalone distribution cache has Q only for accepted hard
                    # rows; require calibration status when calibration table supplied.
                    elif len(table):
                        entries.append(None);continue
                    try:row=_signal_from_frame(f,discount)
                    except (ValueError,FloatingPointError):row=None
            entries.append(row)
        panel[key]=entries
    return panel

def rank_signals(signals,history,min_prior_dates=MIN_PRIOR_DATES):
    """Pooled historical empirical midranks, strict prior dates only.

    Each historical item is a six-list or equivalent enclosing list, one date.
    Missing values are omitted; warmup ranks are None (not zero).
    """
    if signals is None:return [None]*len(TICKERS)
    history=[] if history is None else list(history)
    result=[]
    for sig in signals:
        if sig is None:result.append(None);continue
        row=dict(sig);ranks={};counts={};datecounts={}
        for metric in SIGNAL_METRICS:
            prior=[];n_dates=0
            for earlier in history:
                if not isinstance(earlier,(list,tuple)):continue
                vals=[float(x[metric]) for x in earlier
                      if isinstance(x,dict) and metric in x and x[metric] is not None and np.isfinite(x[metric])]
                if vals:prior.extend(vals);n_dates+=1
            value=row.get(metric,np.nan)
            counts[metric]=len(prior);datecounts[metric]=n_dates
            if value is None or not np.isfinite(value) or n_dates<min_prior_dates:
                ranks[metric]=None
            else:
                a=np.asarray(prior)
                ranks[metric]=float((np.count_nonzero(a<value)+.5*np.count_nonzero(a==value))/len(a))
        available=[x for x in ranks.values() if x is not None]
        ranks["composite"]=float(np.mean(available)) if available else None
        row.update(ranks=ranks,rank_prior_observations=counts,rank_prior_dates=datecounts,
                   warmup=not bool(available))
        result.append(row)
    return result

def signals_for_date(date,folder="research_results_stage4"):
    key=pd.Timestamp(date).strftime("%Y-%m-%d")
    panel=_load_panel(str(Path(folder).resolve()))
    return rank_signals(panel.get(key,[None]*len(TICKERS)),[v for d,v in sorted(panel.items()) if d<key])

def signal_panel(folder="research_results_stage4"):
    panel=_load_panel(str(Path(folder).resolve()))
    return {d:signals_for_date(d,folder) for d in sorted(panel)}

def _scores(signals,history,metric,n,strength,direction):
    if direction not in ("defensive","reward"):raise ValueError("direction defensive/reward")
    metric={"cg_kl":"cg_kl_quantile","wasserstein":"wasserstein_std","downside_kl":"down_kl",
            "macro_kernel":"macro_kernel_down","downside_prob_diff":"down_prob_diff","cvar_delta":"fusion_cvar_delta"}.get(metric,metric)
    if metric not in SIGNAL_METRICS+("composite",):raise ValueError(f"unknown signal {metric}")
    if signals is None:signals=[None]*n
    if len(signals)!=n:raise ValueError("signals must align with risky assets")
    if any(isinstance(x,dict) and "ranks" not in x for x in signals):
        earlier=history.get("signals",[]) if isinstance(history,dict) else history
        earlier=earlier if isinstance(earlier,(list,tuple)) else []
        signals=rank_signals(signals,earlier)
    scores=np.array([np.nan if s is None or s.get("ranks",{}).get(metric) is None
                     else float(s["ranks"][metric]) for s in signals])
    if np.any(np.isfinite(scores)&((scores<0)|(scores>1))):raise ValueError("rank outside unit interval")
    # A missing Q gets the unadjusted baseline risk budget, not zero information.
    centered=np.where(np.isfinite(scores),scores-.5,0.)
    sign=-1. if direction=="defensive" else 1.
    m=np.exp(sign*strength*centered)
    b=m/m.sum()
    return b,dict(signal_metric=metric,signal_direction=direction,signal_strength=strength,
                  q_available=sum(x is not None for x in signals),rank_available=int(np.isfinite(scores).sum()),
                  q_missing=sum(x is None for x in signals),rank_warmup=sum(x is not None and not np.isfinite(scores[j]) for j,x in enumerate(signals)),
                  score_mean=float(np.nanmean(scores)) if np.any(np.isfinite(scores)) else np.nan,
                  rank_scores=scores.tolist(),budget_multiplier=m.tolist(),risk_budget=b.tolist())

def _check_scenarios(R,p,cap):
    R,p=np.asarray(R,float),np.asarray(p,float)
    if R.ndim!=2 or R.shape[1]<2 or p.shape!=(len(R),) or not np.isfinite(R).all() or not np.isfinite(p).all() or np.any(p<0) or p.sum()<=0 or np.any(R<=-1):
        raise ValueError("invalid joint simple-return scenarios/masses")
    if not 0<cap<=1:raise ValueError("invalid risky cap")
    return R,p/p.sum()

def _cov(R,p):
    X=R-p@R
    S=(X*p[:,None]).T@X
    scale=max(float(np.trace(S)/S.shape[0]),1e-12)
    # Numerical ridge only, fixed scale; log budget uses covariance normalized by this scale.
    return S+np.eye(S.shape[0])*scale*1e-8,scale,X

def _kkt_nonnegative_linear(gradient,x,ineq,jac,bounds=None,equality=None):
    """KKT stationarity residual from active constraint multipliers (diagnostic).
    SLSQP minimization: inequality g(x)>=0 contributes -nu*grad(g).
    """
    active=np.asarray(ineq)<=1e-7
    cols=[];lo=[];hi=[]
    if equality is not None:cols.extend(np.atleast_2d(equality));lo.extend([-np.inf]*len(cols));hi.extend([np.inf]*len(cols))
    if np.any(active):
        cols.extend(-np.asarray(jac)[active]);lo.extend([0.]*int(active.sum()));hi.extend([np.inf]*int(active.sum()))
    if bounds is not None:
        for i,(lb,ub) in enumerate(bounds):
            if lb is not None and x[i]-lb<=1e-7:
                e=np.zeros(len(x));e[i]=-1.;cols.append(e);lo.append(0.);hi.append(np.inf)
            if ub is not None and ub-x[i]<=1e-7:
                e=np.zeros(len(x));e[i]=1.;cols.append(e);lo.append(0.);hi.append(np.inf)
    if not cols:return float(np.max(np.abs(gradient)))
    A=np.column_stack(cols)
    try:
        fit=lsq_linear(A,-np.asarray(gradient),bounds=(np.asarray(lo),np.asarray(hi)),lsmr_tol="auto")
        return float(np.max(np.abs(gradient+A@fit.x)))
    except (ValueError,RuntimeError):return np.nan

def _sleeve(R,p,a,sleeve,budget,cap=.30,alpha=.1,tail=.05):
    """Risk-only inner allocation, with cap on FINAL whole portfolio a*v."""
    n=R.shape[1];v0=np.full(n,1/n);b=np.asarray(budget,float);b=b/b.sum()
    if a<=1e-12:return v0,dict(success=True,solver="zero_exposure",budget_error=0.,kkt_residual=0.)
    vmax=min(1.,cap/a)
    if n*vmax<1.-1e-10:raise ValueError("exposure infeasible under risky cap")
    if sleeve=="ew" or abs(n*vmax-1.)<1e-10:
        return v0,dict(success=True,solver="equalweight" if sleeve=="ew" else "cap_forced_equalweight",kkt_residual=0.,budget_error=np.nan)
    S,scale,X=_cov(R,p); Sn=S/scale
    if sleeve in ("minvar","entropy"):
        ref=v0; floor=1e-12
        def fun(v):
            loss=.5*v@Sn@v; grad=Sn@v
            if sleeve=="entropy":
                vf=np.maximum(v,floor)
                loss+=alpha*np.sum(v*np.log(vf/ref));grad+=alpha*(np.log(vf/ref)+1.)
            return float(loss),grad
        bounds=[(0.,vmax)]*n
        opt=minimize(fun,v0,jac=True,method="SLSQP",bounds=bounds,
                     constraints={"type":"eq","fun":lambda v:v.sum()-1.,"jac":lambda v:np.ones(n)},
                     options={"ftol":1e-10,"maxiter":150})
        v=np.asarray(opt.x); feasible=np.isfinite(v).all() and abs(v.sum()-1)<1e-7 and v.min()>=-1e-8 and v.max()<=vmax+1e-8
        success=bool(opt.success and feasible)
        kkt=_kkt_nonnegative_linear(fun(v)[1],v,np.array([]),np.empty((0,n)),bounds,equality=np.ones(n)) if feasible else np.nan
        diag=dict(success=success,solver="SLSQP_"+sleeve,kkt_residual=kkt,iterations=int(opt.nit),objective=float(opt.fun),budget_error=np.nan,solver_message=str(opt.message))
    elif sleeve in ("rp","cvar_budget"):
        # Convex positive-exposure formulation; the normalized sleeve hits each
        # budget in the unconstrained case. Cap adds linear constraints
        # x_i <= vmax*sum(x), not an unrealistic cap on v independent of a.
        M=np.full((n,n),vmax)-np.eye(n)
        lower=max(1e-9,1e-8*float(b.min()))
        if sleeve=="rp":
            def risk(x):return float(.5*x@Sn@x),Sn@x
            x0=np.sqrt(b/np.maximum(np.diag(Sn),1e-12))
        else:
            # Center returns to isolate downside dependence from estimated means.
            risk_scale=max(np.sqrt(scale),1e-6)
            def risk(x):
                result,w=_es(-(X@x),p,tail)
                return result/risk_scale,-(w@X)/risk_scale
            x0=v0.copy()
        if x0.max()/x0.sum()>vmax:x0=np.full(n,x0.sum()/n)
        def fun(x):
            val,grad=risk(x)
            return float(val-b@np.log(x)),grad-b/x
        bounds=[(lower,None)]*n
        opt=minimize(fun,np.maximum(x0,lower*2),jac=True,method="SLSQP",bounds=bounds,
                     constraints={"type":"ineq","fun":lambda x:M@x,"jac":lambda x:M},
                     options={"ftol":1e-9,"maxiter":220})
        x=np.asarray(opt.x);v=x/max(x.sum(),1e-20)
        feasible=np.isfinite(v).all() and abs(v.sum()-1)<1e-7 and v.min()>=0 and v.max()<=vmax+1e-8
        success=bool(opt.success and feasible)
        kkt=_kkt_nonnegative_linear(fun(x)[1],x,M@x,M,bounds) if feasible else np.nan
        if sleeve=="rp":
            rc=v*(S@v);total=rc.sum()
        else:
            loss,w=_es(-(X@v),p,tail);rc=v*(-w@X);total=rc.sum()
        ref_rc=rc/total if total>1e-15 else np.full(n,np.nan)
        diag=dict(success=success,solver="SLSQP_"+sleeve,kkt_residual=kkt,iterations=int(opt.nit),objective=float(opt.fun),
                  solver_message=str(opt.message),budget_error=float(np.sum(np.abs(ref_rc-b))),risk_contributions=ref_rc.tolist())
    else:raise ValueError(f"unknown sleeve {sleeve}")
    if not success:
        # Fixed predeclared failure fallback; never report fallback as optimization success.
        diag.update(fallback=True,fallback_reason="sleeve_optimization_failed",fallback_policy="equalweight")
        v=v0
    v=np.maximum(v,0.);v=v/v.sum()
    if v.max()>vmax+1e-7:
        diag.update(success=False,fallback=True,fallback_reason="final_sleeve_cap_failed",fallback_policy="equalweight")
        v=v0
    return v,diag

def _drawdown(history,drawdown,n):
    if drawdown is not None:return abs(float(drawdown)),False
    if isinstance(history,dict):
        if "drawdown" in history:return abs(float(history["drawdown"])),False
        history=history.get("log_returns")
    if isinstance(history,np.ndarray) and history.ndim==2 and len(history)>2:
        x=np.expm1(history[-63:,:n]) # historical daily log returns
        path=np.r_[1.,np.cumprod(1.+x.mean(axis=1))]
        return float(1-path[-1]/np.max(path)),False
    return 0.,True

def allocate(R,p,signals=None,history=None,current=None,kind="info",direction="defensive",metric="composite",strength=1.,
             outer="fixed",sleeve="rp",exposure=.75,horizon=21,annual_vol_target=.12,cvar_target=.05,
             cap=.30,alpha=.1,tail=.05,drawdown=None,drawdown_strength=2.,exposure_rule=None,inner=None,
             **kwargs):
    """Whole weights long-only, final risky caps. No automatic execution.
    H24 'info': change risky sleeve budgets, keep outer exposure fixed by default.
    H25 'twolayer': select outer exposure rule and inner risk-only sleeve separately.
    Extra aliases: exposure_rule=volatility/fixed/cvar/drawdown/info,
    inner=riskparity/equalweight/minimumvariance/cvar_budget/entropy.
    """
    if kwargs:raise TypeError(f"unexpected parameters: {sorted(kwargs)}")
    if exposure_rule is not None:outer=exposure_rule
    if inner is not None:sleeve=inner
    outer={"volatility":"vol","voltarget":"vol","fixed_exposure":"fixed","information":"info"}.get(outer,outer)
    sleeve={"riskparity":"rp","risk_parity":"rp","equalweight":"ew","equal_weight":"ew",
            "minimumvariance":"minvar","minimum_variance":"minvar","cvar":"cvar_budget","entropy_regularized":"entropy"}.get(sleeve,sleeve)
    R,p=_check_scenarios(R,p,cap);n=R.shape[1]-1; risky=R[:,:n]
    if kind not in ("info","twolayer"):raise ValueError("kind info/twolayer")
    if horizon<=0 or strength<0 or not np.isfinite([exposure,strength]).all() or not 0<=exposure<=1:raise ValueError("invalid exposure/signal params")
    budget,sdiag=_scores(signals,history,metric,n,strength,direction)
    use_budget=kind=="info"
    if not use_budget:budget=np.full(n,1/n)
    amax=min(1.,n*cap)
    base=float(np.clip(exposure,0,amax));target=np.nan
    diagnostics=dict(sdiag,kind=kind,outer=outer,sleeve=sleeve,base_exposure=exposure,cap=cap,
                     signal_controls_sleeve=use_budget,signal_controls_outer=(outer=="info"),
                     raw_eligible_budget=budget.tolist(),history_warmup=not sdiag["rank_available"])
    cache={}
    def build(a):
        a=float(np.clip(a,0,amax));key=round(a,12)
        if key not in cache:
            v,d=_sleeve(risky,p,a,sleeve,budget,cap,alpha,tail)
            w=np.r_[a*v,1-a]; x=R@w; mu=float(p@x)
            cache[key]=(w,d,float(np.sqrt(p@((x-mu)**2))),_es(-x,p,tail)[0])
        return cache[key]
    if outer=="fixed":a=base
    elif outer=="info":
        # Mean of eligible ranked signals only. Missing Q contributes no score;
        # in all-missing/warmup case leave exposure exactly at baseline.
        direction_sign=-1. if direction=="defensive" else 1.
        avg=sdiag["score_mean"]
        a=float(np.clip(base*np.exp(direction_sign*strength*(avg-.5)),0,amax)) if np.isfinite(avg) else base
    elif outer=="drawdown":
        dd,missing=_drawdown(history,drawdown,n)
        if not np.isfinite(dd):dd=0.;missing=True
        a=float(np.clip(base*np.exp(-drawdown_strength*dd),0,amax))
        diagnostics.update(drawdown_proxy=dd,drawdown_history_missing=missing)
    elif outer in ("vol","cvar"):
        target=annual_vol_target*np.sqrt(horizon/252.) if outer=="vol" else cvar_target
        if not np.isfinite(target) or target<0:raise ValueError("invalid target risk")
        risk_index=2 if outer=="vol" else 3
        # Search for highest feasible risk exposure, recomputing inner caps at
        # each tested a. Do not assume exact match when unreachable.
        # A scaffold grid handles possible nonmonotonicity; then bisect highest
        # observed feasible interval. This is not a global monotonicity proof.
        grid=np.linspace(0.,amax,9)
        values=[build(a)[risk_index] for a in grid]
        feasible=[i for i,val in enumerate(values) if val<=target+1e-10]
        if not feasible:
            a=float(grid[int(np.argmin(values))])
            diagnostics["outer_feasible"]=False
        elif feasible[-1]==len(grid)-1:
            a=float(grid[-1]); diagnostics["outer_feasible"]=True
        else:
            i=feasible[-1];lo,hi=float(grid[i]),float(grid[i+1])
            for _ in range(14):
                mid=(lo+hi)/2
                if build(mid)[risk_index]<=target:lo=mid
                else:hi=mid
            a=lo;diagnostics["outer_feasible"]=True
        diagnostics.update(outer_grid_min=float(min(values)),outer_grid_max=float(max(values)),
                           target_risk=float(target),outer_monotone_observed=bool(np.min(np.diff(values))>=-1e-8))
    else:raise ValueError(f"unknown outer rule {outer}")
    a=float(np.clip(a,0,amax));w,d,vol,cvar=build(a)
    if abs(w.sum()-1)>1e-8 or w.min()<-1e-9 or w[:-1].max()>cap+1e-7:
        raise RuntimeError("invalid final whole-portfolio cap or simplex")
    diagnostics.update(d,risky_exposure=float(w[:-1].sum()),cash_weight=float(w[-1]),
                       inner_weights=(w[:-1]/a).tolist() if a>1e-12 else np.full(n,1/n).tolist(),
                       predicted_vol=float(vol),predicted_cvar=float(cvar),outer_evaluations=len(cache),
                       final_cap_error=max(0.,float(w[:-1].max()-cap)))
    if outer in ("vol","cvar"):
        actual=vol if outer=="vol" else cvar
        diagnostics["target_risk_error"]=float(actual-target)
        diagnostics["target_risk_matched"]=bool(abs(actual-target)<=1e-5 and diagnostics.get("outer_feasible",False))
    if current is not None:
        cur=np.asarray(current,float)
        if cur.shape==w.shape:diagnostics["target_l1_change"]=float(np.abs(w-cur).sum())
    return w,diagnostics



def export_signal_diagnostics(folder="research_results_stage4",output="research_results_stage5"):
    out=Path(output);panel=signal_panel(folder);rows=[]
    for date,entries in panel.items():
        for ticker,entry in zip(TICKERS,entries):
            row=dict(date=date,ticker=ticker,q_available=entry is not None)
            if entry is not None:
                row.update({k:entry[k] for k in SIGNAL_METRICS})
                row["warmup"]=entry["warmup"]
                for k,v in entry["ranks"].items():row["rank_"+k]=v
                for k,v in entry["rank_prior_dates"].items():row["prior_dates_"+k]=v
            rows.append(row)
    for exp in [49,50]:(out/f"Exp{exp}").mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"Exp49"/"past_only_information_signals.csv",index=False)
    text="""# Exp49/50 — information budgets and two-layer portfolio allocation

Inputs are saved Stage4 date-specific P, hard Q and Geometric20 files; no new API,
data update, interpolation or order submission. Missing Q is None, not a zero
information value. The six-risk-asset order is MSFT, JPM, XOM, KO, JNJ, CAT,
SGOV is the last asset.

## Information signals (all computed on the common terminal price-relative grid)
- Quantile CG-KL: 5 bins whose boundaries are P probability quintiles.
- Jensen-Shannon divergence in nats.
- W1 divided by P forecast terminal standard deviation.
- Downside KL: binary KL for event price return < -5% and Q_down*conditional KL.
- Macro kernel: exp(-rT) * Q_down / P_down; if discount or P_down unavailable, missing.
- Downside probability difference Q_down-P_down, signed.
- Fusion CVaR change: exact worst-5%-mass loss of saved Geometric20 minus P, signed.
- Composite: arithmetic mean of available empirical ranks, not raw metric average.

At each date ranks compare current information to pooled values at strictly
earlier observed dates only; at least 3 prior distinct dates per metric required.
Ties get midpoint empirical CDF ranks. No date-level or future normalization.
Missing or warmup signals do not get a numeric rank. Their risk budget multiplier
is exactly 1 and they are excluded from global rank mean. If none are ready,
all budgets/exposure equal baseline. Observed cache coverage: 44/66 hard Q
(33 with ranks after the first 3 dates). Same 11 already-explored date sample;
no independent out-of-sample claim.

H24 (A17): overall risky exposure a fixed (default 75%) and risky budget
b_i proportional to exp(sign*strength*(rank_i-0.5)), with sign - for defensive
and + for reward. Budget is a target of variance risk contributions by default,
not an expected-return modifier. Missing ranks retain unadjusted multiplier.
Both directions must be retained, with no post-hoc choice.

H25 (A18): a determined separately from risky sleeve v, final w=(a*v,1-a).
Outer fixed, predicted volatility target, terminal CVaR loss target,
drawdown-aware scaling exp(-2*drawdown), or aggregate information rank:
a=clip(a_base*exp(sign*strength*(mean_rank-0.5)),0,1).
Volatility targeting converts annual target to horizon using sqrt(D/252).
CVaR uses full return loss (including SGOV); exact weighted worst-5% atoms.
The outer risk-target search computes sleeve at each trial exposure, 9-grid
scaffold and 14 bisection steps around highest observed feasible interval.
Targets unachievable within tested exposure range are reported, not exact
matches. Drawdown uses caller's as-of drawdown or trailing 63-day EW risky
proxy from historical log-returns; missing history gives flagged baseline.

Inner equal weight, minvar, variance risk parity, centered-loss CVaR risk
budgeting and entropy-regularized minimum variance relative to EW (alpha=0.1).
Centering CVaR sleeve returns isolates downside risk from noisy means.
Convex log-budget objective on positive x, then normalize v=x/sum x. Risk
parity minimizes .5*x'Cov*x / covariance scale - sum b_i log(x_i);
CVaR budget minimizes centered tail loss / volatility scale - sum b_i log(x_i).
Final whole-portfolio cap a*v_i<=.30 enforced by linear inequality
x_i <= (cap/a)*sum(x); actual risk contributions may not exactly achieve target
when constrained. Minvar+entropy uses scaled variance plus KL(v||EW).
All solvers analytic gradients (CVaR subgradient) and KKT diagnostics; finite
difference tested; equal-weight fallback on failed solver, explicitly flagged
not success. In CVaR ties the returned subgradient stationarity diagnostic can
be conservative, not a proof of unique smooth gradients.

Current holdings are used only for target L1 comparison, not a trade request.
Trading costs and actual drift measured by separate common evaluator.
Cap, risk budget residual and target-error diagnostics are saved by root policy
evaluator. This methodology does not claim that either direction is superior.
"""
    (out/"Exp49"/"risk_budget_methodology.md").write_text(text,encoding="utf-8")
    (out/"Exp50"/"two_layer_methodology.md").write_text(text,encoding="utf-8")

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--folder",default="research_results_stage4");ap.add_argument("--output",default="research_results_stage5")
    a=ap.parse_args();export_signal_diagnostics(a.folder,a.output)

