"""Stage6 Exp67: CVaR risk budgeting with signed Euler contributions.

Finite empirical CVaR is convex and positively homogeneous, but its contribution
ratios need not be nonnegative. Entropy/KL are reported ONLY for valid probability
vectors. At a VaR atom CVaR has a set of subgradients; distinguish deterministic
fractional-tail selection from a convex-budget KKT-compatible selected subgradient.
No data fetching, scheduling, or live execution.
"""
import time
import numpy as np
from scipy.optimize import minimize,nnls
from scipy.special import xlogy,kl_div
from .stage5_risk import allocate as stage5_allocate,cvar,_validate,_cvar_lp,_ineq_kkt

def contribution_entropy(c,b):
    """Return entropy metrics only for a truly nonnegative normalized vector."""
    c=np.asarray(c,float);b=np.asarray(b,float)
    valid=bool(np.isfinite(c).all() and (c>=0).all() and abs(c.sum()-1)<1e-7)
    if not valid:return dict(entropy_defined=False,entropy=None,normalized_entropy=None,risk_kl=None)
    # Euler RC is retained unchanged. Correct roundoff-only probability sum for
    # entropy arithmetic; NO clipping or absolute value of signed contributions.
    cc=c/c.sum();bb=b/b.sum()
    h=float(-np.sum(xlogy(cc,cc)))
    return dict(entropy_defined=True,entropy=h,normalized_entropy=h/np.log(len(c)) if len(c)>1 else 0.,
                risk_kl=max(0.,float(np.sum(kl_div(cc,bb)))),
                entropy_probability_normalization_error=float(abs(c.sum()-1)))

def _loss_matrix(R,p,centered):
    risky=R[:,:-1]
    return -(risky-p@risky) if centered else -risky

def tail_contributions(L,p,v,alpha=.95):
    """Exact empirical CVaR and one valid subgradient, with proportional VaR ties.
    L is risky sleeve scenario loss matrix. Unlike variance RC, g can be negative.
    """
    v=np.asarray(v,float);L=np.asarray(L,float);p=np.asarray(p,float)
    loss=L@v;tail=1-alpha
    order=np.argsort(loss)[::-1]
    csum=np.cumsum(p[order])
    j=min(np.searchsorted(csum,tail),len(p)-1)
    threshold=loss[order[j]]
    above=loss>threshold;at=loss==threshold
    rem=tail-p[above].sum()
    q=np.zeros(len(p))
    q[above]=p[above]/tail
    q[at]=p[at]/p[at].sum()*rem/tail
    q/=q.sum()
    g=q@L;risk=float(q@loss)
    c=v*g/risk if risk>1e-15 else np.full(len(v),np.nan)
    other=np.abs(loss[~at]-threshold)
    return risk,g,c,dict(var=float(threshold),var_tie_count=int(at.sum()),
                         tail_atom_mass=float(p[at].sum()),tail_boundary_gap=float(other.min()) if len(other) else 0.)

def ratio_jacobian(v,g,risk):
    """Analytic derivative holding the tail subgradient fixed (piecewise exact)."""
    if not risk>1e-15:raise ValueError("Positive CVaR required")
    return np.diag(g/risk)-np.outer(v*g,g)/risk**2

def _project(v,cap):
    """Euclidean projection onto capped unit simplex (weights, never RC clipping)."""
    lo=min(v)-cap;hi=max(v)
    for _ in range(100):
        mid=(lo+hi)/2
        if np.clip(v-mid,0,cap).sum()>1:lo=mid
        else:hi=mid
    return np.clip(v-(lo+hi)/2,0,cap)

def _raw_convex(L,p,b,alpha,cap):
    """Exact raw-loss positive-homogeneous CVaR convex budget, if coercive.
    Reuses the Stage5 empirical CVaR LP and a separating-hyperplane epigraph.
    """
    n=len(b);scale=max(float(np.sqrt(np.mean(L**2))),1e-6);Z=L/scale
    # Unit risky exposure; zero cash. Minimum over same capped simplex verifies
    # positivity and therefore coercivity of the homogeneous risk objective.
    _,m=_cvar_lp(np.c_[-Z,np.zeros(len(p))],p,1.,cap,alpha)
    minimum=m["nominal_cvar"]
    if minimum<=1e-8:raise RuntimeError("Raw CVaR budget not coercive: min CVaR <=0")
    def oracle(x):
        risk,q=cvar(Z@x,p,alpha,True)
        return risk,q@Z
    cuts=[oracle(np.ones(n)/n)[1]]+[oracle(np.eye(n)[i])[1] for i in range(n)]
    cmat=np.c_[cap*np.ones((n,n))-np.eye(n),np.zeros(n)]
    x0=np.ones(n)/(n*max(minimum,.1))
    z0=np.r_[x0,oracle(x0)[0]]
    def fun(z):return float(z[-1]-b@np.log(z[:-1])),np.r_[-b/z[:-1],1.]
    total=0
    for it in range(100):
        mat=np.vstack((cmat,np.c_[-np.asarray(cuts),np.ones(len(cuts))]))
        res=minimize(fun,z0,jac=True,method="SLSQP",bounds=[(1e-10,max(10.,10./minimum))]*n+[(0.,None)],
                 constraints=[{"type":"ineq","fun":lambda z:mat@z,"jac":lambda z:mat}],
                 options={"ftol":1e-12,"maxiter":350})
        total+=res.nit
        z=res.x
        if not res.success or np.min(mat@z)<-1e-7:raise RuntimeError("Raw CVaR convex epigraph: "+res.message)
        risk,g=oracle(z[:-1]);gap=max(0.,risk-z[-1])
        if gap<=2e-8:break
        cuts.append(g);z0=np.r_[z[:-1],max(risk,z[-1])]
    else:raise RuntimeError("Raw CVaR convex separation failure")
    v=z[:-1]/z[:-1].sum()
    kkt,lam=_ineq_kkt(fun(z)[1],mat,mat@z,tol=5e-6)
    r,gg=oracle(v);ll=lam[n:]
    sg=(ll@np.asarray(cuts)/ll.sum()) if ll.sum()>1e-10 else gg
    c=v*sg/r
    if kkt>2e-3 or abs(c.sum()-1)>1e-6:raise RuntimeError("Raw CVaR KKT contribution infeasible")
    return v,c,dict(solver="Raw centered-free convex CVaR epigraph",kkt_residual=max(kkt,gap),
                     separation_gap=gap,iterations=int(total),cuts=len(cuts),
                     minimum_raw_cvar=minimum*scale,subgradient_source="active_cut_dual_combination",
                     subgradient_homogeneity_error=float(abs(sg@v-r)))

def _convex(R,p,b,a,cap,alpha,centered):
    if centered:
        w,d=stage5_allocate(R,p,"cvarbudget",exposure=a,cap=cap,alpha=alpha,budget=b)
        v=w[:-1]/a;c=np.asarray(d["sleeve_risk_contributions"])
        return v,c,dict(solver=d["solver"],kkt_residual=d["kkt_residual"],iterations=d["iterations"],
                        separation_gap=d["separation_gap"],cuts=d["cuts"],
                        subgradient_source=d["risk_contribution_source"],
                        subgradient_homogeneity_error=d["subgradient_homogeneity_error"])
    return _raw_convex(_loss_matrix(R,p,False),p,b,alpha,cap/a)

def _piecewise_kkt(g,v,cap,rc,J,erb):
    n=len(v);rows=[np.eye(n),-np.eye(n)];slacks=[v,cap-v]
    if erb:rows.append(J);slacks.append(rc)
    A=np.vstack(rows);s=np.concatenate(slacks)
    active=s<2e-6
    # Equality multiplier is free, represented as difference of nonnegative vars.
    M=np.column_stack((A[active].T,np.ones(n),-np.ones(n)))
    try:
        l=nnls(M,g,maxiter=1000)[0]
        return float(max(np.max(abs(g-M@l)),max(0.,-s.min()),abs(v.sum()-1)))
    except Exception:return np.inf

def _objective(c,b,kind):
    if kind=="signed_l2":return float(np.sum((c-b)**2))
    if np.any(c<0) or not np.isfinite(c).all() or abs(c.sum()-1)>1e-6:return None
    return max(0.,float(np.sum(kl_div(c/c.sum(),b/b.sum()))))

class DirectOptimizationError(RuntimeError):
    def __init__(self,message,details):
        super().__init__(message);self.details=details

def _direct(L,p,b,cap,alpha,kind,convex=None,starts=5,seed=67,force_multistart=False):
    """Finite-scenario piecewise subgradient search, with feasible final selection.

    CVaR contribution ratios are discontinuous at some empirical VaR ties.
    KKT-compatible convex solution provides a valid selected-subgradient global
    zero certificate if its contribution ratios match b. Otherwise no global
    claim; independently record local piecewise stationarity and multistart.
    """
    n=len(b);scale=max(float(np.sqrt(np.mean(L*L))),1e-6);Z=L/scale
    candidate=[];detail=[]
    if convex is not None:
        v,c,d=convex;f=_objective(c,b,kind)
        if f is not None and abs(c.sum()-1)<1e-6:
            cert=bool(f<=1e-10 and np.max(abs(c-b))<=1e-5)
            if cert:
                # Zero is the global lower bound of a squared norm or KL.
                candidate.append((f,v,c,dict(solver="Convex subgradient zero certificate",kkt_residual=d["kkt_residual"],
                   iterations=d["iterations"],subgradient_source=d["subgradient_source"],global_zero_certificate=True,
                   piecewise_kkt_residual=None)))
                if not force_multistart:return v,c,dict(candidate[0][3],multistart_attempted=0,
                     multistart_successes=0,multistart_details=[],multistart_skipped_global_certificate=True)
    rng=np.random.default_rng(seed)
    initials=[np.full(n,1/n)]
    if convex is not None:initials.append(convex[0])
    initials.extend(_project(rng.dirichlet(np.ones(n)*2),cap) for _ in range(max(0,starts-len(initials))))
    eps=1e-5
    def state(v):
        risk,g,c,d=tail_contributions(Z,p,v,alpha)
        if not np.isfinite(c).all() or risk<=1e-10:
            return risk,g,c,None,d
        return risk,g,c,ratio_jacobian(v,g,risk),d
    def fun(v):
        risk,g,c,J,d=state(v)
        if J is None:
            # Invalid-risk extension guides the solver back toward the domain;
            # not a KL, reported only as infeasible if final state invalid.
            return float(1e4+1e4*(1e-10-risk)**2),-2e4*(1e-10-risk)*g
        if kind=="signed_l2":
            return float(np.sum((c-b)**2)),2*J.T@(c-b)
        # Smooth continuation only used by numerical search below eps.
        # A separate exact c>=0 domain constraint applies; final objective
        # never uses this continuation or clipped/absolute contributions.
        hi=c>=eps
        val=np.empty(n);der=np.empty(n)
        val[hi]=c[hi]*np.log(c[hi]/b[hi]);der[hi]=np.log(c[hi]/b[hi])+1
        diff=c[~hi]-eps;k=np.log(eps/b[~hi])+1
        val[~hi]=eps*np.log(eps/b[~hi])+k*diff+.5*diff*diff/eps
        der[~hi]=k+diff/eps
        return float(val.sum()),J.T@der
    def c_constraint(v):
        risk,g,c,J,d=state(v)
        return c if J is not None else np.full(n,-1.)
    def c_jac(v):
        risk,g,c,J,d=state(v)
        return J if J is not None else np.zeros((n,n))
    constraints=[{"type":"eq","fun":lambda v:v.sum()-1,"jac":lambda v:np.ones(n)},
                 {"type":"ineq","fun":lambda v:state(v)[0]-1e-10,"jac":lambda v:state(v)[1]}]
    if kind=="erb":constraints.append({"type":"ineq","fun":c_constraint,"jac":c_jac})
    for j,v0 in enumerate(initials[:starts]):
        try:
            res=minimize(fun,v0,jac=True,method="SLSQP",bounds=[(0.,cap)]*n,constraints=constraints,
                      options={"maxiter":150,"ftol":1e-10})
            v=res.x;r,g,c,J,dx=state(v)
            objective=_objective(c,b,kind) if J is not None else None
            feasible=bool(objective is not None and abs(v.sum()-1)<1e-7 and min(v)>=-1e-10 and max(v)<=cap+1e-9)
            kkt=_piecewise_kkt(fun(v)[1],v,cap,c,J,kind=="erb") if feasible else np.inf
            # Near a tail boundary the piecewise KKT residual is not a full
            # nonsmooth stationarity certificate; preserve it transparently.
            row=dict(start=j,solver_success=bool(res.success),feasible=feasible,objective=objective,
                     piecewise_kkt_residual=float(kkt),iterations=int(res.nit),message=str(res.message),
                     negative_contributions=int(np.sum(c<0)),**dx)
            detail.append(row)
            if res.success and feasible and kkt<=2e-3:
                cert=bool(objective<=1e-10 and np.max(abs(c-b))<=1e-5)
                candidate.append((objective,v,c,dict(solver="SLSQP fixed-tail piecewise search",
                   kkt_residual=float(kkt),piecewise_kkt_residual=float(kkt),iterations=int(res.nit),
                   subgradient_source="proportional_fractional_VaR_atom",global_zero_certificate=cert)))
        except Exception as e:
            detail.append(dict(start=j,solver_success=False,feasible=False,error=str(e)))
    if not candidate:
        raise DirectOptimizationError("No converged feasible "+kind+" CVaR contribution solution",detail)
    # Prefer a certified global minimum whenever objectives agree numerically.
    candidate.sort(key=lambda item:(round(item[0],11),not item[3]["global_zero_certificate"],item[0]))
    f,v,c,d=candidate[0]
    return v,c,dict(d,multistart_attempted=len(detail),
                    multistart_successes=sum(bool(x.get("solver_success") and x.get("feasible")) for x in detail),
                    multistart_details=detail,multistart_skipped_global_certificate=False)

def allocate(R,p,b,exposure=6/7,kind="convex",cap=.30,alpha=.95,centered=True,
             starts=5,seed=67,force_multistart=False):
    """Return (w,diag), risky-sleeve signed Euler CVaR contributions.

    kind convex | signed_l2 | erb. Primary centered risk removes expected-return
    component; raw loss variant separately tests CVaR-risk budgeting coercivity.
    A failure is explicit; entropy metrics None if any RC < 0, never clipped.
    """
    start=time.perf_counter();a=float(exposure)
    R,p=_validate(R,p,a,cap,alpha)
    n=R.shape[1]-1;b=np.asarray(b,float)
    if b.shape!=(n,) or not np.isfinite(b).all() or np.any(b<=0):raise ValueError("Positive risk budget required")
    b=b/b.sum()
    if kind not in ("convex","signed_l2","erb"):raise ValueError(kind)
    if a<=1e-12:raise ValueError("Zero risky exposure: risky sleeve weights and CVaR RC undefined")
    cv=cap/a;L=_loss_matrix(R,p,centered)
    con=None;convex_error=None
    try:con=_convex(R,p,b,a,cap,alpha,centered)
    except Exception as e:convex_error=str(e)
    if kind=="convex":
        if con is None:raise RuntimeError(convex_error)
        v,c,d=con
        d["global_zero_certificate"]=bool(np.max(abs(c-b))<=1e-5)
    else:
        v,c,d=_direct(L,p,b,cv,alpha,kind,con,starts,seed,force_multistart)
    w=np.r_[a*v,1-a]
    residual=float(max(abs(w.sum()-1),abs(w[:-1].sum()-a),max(0,-w.min()),max(0,max(w[:-1])-cap)))
    if residual>1e-7 or abs(c.sum()-1)>1e-6 or not np.isfinite(c).all():
        raise RuntimeError("CVaR allocation feasibility or Euler decomposition failure")
    risk,g,det,td=tail_contributions(L,p,v,alpha)
    if risk<=0:raise RuntimeError("Nonpositive CVaR denominator")
    # At a kink, deterministic proportional VaR tie RC may differ from the
    # valid KKT-compatible selected subgradient. Both are preserved.
    e=contribution_entropy(c,b)
    if kind=="erb" and not e["entropy_defined"]:
        raise RuntimeError("ERB undefined for negative signed CVaR contributions")
    d.update(success=True,kind=kind,centered=bool(centered),risk_measure="centered risky CVaR" if centered else "raw risky CVaR loss",
             alpha=alpha,exposure=a,risky_exposure=a,cash_weight=1-a,cap=cap,simplex_residual=residual,
             risk_budget=b.tolist(),risk_contributions=c.tolist(),sleeve_risk_contributions=c.tolist(),
             deterministic_tail_contributions=det.tolist(),selected_vs_tail_rc_l1=float(np.sum(abs(c-det))),
             rc_sum=float(c.sum()),negative_contributions=int(np.sum(c<0)),
             deterministic_negative_contributions=int(np.sum(det<0)),sleeve_cvar=risk,
             risk_budget_max_abs_error=float(np.max(abs(c-b))),budget_signed_l2=float(np.sum((c-b)**2)),
             objective=(_objective(c,b,kind) if kind!="convex" else float(np.sum((c-b)**2))),
             active_caps=int(np.sum(w[:-1]>=cap-1e-6)),portfolio_cvar=cvar(-R@w,p,alpha),
             elapsed_seconds=time.perf_counter()-start,convex_error=convex_error,**e,**td)
    return w,d



def run_cached(output="research_results_stage6/Exp67"):
    """All 11 prior Stage4 P cohorts, read-only cached historical replay."""
    from pathlib import Path
    import json
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .stage4_historical import load_prices,SYMS,OUT as OLD,scheduled_prices
    from .stage3_physical import joint_marginal_scenarios
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    prices=load_prices()
    close=pd.concat({t:prices[t].adj_close for t in SYMS+["SGOV"]},axis=1).dropna()
    calibration=pd.read_csv(OLD/"calibration.csv")
    dates=scheduled_prices(prices)
    rows=[];rc=[];starts=[];baseline_rc=[]
    for i,date in enumerate(dates):
        dt=str(date.date());folder=OLD/"distributions"/dt
        obs=calibration[calibration.date==dt].set_index("ticker")
        if not set(SYMS)<=set(obs.index):continue
        D=int(obs.D.iloc[0])
        h=np.log(close.loc[:date,SYMS]).diff().dropna().tail(756).to_numpy()
        cash=float(np.expm1(np.log(close.loc[:date,"SGOV"]).diff().dropna().tail(63).mean()*D))
        marg=[pd.read_csv(folder/f"{t}.csv") for t in SYMS]
        factors=[np.exp(float(obs.loc[t,"dividend_yield_proxy"])*float(obs.loc[t,"T"])) for t in SYMS]
        R,p,_=joint_marginal_scenarios([(f.state.to_numpy()*a,f.P.to_numpy()) for f,a in zip(marg,factors)],
                                      h,horizon=D,paths=4096,seed=702,cash_return=cash)
        n=len(SYMS);b=np.ones(n)/n
        rng=np.random.default_rng(6700+i)
        for centered in (True,False):
            L=_loss_matrix(R,p,centered)
            # Uniform and ten random cap-feasible probes, not actual portfolios.
            for j,v in enumerate([b]+[_project(rng.dirichlet(np.ones(n)*2),.30/(6/7)) for _ in range(10)]):
                risk,g,c,d=tail_contributions(L,p,v)
                e=contribution_entropy(c,b)
                baseline_rc.append(dict(date=dt,centered=centered,probe=j,risk=risk,negative=int(np.sum(c<0)),
                                        risk_defined=bool(np.isfinite(c).all()),**e))
            budgets=[("uniform",b)]
            # Explicit cap-constrained first-cohort stress (not tuned from performance).
            if i==0:budgets.append(("concentrated_stress",np.r_[.70,np.full(n-1,.30/(n-1))]))
            for name,bb in budgets:
                for kind in ("convex","signed_l2","erb"):
                    row=dict(date=dt,centered=centered,kind=kind,budget_case=name,horizon=D)
                    try:
                        w,d=allocate(R,p,bb,kind=kind,centered=centered,starts=4,
                                     force_multistart=(i==0 and name=="uniform"))
                        row.update({k:v for k,v in d.items() if not isinstance(v,list)})
                        row.update(dict(zip(SYMS+["SGOV"],w)))
                        for j,t in enumerate(SYMS):
                            rc.append(dict(date=dt,centered=centered,kind=kind,budget_case=name,ticker=t,
                                    weight=w[j],target=d["risk_budget"][j],contribution=d["risk_contributions"][j],
                                    deterministic_tail=d["deterministic_tail_contributions"][j]))
                        for x in d.get("multistart_details",[]):
                            starts.append(dict(date=dt,centered=centered,kind=kind,budget_case=name,**x))
                    except Exception as e:
                        row.update(success=False,error=str(e))
                        for x in getattr(e,"details",[]):
                            starts.append(dict(date=dt,centered=centered,kind=kind,budget_case=name,**x))
                    rows.append(row)
        print("Exp67 CVaR",dt,flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/"optimization_diagnostics.csv",index=False)
    rd=pd.DataFrame(rc);rd.to_csv(out/"risk_contributions.csv",index=False)
    pd.DataFrame(starts).to_csv(out/"multistart_diagnostics.csv",index=False)
    probes=pd.DataFrame(baseline_rc);probes.to_csv(out/"signed_rc_probe_diagnostics.csv",index=False)
    ok=df[df.success==True]
    summary=ok.groupby(["centered","kind","budget_case"])[["budget_signed_l2","risk_kl","risk_budget_max_abs_error",
             "kkt_residual","selected_vs_tail_rc_l1","entropy","sleeve_cvar"]].agg(["mean","max","count"])
    summary.to_csv(out/"summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for a,centered in zip(axes,(True,False)):
        d=rd[(rd.centered==centered)&(rd.budget_case=="uniform")&(rd.kind=="convex")]
        for ticker,g in d.groupby("ticker"):a.plot(pd.to_datetime(g.date),g.contribution,label=ticker)
        a.axhline(1/6,color="black",ls="--",label="Target")
        a.set(title="Centered CVaR" if centered else "Raw CVaR",ylabel="Signed normalized contribution")
        a.tick_params(axis="x",rotation=45);a.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/"risk_contribution_history.png",dpi=150);plt.close(fig)
    (out/"config.json").write_text(json.dumps(dict(dates=[str(d.date()) for d in dates],dist="P",paths=4096,
                seed=702,alpha=.95,exposure=6/7,cap=.30,raw_and_centered=True,starts=4),indent=2),encoding="utf8")
    (out/"report.md").write_text(f"""# Exp67 — signed CVaR risk budgeting extension
Read-only prior Stage4 historical P scenarios, all 11 dates. Same 4096 stratified
Gaussian rank-copula samples, 6/7 exposure, 30% final cap, 95% CVaR confidence.
{len(ok)}/{len(df)} solver solutions passed; failed optimization or infeasibility
is retained explicitly. Uniform-budget comparisons and first-date concentrated
stress budget (70% first asset, 6% each other) are not optimized for portfolio performance.
Primary risk is centered risky-sleeve loss CVaR (variance-like distributional risk,
does not use means); raw loss CVaR is a distinct means-dependent alternative.
Convex log-risk-budgeting solves homogeneous CVaR risk via epigraph cuts and
requires positive minimum risk to be coercive. Signed L2 targets the true
signed Euler contribution ratios; KL/entropy is defined ONLY when all ratios
are nonnegative, and no abs/clipping converts them into probabilities.
The finite sample CVaR subgradient can be nonunique at a VaR atom. A valid
KKT-compatible selected subgradient and a proportional VaR-atom tail
subgradient are BOTH retained. Their differences quantify atom sensitivity.
For positive budget b, if a valid subgradient yields c=b, squared norm and KL
have a globally certified zero lower bound. Direct objective multistart is then
unnecessary by default; explicitly forced at first date. Otherwise the
piecewise analytic derivative and SLSQP multi-start search records local
stationarity, not a global certificate. KL search uses a smooth continuation
only for invalid-boundary numerical evaluations, never to report entropy or
select infeasible final contributions. Nonnegative domain is explicit.
Uniform/random cap-feasible probes: {int((probes.negative>0).sum())}/{len(probes)}
with at least one negative signed contribution (entropy explicitly undefined).
These are allocation diagnostics, not new investment forecasts or independent holdout.
```
{summary.to_string()}
```
""",encoding="utf8")
    print("Exp67",len(ok),"/",len(df),"passed, negative probe cases",int((probes.negative>0).sum()),flush=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--output",default="research_results_stage6/Exp67")
    run_cached(p.parse_args().output)


