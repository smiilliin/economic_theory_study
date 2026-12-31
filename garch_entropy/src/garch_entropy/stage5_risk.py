"""Stage5 A07/A08/A09/A10/A19 risk allocation kernels (research only).

Input finite joint simple TOTAL returns, SGOV last. Fixed final risky exposure a
and final per-risky-asset cap; no trading, data collection, or live orders.
Risk budgets are defined in the risky sleeve independently of overall exposure.

A19 exact W1 robust CVaR over unrestricted risky-return vectors, with empirical
SGOV coordinate preserved by transport. Cost is L1 distance in decimal risky
returns. This mathematical stress ambiguity set permits returns below -100%:
it is not a physically constrained stock-price distribution.
"""
import time
import numpy as np
from scipy.optimize import minimize,linprog,nnls
from scipy.sparse import csr_matrix,hstack,eye,vstack

def _validate(R,p,a,cap,alpha):
    R=np.asarray(R,float);p=np.asarray(p,float)
    if R.ndim!=2 or R.shape[1]<2 or p.shape!=(len(R),) or len(R)<2:
        raise ValueError("Joint scenarios with final SGOV column required")
    if not np.isfinite(R).all() or np.any(R<=-1) or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1.,atol=1e-8,rtol=0):
        raise ValueError("Invalid total-return scenario distribution")
    n=R.shape[1]-1
    if not 0<=a<=1 or not 0<cap<=1 or a>n*cap+1e-12 or not 0<alpha<1:
        raise ValueError("Exposure/cap/confidence constraint infeasible")
    positive=p>0
    return R[positive],p[positive]/p[positive].sum()

def minvar_loss(wr,C,a,scale):
    w=np.r_[wr,1-a]
    return float(.5*w@C@w/scale),(C@w)[:-1]/scale

def log_variance_loss(x,C,b):
    return float(.5*x@C@x-b@np.log(x)),C@x-b/x

def cvar_epigraph_loss(z,b):
    return float(z[-1]-b@np.log(z[:-1])),np.r_[-b/z[:-1],1.]

def covariance(R,p):
    C=R-p@R
    return (C*p[:,None]).T@C

def cvar(loss,p,alpha=.95,return_tail=False):
    """Upper-tail expected loss, with EXACT fractional inclusion at the VaR atom."""
    loss=np.asarray(loss,float);p=np.asarray(p,float);tau=1-alpha
    order=np.argsort(loss)[::-1]
    ps=p[order]
    take=np.minimum(ps,np.maximum(tau-(np.cumsum(ps)-ps),0.))
    q=np.zeros(len(p));q[order]=take/tau
    # Normalize tiny cumulative rounding; valid tail distribution.
    q/=q.sum()
    value=float(q@loss)
    return (value,q) if return_tail else value

def _cap_residual(w,a,cap):
    return float(max(abs(w.sum()-1),abs(w[:-1].sum()-a),max(0,-w.min()),max(0,w[:-1].max()-cap)))

def _simplex_kkt(grad,w,cap):
    free=(w>1e-7)&(w<cap-1e-7)
    low=w<=1e-7;high=w>=cap-1e-7
    if free.any():lam=float(np.mean(grad[free]))
    else:
        lower=float(max(grad[high],default=-np.inf))
        upper=float(min(grad[low],default=np.inf))
        if np.isfinite(lower) and np.isfinite(upper):lam=(lower+upper)/2
        elif np.isfinite(lower):lam=lower
        elif np.isfinite(upper):lam=upper
        else:lam=0.
    return float(max(np.max(abs(grad[free]-lam),initial=0.),np.max(np.maximum(lam-grad[low],0.),initial=0.),
                     np.max(np.maximum(grad[high]-lam,0.),initial=0.)))

def _ineq_kkt(g,mat,slacks,tol=2e-6):
    """Stationarity grad f - A^T lambda=0 for A x>=b, lambda>=0."""
    active=slacks<=tol
    lam=np.zeros(len(slacks))
    if active.any():lam[active]=nnls(mat[active].T,g,maxiter=max(100,len(slacks)*20))[0]
    stat=np.max(np.abs(g-mat.T@lam),initial=0.)
    comp=np.max(np.abs(lam*slacks),initial=0.)
    primal=max(0.,-np.min(slacks,initial=0.))
    return float(max(stat,comp,primal)),lam

def _lp_kkt(res,c,A,b,E,d):
    x=res.x
    stat=c-A.T@res.ineqlin.marginals-E.T@res.eqlin.marginals-res.lower.marginals-res.upper.marginals
    terms=[np.max(np.abs(stat),initial=0.),np.max(np.maximum(A@x-b,0),initial=0.),
           np.max(np.abs(E@x-d),initial=0.),np.max(np.abs(res.ineqlin.marginals*res.ineqlin.residual),initial=0.)]
    for v in (res.lower,res.upper):
        mask=np.isfinite(v.residual)
        terms.append(np.max(np.abs(v.marginals[mask]*v.residual[mask]),initial=0.))
    return float(max(terms))

def _cvar_lp(R,p,a,cap,alpha,radius=0.):
    """Exact empirical CVaR epigraph and optional robust W1 L-infinity term."""
    n=R.shape[1]-1;m=len(R);tail=1-alpha;cash=1-a
    # Scale the losses, not weights or radius definition.
    scale=max(float(np.sqrt(np.mean(R[:,:n]**2))),1e-4)
    extra=bool(radius>0)
    blocks=[csr_matrix(-R[:,:n]/scale),csr_matrix(-np.ones((m,1))),-eye(m,format="csr")]
    if extra:blocks.append(csr_matrix((m,1)))
    A=hstack(blocks,format="csr")
    b=cash*R[:,-1]/scale
    c=np.r_[np.zeros(n),1.,p/tail]
    bounds=[(0,cap)]*n+[(None,None)]+[(0,None)]*m
    if extra:
        # final w_i <= t_norm ; L1 ground metric dual = L-infinity.
        A=vstack((A,hstack((eye(n,format="csr"),csr_matrix((n,1+m)),csr_matrix(-np.ones((n,1))),),format="csr")),format="csr")
        b=np.r_[b,np.zeros(n)]
        c=np.r_[c,radius/(scale*tail)]
        bounds.append((0,cap))
    E=csr_matrix(np.r_[np.ones(n),np.zeros(len(c)-n)][None,:]);d=np.array([a])
    res=linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=d,bounds=bounds,method="highs")
    if not res.success:raise RuntimeError("CVaR LP: "+res.message)
    w=np.r_[res.x[:n],cash]
    nominal=cvar(-R@w,p,alpha)
    robust=nominal+radius*np.max(w[:-1])/tail
    return w,dict(success=True,solver="HiGHS LP",iterations=int(res.nit),
             objective=float(robust),nominal_cvar=float(nominal),robust_cvar=float(robust),
             wasserstein_radius=float(radius),scale=scale,kkt_residual=_lp_kkt(res,c,A,b,E,d),
             lp_objective_gap=float(abs(scale*res.fun-robust)))

def _risk_budget(n,budget):
    if budget is None:return np.full(n,1/n)
    b=np.asarray(budget,float)
    if b.shape!=(n,) or not np.isfinite(b).all() or np.any(b<=0):
        raise ValueError("Positive risky sleeve budget required")
    return b/b.sum()

def _riskparity(C,a,cap,b):
    n=len(b);cv=cap/a
    scale=max(float(np.mean(np.diag(C))),1e-12)
    Cn=C/scale+1e-10*np.eye(n)
    # homogeneous direction x, with constraints on final normalized weights
    mat=cv*np.ones((n,n))-np.eye(n)
    def fun(x):
        return log_variance_loss(x,Cn,b)
    init=np.full(n,1/np.sqrt(n))
    res=minimize(fun,init,jac=True,method="SLSQP",bounds=[(1e-10,None)]*n,
                 constraints=[{"type":"ineq","fun":lambda x:mat@x,"jac":lambda x:mat}],
                 options={"ftol":1e-12,"maxiter":400})
    if not res.success or np.min(mat@res.x)<-1e-7:raise RuntimeError("Risk parity: "+res.message)
    x=res.x;v=x/x.sum();risk=float(v@C@v)
    rc=v*(C@v)/risk if risk>1e-20 else np.zeros(n)
    kkt,_=_ineq_kkt(fun(x)[1],mat,mat@x)
    return np.r_[a*v,1-a],dict(success=True,solver="Convex log-barrier risk parity",
             iterations=int(res.nit),objective=float(res.fun),kkt_residual=kkt,
             covariance_scale=scale,covariance_ridge_scaled=1e-10,
             sleeve_variance=risk,sleeve_risk_contributions=rc.tolist(),
             risk_budget=b.tolist(),risk_budget_max_abs_error=float(np.max(abs(rc-b))))

def _cvar_budget(R,p,a,cap,b,alpha):
    """Convex positive-homogeneous centered CVaR risk budgeting.

    Minimum centered CVaR over admissible simplex first verifies coercivity.
    Separation oracle produces exact empirical CVaR supporting hyperplanes.
    Restricted epigraph cuts solved by small-dimensional smooth convex objective
    t - sum_i b_i log(x_i), cap_i a*x_i <= cap*sum_j x_j.
    """
    n=R.shape[1]-1;cv=cap/a
    centered=R[:,:n]-(p@R[:,:n])
    scale=max(float(np.sqrt(np.mean(centered**2))),1e-5)
    L=-centered/scale
    # Min centered CVaR on unit risky sleeve; use 0-risk cash and unit exposure.
    # _cvar_lp doesn't validate returns (centered normalized losses can exceed 1).
    minw,mind=_cvar_lp(np.column_stack((-L,np.zeros(len(p)))),p,1.,cv,alpha)
    minimum=mind["nominal_cvar"]
    if minimum<=1e-8:
        raise RuntimeError("Centered CVaR risk budgeting non-coercive (minimum zero)")
    def oracle(x):
        value,q=cvar(L@x,p,alpha,True)
        return value,q@L
    # Initial cuts cover directions at or near individual risky assets.
    cuts=[oracle(np.ones(n)/n)[1]]
    cuts.extend(oracle(np.eye(n)[j])[1] for j in range(n))
    capmat=np.column_stack((cv*np.ones((n,n))-np.eye(n),np.zeros(n)))
    init_x=np.ones(n)/(n*max(minimum,.1))
    init=np.r_[init_x,oracle(init_x)[0]]
    x_upper=max(10.,10./minimum)
    def fun(z):
        return cvar_epigraph_loss(z,b)
    total=0;gap=np.inf
    for it in range(80):
        cutmat=np.column_stack((-np.asarray(cuts),np.ones(len(cuts))))
        mat=np.vstack((capmat,cutmat))
        res=minimize(fun,init,jac=True,method="SLSQP",bounds=[(1e-10,x_upper)]*n+[(0.,None)],
                     constraints=[{"type":"ineq","fun":lambda z:mat@z,"jac":lambda z:mat}],
                     options={"ftol":1e-12,"maxiter":300})
        total+=res.nit
        z=res.x
        if not res.success or min(mat@z)<-1e-7:raise RuntimeError("CVaR budget epigraph: "+res.message)
        real,g=oracle(z[:-1]);gap=real-z[-1]
        if gap<=2e-8:
            break
        cuts.append(g)
        init=np.r_[z[:-1],max(real,z[-1])]
    else:raise RuntimeError(f"CVaR budget separation failed, gap={gap}")
    x=z[:-1];v=x/x.sum()
    kkt,lam=_ineq_kkt(fun(z)[1],mat,mat@z,tol=5e-6)
    # Aggregate binding cut normals to recover a KKT-compatible CVaR subgradient.
    c_lam=lam[n:]
    if c_lam.sum()>1e-10:
        sg=c_lam@np.asarray(cuts)/c_lam.sum()
        source="active_epigraph_dual_combination"
    else:
        sg=g;source="tail_oracle"
    risk,rgrad=oracle(v)
    rc=v*sg/risk
    return np.r_[a*v,1-a],dict(success=True,solver="Convex CVaR cutting-plane risk budgeting",
             iterations=int(total),cuts=len(cuts),objective=float(res.fun+max(0.,gap)),
             kkt_residual=float(max(kkt,max(0.,gap))),separation_gap=float(max(0.,gap)),
             centered_cvar_scale=scale,minimum_centered_cvar=minimum*scale,sleeve_cvar=risk*scale,
             sleeve_risk_contributions=rc.tolist(),risk_contribution_source=source,
             risk_budget=b.tolist(),risk_budget_max_abs_error=float(np.max(abs(rc-b))),
             subgradient_homogeneity_error=float(abs(sg@v-risk)))

def allocate(R,p,kind,exposure=6/7,cap=.30,alpha=.95,radius=.001,budget=None):
    """Return (w,diagnostics), or raise explicit error on failure (no fallback).

    kind=minvar,riskparity,mincvar,cvarbudget,wasserstein. alpha=loss CVaR
    confidence level, radius=W1 L1 transport budget in decimal risky returns.
    The external exposure is never optimized by this function.
    """
    start=time.perf_counter()
    a=float(exposure);R,p=_validate(R,p,a,cap,alpha)
    n=R.shape[1]-1
    if kind not in ("minvar","riskparity","mincvar","cvarbudget","wasserstein"):raise ValueError(kind)
    if not np.isfinite(radius) or radius<0:raise ValueError("Nonnegative finite radius required")
    C=covariance(R,p);Cr=C[:-1,:-1]
    if a<=1e-12:
        w=np.r_[np.zeros(n),1.];dx=dict(success=True,solver="Zero risky exposure",iterations=0,kkt_residual=0.,objective=0.)
    elif kind=="minvar":
        scale=max(float(np.mean(np.diag(Cr))),1e-12)
        def fun(wr):
            w=np.r_[wr,1-a]
            return minvar_loss(wr,C,a,scale)
        res=minimize(fun,np.full(n,a/n),jac=True,method="SLSQP",bounds=[(0.,cap)]*n,
                     constraints=[{"type":"eq","fun":lambda w:w.sum()-a,"jac":lambda w:np.ones(n)}],
                     options={"ftol":1e-12,"maxiter":300})
        if not res.success:raise RuntimeError("Minimum variance: "+res.message)
        w=np.r_[res.x,1-a]
        dx=dict(success=True,solver="Convex minimum variance",iterations=int(res.nit),
                objective=float(w@C@w),covariance_scale=scale,kkt_residual=_simplex_kkt(fun(res.x)[1],res.x,cap))
    elif kind=="riskparity":
        w,dx=_riskparity(Cr,a,cap,_risk_budget(n,budget))
    elif kind=="cvarbudget":
        w,dx=_cvar_budget(R,p,a,cap,_risk_budget(n,budget),alpha)
    else:
        # radius=0 useful as exact ablation of nominal CVaR LP
        w,dx=_cvar_lp(R,p,a,cap,alpha,radius if kind=="wasserstein" else 0.)
    residual=_cap_residual(w,a,cap)
    if residual>1e-7 or not np.isfinite(w).all():raise RuntimeError(f"{kind} feasibility residual {residual}")
    if not np.isfinite(dx["kkt_residual"]) or dx["kkt_residual"]>2e-3:
        raise RuntimeError(f"{kind} KKT residual {dx['kkt_residual']}")
    variance=float(w@C@w);port_cvar,q=cvar(-R@w,p,alpha,True)
    rc_variance=w*(C@w)/variance if variance>1e-20 else np.zeros(n+1)
    rc_cvar=w*(q@(-R));risky_variance=float(w[:-1]@Cr@w[:-1])
    sleeve_rc=w[:-1]*(Cr@w[:-1])/risky_variance if risky_variance>1e-20 else np.zeros(n)
    dx.update(kind=kind,exposure=a,cap=float(cap),alpha=float(alpha),simplex_residual=residual,
              risky_exposure=float(w[:-1].sum()),cash_weight=float(w[-1]),active_caps=int(np.sum(w[:-1]>=cap-1e-6)),
              expected_return=float(p@(R@w)),variance=variance,volatility=np.sqrt(max(variance,0.)),
              cvar=float(port_cvar),total_variance_contributions=rc_variance.tolist(),
              total_cvar_contributions=rc_cvar.tolist(),sleeve_variance_contributions=sleeve_rc.tolist(),
              concentration=float(w@w),shannon_entropy=float(-w[w>0]@np.log(w[w>0])),
              elapsed_seconds=time.perf_counter()-start)
    if kind=="wasserstein":
        dx.update(wasserstein_metric="L1 on risky decimal returns, SGOV coordinate preserved",
                  wasserstein_support="unrestricted risky R^n, may include returns below -100%",
                  wasserstein_radius=float(radius),robust_cvar=float(port_cvar+radius*max(w[:-1])/(1-alpha)))
    return w,dx




def run_cached_diagnostics(output="research_results_stage5/Exp43_44_51"):
    """Read-only Stage4 scenario replay for operator diagnostics (not a backtest)."""
    from pathlib import Path
    import pandas as pd
    from .stage4_historical import load_prices,SYMS,OUT as OLD,scheduled_prices
    from .stage3_physical import joint_marginal_scenarios
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    prices=load_prices()
    close=pd.concat({t:prices[t].adj_close for t in SYMS+["SGOV"]},axis=1).dropna()
    calibration=pd.read_csv(OLD/"calibration.csv")
    rows=[];rc=[];tickers=SYMS+["SGOV"]
    for date in scheduled_prices(prices):
        dt=str(date.date());folder=OLD/"distributions"/dt
        obs=calibration[calibration.date==dt].set_index("ticker")
        if not set(SYMS)<=set(obs.index):continue
        D=int(obs.D.iloc[0])
        hist=np.log(close.loc[:date,SYMS]).diff().dropna().tail(756).to_numpy()
        cash=float(np.expm1(np.log(close.loc[:date,"SGOV"]).diff().dropna().tail(63).mean()*D))
        marg=[pd.read_csv(folder/f"{t}.csv") for t in SYMS]
        factors=[np.exp(float(obs.loc[t,"dividend_yield_proxy"])*float(obs.loc[t,"T"])) for t in SYMS]
        for dist in ("P","Geometric20"):
            m=[(f.state.to_numpy()*factor,f[dist if dist in f else "P"].to_numpy()) for f,factor in zip(marg,factors)]
            R,p,_=joint_marginal_scenarios(m,hist,horizon=D,paths=4096,seed=702,cash_return=cash)
            for kind in ("minvar","riskparity","mincvar","cvarbudget","wasserstein"):
                row=dict(date=dt,dist=dist,operator=kind,horizon=D,Q_coverage=sum("Q" in f for f in marg))
                try:
                    w,d=allocate(R,p,kind)
                    row.update({k:v for k,v in d.items() if not isinstance(v,list)})
                    row.update(dict(zip(tickers,w)))
                    for j,t in enumerate(tickers):
                        rc.append(dict(date=dt,dist=dist,operator=kind,ticker=t,weight=w[j],
                                  variance_contribution=d["total_variance_contributions"][j],
                                  cvar_contribution=d["total_cvar_contributions"][j],
                                  sleeve_variance_contribution=d["sleeve_variance_contributions"][j] if j<len(SYMS) else np.nan,
                                  target_risk_contribution=d["sleeve_risk_contributions"][j] if "sleeve_risk_contributions" in d and j<len(SYMS) else np.nan,
                                  risk_budget=d["risk_budget"][j] if "risk_budget" in d and j<len(SYMS) else np.nan))
                except Exception as e:row.update(success=False,error=str(e))
                rows.append(row)
        print("Risk kernel cached diagnostics",dt,flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/"optimization_diagnostics.csv",index=False)
    pd.DataFrame(rc).to_csv(out/"risk_contributions.csv",index=False)
    ok=df[df.success]
    summary=ok.groupby(["dist","operator"])[["expected_return","volatility","cvar","concentration","kkt_residual","elapsed_seconds"]].agg(["mean","max"])
    summary.to_csv(out/"operator_diagnostics_summary.csv")
    (out/"report.md").write_text(f"""# Exp43–44, Exp51 allocation kernel diagnostics
Read-only Stage4 prior and Geometric20 (P fallback) scenario replay, seed 702,
4096 stratified Gaussian rank-copula scenarios, same carry approximation,
fixed exposure 6/7, cap .30 and confidence .95. {len(ok)}/{len(df)} solver calls
passed numerical checks; failures retained with error. No new API access.
A07 min variance minimizes total covariance with fixed cash. A08 minimizes
convex variance log-barrier risk-budget problem in the risky sleeve; normalized
weights satisfy final cap (binding caps can prevent exact budget equality).
A09 is full portfolio empirical CVaR minimum via LP; because raw loss CVaR
reflects means, it is not a purely covariance-only policy.
A10 centered risky-return CVaR risk budgeting is the exact positive-homogeneous
risk objective, solved by finite-distribution cutting-plane epigraph; caps and
binding tail cuts determine a KKT-compatible subgradient. Centering removes
the raw expected-return component for internal risk budgeting.
A19 W1 ball with ground L1 distance of risky decimal returns and SGOV coordinate
preserved by transport. On unrestricted risky support, worst-case CVaR exactly
nominal CVaR + radius * maximum risky weight / (1-confidence). Upper bound
follows CVaR Lipschitz constant; equality attained by spending transport budget
shifting worst-tail mass in max-weight coordinate. Default radius=.001 in
21-ish-day simple return units; support stress model can admit below -100%
returns, not a physically bounded price model. Unit test constructs attaining
adversarial distribution. Radius 0 exactly reduces to A09.
All comparisons here are expected scenario risk diagnostics, not historical
investment performance; backtest integration is separate. No winner inferred.
```
{summary.to_string()}
```
""",encoding="utf8")
    print("Kernel diagnostics",len(ok),"of",len(df),"success",flush=True)

if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser();a.add_argument("--output",default="research_results_stage5/Exp43_44_51")
    run_cached_diagnostics(a.parse_args().output)

