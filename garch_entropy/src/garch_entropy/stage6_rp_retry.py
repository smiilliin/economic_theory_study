"""Independent Stage6 retry for prior convex Risk Budgeting KKT failures.
Same log-barrier objective and cap as Stage5; no historical data modification.
Exhaustive feasible active-cap enumeration + equality-reduced damped Newton,
exact Hessian, independent KKT certificate. Strict convexity of scaled ridge
objective makes feasible KKT sufficient for unique global optimizer.
"""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy.linalg import null_space
from .stage5_risk import _riskparity,covariance,_risk_budget

def _value(x,C,b):
    return float(.5*x@C@x-b@np.log(x))

def _grad(x,C,b):
    return C@x-b/x

def _hess(x,C,b):
    return C+np.diag(b/x**2)

def _reduced_newton(C,b,A,u,active,maxiter=200):
    n=len(b);active=np.asarray(active,int)
    v=np.zeros(n)
    free=np.setdiff1d(np.arange(n),active)
    v[active]=u
    if len(free)==0 or 1-len(active)*u<=1e-12:return None
    # Positive initial free weights, not required to satisfy inactive caps.
    v[free]=(1-len(active)*u)/len(free)
    x=v/np.sqrt(v@C@v)
    E=A[active]
    Z=null_space(E) if len(active) else np.eye(n)
    for k in range(maxiter):
        g=_grad(x,C,b);projected=Z.T@g
        if np.max(abs(projected),initial=0.)<1e-10:break
        H=_hess(x,C,b);step=-Z@np.linalg.solve(Z.T@H@Z,projected)
        directional=float(g@step)
        if directional>=0:break
        # Armijo and exact positive domain. The existing solver uses 1e-10 lower.
        neg=step<0
        a=min(1.,.995*np.min(-x[neg]/step[neg])) if neg.any() else 1.
        old=_value(x,C,b)
        while a>1e-15:
            y=x+a*step
            if y.min()>1e-10 and _value(y,C,b)<=old+1e-4*a*directional+1e-14:
                x=y;break
            a*=.5
        if a<=1e-15:break
    g=_grad(x,C,b)
    lam=np.linalg.lstsq(E.T,g,rcond=None)[0] if len(active) else np.zeros(0)
    stat=float(np.max(abs(g-(E.T@lam if len(active) else 0))))
    slacks=A@x
    primal=float(max(0.,-slacks.min(),1e-10-x.min()))
    dual=float(max(0.,-lam.min(initial=0.)))
    comp=float(np.max(abs(lam*slacks[active]),initial=0.))
    return x,dict(active_set=active.tolist(),iterations=k+1,objective=_value(x,C,b),
                  kkt_stationarity=stat,kkt_primal=primal,kkt_dual_feasibility=dual,kkt_complementarity=comp,
                  kkt_residual=max(stat,primal,dual,comp),multipliers=lam.tolist())

def solve(Sigma,b,exposure=6/7,cap=.3,tol=1e-6):
    Sigma=np.asarray(Sigma,float);b=np.asarray(b,float);b=b/b.sum();n=len(b)
    if np.any(b<=0) or not 0<exposure<=1 or not 0<cap<=1 or n*cap<=exposure:
        raise ValueError("strictly feasible positive capped simplex required")
    u=cap/exposure
    scale=max(float(np.mean(np.diag(Sigma))),1e-12)
    C=Sigma/scale+1e-10*np.eye(n)
    if np.linalg.eigvalsh(C).min()<=0:raise ValueError("strictly convex objective required")
    A=u*np.ones((n,n))-np.eye(n)
    best=None;attempt=0
    maxactive=min(n-1,int(np.ceil(1/u))-1)
    # Number of cap-active coordinates limited by strict positivity, since all b>0.
    for m in range(maxactive+1):
        for active in combinations(range(n),m):
            attempt+=1
            x,d=_reduced_newton(C,b,A,u,active)
            if best is None or d["kkt_residual"]<best[0]:best=(d["kkt_residual"],x,d)
            if d["kkt_residual"]<=tol:
                v=x/x.sum();w=np.r_[exposure*v,1-exposure]
                rc=v*(Sigma@v)/float(v@Sigma@v)
                d.update(success=True,solver="enumerated_active_set_exact_Hessian_Newton",attempts=attempt,
                         strict_feasibility_witness=True,min_eigen_scaled=float(np.linalg.eigvalsh(C).min()),
                         covariance_scale=scale,min_x=float(x.min()),cap_residual=float(max(0,w[:-1].max()-cap)),
                         rc=rc.tolist(),budget=b.tolist(),tracking_l1=float(np.abs(rc-b).sum()),
                         exact_budget=bool(np.max(abs(rc-b))<1e-6))
                return w,d
    raise RuntimeError(f"all active sets unresolved; best KKT {best[0] if best else None}")

def main(out=Path("research_results_stage6/stage6_rp_solver_retry.csv")):
    from .stage6_common import load_contexts
    raw=pd.read_csv("research_results_stage6/optimization_diagnostics.csv",low_memory=False)
    fails=raw[(~raw.success)&raw.policy.str.startswith("M4_RP|")]
    _,ctxs=load_contexts();ctx={str(x["date"].date()):x for x in ctxs}
    rows=[]
    for r in fails.itertuples():
        c=ctx[r.date];prob=c["p"];positive=prob>0
        S=covariance(c["R"][positive],prob[positive]/prob[positive].sum())[:-1,:-1]
        b=_risk_budget(len(S),np.array(json.loads(r.signal_risk_budget)))
        base=dict(policy=r.policy,date=r.date,prior_error=r.error,source="same cached as-of P covariance and exact original budget",
                  original_fallback_retained=True,covariance_diff_vs_direct_p=float(np.max(abs(S-c["Sigma"]))))
        prior,pd0=_riskparity(S,6/7,.3,b)
        try:
            w,d=solve(S,b)
            rows.append(dict(base,**{k:json.dumps(v) if isinstance(v,list) else v for k,v in d.items()},
                         prior_raw_objective=pd0["objective"],prior_raw_kkt=pd0["kkt_residual"],
                         weight_l1_vs_prior_raw=float(abs(w-prior).sum()),**{f"w_{t}":float(a) for t,a in zip(("MSFT","JPM","XOM","KO","JNJ","CAT","SGOV"),w)}))
        except Exception as e:rows.append(dict(base,success=False,retry_error=str(e)))
    df=pd.DataFrame(rows);df.to_csv(out,index=False)
    print("retry successes",df.success.sum(),"/",len(df),flush=True)
    print(df[["policy","date","success","prior_raw_kkt","kkt_residual","tracking_l1","weight_l1_vs_prior_raw","cap_residual"]].to_string(index=False),flush=True)
    return df

if __name__=="__main__":main()


