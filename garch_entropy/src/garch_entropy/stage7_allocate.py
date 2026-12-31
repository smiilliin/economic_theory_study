"""Stage7 A0–A8 risk-only allocation, conditional variance calibration.
No API, broker, or realized-return evaluation. Multipliers are VARIANCE
ratios (not standard deviations): D=diag(sqrt(m)). SGOV last unchanged.
Covariance validity and scenario economic-support validity are separate.
"""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize,brentq
from .stage3_portfolio import validate
from .stage5_risk import covariance,cvar,_simplex_kkt,_riskparity
from .stage6_cvar import allocate as cvar_budget
from .stage6_rp_retry import solve as retry_rp

KINDS={"A0":"EqualWeight","A1":"Original_MinVar","A2":"Calibrated_MinVar",
       "A3":"Original_RP","A4":"Calibrated_RP","A5":"Original_CVaRBudget",
       "A6":"Calibrated_CVaRBudget","A7":"Information_RP","A8":"Combined_Calibration_RP"}

def _multipliers(m,n):
    x=np.asarray(m,float)
    if x.shape!=(n,) or not np.isfinite(x).all() or np.any(x<=0):
        raise ValueError("positive variance multiplier per risky asset required")
    return x

def covariance_calibrate(Sigma,multipliers):
    S=np.asarray(Sigma,float)
    if S.ndim!=2 or S.shape[0]!=S.shape[1] or not np.isfinite(S).all():raise ValueError("finite square covariance required")
    m=_multipliers(multipliers,len(S));d=np.sqrt(m)
    if not np.allclose(S,S.T,atol=1e-12,rtol=1e-9):raise ValueError("asymmetric covariance")
    out=d[:,None]*S*d[None,:]
    eig=np.linalg.eigvalsh(out)
    if eig.min()<-1e-10*max(float(np.max(np.diag(out))),1e-12):
        raise ValueError("indefinite calibrated covariance")
    return out

def _corr(C):
    sd=np.sqrt(np.maximum(np.diag(C),0))
    denom=sd[:,None]*sd[None,:]
    return np.divide(C,denom,out=np.full_like(C,np.nan),where=denom>0)

def covariance_diagnostics(Sigma,multipliers):
    S=np.asarray(Sigma,float);m=_multipliers(multipliers,len(S));C=covariance_calibrate(S,m)
    corr_error=abs(_corr(C)-_corr(S));finite=np.isfinite(corr_error)
    return dict(covariance_symmetry_error=float(np.max(abs(C-C.T))),
                covariance_min_eigenvalue=float(np.linalg.eigvalsh(C).min()),
                covariance_condition_number=float(np.linalg.cond(C)),
                covariance_diag_error=float(np.max(abs(np.diag(C)-m*np.diag(S)))),
                covariance_correlation_error=float(np.max(corr_error[finite])) if finite.any() else np.nan)

def linear_scenarios(R,p,multipliers):
    """Mean-preserving scaling (same paths/weights); report support failure.
    Invalid transformed returns are retained verbatim, never clipped.
    """
    R,p=np.asarray(R,float),np.asarray(p,float)
    if R.ndim!=2 or p.shape!=(len(R),) or not np.isfinite(R).all() or not np.isfinite(p).all() or not np.isclose(p.sum(),1.,atol=1e-8) or np.any(p<0) or np.any(R<=-1):
        raise ValueError("valid original joint total-return scenarios required")
    m=_multipliers(multipliers,R.shape[1]-1)
    mu=p@R;d=np.sqrt(m);out=R.copy()
    out[:,:-1]=mu[:-1]+d*(R[:,:-1]-mu[:-1])
    # Explicit economic support boundary. -100% itself is excluded from
    # downstream log/wealth methods; record both < and <= threshold.
    invalid=out[:,:-1]<=-1.;rows=invalid.any(axis=1)
    expected=covariance_calibrate(covariance(R,p),np.r_[m,1.])
    return out,dict(scenario_transform="linear",support_valid=not bool(rows.any()),
                    scenario_invalid_count=int(invalid.sum()),scenario_invalid_rows=int(rows.sum()),
                    scenario_below_minus_one=int((out[:,:-1]<-1).sum()),
                    scenario_invalid_probability=float(p[rows].sum()),
                    scenario_min_return=float(out[:,:-1].min()),
                    scenario_mean_error=float(np.max(abs(p@out-mu))),
                    scenario_covariance_error=float(np.max(abs(covariance(out,p)-expected))))

def _scenario_transform(R,p,m,method,supplied,corr_shrink=0.):
    if supplied is not None:
        out,pr=supplied
        out,pr=np.asarray(out,float),np.asarray(pr,float)
        if out.ndim==0 and not np.isfinite(out):return None,dict(scenario_transform="supplied_"+str(method),support_valid=False,scenario_invalid_count=np.nan,scenario_transform_error="supplied_transform_unavailable",scenario_covariance_error=np.nan)
        if out.shape!=R.shape or pr.shape!=p.shape or not np.allclose(pr,p,atol=1e-12,rtol=0) or not np.isfinite(out).all():
            raise ValueError("supplied scenarios must retain same paths/weights")
        if not np.allclose(out[:,-1],R[:,-1],atol=1e-12,rtol=0):raise ValueError("SGOV altered in supplied scenarios")
        expected=covariance_calibrate(covariance(R,p),np.r_[m,1.])
        if corr_shrink:expected=(1-corr_shrink)*expected+corr_shrink*np.diag(np.diag(expected))
        invalid=out[:,:-1]<=-1;rows=invalid.any(axis=1)
        return out,dict(scenario_transform="supplied_"+str(method),support_valid=not bool(rows.any()),
            scenario_invalid_count=int(invalid.sum()),scenario_invalid_rows=int(rows.sum()),
            scenario_invalid_probability=float(p[rows].sum()),scenario_min_return=float(out[:,:-1].min()),
            scenario_mean_error=float(np.max(abs(p@out-p@R))),
            scenario_covariance_error=float(np.max(abs(covariance(out,p)-expected))))
    if method=="linear" and not corr_shrink:return linear_scenarios(R,p,m)
    if method not in ("linear","log"):raise ValueError("unknown scenario transform")
    from .stage7_transform import calibrate
    out,raw=calibrate(R,p,m,mode=method,corr_shrink=corr_shrink)
    if out is None:return None,dict(scenario_transform=method,support_valid=False,scenario_invalid_count=raw.get("support_violation_count",np.nan),scenario_transform_error=str(raw),scenario_covariance_error=np.nan)
    result,dx=_scenario_transform(R,p,m,method,(out,p),corr_shrink)
    dx["scenario_covariance_error"]=float(raw.get("covariance_error",dx["scenario_covariance_error"]))
    return result,dx
    
def _budget(b,n):
    if b is None:return np.full(n,1/n)
    a=np.asarray(b,float)
    if a.shape!=(n,) or np.any(a<=0) or not np.isfinite(a).all():raise ValueError("strictly positive risk budget required")
    return a/a.sum()

def _minvar(S,a,cap):
    """Risky-sleeve variance, scale normalization exactly as Stage5."""
    n=len(S);scale=max(float(np.mean(np.diag(S))),1e-12)
    def fun(x):return float(.5*x@S@x/scale),S@x/scale
    res=minimize(fun,np.full(n,a/n),jac=True,method="SLSQP",bounds=[(0.,cap)]*n,
                 constraints=[dict(type="eq",fun=lambda x:x.sum()-a,jac=lambda x:np.ones(n))],
                 options=dict(ftol=1e-12,maxiter=300))
    x=res.x;err=max(abs(x.sum()-a),float(np.max(x-cap)),float(np.max(-x)),0.)
    kkt=_simplex_kkt(fun(x)[1],x,cap)
    if not res.success or err>1e-7 or kkt>2e-3:raise RuntimeError(f"MinVar optimizer failed: {res.message}; KKT {kkt}")
    return np.r_[x,1-a],dict(success=True,solver="MinVar_SLSQP",iterations=int(res.nit),kkt_residual=kkt,
             covariance_scale=scale,objective=float(x@S@x))

def _rp(S,a,cap,b):
    try:
        w,d=_riskparity(S,a,cap,b)
        if d["kkt_residual"]>2e-3:raise RuntimeError("Stage5 RP KKT residual "+str(d["kkt_residual"]))
        return w,dict(d,rp_retry=False)
    except (RuntimeError,ValueError) as exc:
        w,d=retry_rp(S,b,exposure=a,cap=cap)
        return w,dict(d,rp_retry=True,rp_prior_failure=str(exc))

def _rc(S,w):
    a=float(w[:-1].sum())
    if a<=1e-12:return np.full(len(w)-1,np.nan)
    v=w[:-1]/a;den=float(v@S@v)
    return v*(S@v)/den if den>0 else np.full(len(v),np.nan)

def _variance_vol(C,w):
    v=float(w@C@w)
    if v<-1e-12:raise ValueError("negative portfolio variance")
    return float(np.sqrt(max(v,0)))

def allocate(R,p,multipliers,kind,exposure=6/7,outer="fixed",outer_risk="original",horizon=21,budget=None,
             cap=.30,scenario_transform="linear",calibrated_scenarios=None,confidence=.95,corr_shrink=0.):
    """Return full weights and original/calibrated diagnostics.
    A0 EW; A1/A2 original/calibrated MinVar; A3/A4 original/calibrated uniform RP;
    A5/A6 original/calibrated centered CVaR risk budget; A7/A8 information budgets
    with original/calibrated covariance. No mean estimates enter inner allocation.
    DΣD covariance-based policies remain valid independently of support violations
    in linearly transformed return scenarios. A6 or calibrated CVaR outer policy
    requires valid calibrated return scenarios.
    """
    tic=perf_counter()
    if kind not in KINDS or outer not in ("fixed","fixed67","fixed100","vol8","vol12","vol16","cvar5") or outer_risk not in ("original","calibrated"):
        raise ValueError("unknown allocation/exposure policy")
    if not 0<cap<=1 or not 0<confidence<1 or int(horizon)<1 or not 0<=corr_shrink<=1:raise ValueError("invalid cap/confidence/horizon")
    R,p=validate(R,p);n=R.shape[1]-1;m=_multipliers(multipliers,n)
    b=_budget(budget if kind in ("A7","A8") else None,n)
    if kind in ("A7","A8") and budget is None:raise ValueError("information budget missing")
    C=covariance(R,p);S=C[:-1,:-1]
    if corr_shrink:
        from .stage7_transform import covariance_calibration
        Ct,cdiag=covariance_calibration(C,np.r_[m,1.],corr_shrink=corr_shrink)
    else:Ct=covariance_calibrate(C,np.r_[m,1.])
    St=Ct[:-1,:-1]
    Rt,sd=_scenario_transform(R,p,m,scenario_transform,calibrated_scenarios,corr_shrink)
    valid=sd["support_valid"]
    if (kind=="A6" or (outer=="cvar5" and outer_risk=="calibrated")) and not valid:
        raise ValueError(f"calibrated scenario support invalid: {sd['scenario_invalid_count']} cells; no clipping performed")
    Couter=Ct if outer_risk=="calibrated" else C
    Router=Rt if outer_risk=="calibrated" else R
    max_a=min(1.,n*cap)
    def inner(a):
        if a<=1e-12:return np.r_[np.zeros(n),1.],dict(success=True,solver="zero_exposure",iterations=0,kkt_residual=0.)
        if abs(a-n*cap)<=1e-10:
            return np.r_[np.full(n,a/n),1-a],dict(success=True,solver="unique_cap_feasible",iterations=0,kkt_residual=0.)
        if kind=="A0":return np.r_[np.full(n,a/n),1-a],dict(success=True,solver="equal_weight",iterations=0,kkt_residual=0.)
        if kind in ("A1","A2"):return _minvar(St if kind=="A2" else S,a,cap)
        if kind in ("A3","A4","A7","A8"):return _rp(St if kind in ("A4","A8") else S,a,cap,b)
        return cvar_budget(Rt if kind=="A6" else R,p,b,exposure=a,kind="convex",cap=cap,alpha=confidence,centered=True)
    local={}
    def get(a):
        a=float(a)
        if a not in local:
            # Homogeneous sleeve optimum with slack cap at full exposure is
            # also optimal for each smaller exposure. Avoid redundant solves.
            full=local.get(float(max_a))
            if full is not None and 0<a<max_a and float(full[0][:-1].max())<cap-1e-7:
                w=np.r_[full[0][:-1]*a/max_a,1-a];d=dict(full[1],scaled_from_cap_inactive=True)
                if kind in ("A1","A2"):d["objective"]=float(w[:-1]@(St if kind=="A2" else S)@w[:-1])
            else:w,d=inner(a)
            risk=cvar(-Router@w,p,confidence) if outer=="cvar5" else _variance_vol(Couter,w)
            local[a]=(w,d,float(risk))
        return local[a]
    if outer in ("fixed","fixed67","fixed100"):
        a=float(exposure if outer=="fixed" else 6/7 if outer=="fixed67" else 1.)
        if not 0<=a<=max_a+1e-10:raise ValueError("fixed exposure/cap infeasible")
        w,z,_=get(a);target=None;err=0.;matched=True;status="fixed"
    else:
        target=(.05*np.sqrt(horizon/21)) if outer=="cvar5" else float(outer[3:])/100*np.sqrt(horizon/252.)
        lo=get(0.);hi=get(max_a);tol=1e-7
        if hi[2]<=target+tol:
            a=max_a;w,z,r=hi;err=r-target;matched=abs(err)<=tol
            status="matched" if matched else "below_target_full_exposure"
        elif lo[2]<=target:
            a=brentq(lambda x:get(x)[2]-target,0.,max_a,xtol=1e-8,maxiter=40)
            w,z,r=get(a);err=r-target;matched=abs(err)<=1e-6
            status="matched" if matched else "approximate_root"
        else:
            # Cash risk may exceed target (SGOV is not assumed riskless).
            # Search cap-feasible exposure path for crossing instead of declaring
            # all infeasible solely from cash endpoint.
            grid=np.linspace(0,max_a,17)
            values=[get(q)[2] for q in grid]
            feasible=[i for i,r in enumerate(values) if r<=target]
            if feasible:
                j=max(feasible)
                a=brentq(lambda x:get(x)[2]-target,grid[j],grid[j+1],xtol=1e-8,maxiter=40)
                w,z,r=get(a);err=r-target;matched=abs(err)<=1e-6
                status="matched_nonmonotonic_grid" if matched else "approximate_grid_root"
            else:
                j=int(np.argmin(np.abs(np.asarray(values)-target)));a=float(grid[j]);w,z,r=get(a)
                err=r-target;matched=False;status="target_unattained_grid"
        if not matched and err>1e-6 and status not in ("target_unattained_grid",):
            feasible=[(q,val) for q,val in local.items() if val[2]<=target+1e-8]
            if feasible:
                a,(w,z,r)=max(feasible,key=lambda row:row[0]);err=r-target;status="under_target_feasible"
    w=np.asarray(w,float)
    capres=max(0.,float(w[:-1].max()-cap));simp=float(abs(w.sum()-1))
    if not np.isfinite(w).all() or w.min()<-1e-8 or capres>1e-7 or simp>1e-7:
        raise RuntimeError("target cap/simplex failure")
    rc0=_rc(S,w);rc1=_rc(St,w)
    vo=_variance_vol(C,w);vc=_variance_vol(Ct,w)
    cvo=cvar(-R@w,p,confidence);cvc=cvar(-Rt@w,p,confidence) if valid else np.nan
    d=dict(z,success=True,kind=kind,description=KINDS[kind],exposure=float(a),risky_exposure=float(w[:-1].sum()),
           cash_weight=float(w[-1]),outer=outer,outer_risk=outer_risk,outer_target=target,outer_error=float(err),
           outer_matched=bool(matched),outer_status=status,outer_evaluations=len(local),horizon=int(horizon),
           variance_multipliers=m.tolist(),vol_original=vo,vol_calibrated=vc,predicted_vol_original=vo,
           predicted_vol_calibrated=vc,annual_vol_original=vo*np.sqrt(252/horizon),
           annual_vol_calibrated=vc*np.sqrt(252/horizon),cvar_original=float(cvo),cvar_calibrated=float(cvc),
           risk_contributions_original=rc0.tolist(),risk_contributions_calibrated=rc1.tolist(),
           risk_budget=b.tolist(),risk_budget_l1_original=float(np.abs(rc0-b).sum()),
           risk_budget_l1_calibrated=float(np.abs(rc1-b).sum()),variance_contribution_negative_original=int((rc0<0).sum()),
           variance_contribution_negative_calibrated=int((rc1<0).sum()),active_caps=int((abs(w[:-1]-cap)<1e-7).sum()),
           cap_residual=capres,simplex_residual=simp,weight_concentration=float(w@w),
           elapsed_seconds=float(perf_counter()-tic),corr_shrink=float(corr_shrink),**covariance_diagnostics(S,m),**sd)
    if corr_shrink:
        d.update(covariance_min_eigenvalue=float(np.linalg.eigvalsh(St).min()),covariance_condition_number=float(np.linalg.cond(St)),covariance_diag_error=float(np.max(abs(np.diag(St)-m*np.diag(S)))),covariance_correlation_error=float(cdiag["corr_target_error"]))
    # Root Stage6-style compatibility: expose actual outer risk metric values and
    # inner variance contribution only as diagnostics, never realized performance.
    d["vol"]=vo;d["cvar"]=float(cvo)
    return w,d





def equivalence_report(out):
    """Exp91/92 numerical identities on immutable Stage6 P cohort.
    Multipliers prespecified, no realized P&L used. Cap-bound case separate.
    """
    from pathlib import Path
    import pandas as pd
    import json
    from .stage6_common import load_contexts,ASSETS
    _,ctx=load_contexts()
    prior=pd.read_csv("research_results_stage6/target_weights.csv",low_memory=False)
    rows=[]
    uniform=np.ones(len(ASSETS)-1)
    patterns={"heterogeneous":np.array([.8,1.25,.9,1.1,.7,1.3]),
              "cap_stress":np.array([.25,4.,4.,4.,4.,4.])}
    for c in ctx:
        date=str(c["date"].date());R,p=c["R"],c["p"];S=c["Sigma"]
        for ex,a in (("fixed67",6/7),("fixed100",1.)):
            r1,_=allocate(R,p,uniform,"A1",exposure=a)
            r3,_=allocate(R,p,uniform,"A3",exposure=a)
            s1,_=allocate(R,p,np.full(6,1.5),"A2",exposure=a)
            s3,_=allocate(R,p,np.full(6,1.5),"A4",exposure=a)
            old1=prior[(prior.model=="M1_MinVar")&(prior.exposure_policy==ex)&(prior.date==date)&(prior.variant=="default")]
            old3=prior[(prior.model=="M2_RP")&(prior.exposure_policy==ex)&(prior.date==date)&(prior.variant=="default")]
            l1=float(np.abs(r1-old1.iloc[0][ASSETS].to_numpy(float)).sum()) if len(old1)==1 else np.nan
            l3=float(np.abs(r3-old3.iloc[0][ASSETS].to_numpy(float)).sum()) if len(old3)==1 else np.nan
            unc,_=allocate(R,p,uniform,"A3",exposure=a,cap=1.)
            for pattern,m in patterns.items():
                free,fg=allocate(R,p,m,"A4",exposure=a,cap=1.)
                v=unc[:-1]/np.sqrt(m);ideal=np.r_[a*v/v.sum(),1-a]
                capw,capd=allocate(R,p,m,"A4",exposure=a)
                mv,mvd=allocate(R,p,m,"A2",exposure=a)
                rows.append(dict(date=date,exposure_policy=ex,exposure=a,multiplier_pattern=pattern,
                    variance_multipliers=json.dumps(m.tolist()),uncapped_identity_l1=float(abs(free-ideal).sum()),
                    capped_identity_l1=float(abs(capw-ideal).sum()),unconstrained_target_cap_feasible=bool(ideal[:-1].max()<=.30+1e-10),
                    cap_active=capd["active_caps"],uncapped_bmax=float(ideal[:-1].max()),
                    common_minvar_l1=float(abs(r1-s1).sum()),common_rp_l1=float(abs(r3-s3).sum()),
                    stage6_minvar_reproduction_l1=l1,stage6_rp_reproduction_l1=l3,
                    calibrated_minvar_change_l1=float(abs(mv-r1).sum()),
                    calibrated_rp_change_l1=float(abs(capw-r3).sum()),
                    calibrated_rc_on_original=json.dumps(capd["risk_contributions_original"]),
                    calibrated_rc_on_calibrated=json.dumps(capd["risk_contributions_calibrated"]),
                    orig_budget_tracking_l1=capd["risk_budget_l1_original"],
                    calib_budget_tracking_l1=capd["risk_budget_l1_calibrated"],
                    minvar_cov_diag_error=mvd["covariance_diag_error"],max_kkt=max(fg["kkt_residual"],capd["kkt_residual"],mvd["kkt_residual"]),
                    source="historical_cached_covariance_predeclared_numerical_multipliers"))
    df=pd.DataFrame(rows);out=Path(out);out.parent.mkdir(exist_ok=True,parents=True);df.to_csv(out,index=False)
    print("identity rows",len(df),"uncapped max L1",df.uncapped_identity_l1.max(),
          "cap-feasible max L1",df[df.unconstrained_target_cap_feasible].capped_identity_l1.max(),
          "cap-infeasible count",int((~df.unconstrained_target_cap_feasible).sum()),
          "common MinVar/RP max",df.common_minvar_l1.max(),df.common_rp_l1.max(),
          "Stage6 baseline max",df.stage6_minvar_reproduction_l1.max(),df.stage6_rp_reproduction_l1.max(),flush=True)
    return df

if __name__=="__main__":
    import argparse
    from pathlib import Path
    ap=argparse.ArgumentParser();ap.add_argument("--equivalence",type=Path,default=Path("research_results_stage7/risk_budgeting_equivalence.csv"))
    equivalence_report(ap.parse_args().equivalence)

