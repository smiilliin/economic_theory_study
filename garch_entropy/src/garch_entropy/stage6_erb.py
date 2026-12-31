"""Stage6 variance Entropy Risk Budgeting. Research only. No data download/I/O.
Risk contributions are signed raw Euler variance fractions. A negative
contribution is NEVER clipped/absolute-valued into a probability. KL/H are
only evaluated on the nonnegative domain; infeasible SLSQP trial steps use
an explicitly non-KL smooth extension to steer back to constraint feasibility,
and no infeasible final candidate is accepted.
"""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize,linprog,nnls,lsq_linear
from scipy.special import xlogy
from .stage5_risk import _riskparity
from .stage5_entropy import smooth_denominator

def validate_sigma(Sigma):
    S=np.asarray(Sigma,float)
    if S.ndim!=2 or S.shape[0]!=S.shape[1] or S.shape[0]<2 or not np.isfinite(S).all():
        raise ValueError("finite square covariance required")
    scale=max(float(np.mean(np.diag(S))),1e-15)
    if not np.allclose(S,S.T,atol=1e-10*scale,rtol=1e-9):raise ValueError("covariance must be symmetric")
    S=(S+S.T)/2
    if np.linalg.eigvalsh(S).min() < -1e-9*scale:raise ValueError("covariance not PSD")
    return S,scale

def risk_contributions(Sigma,v):
    """Raw signed variance Euler fractions; no modification of signs."""
    S=np.asarray(Sigma,float);v=np.asarray(v,float)
    m=S@v;V=float(v@m)
    if not np.isfinite(V) or V<=0:raise ValueError("nonpositive variance, RC undefined")
    return v*m/V

def risk_contribution_jacobian(Sigma,v):
    S=np.asarray(Sigma,float);v=np.asarray(v,float);m=S@v;V=float(v@m)
    if V<=0 or not np.isfinite(V):raise ValueError("nonpositive variance")
    q=v*m
    J=np.diag(m)+v[:,None]*S
    return J/V-np.outer(q,2*m)/V**2

def contribution_metrics(Sigma,v,b):
    c=risk_contributions(Sigma,v);b=np.asarray(b,float);b=b/b.sum()
    valid=bool(np.all(c>=0) and abs(c.sum()-1)<1e-8)
    H=-float(np.sum(xlogy(c,c))) if valid else np.nan
    kl=float(np.sum(xlogy(c,c)-c*np.log(b))) if valid else np.nan
    return dict(risk_contributions=c.tolist(),sleeve_risk_contributions=c.tolist(),risk_budget=b.tolist(),
                tracking_kl=kl,risk_budget_kl=kl,tracking_l1=float(np.abs(c-b).sum()),
                tracking_l2=float(np.linalg.norm(c-b)),risk_budget_max_abs_error=float(np.max(abs(c-b))),
                entropy=H,risk_entropy=H,normalized_entropy=H/np.log(len(c)),
                risk_concentration=float(c@c) if valid else np.nan,
                min_risk_contribution=float(c.min()),rc_sum_error=float(abs(c.sum()-1)),
                negative_rc_count=int((c<0).sum()),zero_rc_count=int((c==0).sum()),nonnegative_rc_domain=valid)

def _simplex(w,n,label):
    x=np.asarray(w,float)
    if x.shape!=(n,) or not np.isfinite(x).all() or np.any(x<0) or not np.isclose(x.sum(),1.,atol=1e-8,rtol=0):
        raise ValueError(label+" must be nonnegative normalized vector")
    return x/x.sum()

def _positive_budget(b,n):
    x=np.asarray(b,float)
    if x.shape!=(n,) or not np.isfinite(x).all() or np.any(x<=0):raise ValueError("budget must be strictly positive")
    return x/x.sum()

def _cap_project(v,u):
    v=np.asarray(v,float);n=len(v)
    if n*u<1-1e-12:raise ValueError("sleeve cap infeasible")
    lo=float(np.min(v-u))-1.;hi=float(np.max(v))+1.
    for _ in range(56):
        m=(lo+hi)/2
        if np.clip(v-m,0,u).sum()>1:lo=m
        else:hi=m
    w=np.clip(v-(lo+hi)/2,0,u)
    err=1-w.sum();j=int(np.argmax(u-w) if err>=0 else np.argmax(w));w[j]+=err
    return w

def _objective(v,S,b,ref,anchor,alpha,beta,*,extension=True,zero_grad_floor=1e-14):
    # Normalized covariance provides scale invariance; raw fractions unchanged.
    c=risk_contributions(S,v);J=risk_contribution_jacobian(S,v)
    valid=c>=0
    if not valid.all() and not extension:
        raise ValueError("negative risk contribution: KL undefined")
    # True xlogy at zeros, one-sided derivative approximated at zero only.
    # Negative terms are an explicitly separate infeasibility extension, not KL.
    val=float(np.sum(xlogy(c[valid],c[valid])-c[valid]*np.log(b[valid])))
    g=np.empty_like(c)
    pos=valid&(c>0);zero=valid&~pos
    g[pos]=np.log(c[pos]/b[pos])+1.;g[zero]=np.log(zero_grad_floor/b[zero])+1.
    if (~valid).any():
        d=c[~valid];slope=np.log(zero_grad_floor/b[~valid])+1.
        val+=float(np.sum(slope*d+100*d*d));g[~valid]=slope+200*d
    grad=J.T@g
    if alpha:
        val+=alpha*float(np.sum(xlogy(v,v)-v*np.log(ref)))
        grad+=alpha*(np.log(np.maximum(v,1e-300))-np.log(ref)+1.)
    if beta:
        val+=beta*float(np.sum(xlogy(v,v)-v*np.log(anchor)))
        grad+=beta*(np.log(np.maximum(v,1e-300))-np.log(anchor)+1.)
    return val,grad

def objective(v,Sigma,b,reference,anchor,alpha=0.,beta=0.):
    """True smooth objective & analytic gradient; negative RC raises.
    reference and anchor passed here must be strictly positive (smoothed).
    """
    S,scale=validate_sigma(Sigma);v=np.asarray(v,float);n=len(v);b=_positive_budget(b,n)
    ref=_positive_budget(reference,n);cur=_positive_budget(anchor,n)
    return _objective(v,S/scale,b,ref,cur,alpha,beta,extension=False)

def _ineq_kkt(g,E,eq_error,A,slack,tol=2e-6):
    """KKT stationarity with free equality multiplier and nonnegative slacks.
    Project out equality direction, solve active multipliers with NNLS.
    """
    active=slack<=tol;norm=float(E@E)
    project=lambda x:x-E*(E@x)/norm
    lam=np.zeros(len(slack))
    if active.any():
        B=A[active].T;B=B-np.outer(E,E@B/norm);rhs=project(g)
        try:lam[active]=nnls(B,rhs,maxiter=max(300,len(slack)*40))[0]
        except (RuntimeError,ValueError):
            lam[active]=lsq_linear(B,rhs,bounds=(0,np.inf),tol=1e-12,max_iter=300).x
    rem=g-A.T@lam
    stat=float(np.max(np.abs(project(rem))))
    comp=float(np.max(np.abs(lam*slack),initial=0.))
    primal=float(max(abs(eq_error),-slack.min(initial=0.),0.))
    return dict(kkt_stationarity=stat,kkt_complementarity=comp,kkt_primal=primal,
                kkt_residual=float(max(stat,comp,primal)),kkt_ok=bool(max(stat,comp,primal)<=1e-4),active_constraints=int(active.sum()))

def _feasible(v,S,u,tol=1e-8,strict=True):
    if not np.isfinite(v).all() or np.any(v<0) or np.any(v>u+tol) or abs(v.sum()-1)>tol:return False
    try:c=risk_contributions(S,v)
    except ValueError:return False
    return bool(np.all(c>=0) if strict else c.min()>=-tol)

def _feasible_support(S,u,subset=None):
    """LP maximizing active marginal RC margin under capped simplex.
    Strictly positive margins give a safe starting point. Inactive coordinates
    are fixed zero; unlike demanding all marginal risks >=0, this permits a
    zero-weight hedging asset with negative marginal risk.
    """
    n=len(S);idx=np.arange(n) if subset is None else np.asarray(subset,int)
    if len(idx)*u<1-1e-12:return None
    c=np.r_[np.zeros(n),-1.]
    A=np.column_stack((-S[idx],np.ones(len(idx))))
    E=np.r_[np.ones(n),0.][None,:]
    bounds=[(0.,u) if i in idx else (0.,0.) for i in range(n)]+[(None,None)]
    res=linprog(c,A_ub=A,b_ub=np.zeros(len(idx)),A_eq=E,b_eq=[1.],bounds=bounds,method="highs")
    if not res.success:return None
    v=res.x[:n];v[np.abs(v)<1e-14]=0.
    # Only normalize feasible exact nonnegative. Do not modify RC.
    v=v/v.sum()
    return v if _feasible(v,S,u) else None

def _starts(S,b,u,a,cap,old,ref,starts,seed):
    n=len(b);candidates=[]
    def add(v,label):
        if v is None:return
        v=np.asarray(v,float)
        if _feasible(v,S,u) and all(np.max(abs(v-x[0]))>1e-7 for x in candidates):
            candidates.append((v.copy(),label))
    try:
        # Existing Stage5 convex RP, cap aware; only a start until exact ERB solved.
        w,_=_riskparity(S,max(a,1e-12),cap if a>0 else 1.,b)
        add(w[:-1]/max(a,1e-12),"convex_RP")
    except (ValueError,RuntimeError):pass
    add(np.full(n,1/n),"uniform")
    add(_cap_project(ref,u),"reference")
    add(_cap_project(old,u),"current")
    if len(candidates)<starts:
        add(_cap_project(1/np.sqrt(np.maximum(np.diag(S),1e-15))/np.sum(1/np.sqrt(np.maximum(np.diag(S),1e-15))),u),"inverse_vol")
    if len(candidates)<starts:
        rng=np.random.default_rng(seed)
        for _ in range(24):
            add(_cap_project(rng.dirichlet(np.ones(n)*2),u),"seeded_dirichlet")
            if len(candidates)>=starts:break
    if len(candidates)<starts:
        add(_feasible_support(S,u),"marginal_margin_LP")
    if not candidates:
        # Exact RC domain is union of feasible supports. Try smaller support
        # subsets when all-positive-marginal domain fails.
        from itertools import combinations
        for size in range(n-1,max(1,int(np.ceil(1/u)))-1,-1):
            for idx in combinations(range(n),size):
                add(_feasible_support(S,u,idx),"support_LP")
                if len(candidates)>=starts:break
            if len(candidates)>=starts:break
    return candidates[:starts]

def allocate(Sigma,b,exposure=6/7,current=None,reference=None,alpha=0.,beta=0.,gamma=0.,fee=.001,floor=1e-6,cap=.30,*,starts=3,initial_anchor="reference",seed=6107):
    """Full risky+SGOV allocation and diagnostics for M3/M4/M5.
    Alpha reference sleeve KL, beta temporal sleeve KL, gamma multiplies
    fee*full-weight L1. M3/M4 all alpha,beta,gamma=0. No market data needed.
    """
    clock=perf_counter()
    Sigma,scale=validate_sigma(Sigma);S=Sigma/scale;n=len(S);b=_positive_budget(b,n)
    a=float(exposure)
    if not 0<=a<=1 or not 0<cap<=1 or a>n*cap+1e-12:raise ValueError("infeasible exposure/cap")
    if not np.isfinite([alpha,beta,gamma,fee,floor]).all() or min(alpha,beta,gamma,fee)<0 or not 0<floor<1:
        raise ValueError("invalid regularization/floor")
    if starts<1:raise ValueError("starts must be positive")
    u=min(1.,cap/a) if a>0 else 1.
    ref=_simplex(np.full(n,1/n) if reference is None else reference,n,"reference")
    old=_simplex(np.r_[np.zeros(n),1.] if current is None else current,n+1,"current")
    old_exposure=float(old[:-1].sum())
    if old_exposure>1e-12:
        anchor=old[:-1]/old_exposure;source="actual_risky_sleeve"
    else:
        if isinstance(initial_anchor,str):
            if initial_anchor=="reference":anchor=ref;source="all_SGOV_reference"
            elif initial_anchor=="equal":anchor=np.full(n,1/n);source="all_SGOV_equal"
            else:raise ValueError("unknown initial_anchor")
        else:anchor=_simplex(initial_anchor,n,"initial_anchor");source="all_SGOV_explicit"
    ref_s=smooth_denominator(ref,floor);anchor_s=smooth_denominator(anchor,floor)
    cfee=gamma*fee
    epi=bool(cfee>0 and a>0)
    cash_change=abs(1-a-old[-1])
    lo=np.zeros(n);hi=np.full(n,u)
    init=_starts(S,b,u,a,cap,anchor,ref,starts,seed)
    if not init:raise RuntimeError("no feasible nonnegative risk-contribution start found")
    best=None;records=[];attempts=0;invalid_trials=0
    for v0,label in init:
        # z for risky assets; SGOV turnover term exact constant at fixed exposure.
        x0=np.r_[v0,abs(a*v0-old[:-1])] if epi else v0
        E=np.r_[np.ones(n),np.zeros(n)] if epi else np.ones(n)
        I=np.eye(n);Aepi=np.block([[-a*I,I],[a*I,I]]) if epi else None
        bepi=np.r_[old[:-1],-old[:-1]] if epi else None
        bounds=[(0.,u)]*n+([(0.,1.)]*n if epi else [])
        def rc_constraint(x):
            v=x[:n];return v*(S@v)
        def rc_jac(x):
            v=x[:n];J=np.diag(S@v)+v[:,None]*S
            return np.column_stack((J,np.zeros((n,n)))) if epi else J
        local_invalid=[0]
        def fun(x):
            v=x[:n]
            # Non-simplex trial iterate can still have strictly positive variance.
            # SLSQP bounds constrain long-only. Infeasible negative RC uses extension.
            try:
                if np.any(risk_contributions(S,v)<0):local_invalid[0]+=1
                val,g=_objective(v,S,b,ref_s,anchor_s,alpha,beta,extension=True)
            except ValueError:
                # Zero portfolio variance is undefined: penalty outside feasible set.
                local_invalid[0]+=1
                val=1e8;g=-np.ones(n)*1e3
            if epi:val+=cfee*(float(x[n:].sum())+cash_change);g=np.r_[g,np.full(n,cfee)]
            elif cfee:val+=cfee*(abs(a*v-old[:-1]).sum()+cash_change)
            return val,g
        constraints=[dict(type="eq",fun=lambda x:E@x-1,jac=lambda x:E),
                     dict(type="ineq",fun=rc_constraint,jac=rc_jac)]
        if epi:constraints.append(dict(type="ineq",fun=lambda x:Aepi@x+bepi,jac=lambda x:Aepi))
        # Independently record each local start; objective unscaled, normalized covariance.
        res=minimize(fun,x0,jac=True,method="SLSQP",bounds=bounds,constraints=constraints,
                  options=dict(ftol=1e-11,maxiter=350))
        attempts+=1;invalid_trials+=local_invalid[0]
        v=np.asarray(res.x[:n],float)
        # Normalize solver roundoff; never alter RC signs. Exact negative rejects.
        if np.all(v>=0) and abs(v.sum()-1)<=1e-7:v=v/v.sum()
        feasible=_feasible(v,S,u,tol=1e-7)
        ep_err=float(max(0.,-np.min(Aepi@res.x+bepi))) if epi else 0.
        if not feasible or ep_err>1e-7 or not res.success:
            records.append(dict(start=label,solver_success=bool(res.success),feasible=feasible,
                          status=str(res.message),objective=np.nan));continue
        exact_val,g=_objective(v,S,b,ref_s,anchor_s,alpha,beta,extension=False)
        turnover=float(np.abs(np.r_[a*v,1-a]-old).sum());exact_val+=cfee*turnover
        xr=np.r_[v,np.abs(a*v-old[:-1])] if epi else v
        if epi:g=np.r_[g,np.full(n,cfee)]
        D=np.eye(len(xr));upper=np.r_[hi,np.ones(n)] if epi else hi
        mats=[rc_jac(xr),D,-D];slacks=[rc_constraint(xr),xr,upper-xr]
        if epi:mats.append(Aepi);slacks.append(Aepi@xr+bepi)
        kkt=_ineq_kkt(g,E,E@xr-1,np.vstack(mats),np.concatenate(slacks))
        records.append(dict(start=label,solver_success=True,feasible=True,status="accepted",
                             objective=float(exact_val),kkt_residual=kkt["kkt_residual"]))
        if best is None or exact_val<best[0]:best=(exact_val,v.copy(),res,kkt,label,ep_err,turnover)
    if best is None:raise RuntimeError(f"ERB no feasible solution after {attempts} starts: {records}")
    value,v,res,kkt,label,ep_err,turnover=best
    w=np.r_[a*v,1-a]
    metrics=contribution_metrics(Sigma,v,b)
    if not metrics["nonnegative_rc_domain"]:raise RuntimeError("ERB final negative RC or sum failure")
    ok=[r["objective"] for r in records if r["feasible"] and r["solver_success"]]
    klref=float(np.sum(xlogy(v,v)-v*np.log(ref_s)))
    klold=float(np.sum(xlogy(v,v)-v*np.log(anchor_s)))
    status=dict(success=True,solver="SLSQP_multistart_ERB",iterations=int(res.nit),objective=float(value),
                alpha=float(alpha),beta=float(beta),gamma=float(gamma),fee=float(fee),floor=float(floor),cap=float(cap),
                exposure=a,sleeve_cap=u,sleeve_weights=v.tolist(),sleeve_variance=float(v@Sigma@v),
                initial_anchor_source=source,initial_anchor_weights=anchor.tolist(),current_risky_exposure=old_exposure,
                reference_weights=ref.tolist(),reference_kl=klref,temporal_kl=klold,
                kl_reference=klref,kl_current=klold,reference_penalty=alpha*klref,temporal_penalty=beta*klold,
                full_turnover_l1=turnover,turnover_l1=turnover,cost_penalty=cfee*turnover,
                active_risky_caps=int((abs(w[:-1]-cap)<1e-7).sum()),active_cap_count=int((abs(w[:-1]-cap)<1e-7).sum()),
                covariance_scale=scale,starts_requested=int(starts),starts_attempted=attempts,
                starts_successful=len(ok),start_selected=label,start_objective_range=float(max(ok)-min(ok)),
                local_start_diagnostics=records,infeasible_trial_evaluations=invalid_trials,
                epigraph_error=ep_err,epigraph_slack=float(np.max(abs(res.x[n:]-abs(a*v-old[:-1])))) if epi else 0.,
                cap_violation=max(0.,float(w[:-1].max()-cap)),simplex_error=float(abs(w.sum()-1)),
                runtime_seconds=float(perf_counter()-clock),**metrics,**kkt)
    return w,status


def equivalence_report(output):
    """Exp59 reproduce actual Stage4/5 cached cohort; no new APIs."""
    from pathlib import Path
    import pandas as pd
    from .stage5_common import load_contexts
    from .stage5_risk import covariance
    _,contexts=load_contexts();rows=[]
    def compare(S,a,source,date,distribution):
        b=np.full(len(S),1/len(S))
        r,rd=_riskparity(S,a,.30,b)
        w,d=allocate(S,b,a,starts=3)
        rm=contribution_metrics(S,r[:-1]/a,b)
        row=dict(source=source,date=date,distribution=distribution,exposure=a,cap=.30,
                 weight_l1=float(abs(w-r).sum()),weight_linf=float(abs(w-r).max()),
                 RP_tracking_kl=rm["tracking_kl"],ERB_tracking_kl=d["tracking_kl"],
                 RP_tracking_l1=rm["tracking_l1"],ERB_tracking_l1=d["tracking_l1"],
                 RP_entropy=rm["entropy"],ERB_entropy=d["entropy"],
                 RP_caps=int((abs(r[:-1]-.30)<1e-7).sum()),ERB_caps=d["active_risky_caps"],
                 RP_negative_rc=rm["negative_rc_count"],ERB_negative_rc=d["negative_rc_count"],
                 ERB_KKT=d["kkt_residual"],RP_KKT=rd["kkt_residual"],starts=d["starts_attempted"],
                 feasible_exact_budget=bool(d["tracking_l1"]<1e-5),status="complete")
        rows.append(row)
    for ctx in contexts:
        for dist in ("P","Geometric20"):
            R,p=ctx["scenarios"][dist];S=covariance(R,p)[:-1,:-1]
            for a in (6/7,1.):
                try:compare(S,a,"historical_cached",str(ctx["date"].date()),dist)
                except (RuntimeError,ValueError) as e:rows.append(dict(source="historical_cached",date=str(ctx["date"].date()),distribution=dist,exposure=a,status="failed",error=str(e)))
    for a in (6/7,1.):
        compare(np.diag(np.array([.015,.10,.13,.16,.19,.22])**2),a,"numerical_fixture_only","not_market_date","diagonal_cap_bound")
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True);df=pd.DataFrame(rows);df.to_csv(out,index=False)
    actual=df[(df.source=="historical_cached")&(df.status=="complete")]
    print("historical cached comparisons",len(actual),"/",int((df.source=="historical_cached").sum()),
          "max L1",actual.weight_l1.max(),"max ERB tracking KL",actual.ERB_tracking_kl.max(),
          "max KKT",actual.ERB_KKT.max(),"cap bound",int((actual.ERB_caps>0).sum()),flush=True)
    print(df[df.source=="numerical_fixture_only"][["exposure","weight_l1","RP_tracking_kl","ERB_tracking_kl","RP_caps","ERB_caps"]].to_string(index=False),flush=True)
    return df

def anchor_sensitivity_report(output):
    """H29 numerical anchor/floor sensitivity on unchanged actual as-of covariance.
    Current vectors are hypothetical diagnostics, NOT executed strategy holdings.
    """
    from pathlib import Path
    import pandas as pd
    from .stage5_common import load_contexts
    from .stage5_risk import covariance
    _,contexts=load_contexts();rows=[]
    for ctx in contexts:
        R,p=ctx["scenarios"]["P"];S=covariance(R,p)[:-1,:-1];n=len(S)
        b=np.full(n,1/n);rp,_=_riskparity(S,6/7,.30,b);ref=rp[:-1]/(6/7)
        old0=np.r_[np.zeros(n),1.]
        # Six-asset study: a diagnostic partial sleeve with true zeros and
        # positive positions. Not a historical realized holding.
        old1=np.r_[.3,.25,0.,.2,0.,.1,.15]
        assert len(old1)==n+1
        cases=(("all_SGOV_reference",old0,"reference"),
               ("all_SGOV_equal",old0,"equal"),
               ("hypothetical_zero_assets",old1,"reference"))
        results={}
        for name,current,initial in cases:
            for floor in (1e-8,1e-6,1e-4):
                w,d=allocate(S,b,current=current,reference=ref,alpha=.05,beta=.1,gamma=1.,floor=floor,
                             initial_anchor=initial,starts=3)
                results[(name,floor)]=(w,d)
        for (name,floor),(w,d) in results.items():
            same=results[(name,1e-6)][0];refbase=results[("all_SGOV_reference",floor)][0]
            rows.append(dict(date=str(ctx["date"].date()),source="historical_covariance_hypothetical_current_only",
                 distribution="P",case=name,floor=floor,alpha=.05,beta=.1,gamma=1.,fee=.001,
                 floor_weight_l1=float(np.abs(w-same).sum()),
                 anchor_vs_reference_weight_l1=float(np.abs(w-refbase).sum()) if name.startswith("all_SGOV") else np.nan,
                 tracking_kl=d["tracking_kl"],tracking_l1=d["tracking_l1"],reference_kl=d["reference_kl"],
                 temporal_kl=d["temporal_kl"],turnover=d["full_turnover_l1"],entropy=d["entropy"],
                 objective=d["objective"],KKT=d["kkt_residual"],starts=d["starts_attempted"],negative_rc=d["negative_rc_count"],
                 **{f"w{i}":float(v) for i,v in enumerate(w)}))
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows);df.to_csv(out,index=False)
    print("anchor/floor diagnostic rows",len(df),"negative RC",df.negative_rc.sum(),flush=True)
    print(df.groupby("case")[["floor_weight_l1","anchor_vs_reference_weight_l1","tracking_kl"]].agg(["mean","max"]).to_string(),flush=True)
    return df


if __name__=="__main__":
    import argparse
    from pathlib import Path
    ap=argparse.ArgumentParser();ap.add_argument("--equivalence",type=Path,default=Path("research_results_stage6/risk_budgeting_equivalence.csv"))
    ap.add_argument("--anchor-sensitivity",type=Path)
    args=ap.parse_args()
    if args.anchor_sensitivity:anchor_sensitivity_report(args.anchor_sensitivity)
    else:equivalence_report(args.equivalence)



