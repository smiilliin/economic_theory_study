"""Exp53: exact ex-ante risk/turnover-controlled counterfactuals on Stage4 pilot.

Read-only inputs; same P scenarios and actual close-to-close monthly schedule.
Exact matching is not causal identification. Distinguish incompatible budgets
and comparator degeneracy, retain per-date diagnostics and self-financing fees.
"""
from __future__ import annotations
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
from itertools import combinations
import json
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize,linprog,brentq
from scipy.sparse import hstack,eye,csr_matrix
from .stage4_historical import SYMS,OUT as OLD,load_prices,scheduled_prices
from .stage3_physical import joint_marginal_scenarios
from .stage3_portfolio import trade,volatility_match,CAP,FEES

ASSETS=SYMS+["SGOV"]
N=len(ASSETS)
REFS=("P_CRRA","Geometric20_CRRA")
OUT=Path("research_results_stage5")
VTOL=1e-7     # absolute horizon standard deviation
CTOL=1e-7     # absolute 5% loss-CVaR
WTOL=1e-8     # risky exposure
TTOL=1e-7     # exact self-financing traded-notional L1
ALPHA=.05

def exposure_ew(a,n=N):
    return np.r_[np.full(n-1,a/(n-1)),1-a]

def validate_weight(w,a,tol=WTOL):
    w=np.asarray(w,float)
    return bool(w.shape==(N,) and np.isfinite(w).all() and abs(w.sum()-1)<=tol and
        abs(w[:-1].sum()-a)<=tol and np.min(w)>=-tol and np.max(w[:-1])<=CAP+tol)

def clean_weight(w,a):
    # SLSQP numerical residue only; preserve the exact prescribed risky mass.
    w=np.asarray(w,float).copy();v=np.clip(w[:-1],0,CAP)
    for _ in range(10):
        diff=a-v.sum()
        if abs(diff)<1e-13:break
        if diff>0:
            room=CAP-v
            if room.sum()==0:break
            v+=diff*room/room.sum()
        else:
            if v.sum()==0:break
            v+=diff*v/v.sum()
        v=np.clip(v,0,CAP)
    result=np.r_[v,1-a]
    if not validate_weight(result,a):raise ValueError("invalid capped-simplex weight")
    return result

def vertices(a,n=N,cap=CAP):
    """All vertices of fixed risky mass capped simplex; cash is fixed."""
    a=float(np.clip(a,0,1));m=n-1
    k=int(np.floor(a/cap+1e-10));frac=a-k*cap
    if frac<1e-10:frac=0.
    rows=[]
    for full in combinations(range(m),k):
        base=np.zeros(n);base[list(full)]=cap;base[-1]=1-a
        if frac:
            for j in range(m):
                if j not in full:
                    w=base.copy();w[j]=frac;rows.append(w)
        else:rows.append(base)
    return np.asarray(rows if rows else [exposure_ew(a,n)])

def covar(R,p):
    C=R-p@R
    return (C*p[:,None]).T@C

def vol_gradient(C,w):
    var=max(0.,float(w@C@w));v=np.sqrt(var)
    return v,C@w/v if v>1e-15 else np.zeros_like(w)

def cvar_gradient(R,p,w,alpha=ALPHA):
    losses=-(R@w);order=np.argsort(losses)[::-1];mass=p[order]
    prev=np.r_[0.,np.cumsum(mass)[:-1]]
    tail=np.minimum(mass,np.maximum(0.,alpha-prev))/alpha
    return float(tail@losses[order]),-(tail@R[order])

def risk_fn(kind,R,p,C):
    if kind=="vol":return lambda w:vol_gradient(C,w)
    if kind=="cvar":return lambda w:cvar_gradient(R,p,w)
    raise ValueError(kind)

def eq_constraints(a):
    return {"type":"eq","fun":lambda w:np.array([w.sum()-1,w[:-1].sum()-a]),
            "jac":lambda w:np.array([np.ones(N),np.r_[np.ones(N-1),0.]])}

BOUNDS=[(0.,CAP)]*(N-1)+[(0.,1.)]

def min_risk(kind,R,p,C,a,center,ref):
    if a<=1e-12:return exposure_ew(a),True,"singleton_cash"
    if kind=="vol":
        # Convex quadratic variance; positive scale avoids tiny gradients.
        scale=max(float(center@C@center),1e-7)
        r=minimize(lambda w:(float(w@C@w)/scale,2*C@w/scale),center,jac=True,
                   method="SLSQP",bounds=BOUNDS,constraints=[eq_constraints(a)],
                   options={"ftol":1e-12,"maxiter":300})
        if r.success and validate_weight(r.x,a):return clean_weight(r.x,a),True,str(r.message)
    else:
        # Exact empirical loss-CVaR LP: min t + sum p*z/alpha; z>=-R*w-t.
        M=len(R);A=hstack([csr_matrix(-R),csr_matrix(-np.ones((M,1))),-eye(M,format="csr")],format="csr")
        eq=np.zeros((2,N+1+M));eq[0,:N]=1;eq[1,:N-1]=1
        r=linprog(np.r_[np.zeros(N),1.,p/ALPHA],A_ub=A,b_ub=np.zeros(M),
                  A_eq=csr_matrix(eq),b_eq=[1.,a],bounds=BOUNDS+[(None,None)]+[(0,None)]*M,
                  method="highs")
        if r.success and validate_weight(r.x[:N],a):return clean_weight(r.x[:N],a),True,str(r.message)
    # Never claim a proven minimum on numerical failure; reference known feasible.
    fn=risk_fn(kind,R,p,C);w=min((center,ref),key=lambda x:fn(x)[0])
    return w,False,str(r.message)

def line_candidates(center,others,fn,target,tol):
    c=float(fn(center));out=[]
    if abs(c-target)<=tol:return [center.copy()]
    for endpoint in others:
        e=float(fn(endpoint))
        if abs(e-target)<=tol:out.append(endpoint.copy())
        elif (c-target)*(e-target)<0:
            alpha=brentq(lambda k:fn(center+k*(endpoint-center))-target,0.,1.,xtol=1e-14)
            out.append(center+alpha*(endpoint-center))
    return out

def risk_match(kind,R,p,C,ref,a,center,V,minimum=None):
    fn=risk_fn(kind,R,p,C);target=fn(ref)[0]
    tol=VTOL if kind=="vol" else CTOL
    minw,minimum_ok,msg=min_risk(kind,R,p,C,a,center,ref) if minimum is None else minimum
    values=np.array([fn(v)[0] for v in V]);maxw=V[np.argmax(values)]
    lo,hi=fn(minw)[0],fn(maxw)[0]
    # Reference itself lies in the feasible set; numerical errors are audited.
    candidates=line_candidates(center,[minw,*V,ref],lambda w:fn(w)[0],target,tol/10)
    if not candidates:candidates=[ref.copy()]
    candidates=[clean_weight(x,a) for x in candidates]
    best=min(candidates,key=lambda x:np.sum((x-center)**2));root=best.copy()
    scale=max(abs(target),.005)
    cons=[eq_constraints(a),{"type":"eq","fun":lambda w:(fn(w)[0]-target)/scale,
                             "jac":lambda w:fn(w)[1]/scale}]
    start=time.perf_counter()
    r=minimize(lambda w:(.5*np.sum((w-center)**2),w-center),best,jac=True,method="SLSQP",
               bounds=BOUNDS,constraints=cons,options={"ftol":1e-11,"maxiter":180})
    if r.success and validate_weight(r.x,a):
        w=clean_weight(r.x,a)
        if abs(fn(w)[0]-target)<=tol and np.sum((w-center)**2)<=np.sum((best-center)**2)+1e-10:best=w
    matched=abs(fn(best)[0]-target)<=tol and validate_weight(best,a)
    return best,dict(metric=kind,target_metric=target,actual_metric=fn(best)[0],
        match_error=fn(best)[0]-target,matched=matched,feasible_min=lo,feasible_max=hi,
        min_solver_success=minimum_ok,min_solver_message=msg,closest_ew_solver_success=bool(r.success),
        solver_message=str(r.message),fallback_segment=bool(np.linalg.norm(best-root)<1e-12 and not r.success),
        runtime_sec=time.perf_counter()-start,degenerate_same_reference=bool(np.abs(best-ref).sum()<1e-6))

def joint_budget(R,p,C,ref,a,center):
    vf=risk_fn("vol",R,p,C);cf=risk_fn("cvar",R,p,C);v,c=vf(ref)[0],cf(ref)[0]
    constraints=[eq_constraints(a),
        {"type":"ineq","fun":lambda w:(v-vf(w)[0])/max(v,.005),"jac":lambda w:-vf(w)[1]/max(v,.005)},
        {"type":"ineq","fun":lambda w:(c-cf(w)[0])/max(abs(c),.005),"jac":lambda w:-cf(w)[1]/max(abs(c),.005)}]
    start=center if vf(center)[0]<=v+VTOL and cf(center)[0]<=c+CTOL else ref
    r=minimize(lambda w:(.5*np.sum((w-center)**2),w-center),start,jac=True,method="SLSQP",
               bounds=BOUNDS,constraints=constraints,options={"ftol":1e-11,"maxiter":180})
    candidate=clean_weight(r.x,a) if r.success and validate_weight(r.x,a) else ref.copy()
    if vf(candidate)[0]>v+VTOL or cf(candidate)[0]>c+CTOL:candidate=ref.copy()
    return candidate,dict(metric="joint_upper_budget",target_metric=np.nan,actual_metric=np.nan,match_error=np.nan,
        matched=bool(vf(candidate)[0]<=v+VTOL and cf(candidate)[0]<=c+CTOL),closest_ew_solver_success=bool(r.success),
        solver_message=str(r.message),degenerate_same_reference=bool(np.abs(candidate-ref).sum()<1e-6),
        vol_budget_slack=v-vf(candidate)[0],cvar_budget_slack=c-cf(candidate)[0])

def turnover_interval(current,a,fee,V):
    """Exact min turnover via dollar-holdings linear program; max at vertices.

    z=s*w, t>=|z-current|, s=sum(z), s+fee*sum(t)=1. Minimizing sum(t)
    enforces tight absolute-dollar epigraph; capped proportion and risky mass
    are linear in z. Actual turnover sublevel sets are convex (s is fixed
    for any candidate level), so max occurs at a vertex.
    """
    c=np.asarray(current,float);I=np.eye(N)
    A=np.vstack([np.c_[I,-I],np.c_[-I,-I],np.c_[I[:-1]-CAP*np.ones((N-1,N)),np.zeros((N-1,N))]])
    b=np.r_[c,-c,np.zeros(N-1)]
    eq=np.array([np.r_[np.ones(N),np.full(N,fee)],
                 np.r_[np.r_[np.ones(N-1),0.]-a*np.ones(N),np.zeros(N)]])
    r=linprog(np.r_[np.zeros(N),np.ones(N)],A_ub=A,b_ub=b,A_eq=eq,b_eq=[1.,0.],
              bounds=[(0.,1.)]*N+[(0.,2.)]*N,method="highs")
    if not r.success:raise RuntimeError("minimum turnover LP failed: "+str(r.message))
    w=clean_weight(r.x[:N]/r.x[:N].sum(),a)
    s,lo=trade(c,w,fee)
    if abs(lo-r.fun)>TTOL or abs(s-r.x[:N].sum())>TTOL:raise RuntimeError("turnover LP epigraph not exact")
    tr=np.array([trade(c,clean_weight(v,a),fee)[1] for v in V]);imax=int(np.argmax(tr))
    return w,float(lo),clean_weight(V[imax],a),float(tr[imax])

def turnover_match(current,a,fee,desired,center,V,interval=None):
    low,lo,high,hi=turnover_interval(current,a,fee,V) if interval is None else interval
    selected=float(np.clip(desired,lo,hi));center=clean_weight(center,a)
    turn=lambda w:trade(current,w,fee)[1]
    candidates=line_candidates(center,[low,*V,high],turn,selected,TTOL/10)
    if not candidates:
        candidates=[min((low,high),key=lambda w:abs(turn(w)-selected))]
    best=min((clean_weight(w,a) for w in candidates),key=lambda w:np.sum((w-center)**2))
    root=best.copy();s=1-fee*selected;sign=np.where(s*best-current>=0,1.,-1.)
    # On the root's sign cell, exact traded-dollar L1 is a linear equality.
    con=[eq_constraints(a),{"type":"eq","fun":lambda w:sign@(s*w-current)-selected,"jac":lambda w:s*sign},
         {"type":"ineq","fun":lambda w:sign*(s*w-current),"jac":lambda w:s*np.diag(sign)}]
    r=minimize(lambda w:(.5*np.sum((w-center)**2),w-center),best,jac=True,method="SLSQP",
               bounds=BOUNDS,constraints=con,options={"ftol":1e-11,"maxiter":180})
    if r.success and validate_weight(r.x,a):
        w=clean_weight(r.x,a)
        if abs(turn(w)-selected)<=TTOL and np.sum((w-center)**2)<=np.sum((best-center)**2)+1e-10:best=w
    actual=turn(best);scale,_=trade(current,best,fee)
    return best,dict(requested_turnover=desired,selected_turnover=selected,actual_turnover=actual,
        turnover_error=actual-desired,selected_error=actual-selected,feasible_min=lo,feasible_max=hi,
        matched=bool(abs(actual-desired)<=TTOL),selected_matched=bool(abs(actual-selected)<=TTOL),
        closest_solver_success=bool(r.success),solver_message=str(r.message),
        fallback_segment=bool(np.linalg.norm(best-root)<1e-12 and not r.success),
        self_financing_error=abs(scale+fee*actual-1))

def load_cohorts():
    prices=load_prices();dates=scheduled_prices(prices);close=pd.concat({t:prices[t].adj_close for t in ASSETS},axis=1).dropna()
    calibration=pd.read_csv(OLD/"calibration.csv")
    targets=pd.read_csv(OLD/"portfolio_targets.csv")
    cohorts=[]
    for dt,next_dt in zip(dates,dates[1:]):
        d=str(dt.date());g=calibration[calibration.date==d].set_index("ticker")
        if not set(SYMS)<=set(g.index):raise RuntimeError("missing cohort "+d)
        D=int(g.D.iloc[0]);hist=np.log(close.loc[:dt,SYMS]).diff().dropna().tail(756).to_numpy()
        cash=float(np.expm1(np.log(close.loc[:dt,"SGOV"]).diff().dropna().tail(63).mean()*D))
        folder=OLD/"distributions"/d
        frames=[pd.read_csv(folder/f"{t}.csv") for t in SYMS]
        states=[f.state.to_numpy()*np.exp(float(g.loc[t,"dividend_yield_proxy"])*float(g.loc[t,"T"])) for f,t in zip(frames,SYMS)]
        R,p,_=joint_marginal_scenarios([(s,f.P.to_numpy()) for s,f in zip(states,frames)],hist,horizon=D,paths=4096,seed=702,cash_return=cash)
        ex=close.index[close.index>dt][0];end=close.index[close.index>next_dt][0];C=covar(R,p)
        refs={}
        for name in REFS:
            row=targets[(targets.date==d)&(targets.policy==name)].iloc[0];w=row[ASSETS].to_numpy(float)
            a=float(np.clip(w[:-1].sum(),0.,1.));w=clean_weight(w,a)
            if abs(vol_gradient(C,w)[0]-row.predicted_P_vol)>1e-8:raise RuntimeError("P scenario mismatch "+d)
            refs[name]=w
        cohorts.append(dict(date=d,execution=ex,end=end,D=D,R=R,p=p,C=C,refs=refs,
            Q_coverage=int(sum("Q" in f for f in frames))))
    return close,cohorts

def metrics(path,fee):
    p=pd.DataFrame(path);nav=np.r_[1.,p.nav.to_numpy(float)];r=nav[1:]/nav[:-1]-1
    ex=r-p.cash_return.to_numpy(float);dd=nav/np.maximum.accumulate(nav)-1
    return dict(days=len(r),period_return=nav[-1]-1,annualized_vol=float(np.std(r,ddof=1)*np.sqrt(252)),
        daily_excess_sharpe=float(ex.mean()/ex.std(ddof=1)*np.sqrt(252)) if ex.std(ddof=1)>1e-12 else np.nan,
        sortino=float(ex.mean()/np.sqrt(np.mean(np.minimum(ex,0)**2))*np.sqrt(252)) if np.mean(np.minimum(ex,0)**2)>1e-20 else np.nan,
        mdd=float(dd.min()),cvar_95_daily=float(r[r<=np.quantile(r,.05)].mean()),
        turnover=float(p.turnover.sum()),transaction_cost_fraction_sum=float(p.transaction_cost.sum()),
        mean_risky_exposure=float(p.risky_exposure.mean()),mean_cash_weight=float(1-p.risky_exposure.mean()),
        max_self_financing_error=float(p.self_financing_error.max()))

def advance(close,cohort,label,refname,fee,w,cur,nav,paths):
    s,t=trade(cur,w,fee);pre=nav;nav*=s;h=nav*w
    x=close.loc[cohort["execution"]:cohort["end"]].div(close.loc[cohort["execution"]]).to_numpy(float)
    vals=x@h;cust=close.SGOV.pct_change();index=close.loc[cohort["execution"]:cohort["end"]].index
    for i,(day,v) in enumerate(zip(index[1:],vals[1:])):
        drift=(h*x[i+1])/v
        paths.append(dict(date=str(day.date()),observation_date=cohort["date"],reference_policy=refname,policy=label,fee=fee,
            nav=float(v),cash_return=float(cust.loc[day]),turnover=t if i==0 else 0.,
            transaction_cost=1-s if i==0 else 0.,risky_exposure=float(drift[:-1].sum()),
            self_financing_error=abs(s+fee*t-1) if i==0 else 0.))
    nav=float(vals[-1]);cur=h*x[-1]/nav
    return cur,nav,nav/pre-1,t

def comparison(refname,method,fee,reference,comparator,diag,paths,match_kind):
    rm=metrics(reference,fee);cm=metrics(comparator,fee)
    exact=[bool(d["matched"]) for d in diag]
    differences=[d["comparator_period_return"]-d["reference_period_return"] for d in diag if d["matched"]]
    return dict(reference_policy=refname,comparator=method,fee=fee,match_kind=match_kind,
      periods=len(diag),matched_periods=sum(exact),constraints_satisfied_all=all(exact),
      exact_all=all(exact) and match_kind!="joint_upper_budget",
      status=("upper_budget_all_periods" if match_kind=="joint_upper_budget" else "exact_all_periods") if all(exact) else "approximate_unmatched_periods_present",
      max_abs_match_error=max(abs(d.get("match_error",d.get("turnover_error",0.)) or 0.) for d in diag if np.isfinite(d.get("match_error",d.get("turnover_error",0.)))) if any(np.isfinite(d.get("match_error",d.get("turnover_error",0.))) for d in diag) else np.nan,
      mean_exact_period_difference=float(np.mean(differences)) if differences else np.nan,
      mean_l1_reference_difference=float(np.mean([d["l1_reference_difference"] for d in diag])),
      **{f"reference_{k}":v for k,v in rm.items()},**{f"comparator_{k}":v for k,v in cm.items()},
      period_return_difference=cm["period_return"]-rm["period_return"],
      sharpe_difference=cm["daily_excess_sharpe"]-rm["daily_excess_sharpe"])

def main():
    OUT.mkdir(exist_ok=True);exp=OUT/"Exp53";exp.mkdir(exist_ok=True)
    close,cohorts=load_cohorts();riskrows=[];turnrows=[];riskdiag=[];turndiag=[];paths=[];static={}
    # Precompute static targets with P risk only (no realized returns).
    for j,c in enumerate(cohorts):
        R,p,C=c["R"],c["p"],c["C"]
        for refname,ref in c["refs"].items():
            a=float(ref[:-1].sum());center=exposure_ew(a);V=vertices(a)
            matches={"ExposureEW":(center,dict(metric="exposure",target_metric=a,actual_metric=float(center[:-1].sum()),match_error=float(center[:-1].sum()-a),matched=True))}
            old,old_diag=volatility_match(R,p,vol_gradient(C,ref)[0])
            matches["Stage4VolMatchedEW"]=(old,dict(metric="vol_old_unrestricted_EW",target_metric=vol_gradient(C,ref)[0],actual_metric=vol_gradient(C,old)[0],match_error=old_diag["vol_match_error"],matched=old_diag["vol_match_feasible"]))
            for kind in ("vol","cvar"):
                matches["Exact"+kind.upper()+"_FixedExposure"]=risk_match(kind,R,p,C,ref,a,center,V)
            matches["JointVolCVaRBudgetEW"]=joint_budget(R,p,C,ref,a,center)
            for name,(w,d) in matches.items():
                static[j,refname,name]=(w,dict(d,reference_vol=vol_gradient(C,ref)[0],comparator_vol=vol_gradient(C,w)[0],
                    reference_cvar=cvar_gradient(R,p,ref)[0],comparator_cvar=cvar_gradient(R,p,w)[0],
                    reference_risky=a,comparator_risky=float(w[:-1].sum()),exposure_error=float(w[:-1].sum()-a),
                    l1_reference_difference=float(np.abs(w-ref).sum()),
                    max_cap_violation=float(max(0.,np.max(w[:-1])-CAP,-np.min(w))),
                    simplex_error=float(abs(w.sum()-1)),
                    **{f"weight_{t}":float(w[i]) for i,t in enumerate(ASSETS)}))
        print("risk matches",c["date"],flush=True)
    methods=list(k[2] for k in static if k[0]==0 and k[1]==REFS[0])
    default=np.r_[np.zeros(N-1),1.]
    for refname in REFS:
        for fee in FEES:
            orig=[];orig_turn=[];cur=default.copy();nav=1.
            for c in cohorts:
                ref=c["refs"][refname]
                cur,nav,ret,t=advance(close,c,"Original",refname,fee,ref,cur,nav,orig)
                orig_turn.append((ret,t))
            paths+=orig
            # Verify actual 231-day original path/return reproduction at each fee.
            prior=pd.read_csv(OLD/"portfolio_daily.csv");old=prior[(prior.policy==refname)&np.isclose(prior.fee,fee)].sort_values("date")
            if len(old)!=len(orig) or np.max(np.abs(old.nav.to_numpy()-pd.DataFrame(orig).nav.to_numpy()))>1e-8:raise RuntimeError("reference path reproduction failed")
            for method in methods:
                cur=default.copy();nav=1.;local=[];ds=[]
                for j,c in enumerate(cohorts):
                    w,d=static[j,refname,method]
                    cur,nav,rr,tt=advance(close,c,method,refname,fee,w,cur,nav,local)
                    d=dict(d,date=c["date"],execution=str(c["execution"].date()),reference_policy=refname,comparator=method,
                        fee=fee,reference_period_return=orig_turn[j][0],comparator_period_return=rr,
                        reference_turnover=orig_turn[j][1],comparator_turnover=tt)
                    ds.append(d)
                paths+=local;riskdiag+=ds
                riskrows.append(comparison(refname,method,fee,orig,local,ds,paths,ds[0]["metric"]))
            # (1) Match original policy's exact actual turnover with fixed exposure.
            cur=default.copy();nav=1.;local=[];ds=[]
            for j,c in enumerate(cohorts):
                ref=c["refs"][refname];a=float(ref[:-1].sum());center=exposure_ew(a);V=vertices(a)
                desired=orig_turn[j][1];w,d=turnover_match(cur,a,fee,desired,center,V)
                cur,nav,rr,tt=advance(close,c,"OriginalTurnoverMatchedEW",refname,fee,w,cur,nav,local)
                d=dict(d,date=c["date"],reference_policy=refname,comparator="OriginalTurnoverMatchedEW",fee=fee,
                    reference_period_return=orig_turn[j][0],comparator_period_return=rr,
                    reference_turnover=desired,comparator_turnover=tt,l1_reference_difference=float(np.abs(w-ref).sum()),
                    reference_risky=a,comparator_risky=float(w[:-1].sum()),**{f"weight_{t}":float(w[i]) for i,t in enumerate(ASSETS)})
                ds.append(d)
            paths+=local;turndiag+=ds
            turnrows.append(comparison(refname,"OriginalTurnoverMatchedEW",fee,orig,local,ds,paths,"turnover+exposure"))
            # (2) Shared feasible turnover level for both drifting portfolios.
            cr=default.copy();cb=default.copy();nr=nb=1.;rp=[];bp=[];ds=[]
            for j,c in enumerate(cohorts):
                ref=c["refs"][refname];a=float(ref[:-1].sum());center=exposure_ew(a);V=vertices(a)
                ir=turnover_interval(cr,a,fee,V);ib=turnover_interval(cb,a,fee,V)
                lo=max(ir[1],ib[1]);hi=min(ir[3],ib[3]);desired=trade(cr,ref,fee)[1]
                feasible=lo<=hi+TTOL
                level=float(np.clip(desired,lo,hi)) if feasible else desired
                wr,dr=turnover_match(cr,a,fee,level,ref,V,ir)
                wb,db=turnover_match(cb,a,fee,level,center,V,ib)
                cr,nr,rr,tr=advance(close,c,"CommonFeasibleAdjustedReference",refname,fee,wr,cr,nr,rp)
                cb,nb,rb,tb=advance(close,c,"CommonFeasibleEW",refname,fee,wb,cb,nb,bp)
                d=dict(date=c["date"],reference_policy=refname,comparator="CommonFeasibleEW",fee=fee,
                    requested_turnover=desired,selected_turnover=level,reference_turnover=tr,comparator_turnover=tb,
                    turnover_error=tb-tr,matched=bool(feasible and abs(tb-tr)<=TTOL),
                    reference_feasible_min=ir[1],reference_feasible_max=ir[3],comparator_feasible_min=ib[1],comparator_feasible_max=ib[3],
                    common_min=lo,common_max=hi,common_feasible=feasible,target_adjustment_l1=float(np.abs(wr-ref).sum()),
                    l1_reference_difference=float(np.abs(wb-wr).sum()),reference_risky=float(wr[:-1].sum()),comparator_risky=float(wb[:-1].sum()),
                    reference_period_return=rr,comparator_period_return=rb,reference_solver_success=dr["closest_solver_success"],
                    comparator_solver_success=db["closest_solver_success"],self_financing_error=max(dr["self_financing_error"],db["self_financing_error"]),
                    **{f"weight_{t}":float(wb[i]) for i,t in enumerate(ASSETS)},
                    **{f"reference_weight_{t}":float(wr[i]) for i,t in enumerate(ASSETS)})
                ds.append(d)
            paths+=rp+bp;turndiag+=ds
            turnrows.append(comparison(refname,"CommonFeasibleEW",fee,rp,bp,ds,paths,"matched adjusted pair turnover+exposure"))
            print("turn matches",refname,fee,flush=True)
    risk=pd.DataFrame(riskrows);turn=pd.DataFrame(turnrows);rd=pd.DataFrame(riskdiag);td=pd.DataFrame(turndiag);daily=pd.DataFrame(paths)
    for name,df in (("risk_matched_comparison",risk),("turnover_matched_comparison",turn),("risk_match_diagnostics",rd),("turnover_match_diagnostics",td),("exp53_daily_paths",daily)):
        df.to_csv(OUT/f"{name}.csv",index=False);df.to_csv(exp/f"{name}.csv",index=False)
    print(risk[risk.fee==.001][["reference_policy","comparator","matched_periods","period_return_difference"]].to_string(index=False),flush=True)
    print(turn[turn.fee==.001][["reference_policy","comparator","matched_periods","period_return_difference"]].to_string(index=False),flush=True)
    write_report(exp,risk,turn,rd,td,daily)

def write_report(exp,risk,turn,rd,td,daily):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(14,8),sharex=True)
    for i,ref in enumerate(REFS):
        x=daily[(daily.reference_policy==ref)&np.isclose(daily.fee,.001)]
        for name,g in x.groupby("policy"):
            if name not in ("Original","ExposureEW","ExactVOL_FixedExposure","ExactCVAR_FixedExposure","JointVolCVaRBudgetEW","CommonFeasibleAdjustedReference","CommonFeasibleEW"):continue
            dst=axes[0,i] if name not in ("CommonFeasibleAdjustedReference","CommonFeasibleEW") else axes[1,i]
            dst.plot(pd.to_datetime(g.date),g.nav,label=name)
        axes[0,i].set_title(ref+" risk control");axes[1,i].set_title(ref+" common turnover")
        for ax in axes[:,i]:ax.axhline(1,color="gray",lw=.7);ax.legend(fontsize=7);ax.grid(alpha=.25)
    fig.autofmt_xdate();fig.tight_layout();fig.savefig(exp/"risk_turnover_matched_nav.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(15,5),sharey=True)
    labels=["Original","ExposureEW","ExactVOL_FixedExposure","ExactCVAR_FixedExposure","JointVolCVaRBudgetEW","CommonFeasibleEW"]
    for ax,ref in zip(axes,REFS):
        x=risk[(risk.reference_policy==ref)&np.isclose(risk.fee,.001)].set_index("comparator")
        y=turn[(turn.reference_policy==ref)&np.isclose(turn.fee,.001)].set_index("comparator")
        vals=[x.reference_period_return.iloc[0]]+[x.loc[m,"comparator_period_return"] for m in labels[1:-1]]+[y.loc[labels[-1],"comparator_period_return"]]
        ax.bar(range(len(vals)),np.asarray(vals)*100,color=["#777777","#7593af","#436783","#436783","#6f9687","#527f64"])
        ax.set_xticks(range(len(vals)),["Original","Exposure","Vol+exp","CVaR+exp","Risk budget","Turn+exp"],rotation=25,ha="right")
        ax.axhline(0,color="black",lw=.7);ax.set_title(ref);ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("231-day cumulative return (%)");fig.tight_layout();fig.savefig(exp/"risk_match_performance.png",dpi=150);plt.close(fig)
    report=["# Exp53: risk and turnover matched comparisons","",
      "Stage4 P scenarios (4096 Gaussian rank-coupled paths, seed 702) and actual monthly next-close execution; all 231 daily returns reproduced before comparing. Long-only, 30% risky cap, SGOV retained; fees charge buys and sells including SGOV. No new API, no trading. Historic pilot already inspected, so no independent OOS or causal claim.",
      "",f"Risk tolerance (horizon units): volatility {VTOL:g}; loss-CVaR {CTOL:g}; risky exposure {WTOL:g}; turnover {TTOL:g}. Tail loss uses worst 5% probability including fractional boundary mass.",
      "Fixed exposure risky simplex feasible minima via convex variance SLSQP or exact CVaR epigraph LP; convex maxima over enumerated vertices. Equality level crossed with root along feasible segment then closest-EW local refinement. This guarantees tested feasible matching, not global closest-EW optimality. Comparator that equals reference is explicitly flagged. Joint budget is upper-bound control, not equality of both risks.",
      "Turnover feasible min via exact self-financing dollar holdings LP and max by vertex enumeration (turnover sublevels convex). Shared intersection chooses the closest requested level and adjusts the original reference target if necessary; these are new paired policies, not a comparison to the unmodified original path. Nonmatching dates are recorded; exact-period mean differences are not compounded across gaps.",
      "", "## Representative fee (10bp each side)", "", "Risk comparison (comparator minus reference cumulative return):"]
    for row in risk[np.isclose(risk.fee,.001)].itertuples():
        report.append(f"- {row.reference_policy} / {row.comparator}: {row.matched_periods}/{row.periods}, return difference {row.period_return_difference:+.6f}, Sharpe difference {row.sharpe_difference:+.4f}, mean target L1 {row.mean_l1_reference_difference:.4f}.")
    report+=["","Turnover comparison:"]
    for row in turn[np.isclose(turn.fee,.001)].itertuples():
        report.append(f"- {row.reference_policy} / {row.comparator}: {row.matched_periods}/{row.periods}, return difference {row.period_return_difference:+.6f}, Sharpe difference {row.sharpe_difference:+.4f}.")
    r10=rd[np.isclose(rd.fee,.001)];t10=td[np.isclose(td.fee,.001)]
    report+=["", "## Numerical and interpretive audit",
      f"- Maximum fixed-exposure residual: {r10[r10.comparator!='Stage4VolMatchedEW'].exposure_error.abs().max():.3g}; exact volatility equality residual {r10[r10.comparator=='ExactVOL_FixedExposure'].match_error.abs().max():.3g}; exact CVaR equality residual {r10[r10.comparator=='ExactCVAR_FixedExposure'].match_error.abs().max():.3g}.",
      f"- Exact turnover residual {t10.turnover_error.abs().max():.3g}; self-financing residual {t10.self_financing_error.max():.3g}; common feasible reference adjustment max L1 {t10.target_adjustment_l1.max():.3g}.",
      f"- Same-reference degenerate risk-matched cohorts: {int(r10.degenerate_same_reference.eq(True).sum())}; equality alone does not give a distinct comparison in those periods.",
      "- Separate controls establish different conditional comparisons: exact exposure+volatility or exposure+CVaR need not control turnover; exact exposure+turnover need not match volatility/CVaR. The joint risk budget is an upper bound, not equality. No causal attribution to option information is claimed.",
      "All fee sensitivities, feasible intervals, weights, mismatches, original vs adjusted portfolio paths and per-date outcomes are saved. KKT/global nearest-EW optimality is not asserted for nonsmooth equality search; actual equality and cap/simplex feasibility are audited, convex minimum/vertex extrema and solver status are logged."]
    (exp/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
if __name__=="__main__":main()
