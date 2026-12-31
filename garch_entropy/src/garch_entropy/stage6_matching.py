"""Exp71: information ERB versus uniform RP/ERB exact controlled comparisons.
Read-only Stage4/5 historical cache and Stage6 target table. No API or trading.
Exact risk+turnover cells enumerate buy/sell signs at fixed exposure and fee.
"""
from __future__ import annotations
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse, json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize,brentq
from .stage5_matching import (ASSETS,N,CAP,FEES,VTOL,CTOL,WTOL,TTOL,vertices,validate_weight,clean_weight,
    exposure_ew,vol_gradient,cvar_gradient,min_risk,risk_match,joint_budget,turnover_interval,turnover_match,
    load_cohorts,advance,comparison,metrics)
from .stage3_portfolio import trade
OUT=Path("research_results_stage6")
A=6/7
DEFAULT_INFO="M4_ERB|fixed67|cg_kl_quantile|rank|defensive|eta1|none|default"
DEFAULT_RP="M2_RP|fixed67|uniform|rank|defensive|eta0|none|default"
DEFAULT_ERB="M3_ERB|fixed67|uniform|rank|defensive|eta0|none|default"

def target_table(path,cohorts,policies):
    df=pd.read_csv(path);output={}
    required={"date","policy",*ASSETS}
    if not required<=set(df):raise ValueError("target table missing required fields "+str(required-set(df)))
    for name in policies:
        rows=df[df.policy==name].copy()
        if "target_design_fee" in rows:rows=rows[np.isclose(pd.to_numeric(rows.target_design_fee,errors="coerce"),.001)]
        if "fee" in rows and rows.duplicated("date").any():rows=rows[np.isclose(pd.to_numeric(rows.fee,errors="coerce"),.001)]
        if rows.duplicated("date").any():raise ValueError("ambiguous target rows "+name)
        rows=rows.set_index("date")
        for c in cohorts:
            date=c["date"]
            if date not in rows.index:raise RuntimeError("missing target "+name+" "+date)
            r=rows.loc[date];w=r[ASSETS].to_numpy(float)
            if abs(w[:-1].sum()-A)>WTOL or not validate_weight(w,A):raise ValueError("not fixed 6/7 capped target "+name+" "+date)
            if "execution" in r and str(r.execution)[:10]!=str(c["execution"].date()):raise ValueError("execution mismatch")
            output[(name,date)]=clean_weight(w,A)
    return output

def group_vertices(lower,upper,total,tol=1e-10):
    """Vertices of box-simplex with one equality; one coordinate free."""
    lower=np.asarray(lower,float);upper=np.asarray(upper,float);n=len(lower)
    if np.any(lower>upper+tol) or total<lower.sum()-tol or total>upper.sum()+tol:return []
    if n==0:return [np.empty(0)] if abs(total)<=tol else []
    rows=[]
    for free in range(n):
        others=[i for i in range(n) if i!=free]
        for bits in product((0,1),repeat=len(others)):
            x=lower.copy()
            for i,b in zip(others,bits):x[i]=upper[i] if b else lower[i]
            x[free]=total-x[others].sum()
            if lower[free]-tol<=x[free]<=upper[free]+tol:rows.append(x)
    if not rows:return []
    arr=np.asarray(rows);_,indices=np.unique(np.round(arr,12),axis=0,return_index=True)
    return [arr[i] for i in indices]

def project_group(preferred,lower,upper,total):
    """Euclidean projection onto bounded simplex by scalar clipping shift."""
    if not len(preferred):return np.empty(0)
    x=np.asarray(preferred,float);lo=np.asarray(lower,float);hi=np.asarray(upper,float)
    if abs(total-lo.sum())<1e-12:return lo.copy()
    if abs(total-hi.sum())<1e-12:return hi.copy()
    shift=brentq(lambda a:np.clip(x-a,lo,hi).sum()-total,
                 float(np.min(x-hi))-1.,float(np.max(x-lo))+1.,xtol=1e-14)
    return np.clip(x-shift,lo,hi)

def cell_equalities(buy,mass,a):
    # All variables are risky, cash fixed. Nonempty groups each impose own total.
    eq=[];target=[]
    for mask,amount in ((buy,mass),(~buy,a-mass)):
        if mask.any():eq.append(mask.astype(float));target.append(amount)
    return np.asarray(eq),np.asarray(target)

def variance_cells(current,a,fee,T,C):
    """Exact turnover level feasible regions at fixed risky exposure.

    s=1-fee*T, net traded dollars=s-1, buys=(T+s-1)/2.
    For each risky buy subset, signed holdings restrictions are box bounds.
    Buy/sell risky group sums fixed by buy budget and cash trade. Product
    of box-simplexes; convex variance minimum + maximum at enumerated vertices.
    """
    c=np.asarray(current,float);s=1-fee*T
    if s<=0:return [],False
    cash=1-a;cash_delta=s*cash-c[-1]
    buy_dollars=(T+s-1)/2-max(cash_delta,0.)
    if buy_dollars< -TTOL:return [],True
    cells=[];certified=True
    for bits in product((False,True),repeat=N-1):
        buy=np.asarray(bits,bool);mass=float((c[:-1][buy].sum()+buy_dollars)/s)
        lo=np.where(buy,c[:-1]/s,0.);hi=np.where(buy,CAP,np.minimum(CAP,c[:-1]/s))
        if np.any(lo>hi+1e-10):continue
        hi=np.maximum(hi,lo)
        B=group_vertices(lo[buy],hi[buy],mass);S=group_vertices(lo[~buy],hi[~buy],a-mass)
        if not len(B) or not len(S):continue
        V=np.empty((len(B)*len(S),N));idx=0
        for b in B:
            for q in S:
                v=np.empty(N);v[:-1][buy]=b;v[:-1][~buy]=q;v[-1]=cash
                V[idx]=v;idx+=1
        eq,target=cell_equalities(buy,mass,a)
        vf=np.einsum("ij,jk,ik->i",V,C,V)
        hiw=V[int(np.argmax(vf))].copy();vmax=float(np.sqrt(max(0.,vf.max())))
        x0=V[:,:-1].mean(axis=0);bounds=list(zip(lo,np.maximum(hi,lo)))
        def obj(x):
            w=np.r_[x,cash];return float(w@C@w),2*(C@w)[:-1]
        scale=max(vmax*vmax,1e-8)
        constraints={"type":"eq","fun":lambda x:eq@x-target,"jac":lambda x:eq}
        if len(V)==1:
            loww=V[0].copy();minok=True;msg="singleton"
        else:
            r=minimize(lambda x:(obj(x)[0]/scale,obj(x)[1]/scale),x0,jac=True,method="SLSQP",
              bounds=bounds,constraints=[constraints],options={"ftol":1e-12,"maxiter":180})
            minok=bool(r.success and np.max(np.abs(eq@r.x-target))<WTOL and np.all(r.x>=lo-WTOL) and np.all(r.x<=hi+WTOL))
            loww=np.r_[r.x,cash] if minok else V[int(np.argmin(vf))].copy()
            msg=str(r.message)
        vmin=vol_gradient(C,loww)[0]
        # Independent verification of exact budget and restricted simplex.
        if not validate_weight(loww,a) or abs(trade(c,clean_weight(loww,a),fee)[1]-T)>TTOL:
            loww=V[int(np.argmin(vf))].copy();minok=False;msg="minimum numerical residual"
            vmin=vol_gradient(C,loww)[0]
        certified=certified and minok
        cells.append(dict(buy=buy,mass=mass,lower=lo,upper=hi,eq=eq,target=target,V=V,
           loww=loww,highw=hiw,low=float(vmin),high=vmax,min_solver_success=minok,solver_message=msg))
    return cells,certified

def merge_intervals(cells):
    pairs=sorted((z["low"],z["high"]) for z in cells)
    out=[]
    for lo,hi in pairs:
        if out and lo<=out[-1][1]+1e-12:out[-1][1]=max(out[-1][1],hi)
        else:out.append([float(lo),float(hi)])
    return out

def risk_level_from_cells(cells,target):
    if not cells:return None
    return min((float(np.clip(target,z["low"],z["high"])) for z in cells),key=lambda x:abs(x-target))

def intersect_risk_levels(one,two,target):
    vals=[]
    for x in one:
        for y in two:
            lo=max(x["low"],y["low"]);hi=min(x["high"],y["high"])
            if lo<=hi+VTOL:vals.append(float(np.clip(target,lo,hi)))
    return min(vals,key=lambda x:abs(x-target)) if vals else None

def match_vol_cells(current,a,fee,T,C,cells,preferred,target,certified):
    """Match requested risk on exact turnover union of sign cells; otherwise nearest risk."""
    value=risk_level_from_cells(cells,target)
    if value is None:raise RuntimeError("no turnover sign cells")
    vf=lambda w:vol_gradient(C,w)[0]
    candidates=[]
    for z in cells:
        if value<z["low"]-VTOL or value>z["high"]+VTOL:continue
        b=z["buy"];x=np.empty(N-1)
        x[b]=project_group(preferred[:-1][b],z["lower"][b],z["upper"][b],z["mass"])
        x[~b]=project_group(preferred[:-1][~b],z["lower"][~b],z["upper"][~b],a-z["mass"])
        center=np.r_[x,1-a];v=vf(center)
        endpoint=z["loww"] if v>value else z["highw"]
        e=vf(endpoint)
        if abs(v-value)<=VTOL/10:w=center
        elif abs(e-value)<=VTOL/10:w=endpoint.copy()
        elif (v-value)*(e-value)<0:
            lam=brentq(lambda t:vf(center+t*(endpoint-center))-value,0.,1.,xtol=1e-13)
            w=center+lam*(endpoint-center)
        else:
            # On near-overlap boundary use the closest certified endpoint only.
            w=min((center,endpoint,z["loww"],z["highw"]),key=lambda w:abs(vf(w)-value))
        try:w=clean_weight(w,a)
        except ValueError:continue
        if abs(trade(current,w,fee)[1]-T)<=TTOL and abs(vf(w)-value)<=VTOL:candidates.append((w,z))
    if not candidates:
        raise RuntimeError("no feasible exact-turnover variance root")
    candidates.sort(key=lambda q:np.sum((q[0]-preferred)**2));best=candidates[0][0].copy();refined=False
    scale=max(value,.005)
    for w,z in candidates[:3]:
        cash=1-a;eq=z["eq"];rhs=z["target"];bounds=list(zip(z["lower"],z["upper"]))
        cons=[{"type":"eq","fun":lambda x:eq@x-rhs,"jac":lambda x:eq},
              {"type":"eq","fun":lambda x:(vol_gradient(C,np.r_[x,cash])[0]-value)/scale,
               "jac":lambda x:vol_gradient(C,np.r_[x,cash])[1][:-1]/scale}]
        r=minimize(lambda x:(.5*np.sum((x-preferred[:-1])**2),x-preferred[:-1]),w[:-1],jac=True,
            method="SLSQP",bounds=bounds,constraints=cons,options={"ftol":1e-11,"maxiter":160})
        if r.success:
            try:ww=clean_weight(np.r_[r.x,cash],a)
            except ValueError:continue
            if abs(trade(current,ww,fee)[1]-T)<=TTOL and abs(vf(ww)-value)<=VTOL and np.sum((ww-preferred)**2)<=np.sum((best-preferred)**2)+1e-12:
                best=ww;refined=True
    actual=vf(best);s,t=trade(current,best,fee)
    exact=abs(actual-target)<=VTOL and abs(t-T)<=TTOL
    return best,dict(target_vol=target,selected_vol=value,actual_vol=actual,
        vol_error=actual-target,variance_error=actual**2-target**2,selected_vol_error=actual-value,
        selected_turnover=T,actual_turnover=t,turnover_error=t-T,matched=bool(exact),
        risk_region_min=min(z["low"] for z in cells),risk_region_max=max(z["high"] for z in cells),
        risk_region_intervals=json.dumps(merge_intervals(cells)),
        sign_cells=len(cells),minimum_solver_certified=certified,closest_uniform_refined=refined,
        feasibility_status="exact" if exact else ("certified_outside_union" if certified else "minimum_solver_uncertain"),
        self_financing_error=abs(s+fee*t-1))

def joint_original(current,a,fee,desired,C,preferred,target_vol,V):
    interval=turnover_interval(current,a,fee,V);T=float(np.clip(desired,interval[1],interval[3]))
    cells,cert=variance_cells(current,a,fee,T,C)
    if not cells:
        # Explicit best feasible turnover-only fallback, no success assertion.
        w,td=turnover_match(current,a,fee,desired,preferred,V,interval)
        return w,dict(td,target_vol=target_vol,actual_vol=vol_gradient(C,w)[0],vol_error=vol_gradient(C,w)[0]-target_vol,
            matched=False,feasibility_status="no_joint_cell",minimum_solver_certified=False)
    try:w,d=match_vol_cells(current,a,fee,T,C,cells,preferred,target_vol,cert)
    except RuntimeError:
        w,td=turnover_match(current,a,fee,desired,preferred,V,interval)
        return w,dict(td,target_vol=target_vol,actual_vol=vol_gradient(C,w)[0],vol_error=vol_gradient(C,w)[0]-target_vol,
            matched=False,feasibility_status="no_joint_root",minimum_solver_certified=cert)
    d.update(requested_turnover=desired,turnover_error=d["actual_turnover"]-desired,feasible_min=interval[1],feasible_max=interval[3])
    d["matched"]=bool(d["matched"] and abs(d["turnover_error"])<=TTOL)
    if abs(T-desired)>TTOL:d["feasibility_status"]="requested_turnover_outside_interval"
    return w,d

def run_path(close,cohorts,weights,refname,label,fee):
    cur=np.r_[np.zeros(N-1),1.];nav=1.;local=[];returns=[];turns=[]
    for c,w in zip(cohorts,weights):
        cur,nav,r,t=advance(close,c,label,refname,fee,w,cur,nav,local);returns.append(r);turns.append(t)
    if len(local)!=231:raise RuntimeError("unexpected evaluation window")
    return local,returns,turns

def flatten(w,prefix="weight_"):return {prefix+t:float(w[i]) for i,t in enumerate(ASSETS)}
def risk_fields(c,w,ref):
    R,p,C=c["R"],c["p"],c["C"];v=vol_gradient(C,w)[0];vr=vol_gradient(C,ref)[0]
    return dict(reference_vol=vr,comparator_vol=v,reference_variance=vr**2,comparator_variance=v**2,
      variance_error=v*v-vr*vr,reference_cvar=cvar_gradient(R,p,ref)[0],comparator_cvar=cvar_gradient(R,p,w)[0],
      reference_risky=float(ref[:-1].sum()),comparator_risky=float(w[:-1].sum()),
      exposure_error=float(w[:-1].sum()-ref[:-1].sum()),max_cap_violation=float(max(0,np.max(w[:-1])-CAP,-np.min(w))),
      simplex_error=abs(float(w.sum())-1),l1_reference_difference=float(np.abs(w-ref).sum()))
def finish_diag(d,c,base,fee,refname,label,rr,rb,tr,tb,w,ref):
    return dict(d,date=c["date"],execution=str(c["execution"].date()),reference_policy=refname,
       uniform_policy=base,comparator=label,fee=fee,reference_period_return=rr,comparator_period_return=rb,
       reference_turnover=tr,comparator_turnover=tb,**risk_fields(c,w,ref),**flatten(w),**flatten(ref,"reference_weight_"))
def compare(refname,base,label,fee,ref,cmp,ds,kind):
    row=comparison(refname,label,fee,ref,cmp,ds,[],kind);row["uniform_policy"]=base
    for key,path in (("reference",ref),("comparator",cmp)):
        z=pd.DataFrame(path)
        row[key+"_cumulative_cost_relative_initial"]=float(np.r_[1.,z.nav.to_numpy()[:-1]]@z.transaction_cost.to_numpy())
    if "vol_error" in ds[0]:
        row["max_abs_vol_error"]=max(abs(d["vol_error"]) for d in ds)
        row["max_abs_turnover_error"]=max(abs(d.get("turnover_error",0.)) for d in ds)
    return row

def common_pair(cr,cb,a,fee,C,ref,center,V,joint=False):
    ir=turnover_interval(cr,a,fee,V);ib=turnover_interval(cb,a,fee,V)
    lo=max(ir[1],ib[1]);hi=min(ir[3],ib[3]);desired=trade(cr,ref,fee)[1];commonT=lo<=hi+TTOL
    level=float(np.clip(desired,lo,hi)) if commonT else desired
    wr,dr=turnover_match(cr,a,fee,level,ref,V,ir);wb,db=turnover_match(cb,a,fee,level,center,V,ib)
    commonV=False;certified=False;requested_v=vol_gradient(C,ref)[0];selected_v=None;reason="not_requested"
    rset=[];bset=[]
    if joint and commonT:
        rset,rc=variance_cells(cr,a,fee,level,C);bset,bc=variance_cells(cb,a,fee,level,C)
        certified=rc and bc
        selected_v=intersect_risk_levels(rset,bset,requested_v)
        if selected_v is not None:
            try:
                wr,dr=match_vol_cells(cr,a,fee,level,C,rset,ref,selected_v,rc)
                wb,db=match_vol_cells(cb,a,fee,level,C,bset,center,selected_v,bc)
                commonV=True;reason="exact_joint_common"
            except RuntimeError:reason="uncertified_root_failure"
        else:reason="no_overlap_at_selected_shared_turnover" if certified else "uncertified_minimum"
    tr=trade(cr,wr,fee)[1];tb=trade(cb,wb,fee)[1];vr=vol_gradient(C,wr)[0];vb=vol_gradient(C,wb)[0]
    exact=commonT and abs(tr-tb)<=TTOL and (not joint or commonV and abs(vr-vb)<=VTOL)
    return wr,wb,dict(requested_turnover=desired,selected_turnover=level,turnover_error=tb-tr,
       target_vol=requested_v,selected_vol=selected_v,actual_vol=vb,vol_error=vb-vr,
       matched=bool(exact),common_turnover_feasible=commonT,common_risk_feasible=commonV if joint else None,
       minimum_solver_certified=certified if joint else None,common_min=lo,common_max=hi,
       reference_feasible_min=ir[1],reference_feasible_max=ir[3],comparator_feasible_min=ib[1],comparator_feasible_max=ib[3],
       target_adjustment_l1=float(np.abs(wr-ref).sum()),feasibility_status=reason if joint else ("exact" if exact else "no_common_turnover"),
       reference_risk_adjustment=vr-requested_v,
       reference_risk_intervals=json.dumps(merge_intervals(rset)),comparator_risk_intervals=json.dumps(merge_intervals(bset)),
       reference_sign_cells=len(rset),comparator_sign_cells=len(bset))

def matched_bootstrap(rd,td,block=3,n_boot=4000,seed=7106):
    """Paired date-block means; incomplete control paths are not relinked."""
    groups=["reference_policy","uniform_policy","comparator","fee"]
    d=pd.concat([rd,td],ignore_index=True)
    out=[]
    for key,g in d.groupby(groups):
        g=g.sort_values("date");x=(g.comparator_period_return-g.reference_period_return).to_numpy()
        good=g.matched.astype(bool).to_numpy();n=len(x);row=dict(zip(groups,key),n=n,matched_dates=int(good.sum()),block=block)
        if n!=11 or not good.all():
            out.append(dict(row,status="blocked_nonexact_or_incomplete",paired_mean=np.nan,ci_lo=np.nan,ci_hi=np.nan,p_raw=np.nan));continue
        rng=np.random.default_rng(seed);nb=int(np.ceil(n/block))
        idx=(rng.integers(n,size=(n_boot,nb,1))+np.arange(block)[None,None,:])%n
        samples=x[idx.reshape(n_boot,-1)[:,:n]].mean(axis=1);mean=float(x.mean())
        pv=(1+np.sum(np.abs(samples-mean)>=abs(mean)))/(n_boot+1)
        out.append(dict(row,status="exploratory_exact_controls",paired_mean=mean,ci_lo=float(np.quantile(samples,.025)),
          ci_hi=float(np.quantile(samples,.975)),p_raw=float(pv)))
    r=pd.DataFrame(out);r["p_holm"]=np.nan
    for fee,g in r.dropna(subset=["p_raw"]).groupby("fee"):
        order=g.sort_values("p_raw");r.loc[order.index,"p_holm"]=np.minimum(1,np.maximum.accumulate(order.p_raw.to_numpy()*np.arange(len(order),0,-1)))
    return r

def reproduction_check(daily,policies,out=OUT):
    path=out/"portfolio_daily_returns.csv"
    if not path.exists():
        return pd.DataFrame([dict(status="root_daily_not_yet_available")])
    root=pd.read_csv(path,usecols=["policy","fee","date","nav","turnover"])
    rows=[]
    labels=[(policies[0],"OriginalInformationERB")]+[(p,p+"__OriginalUniform_fixed_exposure") for p in policies[1:]]
    for name,label in labels:
        x=root[root.policy==name];y=daily[daily.policy==label]
        z=x.merge(y,on=["fee","date"],validate="one_to_one",suffixes=("_root","_matched"))
        nav=float(np.abs(z.nav_root-z.nav_matched).max());turn=float(np.abs(z.turnover_root-z.turnover_matched).max())
        ok=len(z)==len(x)==len(y)==924 and nav<1e-8 and turn<1e-8
        rows.append(dict(policy=name,status="exact_reproduced" if ok else "mismatch",rows=len(z),
            max_nav_difference=nav,max_turnover_difference=turn))
        if not ok:raise RuntimeError("Stage6 original path mismatch "+name)
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--targets",type=Path,default=OUT/"target_weights.csv")
    ap.add_argument("--information-policy",default=DEFAULT_INFO);ap.add_argument("--uniform-rp-policy",default=DEFAULT_RP)
    ap.add_argument("--uniform-erb-policy",default=DEFAULT_ERB);args=ap.parse_args()
    names=(args.information_policy,args.uniform_rp_policy,args.uniform_erb_policy)
    close,cohorts=load_cohorts();table=target_table(args.targets,cohorts,names)
    OUT.mkdir(exist_ok=True);exp=OUT/"Exp71";exp.mkdir(exist_ok=True)
    V=vertices(A);refs=[table[(names[0],c["date"])] for c in cohorts]
    static={};riskrows=[];turrows=[];rd=[];td=[];paths=[]
    for j,c in enumerate(cohorts):
        ref=refs[j];C,R,p=c["C"],c["R"],c["p"]
        mins={kind:min_risk(kind,R,p,C,A,exposure_ew(A),ref) for kind in ("vol","cvar")}
        for base in names[1:]:
            u=table[(base,c["date"])]
            matches={"OriginalUniform_fixed_exposure":(u,dict(metric="exposure",target_metric=A,actual_metric=float(u[:-1].sum()),matched=True,match_error=float(u[:-1].sum()-A)))}
            for kind in ("vol","cvar"):
                w,d=risk_match(kind,R,p,C,ref,A,u,V,mins[kind])
                d["closest_uniform_solver_success"]=d.pop("closest_ew_solver_success")
                matches["Exact"+kind.upper()+"_FixedExposure"]=(w,d)
            matches["JointVolCVaRUpperBudget"]=joint_budget(R,p,C,ref,A,u)
            for method,pair in matches.items():static[j,base,method]=pair
        print("risk matches",c["date"],flush=True)
    methods=[k[2] for k in static if k[0]==0 and k[1]==names[1]]
    start=np.r_[np.zeros(N-1),1.]
    for fee in FEES:
        orig,orig_returns,orig_turns=run_path(close,cohorts,refs,names[0],"OriginalInformationERB",fee);paths+=orig
        for base in names[1:]:
            for method in methods:
                ws=[static[j,base,method][0] for j in range(len(cohorts))]
                path,returns,turns=run_path(close,cohorts,ws,names[0],base+"__"+method,fee);paths+=path;ds=[]
                for j,c in enumerate(cohorts):
                    d=static[j,base,method][1];w=ws[j]
                    ds.append(finish_diag(d,c,base,fee,names[0],method,orig_returns[j],returns[j],orig_turns[j],turns[j],w,refs[j]))
                rd+=ds;riskrows.append(compare(names[0],base,method,fee,orig,path,ds,ds[0]["metric"]))
            # Independent drift states; exact trade() not target weight L1.
            for joint in (False,True):
                label="OriginalJointVolTurnoverMatched" if joint else "OriginalTurnoverMatched"
                cur=start.copy();nav=1.;local=[];ds=[]
                for j,c in enumerate(cohorts):
                    ref=refs[j];u=table[(base,c["date"])];desired=orig_turns[j]
                    if joint:w,d=joint_original(cur,A,fee,desired,c["C"],u,vol_gradient(c["C"],ref)[0],V)
                    else:w,d=turnover_match(cur,A,fee,desired,u,V)
                    cur,nav,r,t=advance(close,c,base+"__"+label,names[0],fee,w,cur,nav,local)
                    ds.append(finish_diag(d,c,base,fee,names[0],label,orig_returns[j],r,desired,t,w,ref))
                paths+=local;td+=ds;turrows.append(compare(names[0],base,label,fee,orig,local,ds,"joint volatility+turnover+exposure" if joint else "turnover+exposure"))
                # Re-compare in shared feasible region; both sides can be adjusted.
                label="CommonJointVolTurnoverMatched" if joint else "CommonTurnoverMatched"
                cr=start.copy();cb=start.copy();nr=nb=1.;rp=[];bp=[];ds=[]
                for j,c in enumerate(cohorts):
                    ref=refs[j];u=table[(base,c["date"])]
                    wr,wb,d=common_pair(cr,cb,A,fee,c["C"],ref,u,V,joint)
                    cr,nr,rr,tr=advance(close,c,base+"__"+label+"__AdjustedInfo",names[0],fee,wr,cr,nr,rp)
                    cb,nb,rb,tb=advance(close,c,base+"__"+label,names[0],fee,wb,cb,nb,bp)
                    ds.append(finish_diag(d,c,base,fee,names[0],label,rr,rb,tr,tb,wb,wr))
                paths+=rp+bp;td+=ds;turrows.append(compare(names[0],base,label,fee,rp,bp,ds,"joint adjusted pair" if joint else "turnover adjusted pair"))
                print("turnover matches",base.split("|")[0],fee,"joint" if joint else "turnover",flush=True)
    risk=pd.DataFrame(riskrows);turn=pd.DataFrame(turrows);rdiag=pd.DataFrame(rd);tdiag=pd.DataFrame(td);daily=pd.DataFrame(paths)
    for name,d in (("risk_matched_comparison",risk),("turnover_matched_comparison",turn),("risk_match_diagnostics",rdiag),("turnover_match_diagnostics",tdiag),("exp71_daily_paths",daily),("exp71_paired_bootstrap",matched_bootstrap(rdiag,tdiag))):
        d.to_csv(OUT/f"{name}.csv",index=False);d.to_csv(exp/f"{name}.csv",index=False)
    replay=reproduction_check(daily,names)
    replay.to_csv(OUT/"exp71_reproduction_check.csv",index=False);replay.to_csv(exp/"exp71_reproduction_check.csv",index=False)
    write_report(exp,risk,turn,rdiag,tdiag,daily)
    print(risk[np.isclose(risk.fee,.001)][["uniform_policy","comparator","matched_periods","period_return_difference"]].to_string(index=False),flush=True)
    print(turn[np.isclose(turn.fee,.001)][["uniform_policy","comparator","matched_periods","period_return_difference"]].to_string(index=False),flush=True)

def write_report(exp,risk,turn,rd,td,daily):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(15,8),sharex=True)
    bases=list(risk.uniform_policy.unique())
    for i,base in enumerate(bases):
        x=daily[np.isclose(daily.fee,.001)]
        for lab in ("OriginalInformationERB",base+"__OriginalUniform_fixed_exposure",base+"__ExactVOL_FixedExposure",
                    base+"__ExactCVAR_FixedExposure",base+"__OriginalTurnoverMatched",base+"__OriginalJointVolTurnoverMatched",
                    base+"__CommonJointVolTurnoverMatched",base+"__CommonJointVolTurnoverMatched__AdjustedInfo"):
            y=x[x.policy==lab];name=lab.split("__")[-1]
            if not len(y):continue
            ax=axes[0,i] if name in ("OriginalInformationERB","OriginalUniform_fixed_exposure","ExactVOL_FixedExposure","ExactCVAR_FixedExposure") else axes[1,i]
            ax.plot(pd.to_datetime(y.date),y.nav,label=name)
            if name=="OriginalInformationERB":axes[1,i].plot(pd.to_datetime(y.date),y.nav,label=name)
        axes[0,i].set_title(base.split("|")[0]+": risk controls");axes[1,i].set_title("turnover/joint controls")
        for ax in axes[:,i]:ax.legend(fontsize=7);ax.grid(alpha=.25);ax.axhline(1,color="gray",lw=.6)
    fig.autofmt_xdate();fig.tight_layout();fig.savefig(exp/"matched_nav.png",dpi=140);plt.close(fig)
    report=["# Exp71: exact risk and turnover matching","",
      "Representative predeclared defensive CG-KL quantile rank, eta=1 information ERB versus uniform RP and uniform ERB, all fixed risky exposure 6/7. Same 11 cached Stage4 P cohorts, 4096 Gaussian rank paths seed702 and 231 actual next-close daily returns. Targets frozen across all four fee rates; SGOV and risky traded dollars included in exact self-financing equation. This is an exploratory, previously observed pilot, not independent OOS.",
      "",f"Tolerances: exposure {WTOL:g}; horizon vol {VTOL:g} (equivalently exact variance), loss 5% CVaR {CTOL:g}; traded-dollar L1 {TTOL:g}. Separate exposure+volatility, exposure+CVaR and exposure+turnover comparisons, plus simultaneous exposure+volatility+turnover. Joint vol/CVaR upper budget is not equality. All risk evaluated under P (not option-tilted distribution).",
      "Exact turnover sign cells use s=1-fee*T, fixed cash, bounds by buys/sells, exact total risky buy and sell weights. For each sign cell, convex variance minimum via SLSQP and vertex maximum provide a continuous feasible volatility interval; roots then local closest-uniform refinement. If target is not in union, nearest feasible risk retained with explicit mismatch; failed minimum prevents global infeasibility certificate. Common-feasible pairs adjust each target as required at a shared turnover; a no-overlap result is only at that selected turnover, not every potential turnover. No global closest-uniform KKT certificate claimed. Degenerate controls and failures remain in diagnostics.",
      "", "## 10bp results (uniform comparator minus information reference)",""]
    for d in (risk,turn):
        for r in d[np.isclose(d.fee,.001)].itertuples():
            report.append(f"- {r.uniform_policy.split('|')[0]} / {r.comparator}: {r.matched_periods}/{r.periods} controls ({r.status}), ref return {r.reference_period_return:+.4%}; comparator {r.comparator_period_return:+.4%}; difference {r.period_return_difference:+.4%}; Sharpe difference {r.sharpe_difference:+.4f}.")
    joint=td[td.comparator.str.contains("Joint")];unmatched=joint[~joint.matched.astype(bool)]
    report+=["","## Numerical audit",
      f"- Across all fees, risk fixed-exposure residual {rd.exposure_error.abs().max():.3g}; volatility equality {rd.loc[rd.comparator=='ExactVOL_FixedExposure','match_error'].abs().max():.3g}; CVaR equality {rd.loc[rd.comparator=='ExactCVAR_FixedExposure','match_error'].abs().max():.3g}.",
      f"- Joint exposure-vol-turnover residuals: volatility {joint.vol_error.abs().max():.3g}, turnover {joint.turnover_error.abs().max():.3g}; total unmatched joint rows {len(unmatched)}. Common-adjusted reference target L1 max {td.target_adjustment_l1.max():.3g}.",
      f"- Joint sign-cell minimum certificates absent on {int(joint.minimum_solver_certified.eq(False).sum())}/{len(joint)} joint rows; actual selected root residuals independently tested irrespective of minimum certification.",
      "","All fees, per-date feasible interval unions, exact/approximate flags, actual target distances and next-close NAV paths are saved. Paired circular date-block bootstrap (block 3, 4000 replicates, Holm across exact groups per fee) is exploratory only; nonexact/incomplete paths are not relinked for exact-control inference. Common-adjusted reference paths are separate from unmodified info ERB; approximate rows do not establish exact control. Exact matches do not imply causal option value or robust future performance."]
    (exp/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
if __name__=="__main__":main()
