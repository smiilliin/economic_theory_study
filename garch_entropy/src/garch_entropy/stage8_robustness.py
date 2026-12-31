"""Exp108 frozen Stage8 input sensitivity, local cached research only."""
import os
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]="1"
from pathlib import Path
from copy import deepcopy
import json,time
import numpy as np
import pandas as pd
from .stage8_common import OUT,OLD6,OLD7,ASSETS,SYMS,load_contexts
from .stage6_signals import build_signal_data,budget_for_date
from .stage5_budget import _signal_from_frame
from .stage6_matrix import spec,target,CACHE
from .stage7_allocate import allocate,covariance_calibrate
from .stage3_physical import joint_marginal_scenarios
from .stage3_q import _hard
from .stage3_portfolio import trade

OLD4=Path("research_results_stage4")
EQ=np.full(6,1/6)
CAP=.30
MODEL6={"B0":"M0_EW","B1":"M1_MinVar","B2":"M2_RP","B3":"CVaR_convex",
        "M1":"M1_MinVar","M2":"M4_ERB","C2":"M4_RP"}
MODEL7={"M3":"A2","M4":"A4"}
MODEL_IDS=tuple(MODEL6)+tuple(MODEL7)
OPTIONS={"M2","C2","M3","M4"}
RATIO={"M3","M4"}
BUDGET={"M2","C2"}
EPS=1e-12

def ordered(table,date):
    x=table[table.date.eq(date)].set_index("ticker").loc[SYMS]
    return x
def covariance(R,p):
    x=R[:,:6];a=x-p@x
    return (a*p[:,None]).T@a
def as_context(c,R):
    if not np.isfinite(R).all() or np.min(R)<=-1:
        raise ValueError("perturbed simple-return support violation; no clipping")
    S=covariance(R,c["p"])
    if np.linalg.eigvalsh(S).min()<-1e-10:raise ValueError("non-PSD")
    return dict(c,R=R,Sigma=S)
def psd_root(S,inverse=False):
    l,u=np.linalg.eigh(S)
    if np.min(l)<=EPS:raise ValueError("positive definite required for exact whitening")
    d=1/np.sqrt(l) if inverse else np.sqrt(l)
    return (u*d)@u.T
def variance_shock(c,size,cross=False):
    R=c["R"].copy();x=R[:,:6];mu=c["p"]@x
    v=np.array([1+size,1-size]*3) if cross else np.full(6,1+size)
    R[:,:6]=mu+(x-mu)*np.sqrt(v)
    return as_context(c,R)
def correlation_shock(c,size):
    S=c["Sigma"];T=(1-size)*S+size*np.diag(np.diag(S))
    R=c["R"].copy();x=R[:,:6];mu=c["p"]@x
    R[:,:6]=mu+(x-mu)@psd_root(S,True)@psd_root(T)
    out=as_context(c,R)
    assert np.max(np.abs(out["Sigma"]-T))<1e-10
    return out
def mc_shock(c,cal,date,seed):
    obs=ordered(cal,date);factors=np.exp(obs.dividend_yield_proxy.to_numpy()*obs["T"].to_numpy())
    marg=[(f.state.to_numpy()*a,f.P.to_numpy()) for f,a in zip(c["frames"],factors)]
    R,p,_=joint_marginal_scenarios(marg,c["h"],horizon=c["D"],paths=4096,seed=seed,cash_return=c["R"][0,-1])
    assert np.array_equal(p,c["p"])
    return as_context(c,R)
def frozen_ratios(date,raw,coef,history):
    """Fixed as-of slope/intercept/scaler. Missing/warmup uses stored R1_qlike baseline log."""
    h=ordered(history,date);v=np.exp(h.baseline_log.to_numpy(float))
    g=coef[coef.date.eq(date)]
    f=g[g.coefficient.eq("down_prob_diff")]
    a=g[g.coefficient.eq("intercept")]
    if len(a)==1 and len(f)==1 and bool(f.fit_success.iloc[0]):
        b=float(f.beta.iloc[0]);mu=float(f.train_mean.iloc[0]);sd=float(f.train_std.iloc[0])
        mask=np.isfinite(raw)
        v[mask]=np.exp(float(a.beta.iloc[0])+b*(raw[mask]-mu)/sd)
    if not np.isfinite(v).all() or np.any(v<=0):raise ValueError("invalid risk multiplier")
    return v
def date_inputs(data,date,coef,history):
    raw=np.asarray([r["down_prob_diff"] for r in data[date]],float)
    b,_=budget_for_date(date,data=data)
    m=frozen_ratios(date,raw,coef,history)
    ref=ordered(history,date).multiplier.to_numpy(float)
    if np.max(abs(m-ref))>1e-10:raise ValueError("frozen multiplier parity failure")
    return b,m
def signals_shock(data,date,scale=None,drop=None,updates=None):
    """Leave every earlier observation fixed, modify only current raw inputs."""
    d=dict(data);d[date]=deepcopy(data[date])
    if scale is not None:
        for r in d[date]:
            for key in ("cg_kl_quantile","down_prob_diff"):
                if np.isfinite(r[key]):r[key]*=scale
    if drop is not None:
        d[date][drop]["q_available"]=False
        for key in ("cg_kl_quantile","down_prob_diff"):d[date][drop][key]=np.nan
    if updates is not None:
        for j,values in updates.items():
            for key,val in values.items():d[date][j][key]=val
    return d
def signal_inputs(data,date,coef,history):
    b,_=budget_for_date(date,data=data)
    raw=np.asarray([r["down_prob_diff"] if r["q_available"] else np.nan for r in data[date]],float)
    return b,frozen_ratios(date,raw,coef,history)

def q_perturbations(c,cal,date):
    """Refits using same selected, jointly corrected European quote intervals.
    Keep original P as comparison and unchanged P scenarios. Embed trimmed Q back
    onto original grid; original P signal reference unchanged.
    """
    rows=ordered(cal,date)
    for kind,size in [("Q_floor_mix",1e-5),("Q_floor_mix",1e-3),("Q_support_trim",.05),
                      ("Q_quote_interval",.5),("Q_quote_interval",.8)]:
        rng=np.random.default_rng(8108+int(size*100000))
        updates={};diag=[]
        for j,(ticker,f) in enumerate(zip(SYMS,c["frames"])):
            if "Q" not in f:continue
            s=f.state.to_numpy();p=f.P.to_numpy();r=rows.loc[ticker]
            fit=pd.read_csv(c["folder"]/(ticker+"_fit.csv"))
            k=fit.strike_rel.to_numpy();bid=fit.euro_bid.to_numpy();ask=fit.euro_ask.to_numpy()
            mask=np.ones(len(s),bool);p0=p.copy()
            if kind=="Q_floor_mix":p0=(1-size)*p+size/len(p)
            if kind=="Q_support_trim":
                lo=s.min()+(1-s.min())*size;hi=s.max()-(s.max()-1)*size
                mask=(s>=lo)&(s<=hi)
                p0=p0[mask];p0/=p0.sum()
            if kind=="Q_quote_interval":
                width=ask-bid;lo=bid+rng.uniform(0,1-size,len(bid))*width
                bid=lo;ask=lo+size*width
            discount=np.exp(-float(r.rate_cc)*float(r["T"]))
            q,z,_=_hard(s[mask],p0,k,fit.kind.to_numpy(),bid,ask,float(r.carry_forward),discount)
            info=None
            if q is not None:
                qfull=np.zeros(len(s));qfull[mask]=q
                ff=pd.DataFrame(dict(state=s,P=p,Q=qfull))
                info=_signal_from_frame(ff,discount)
                if info is not None:
                    updates[j]={key:float(info[key]) for key in ("cg_kl_quantile","down_prob_diff")}
            ok=q is not None and info is not None
            diag.append(dict(date=date,ticker=ticker,perturbation=kind,magnitude=size,success=ok,
                             error=str(z.get("error","")),forward_error=z.get("forward_error"),
                             max_spread_violation=z.get("max_spread_violation"),retained_nodes=int(mask.sum()),
                             cg_kl_quantile=updates.get(j,{}).get("cg_kl_quantile"),
                             down_prob_diff=updates.get(j,{}).get("down_prob_diff")))
        yield kind,size,updates,diag

def rc(S,w):
    v=w[:-1]
    return v*(S@v)/(v@S@v) if v@S@v>EPS else np.full(6,np.nan)
def solve(c,model,ex,b,m,current):
    """Exact frozen stage-specific solver, no cached cross-perturbations."""
    t=time.perf_counter()
    try:
        if model in MODEL6:
            CACHE.clear()
            k=MODEL6[model]
            s=spec(k,ex,metric="cg_kl_quantile" if model in BUDGET else "uniform",
                   eta=1. if model in BUDGET else 0.,centered=True)
            w,d=target(c,0,s,b if model in BUDGET else EQ,current)
        else:
            w,d=allocate(c["R"],c["p"],m,MODEL7[model],outer=ex,horizon=c["D"],cap=CAP)
        w=np.asarray(w,float)
        if not d.get("success",True) or np.min(w)<-1e-8 or np.max(w[:-1])>CAP+1e-8 or abs(w.sum()-1)>1e-8:
            raise RuntimeError("solver/cap/simplex failure")
        return w,d,"",time.perf_counter()-t
    except Exception as e:
        return None,{},type(e).__name__+": "+str(e),time.perf_counter()-t

def prior_weights(manifest):
    old={}
    for stage,path in [(6,OLD6),(7,OLD7)]:
        names={v["policy"]:k for k,v in manifest["models"].items() if v["stage"]==stage}
        df=pd.read_csv(path/"target_weights.csv",low_memory=False)
        for _,r in df[df.policy.isin(names)].iterrows():
            old[names[r.policy],r.date]=r
    return old

def run():
    manifest=json.loads((OUT/"frozen_model_manifest.json").read_text(encoding="utf8"))
    assert manifest["cap"]==CAP
    close,ctx=load_contexts();data=build_signal_data(ctx)
    old=prior_weights(manifest);cal=pd.read_csv(OLD4/"calibration.csv")
    coef=pd.read_csv(OLD7/"calibration_coefficients_history.csv")
    coef=coef[coef.model.eq("R3_down_qlike")]
    hist=pd.read_csv(OLD7/"variance_calibration_history.csv")
    hist=hist[hist.model.eq("R3_down_qlike")]
    records=[];qdiag=[];replay=[];past={}
    for i,c in enumerate(ctx):
        date=str(c["date"].date());b,m=date_inputs(data,date,coef,hist)
        base={};anchors={}
        for model in MODEL_IDS:
            for ex in ([manifest["models"][model]["outer"],"fixed67"] if model=="M1" else [manifest["models"][model]["outer"]]):
                key=(model,ex);cur=np.r_[np.zeros(6),1.]
                if key in past:
                    w0,last_ex=past[key]
                    cur=w0*close.loc[c["date"],ASSETS].to_numpy()/close.loc[last_ex,ASSETS].to_numpy()
                    cur/=cur.sum()
                anchors[key]=cur
                a=solve(c,model,ex,b,m,cur);base[key]=a
                if a[0] is not None:past[key]=(a[0],c["execution"])
                if ex==manifest["models"][model]["outer"]:
                    ow=old[model,date][ASSETS].to_numpy(float)
                    replay.append(dict(date=date,model=model,exposure=ex,success=a[0] is not None,
                                       error=a[2],prior_L1=float(np.abs(a[0]-ow).sum()) if a[0] is not None else np.nan))
        def pair(kind,size,cc=c,bb=b,mm=m,changed="all",drop="",scenario_error=""):
            for (model,ex),a in base.items():
                w0,d0,e0,t0=a;cur=anchors[model,ex]
                needs=(changed=="all" or changed=="option" and model in OPTIONS or changed=="ratio" and model in RATIO)
                if scenario_error and needs:
                    w1,d1,e1,t1=None,{},scenario_error,0.
                elif needs:
                    w1,d1,e1,t1=solve(cc,model,ex,bb,mm,cur)
                else:w1,d1,e1,t1=a
                C0=c["Sigma"];C1=cc["Sigma"]
                S0=covariance_calibrate(C0,m) if model in RATIO else C0
                S1=covariance_calibrate(C1,mm) if model in RATIO else C1
                rec=dict(date=date,model=model,exposure_policy=ex,perturbation=kind,magnitude=size,
                    dropped_ticker=drop,Q_coverage=c["coverage"],success=w0 is not None and w1 is not None,
                    base_error=e0,perturbed_error=e1,base_seconds=t0,perturbed_seconds=t1,
                    solver_reused=not needs,cap=CAP,min_cov_eigenvalue=float(np.linalg.eigvalsh(S1).min()),
                    covariance_rel_fro=float(np.linalg.norm(S1-S0)/max(np.linalg.norm(S0),EPS)),
                    base_ratio_min=float(m.min()),base_ratio_max=float(m.max()),
                    perturbed_ratio_min=float(mm.min()),perturbed_ratio_max=float(mm.max()),
                    budget_L1=float(np.abs(bb-b).sum()) if model in BUDGET else 0.)
                if rec["success"]:
                    d=w1-w0;v0=rc(S0,w0);v1=rc(S1,w1);v1_original=rc(C0,w1)
                    _,turn0=trade(cur,w0,.001);_,turn1=trade(cur,w1,.001)
                    rec.update(weight_L1=float(np.abs(d).sum()),weight_L2=float(np.linalg.norm(d)),
                        max_weight_change=float(np.abs(d).max()),exposure_base=float(w0[:-1].sum()),
                        exposure_perturbed=float(w1[:-1].sum()),RC_L1=float(np.abs(v1-v0).sum()),
                        RC_original_L1=float(np.abs(v1_original-rc(C0,w0)).sum()),
                        turnover_base=turn0,turnover_perturbed=turn1,turnover_change=turn1-turn0,
                        cap_active_base=int(np.sum(w0[:-1]>=CAP-1e-6)),
                        cap_active_perturbed=int(np.sum(w1[:-1]>=CAP-1e-6)),
                        base_kkt=d0.get("kkt_residual"),perturbed_kkt=d1.get("kkt_residual"),
                        outer_error_base=d0.get("outer_error"),outer_error_perturbed=d1.get("outer_error"))
                    if model=="B3":
                        cc0=np.asarray(d0.get("sleeve_risk_contributions",np.full(6,np.nan)))
                        cc1=np.asarray(d1.get("sleeve_risk_contributions",np.full(6,np.nan)))
                        rec["CVaR_RC_L1"]=float(np.abs(cc1-cc0).sum())
                    for j,t in enumerate(ASSETS):
                        rec["base_"+t]=w0[j];rec["perturbed_"+t]=w1[j]
                records.append(rec)
        pair("baseline",0.,changed="none")
        for size in (-.2,.2):
            for cross in (False,True):
                try:cc=variance_shock(c,size,cross);error=""
                except Exception as e:cc=c;error=str(e)
                pair("GARCH_variance_cross" if cross else "GARCH_variance_common",size,cc,scenario_error=error)
        for size in (.1,.3):
            try:cc=correlation_shock(c,size);error=""
            except Exception as e:cc=c;error=str(e)
            pair("correlation_shrink",size,cc,scenario_error=error)
        for size in (.75,1.25):
            bb,mm=signal_inputs(signals_shock(data,date,scale=size),date,coef,hist)
            pair("option_signal_scale",size,bb=bb,mm=mm,changed="option")
        for size in (-.2,.2):
            pair("calibration_ratio_common",size,mm=m*(1+size),changed="ratio")
            pair("calibration_ratio_cross",size,mm=m*np.array([1+size,1-size]*3),changed="ratio")
        for seed in (703,704):
            pair("MC_seed",seed,mc_shock(c,cal,date,seed))
        for j,r in enumerate(data[date]):
            if not r["q_available"]:continue
            bb,mm=signal_inputs(signals_shock(data,date,drop=j),date,coef,hist)
            pair("Q_missing_one",1.,bb=bb,mm=mm,changed="option",drop=SYMS[j])
        if i in (0,len(ctx)//2,len(ctx)-1):
            for kind,size,updates,diags in q_perturbations(c,cal,date):
                qdiag+=diags
                if not all(d["success"] for d in diags):
                    pair(kind,size,changed="option",scenario_error="one or more hard Q refits infeasible")
                else:
                    bb,mm=signal_inputs(signals_shock(data,date,updates=updates),date,coef,hist)
                    pair(kind,size,bb=bb,mm=mm,changed="option")
        pd.DataFrame(records).to_csv(OUT/"input_robustness.csv",index=False)
        pd.DataFrame(qdiag).to_csv(OUT/"input_robustness_q_refits.csv",index=False)
        pd.DataFrame(replay).to_csv(OUT/"input_robustness_replay.csv",index=False)
        print(date,"done",len(records),flush=True)
    plot()
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r=pd.read_csv(OUT/"input_robustness.csv")
    r=r[r.success.eq(True)&~(r.model.eq("M1")&r.exposure_policy.eq("fixed67"))]
    keys=["GARCH_variance_cross","correlation_shrink","option_signal_scale",
          "calibration_ratio_cross","MC_seed","Q_missing_one"]
    fig,axes=plt.subplots(2,3,figsize=(16,9))
    for ax,k in zip(axes.flat,keys):
        for model,g in r[r.perturbation.eq(k)].groupby("model"):
            y=g.groupby("magnitude").weight_L1.median();ax.plot(y.index,y.values,marker="o",label=model)
        ax.set_title(k);ax.set_ylabel("Median target weight L1")
    axes[0,0].legend(fontsize=7);fig.tight_layout()
    fig.savefig(OUT/"stage8_input_weight_stability.png",dpi=155);plt.close(fig)
    q=r[r.perturbation.str.startswith("Q_")&r.perturbation.ne("Q_missing_one")&r.model.isin(OPTIONS)]
    if len(q):
        fig,ax=plt.subplots(figsize=(10,5))
        g=q.groupby(["perturbation","model"]).weight_L1.median().unstack()
        g.plot.bar(ax=ax);ax.set_ylabel("Median target weight L1")
        ax.set_title("Hard Q refits (failed cohorts excluded, separately reported)")
        fig.tight_layout();fig.savefig(OUT/"stage8_q_refit_stability.png",dpi=150);plt.close(fig)

if __name__=="__main__":run()
