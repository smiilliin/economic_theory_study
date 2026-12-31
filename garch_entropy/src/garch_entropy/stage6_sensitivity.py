"""Exp72 local risk-only operator perturbation, research-only; no data retrieval."""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import xlogy
from .stage4_historical import load_prices,SYMS
from .stage3_physical import gaussian_corr
from .stage5_sensitivity import scenarios
from .stage5_risk import _riskparity,_simplex_kkt

OLD=Path("research_results_stage4")
OUT=Path("research_results_stage6")
N=6
EW=np.full(N,1/N)
EXPOSURES=(6/7,1.)
OPS=("EW","MinVar","UniformRP","UniformERB","InformationRP","InformationERB",
     "RegularizedUniformERB","RegularizedInformationERB")
REG=(.1,.1,1.)
BASE_CAP=.30
SEED=702

def covariance(R):
    X=np.asarray(R,float)[:,:N]
    C=X-X.mean(0)
    return C.T@C/len(C)

def covariance_perturb(C,kind,size):
    if kind=="variance_global":
        result=C*size
    elif kind=="variance_cross_section":
        d=np.sqrt(np.array([1+size,1-size]*3))
        result=d[:,None]*C*d[None,:]
    elif kind=="correlation_mix":
        v=np.sqrt(np.diag(C))
        target=np.eye(N) if size<0 else np.ones((N,N))
        result=(1-abs(size))*C+abs(size)*target*v[:,None]*v[None,:]
    else:raise ValueError(kind)
    if np.linalg.eigvalsh(result).min()<-1e-10:raise ValueError("not PSD")
    return result

def shift_budget(b,mask,size):
    """Equivalent to score shifts -/+size under defensive eta=1; missing multiplier unchanged."""
    delta=size*np.array([1,-1]*3)*np.asarray(mask,bool)
    if not np.any(delta):return np.asarray(b).copy()
    q=np.asarray(b)*np.exp(-delta)
    return q/q.sum()

def metrics(Sigma,w,b):
    v=w[:-1]/w[:-1].sum()
    r=v*(Sigma@v)/(v@Sigma@v)
    # No clipping signed contributions. entropy/KL undefined whenever any negative.
    positive=np.all(r>=0)
    return dict(tracking_l1=float(np.abs(r-b).sum()),
                tracking_l2=float(np.linalg.norm(r-b)),
                tracking_kl=float(np.sum(xlogy(r,r/b))) if positive else np.nan,
                risk_entropy=float(-np.sum(xlogy(r,r))) if positive else np.nan,
                normalized_risk_entropy=float(-np.sum(xlogy(r,r))/np.log(N)) if positive else np.nan,
                contribution_sum_residual=float(abs(r.sum()-1)),
                negative_rc=int(np.sum(r<0)),risk_hhi=float(r@r),
                weight_hhi=float(v@v),risk_contributions=r,
                forecast_horizon_vol=float(np.sqrt(w[:-1]@Sigma@w[:-1])))

def evaluate(C,b,op,a,current,cap=.3,reg=REG,mean=None):
    """mean parameter deliberately ignored for all operators; no return forecast in objectives."""
    from .stage6_erb import allocate as erb
    start=time.perf_counter()
    if a>N*cap+1e-12:raise ValueError("infeasible exposure cap")
    if op=="EW":
        w=np.r_[a*EW,1-a];d=dict(success=True,kkt_residual=np.nan)
    elif op=="MinVar":
        scale=max(float(np.mean(np.diag(C))),1e-12)
        def fun(x):return .5*x@C@x/scale,C@x/scale
        res=minimize(fun,a*EW,jac=True,method="SLSQP",bounds=[(0,cap)]*N,
                     constraints=[dict(type="eq",fun=lambda x:x.sum()-a,jac=lambda x:np.ones(N))],
                     options=dict(ftol=1e-12,maxiter=300))
        if not res.success:raise RuntimeError("MinVar: "+str(res.message))
        w=np.r_[res.x,1-a];d=dict(success=True,kkt_residual=_simplex_kkt(fun(res.x)[1],res.x,cap))
    elif op.endswith("RP"):
        w,d=_riskparity(C,a,cap,b)
    elif op.endswith("ERB"):
        alpha,beta,gamma=reg if op.startswith("Regularized") else (0.,0.,0.)
        w,d=erb(C,b,exposure=a,current=current,reference=EW,alpha=alpha,beta=beta,gamma=gamma,
                fee=.001,cap=cap,starts=3)
    else:raise ValueError(op)
    if not d.get("success",True):raise RuntimeError("reported failed optimization")
    if w.shape!=(N+1,) or abs(w.sum()-1)>1e-7 or abs(w[:-1].sum()-a)>1e-7 or min(w)<-1e-7 or max(w[:-1])>cap+1e-7:
        raise RuntimeError("invalid final weights")
    if np.isfinite(d.get("kkt_residual",np.nan)) and d["kkt_residual"]>2e-3:
        raise RuntimeError("large KKT residual "+str(d["kkt_residual"]))
    d.update(metrics(C,w,b));d.update(elapsed=time.perf_counter()-start,
        turnover_L1=float(np.abs(w-current).sum()),active_caps=int(np.sum(w[:-1]>=cap-1e-6)))
    return w,d

def safe(*args,**kwargs):
    t=time.perf_counter()
    try:
        w,d=evaluate(*args,**kwargs)
        return w,d,""
    except Exception as e:return None,dict(elapsed=time.perf_counter()-t),type(e).__name__+": "+str(e)

def paired(base,pert,C0,C1,b0,b1,extra):
    w0,d0,e0=base;w1,d1,e1=pert
    row=dict(**extra,success=w0 is not None and w1 is not None,base_error=e0,perturbed_error=e1,
             covariance_rel_fro=float(np.linalg.norm(C1-C0)/max(np.linalg.norm(C0),1e-15)),
             min_cov_eigenvalue=float(np.linalg.eigvalsh(C1).min()),
             budget_L1=float(np.abs(b1-b0).sum()))
    keys=("tracking_l1","tracking_l2","tracking_kl","risk_entropy","normalized_risk_entropy",
          "risk_hhi","weight_hhi","negative_rc","contribution_sum_residual","kkt_residual","elapsed",
          "turnover_L1","active_caps","forecast_horizon_vol")
    for k in keys:
        row["base_"+k]=d0.get(k,np.nan);row["perturbed_"+k]=d1.get(k,np.nan)
    if row["success"]:
        dw=w1-w0
        row.update(weight_L1=float(np.abs(dw).sum()),weight_L2=float(np.linalg.norm(dw)),
            max_weight_delta=float(np.abs(dw).max()),
            tracking_l1_change=d1["tracking_l1"]-d0["tracking_l1"],
            entropy_change=d1["normalized_risk_entropy"]-d0["normalized_risk_entropy"],
            turnover_change=d1["turnover_L1"]-d0["turnover_L1"])
        states=lambda w,cap:np.where(w[:-1]<=1e-6,-1,np.where(w[:-1]>=cap-1e-6,1,0))
        row["active_constraints_changed"]=int(np.sum(states(w0,extra["base_cap"])!=states(w1,extra["perturbed_cap"])))
        for i,t in enumerate(SYMS):
            row["base_w_"+t]=w0[i];row["perturbed_w_"+t]=w1[i]
            row["base_c_"+t]=d0["risk_contributions"][i];row["perturbed_c_"+t]=d1["risk_contributions"][i]
            row["base_b_"+t]=b0[i];row["perturbed_b_"+t]=b1[i]
    return row

def contexts():
    prices=load_prices()
    close=pd.concat({t:prices[t].adj_close for t in SYMS+["SGOV"]},axis=1).dropna()
    cal=pd.read_csv(OLD/"calibration.csv")
    for date in sorted(cal.date.unique()):
        dt=pd.Timestamp(date);r=cal[cal.date==date].set_index("ticker")
        D=int(r.D.iloc[0]);C=gaussian_corr(np.log(close.loc[:dt,SYMS]).diff().dropna().tail(756).to_numpy())
        cash=float(np.expm1(np.log(close.loc[:dt,"SGOV"]).diff().dropna().tail(63).mean()*D))
        f=[pd.read_csv(OLD/"distributions"/date/(t+".csv")) for t in SYMS]
        adj=[np.exp(float(r.loc[t,"dividend_yield_proxy"])*float(r.loc[t,"T"])) for t in SYMS]
        marg=[(d.state.to_numpy()*a,d.P.to_numpy()) for d,a in zip(f,adj)]
        R=scenarios(marg,C,cash,SEED)
        yield date,D,R,marg,C,cash,np.array(["Q" in x for x in f])

def signal_budget(date):
    # adapter to shared Stage6 signals, fixed representative specification
    from .stage6_signals import budget_for_date
    b,d=budget_for_date(date,metric="cg_kl_quantile",transform="rank",eta=1.,direction="defensive")
    return np.asarray(b,float),np.isfinite(np.asarray(d["signal_scores"],float))

def run():
    OUT.mkdir(exist_ok=True)
    records=[]
    currents={(a,op):np.r_[np.zeros(N),1.] for a in EXPOSURES for op in OPS}
    for date,D,R,marg,copula,cash,qmask in contexts():
        C=covariance(R);mean=R[:,:N].mean(0)
        ib,observed=signal_budget(date)
        assert np.isclose(ib.sum(),1) and np.all(ib>0)
        cov_shocks=[(kind,size,covariance_perturb(C,kind,size)) for kind,size in
                    [("variance_global",.8),("variance_global",1.2),("variance_cross_section",.1),
                     ("variance_cross_section",.3),("correlation_mix",-.2),("correlation_mix",.2)]]
        cov_shocks.extend(("mc_seed",seed,covariance(scenarios(marg,copula,cash,seed))) for seed in (703,704))
        for a in EXPOSURES:
            for op in OPS:
                current=currents[a,op]
                info="Information" in op
                b=ib if info else EW
                base=safe(C,b,op,a,current,mean=mean)
                if base[0] is not None:currents[a,op]=base[0].copy()
                def pair(kind,size,CC=C,bb=b,c=.3,reg=REG,mm=mean,base2=base,reg0=REG):
                    if not op.startswith("Regularized"):reg=reg0=(0.,0.,0.)
                    p=safe(CC,bb,op,a,current,cap=c,reg=reg,mean=mm)
                    records.append(paired(base2,p,C,CC,b,bb,dict(date=date,D=D,operator=op,exposure=a,
                         Q_coverage=int(qmask.sum()),information_observed=int(observed.sum()),
                         perturbation=kind,magnitude=size,base_cap=BASE_CAP,perturbed_cap=c,
                         base_alpha=reg0[0],base_beta=reg0[1],base_gamma=reg0[2],
                         alpha=reg[0],beta=reg[1],gamma=reg[2],
                         mean_shift_l2=float(np.linalg.norm(mm-mean)))))
                # Baseline is re-solved by pair for independent deterministic verification.
                pair("baseline",0.)
                for kind,size,CC in cov_shocks:pair(kind,size,CC)
                for size in (.005,.01):
                    pair("mean_shift",size,mm=mean+size*np.array([1,-1]*3))
                for size in (.25,1.):
                    # Explicit signal score shock only changes information operators.
                    bb=shift_budget(b,observed,size) if info else b
                    pair("signal_shift",size,bb=bb)
                for size in (.25,1.):
                    # Hypothetical direct risk-budget change, not an actual information test.
                    bb=shift_budget(b,np.ones(N,bool),size) if op not in ("EW","MinVar") else b
                    pair("budget_shift",size,bb=bb)
                for c in (.2,1.):
                    pair("cap",c,c=c)
                if op.startswith("Regularized"):
                    # Same anchor/current for all settings; pair within each setting under fixed reference shock.
                    for alpha,beta in ((0.,0.),(.01,.01),(.1,0.),(0.,.1),(.1,.1),(.5,.5)):
                        reg=(alpha,beta,1.)
                        alt=safe(C,b,op,a,current,reg=reg,mean=mean)
                        pair("regularization_corr_shock",.2,CC=covariance_perturb(C,"correlation_mix",.2),
                             reg=reg,base2=alt,reg0=reg)
                        pair("regularization_budget_shock",.25,bb=shift_budget(b,np.ones(N,bool),.25),
                             reg=reg,base2=alt,reg0=reg)
        pd.DataFrame(records).to_csv(OUT/"operator_sensitivity.csv",index=False)
        print(date,"done",len(records),flush=True)
    plot()
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s=pd.read_csv(OUT/"operator_sensitivity.csv")
    g=s[s.success.eq(True)&s.exposure.lt(.99)]
    keys=["variance_cross_section","correlation_mix","mean_shift","signal_shift","budget_shift","mc_seed"]
    fig,axes=plt.subplots(2,3,figsize=(16,9))
    for ax,key in zip(axes.flat,keys):
        for op,h in g[g.perturbation.eq(key)].groupby("operator"):
            y=h.groupby("magnitude").weight_L1.median()
            ax.plot(y.index,y.values,marker="o",label=op)
        ax.set_title(key);ax.set_ylabel("Median portfolio L1 change")
    axes[0,0].legend(fontsize=6);fig.tight_layout()
    fig.savefig(OUT/"stage6_operator_perturbation.png",dpi=155);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,key in zip(axes,["regularization_corr_shock","regularization_budget_shock"]):
        for op,h in g[g.perturbation.eq(key)].groupby("operator"):
            h=h[np.isclose(h.alpha,h.beta)]
            z=h.groupby("alpha").agg(weight_L1=("weight_L1","median"),tracking=("perturbed_tracking_l1","median"))
            ax.plot(z.index,z.weight_L1,marker="o",label=op+" L1")
            ax.plot(z.index,z.tracking,marker="x",linestyle="--",label=op+" budget error")
        ax.set_xlabel("alpha=beta (gamma=1)");ax.set_title(key);ax.legend(fontsize=6)
    fig.tight_layout();fig.savefig(OUT/"stage6_regularization_stability.png",dpi=155);plt.close(fig)

if __name__=="__main__":run()
