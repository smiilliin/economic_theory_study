"""Stage5 H19/Exp40 and Exp54: finite-pair allocation sensitivities.
No data retrieval; fixed date-specific Stage4 cache. Run: python -m garch_entropy.stage5_sensitivity
"""
import os
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]="1"
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import xlogy
from scipy.stats import rankdata, wasserstein_distance
from scipy.spatial.distance import jensenshannon
from .stage4_historical import SYMS,load_prices
from .stage3_physical import gaussian_corr
from .stage3_portfolio import solve_target, objective, volatility_match
from .stage3_fusion import geometric_fusion
from .stage3_q import _hard

SOURCE=Path("research_results_stage4")
OUT=Path("research_results_stage5")
N=4096
SEED=702
EPS=1e-10
OPS=("A00_EW","A02_VolTarget12","A03_MV","A04_CRRA","A05_Entropic",
     "A06_DRO","A07_RiskyMinVar","A12_CRRA_KL_EW")
ALPHA=.02
RISK_NAMES=SYMS+["SGOV"]

def scenarios(marg,corr,cash,seed=SEED,paths=N):
    """Same stratified Gaussian rank coupling as Stage4, fixed p=1/N."""
    if np.linalg.eigvalsh(corr).min() < -1e-9:
        raise ValueError("non-PSD copula")
    z=np.random.default_rng(seed).multivariate_normal(np.zeros(len(marg)),corr,size=paths)
    ret=[]
    for j,(s,p) in enumerate(marg):
        u=(rankdata(z[:,j])-.5)/paths
        ret.append(s[np.minimum(np.searchsorted(np.cumsum(p),u),len(s)-1)]-1)
    return np.column_stack(ret+[np.full(paths,cash)])

def policy(R,op,D,cap):
    p=np.full(len(R),1/len(R))
    n=R.shape[1]; ew=np.full(n,1/n); t=time.perf_counter()
    if op=="A00_EW":
        w=ew; val=np.nan
    elif op=="A02_VolTarget12":
        w,_=volatility_match(R,p,.12*np.sqrt(D/252));val=np.nan
    elif op in ("A03_MV","A04_CRRA","A05_Entropic","A06_DRO") and cap==.3:
        kind={"A03_MV":"mv","A04_CRRA":"crra","A05_Entropic":"entropic","A06_DRO":"dro"}[op]
        w,diag=solve_target(R,p,kind);val=diag["objective"]
    else:
        bounds=[(0,cap)]*(n-1)+[(0,1)]
        kind={"A03_MV":"mv","A04_CRRA":"crra","A05_Entropic":"entropic","A06_DRO":"dro"}.get(op)
        if kind:
            fun=lambda x: objective(x,R,p,kind)
        elif op=="A07_RiskyMinVar":
            # Risky sleeve fully invested; otherwise constant cash is trivial min variance.
            bounds[-1]=(0,0);ew=np.r_[np.full(n-1,1/(n-1)),0.]
            cov=np.cov(R,rowvar=False,bias=True)
            fun=lambda x:(float(x@cov@x),2*cov@x)
        elif op=="A12_CRRA_KL_EW":
            # Monthly utility units; positive numerically stable KL as penalty.
            def fun(x):
                f,g=objective(x,R,p,"crra")
                y=np.maximum(x,1e-12)
                return float(f+ALPHA*np.sum(xlogy(y,y/ew))),g+ALPHA*(np.log(y/ew)+1)
        else: raise ValueError(op)
        dro=kind=="dro"
        x0=np.r_[ew,.1] if dro else ew
        if dro: bounds.append((1e-6,100.))
        eq=np.r_[np.ones(n),0.] if dro else np.ones(n)
        res=minimize(fun,x0,jac=True,method="SLSQP",bounds=bounds,
                     constraints=[dict(type="eq",fun=lambda x:eq@x-1,jac=lambda x:eq)],
                     options=dict(ftol=1e-11,maxiter=400))
        if not res.success or abs(eq@res.x-1)>1e-7: raise RuntimeError(str(res.message))
        w=res.x[:n];val=float(res.fun)
    if min(w)<-1e-7 or max(w[:-1])>cap+1e-7 or abs(w.sum()-1)>1e-7:
        raise ValueError("invalid weight constraint")
    return w,val,time.perf_counter()-t

def safe(R,op,D,cap):
    t=time.perf_counter()
    try:return (*policy(R,op,D,cap),"")
    except Exception as e:return None,np.nan,time.perf_counter()-t,type(e).__name__+": "+str(e)

def distances(A,B):
    # Use actual empirical risky marginal distributions (not joint distance).
    # Histogram edges shared between each pair, on fixed 1%-return grid.
    w=[];js=[]
    for x,y in zip(A[:,:-1].T,B[:,:-1].T):
        w.append(wasserstein_distance(x,y))
        lo=np.floor(min(x.min(),y.min())*100)/100-.01
        hi=np.ceil(max(x.max(),y.max())*100)/100+.02
        edges=np.arange(lo,hi,.01)
        h1=np.histogram(x,edges)[0];h2=np.histogram(y,edges)[0]
        js.append(float(jensenshannon(h1,h2)**2))
    # Specific coupling of row pairs gives upper bound, not optimal multivariate W1.
    joint=float(np.mean(np.linalg.norm(A[:,:-1]-B[:,:-1],axis=1)))
    return float(np.mean(w)),float(np.mean(js)),joint

def perturb(A,marg,C,cash,kind,size,seed=SEED):
    if kind=="mean_shift":
        signs=np.array([1,-1,1,-1,1,-1])
        B=A.copy();B[:,:-1]+=size*signs
    elif kind=="variance_scale":
        B=A.copy();mu=B[:,:-1].mean(axis=0)
        B[:,:-1]=mu+np.sqrt(size)*(B[:,:-1]-mu)
    elif kind=="correlation_mix":
        target=np.ones_like(C) if size>0 else np.eye(len(C))
        return scenarios(marg,(1-abs(size))*C+abs(size)*target,cash,seed)
    elif kind in ("down_tail","up_tail"):
        m=[]
        for s,p in marg:
            c=np.cumsum(p)
            q=s[np.searchsorted(c,.1 if kind=="down_tail" else .9)]
            mask=s<=q if kind=="down_tail" else s>=q
            p2=p*np.where(mask,1+size,1)
            m.append((s,p2/p2.sum()))
        return scenarios(m,C,cash,seed)
    elif kind=="mc_seed":
        return scenarios(marg,C,cash,int(size))
    else:raise ValueError(kind)
    if np.min(B)<=-1:raise ValueError("perturbation nonpositive gross return")
    return B

def compare(A,B,base,op,D,cap,dist,extra):
    w0,v0,t0,e0=base
    w1,v1,t1,e1=safe(B,op,D,cap)
    wd,js,joint=dist
    rec=dict(**extra,operator=op,cap=cap,success=w0 is not None and w1 is not None,
        base_error=e0,perturbed_error=e1,base_seconds=t0,perturbed_seconds=t1,
        mean_marginal_W1=wd,mean_marginal_JS=js,joint_W1_upper_bound_L2=joint,
        zero_W1=wd<=EPS,zero_JS=js<=EPS,base_objective=v0,perturbed_objective=v1,
        objective_change=v1-v0,objective_comparable=op not in ("A00_EW","A02_VolTarget12"))
    if rec["success"]:
        d=w1-w0;l1=float(np.abs(d).sum())
        status=lambda w:np.where(w<=1e-6,-1,np.where(w>=np.r_[np.full(len(w)-1,cap),1]-1e-6,1,0))
        rec.update(weight_L1=l1,weight_L2=float(np.linalg.norm(d)),max_weight_change=float(np.abs(d).max()),
            risky_exposure_change=float(d[:-1].sum()),target_to_target_turnover_L1=l1,
            # Holding fixed base target as current, turnover increment = target-to-target L1.
            active_constraints_changed=int(np.sum(status(w0)!=status(w1))),
            base_active_caps=int(np.sum(w0[:-1]>=cap-1e-6)),
            perturbed_active_caps=int(np.sum(w1[:-1]>=cap-1e-6)),
            L1_over_marginalW1=l1/wd if wd>EPS else np.nan,
            L1_over_marginalJS=l1/js if js>EPS else np.nan)
        for i,t in enumerate(RISK_NAMES):
            rec["base_"+t]=w0[i];rec["perturbed_"+t]=w1[i]
    return rec

def q_variants(folder,frames,rows,adjust,seed):
    # One perturbation at a time across all eligible tickers, same date.
    # Failed hard recalibration is not substituted by soft Q or silently by P.
    for kind,size in [("Q_prior_floor",1e-5),("Q_prior_floor",1e-3),
                      ("Q_support_trim",.05),("Q_quote_resample",.5),("Q_quote_resample",.8)]:
        m=[];detail=[];rng=np.random.default_rng(seed+int(size*100000))
        for j,(ticker,f,a) in enumerate(zip(SYMS,frames,adjust)):
            s=f.state.to_numpy();p=f.P.to_numpy();fitfile=folder/(ticker+"_fit.csv")
            if "Q" not in f or not fitfile.exists():
                m.append((s*a,p));continue
            fit=pd.read_csv(fitfile);r=rows.loc[ticker]
            k=fit.strike_rel.to_numpy();bid=fit.euro_bid.to_numpy();ask=fit.euro_ask.to_numpy()
            s0=s.copy();p0=p.copy()
            if kind=="Q_prior_floor":
                p0=(1-size)*p+size/len(p)
            if kind=="Q_support_trim":
                lo=s.min()+(1-s.min())*size;hi=s.max()-(s.max()-1)*size
                mask=(s>=lo)&(s<=hi)
                s0=s[mask];p0=p[mask];p0/=p0.sum()
            if kind=="Q_quote_resample":
                width=ask-bid;newlo=bid+rng.uniform(0,1-size,len(bid))*width
                bid=newlo;ask=newlo+size*width
            q,diag,_=_hard(s0,p0,k,fit.kind.to_numpy(),bid,ask,r.carry_forward,np.exp(-r.rate_cc*float(r["T"])))
            detail.append(dict(ticker=ticker,success=q is not None,error=str(diag.get("error","")),
                               forward_error=diag.get("forward_error"),spread_violation=diag.get("max_spread_violation")))
            if q is None:
                m.append(None)
            else:m.append((s0*a,geometric_fusion(p0,q,.20)))
        yield kind,size,m,detail

def run():
    OUT.mkdir(exist_ok=True)
    prices=load_prices(); close=pd.concat({t:v.adj_close for t,v in prices.items()},axis=1).dropna()
    diag=pd.read_csv(SOURCE/"calibration.csv"); dates=sorted(diag.date.unique())
    sensitivity=[];robust=[];qdiag=[]
    perturbations=[("mean_shift",.005),("mean_shift",.01),("variance_scale",.8),("variance_scale",1.2),
                   ("correlation_mix",-.2),("correlation_mix",.2),("down_tail",.5),("down_tail",1.),
                   ("up_tail",.5),("up_tail",1.),("mc_seed",703),("mc_seed",704)]
    for i,date in enumerate(dates):
        folder=SOURCE/"distributions"/date;dt=pd.Timestamp(date)
        rows=diag[diag.date==date].set_index("ticker")
        frames=[pd.read_csv(folder/(t+".csv")) for t in SYMS]
        D=int(rows.D.iloc[0])
        C=gaussian_corr(np.log(close.loc[:dt,SYMS]).diff().dropna().tail(756).to_numpy())
        cash=float(np.expm1(np.log(close.loc[:dt,"SGOV"]).diff().dropna().tail(63).mean()*D))
        adjust=[np.exp(float(rows.loc[t,"dividend_yield_proxy"])*float(rows.loc[t,"T"])) for t in SYMS]
        def marg(name):
            return [(f.state.to_numpy()*a,f[name if name in f else "P"].to_numpy()) for f,a in zip(frames,adjust)]
        A=scenarios(marg("P"),C,cash);cov=sum("Q" in f for f in frames)
        base={ (op,cap):safe(A,op,D,cap) for op in OPS for cap in (.3,1.)}
        for name in ("Arithmetic20","Geometric20","Macro20","Q"):
            B=scenarios(marg(name),C,cash);distance=distances(A,B)
            for (op,cap),b in base.items():
                rec=compare(A,B,b,op,D,cap,distance,dict(date=date,base_distribution="P",
                    perturbed_distribution=name,Q_coverage=cov,horizon=D,seed=SEED))
                sensitivity.append(rec)
        for kind,size in perturbations:
            B=perturb(A,marg("P"),C,cash,kind,size);distance=distances(A,B)
            for op in OPS:
                robust.append(compare(A,B,base[op,.3],op,D,.3,distance,dict(date=date,
                    base_distribution="P",perturbation=kind,magnitude=size,Q_coverage=cov,horizon=D,
                    seed=SEED,scenario_status="ok",mean_abs_mean_shift=float(np.mean(abs(B.mean(0)-A.mean(0)))),
                    min_cov_eigenvalue=float(np.linalg.eigvalsh(np.cov(B[:,:-1],rowvar=False)).min()))))
        if i in (0,len(dates)//2,len(dates)-1):
            G=scenarios(marg("Geometric20"),C,cash)
            gb={op:safe(G,op,D,.3) for op in OPS}
            for kind,size,m,detail in q_variants(folder,frames,rows,adjust,SEED+i):
                qdiag.extend(dict(date=date,perturbation=kind,magnitude=size,**d) for d in detail)
                if any(x is None for x in m):
                    for op in OPS:
                        robust.append(dict(date=date,base_distribution="Geometric20",perturbation=kind,
                            magnitude=size,Q_coverage=cov,horizon=D,operator=op,cap=.3,
                            scenario_status="infeasible_Q_refit",success=False))
                    continue
                B=scenarios(m,C,cash);distance=distances(G,B)
                for op in OPS:
                    robust.append(compare(G,B,gb[op],op,D,.3,distance,dict(date=date,
                        base_distribution="Geometric20",perturbation=kind,magnitude=size,Q_coverage=cov,
                        horizon=D,seed=SEED,scenario_status="ok")))
        print(date,"done",flush=True)
        pd.DataFrame(sensitivity).to_csv(OUT/"allocation_sensitivity.csv",index=False)
        pd.DataFrame(robust).to_csv(OUT/"perturbation_robustness.csv",index=False)
        pd.DataFrame(qdiag).to_csv(OUT/"perturbation_q_refit_diagnostics.csv",index=False)
    plot()
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r=pd.read_csv(OUT/"perturbation_robustness.csv")
    s=pd.read_csv(OUT/"allocation_sensitivity.csv")
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,k in zip(axes.flat,["mean_shift","variance_scale","correlation_mix","down_tail","up_tail","mc_seed"]):
        g=r[(r.perturbation==k)&r.success.eq(True)]
        for op,h in g.groupby("operator"):
            a=h.groupby("magnitude").weight_L1.median()
            ax.plot(a.index,a.values,marker="o",label=op)
        ax.set_title(k);ax.set_ylabel("Median target weight L1")
    axes[0,0].legend(fontsize=6)
    fig.tight_layout();fig.savefig(OUT/"input_perturbation_weight_change.png",dpi=150);plt.close(fig)
    # Match only directly comparable Stage4 P baseline operator Sharpe (fee 10bp).
    mapping={"A00_EW":"EqualWeight","A02_VolTarget12":"VolTarget12","A03_MV":"P_MV",
             "A04_CRRA":"P_CRRA","A05_Entropic":"P_Entropic","A06_DRO":"FixedDRO"}
    sharpe=pd.read_csv(SOURCE/"portfolio_summary.csv")
    fig,ax=plt.subplots(figsize=(7,5))
    for op,name in mapping.items():
        a=s[(s.operator==op)&(s.cap==.3)&s.success.eq(True)&s.perturbed_distribution.ne("Q")]
        y=sharpe[(sharpe.policy==name)&np.isclose(sharpe.fee,.001)].daily_excess_sharpe
        if len(y) and len(a):
            x=a.L1_over_marginalW1.median()
            ax.scatter(x,y.iloc[0]);ax.annotate(op,(x,y.iloc[0]),fontsize=8)
    ax.set_xlabel("Median L1 / mean marginal W1 (P vs fusion)")
    ax.set_ylabel("Stage4 descriptive daily excess Sharpe, 10 bp")
    ax.set_title("Exploratory; same historical pilot, not independent")
    fig.tight_layout();fig.savefig(OUT/"allocation_sensitivity_vs_sharpe.png",dpi=150);plt.close(fig)

if __name__=="__main__":run()
