"""Exp15: Pricing kernel reward, defensive alternatives and trading frictions.

Synthetic European quotes only; the pricing measure is not a future-return
distribution. All policy constants are prespecified, never fitted to evaluation
returns. The discounted conditional mean pricing kernel on A is D Q(A)/P(A).
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from .policies import solve,bounded_weights
from .experiments import trade,perf
from .synthetic import market,joint_scenarios,HORIZON,RF,TRADING_DAYS
from .pq_engine import Garch,fit_garch,simulate_terminal,discretize,synth_quotes,project,tail_stats

GAMMA=4.
REWARD=.015
CAP=.45
PARTIAL=.5
DEADBAND=.015
RATIO_CLIP=4.
SHRINK=.5
DEFAULT_SEEDS=(391,472,853,1201,1207,1213,1223,1231,1237,1249)
NAMES=("Exp15_CRRA","Exp15_RawRatio","Exp15_LogReward","Exp15_Defensive",
       "Exp15_TailMeanKernel","Exp15_ClippedShrink","Exp15_MacroKernel",
       "Exp15_Partial","Exp15_Deadband","Exp15_CostAware")

def clip_weights(w):
    w=np.maximum(np.asarray(w,float),0.).copy()
    w[:-1]=np.minimum(w[:-1],CAP)
    if w[:-1].sum()>1.: w[:-1]/=w[:-1].sum()
    w[-1]=1.-w[:-1].sum()
    return w

def macro_masses(s,p,q):
    """Fixed price-relative breakpoints; exact finite grid masses."""
    labels=np.digitize(s-1,[-.15,-.05,.05,.15])
    return np.bincount(labels,weights=p,minlength=5),np.bincount(labels,weights=q,minlength=5)

def kernel_signal(signals):
    """Only marginal masses available at t; never realized P&L or oracle state."""
    ratio=np.array([float(x["down_ratio"]) for x in signals])
    if np.any(ratio<=0) or not np.all(np.isfinite(ratio)):
        raise ValueError("down_ratio must be positive and finite")
    raw=np.maximum(ratio-1,0)
    log=np.maximum(np.log(ratio),0)
    # Shrink probability ratios toward 1, before log; cap only the reward variant.
    shrink=np.maximum(np.log(1+SHRINK*(np.clip(ratio,1/RATIO_CLIP,RATIO_CLIP)-1)),0)
    macro=[]; modes=[]
    for x,tail in zip(signals,shrink):
        # Accept aliases from other stage2 generators, else use exact two-state
        # tail kernel and label fallback (not a five-state signal).
        a=x.get("macro_p",x.get("cg_p"));b=x.get("macro_q",x.get("cg_q"))
        if a is None or b is None:
            macro.append(tail);modes.append("two_state_fallback");continue
        a=np.asarray(a,float);b=np.asarray(b,float)
        if a.shape!=(5,) or b.shape!=(5,): raise ValueError("expected five macro masses")
        # Smooth rare denominator with 0.1% pseudomass, shrink, and cap.
        r=(b[:2]+.001)/(a[:2]+.001)
        r=np.clip(r,1/RATIO_CLIP,RATIO_CLIP)
        z=np.maximum(np.log(1+SHRINK*(r-1)),0)
        macro.append(.6*z[0]+.4*z[1]);modes.append("five_state")
    # kernel conditional mean / discount equals Q(A)/P(A) exactly; no new signal.
    discount=np.array([float(x.get("discount",np.exp(-RF*HORIZON/TRADING_DAYS))) for x in signals])
    mean_kernel=discount*ratio
    return dict(raw=raw,log=log,shrink=shrink,macro=np.asarray(macro),
                tail_mean=mean_kernel,normalised_tail=np.maximum(mean_kernel/discount-1,0),
                macro_mode="five_state" if all(x=="five_state" for x in modes) else "two_state_fallback")

def crra_cost_objective(x,R,p,bonus,fee,gamma=GAMMA):
    """Convex CRRA loss + first-order fee penalty + linear reward.

    x=[w,turnover epigraph t]; t>=|w_risky-current_risky|.
    Fee penalty is local expected-utility approximation at unit wealth;
    evaluation uses exact self-financing transaction costs, not this approximation.
    """
    n=R.shape[1]
    w=x[:n];t=x[n:]
    wealth=1+R@w
    if np.min(wealth)<=0: raise ValueError("nonpositive terminal wealth")
    if abs(gamma-1)<1e-8:
        loss=-np.log(wealth);grad=-R.T@(p/wealth)
    else:
        loss=np.expm1((1-gamma)*np.log(wealth))/(gamma-1)
        grad=-R.T@(p*wealth**(-gamma))
    return float(p@loss-bonus@w+fee*t.sum()),np.r_[grad-bonus,np.full(n-1,fee)]

def solve_cost_aware(R,p,bonus,current,fee,gamma=GAMMA):
    R=np.asarray(R,float);p=np.asarray(p,float);bonus=np.asarray(bonus,float)
    current=np.asarray(current,float);n=R.shape[1];k=n-1
    if fee<0: raise ValueError("negative fee")
    if fee==0: return solve(R,p,"crra",gamma,asset_penalty=-bonus)
    w0=clip_weights(current)
    x0=np.r_[w0,np.abs(w0[:-1]-current[:-1])]
    eq=np.r_[np.ones(n),np.zeros(k)]
    A=np.zeros((2*k,n+k))
    for j in range(k):
        A[j,j]=-1;A[j,n+j]=1
        A[k+j,j]=1;A[k+j,n+j]=1
    b=np.r_[current[:-1],-current[:-1]]
    res=minimize(crra_cost_objective,x0,args=(R,p,bonus,fee,gamma),jac=True,
          method="SLSQP",bounds=bounded_weights(n)+[(0,1)]*k,
          constraints=[{"type":"eq","fun":lambda x:eq@x-1,"jac":lambda x:eq},
                       {"type":"ineq","fun":lambda x:A@x+b,"jac":lambda x:A}],
          options={"ftol":1e-11,"maxiter":300})
    if not res.success or abs(eq@res.x-1)>1e-7 or np.min(A@res.x+b)<-1e-7:
        raise RuntimeError("cost-aware solve: "+res.message)
    w=clip_weights(res.x[:n])
    turn=float(np.abs(w[:-1]-current[:-1]).sum())
    return w,dict(success=True,iterations=int(res.nit),objective=float(res.fun),
                  approx_turnover=turn,epigraph_slack=float(np.max(np.abs(res.x[n:]-np.abs(w[:-1]-current[:-1])))))

def kernel_variants(R,p,signals,current,fee):
    """Return {policy: (target weights already adjusted, diagnostics)}.

    current may be a vector or name -> drifted pretrade weights mapping.
    Missing policy in mapping starts fully in cash. Does not inspect future data.
    """
    n=R.shape[1]
    z=kernel_signal(signals)
    cash=np.r_[np.zeros(n-1),1.]
    def cur(name):
        return np.asarray(current.get(name,cash) if isinstance(current,dict) else current,float)
    def bonus(key):return np.r_[REWARD*z[key],0.]
    def base(b):return solve(R,p,"crra",GAMMA,asset_penalty=-b)
    out={}
    targets=[("Exp15_CRRA",np.zeros(n)),("Exp15_RawRatio",bonus("raw")),
             ("Exp15_LogReward",bonus("log")),("Exp15_Defensive",-bonus("log")),
             ("Exp15_TailMeanKernel",bonus("normalised_tail")),("Exp15_ClippedShrink",bonus("shrink")),
             ("Exp15_MacroKernel",bonus("macro"))]
    for name,b in targets:
        out[name]=base(b)
    # TailMeanKernel is algebraically RawRatio; retained to demonstrate redundancy.
    w,d=out["Exp15_LogReward"]
    name="Exp15_Partial"
    out[name]=(clip_weights(cur(name)+PARTIAL*(w-cur(name))),dict(d,adjustment=PARTIAL))
    name="Exp15_Deadband"
    old=cur(name).copy()
    dmove=w[:-1]-old[:-1]
    proposed=old.copy()
    proposed[:-1]=np.where(np.abs(dmove)>=DEADBAND,w[:-1],old[:-1])
    out[name]=(clip_weights(proposed),dict(d,deadband=DEADBAND,skipped=int((np.abs(dmove)<DEADBAND).sum())))
    name="Exp15_CostAware"
    out[name]=solve_cost_aware(R,p,bonus("log"),cur(name),fee)
    return {name:(clip_weights(w),dict(d,macro_mode=z["macro_mode"])) for name,(w,d) in out.items()}

def forecasts_kernel(seed,months=24,cutoff=.001):
    """Replay stage1 forecasts exactly, adding macro masses without changing RNG."""
    x,v,mu,omega,alpha,beta,nu,warmup=market(seed,months)
    rng=np.random.default_rng(np.random.SeedSequence([seed,301]))
    discount=np.exp(-RF*HORIZON/TRADING_DAYS)
    forward=1/discount
    for month in range(months):
        t=warmup+month*HORIZON
        hist=x[t-warmup:t]
        signals=[];marg=[]
        for j in range(x.shape[1]):
            model=fit_garch(hist[:,j])
            pred=simulate_terminal(model,HORIZON,20000,rng)
            oracle=Garch(mu[j],omega[j],alpha[j],beta[j],nu,v[t,j])
            truth=simulate_terminal(oracle,HORIZON,30000,rng)
            pl,ph=np.quantile(pred,[cutoff,1-cutoff]);ql,qh=np.quantile(truth,[cutoff,1-cutoff])
            bounds=(min(pl,ql,-.12),max(ph,qh,.12))
            s,p,retain=discretize(pred,cutoff,301,bounds);_,p0,_=discretize(truth,cutoff,301,bounds)
            strikes,kinds,bid,ask,mid,q0=synth_quotes(s,p0,forward,discount,4.+2.*np.sin(month*.37+j+seed*.11),.04)
            pr=project(s,p,strikes,kinds,bid,ask,forward,discount)
            if not pr.diagnostics["feasible"]:
                raise RuntimeError(f"calibration infeasible seed={seed}, month={month}, asset={j}")
            macro_p,macro_q=macro_masses(s,p,pr.q)
            signals.append(dict(pr.diagnostics,**tail_stats(s,p,pr.q),macro_p=macro_p,macro_q=macro_q,asset=j))
            marg.append((s,p))
        R,p=joint_scenarios(marg,hist,rng)
        future=np.column_stack((np.expm1(x[t:t+HORIZON]),np.full(HORIZON,np.expm1(RF/TRADING_DAYS))))
        yield month,R,p,signals,future

def run(out,seeds,months,fees=(0.,.001,.003)):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps(dict(seeds=list(seeds),months=months,fees=list(fees),gamma=GAMMA,reward=REWARD,cap=CAP,partial=PARTIAL,deadband=DEADBAND,ratio_clip=RATIO_CLIP,shrink=SHRINK,warmup=756,horizon=21,source="synthetic_european"),indent=2),encoding="utf-8")
    daily=[];weights=[];signalrows=[]
    for seed in seeds:
        state={}
        for month,R,p,signals,future in forecasts_kernel(seed,months):
            z=kernel_signal(signals)
            for j,x in enumerate(signals):
                cumulative=np.cumprod(1+future[:,j])
                signalrows.append(dict(seed=seed,month=month,asset=j,raw=z["raw"][j],log=z["log"][j],
                    shrink=z["shrink"][j],macro=z["macro"][j],mean_kernel=z["tail_mean"][j],
                    downside_prob_p=x["p_down"],downside_prob_q=x["q_down"],realized_return=cumulative[-1]-1,
                    realized_min=cumulative.min()-1,realized_vol=np.std(future[:,j],ddof=1)*np.sqrt(TRADING_DAYS)))
            for fee in fees:
                currents={name:state[(name,fee)][0] for name in (*NAMES,"EqualWeight") if (name,fee) in state}
                model=kernel_variants(R,p,signals,currents,fee)
                model["EqualWeight"]=(np.full(R.shape[1],1/R.shape[1]),dict(success=True,iterations=0))
                for name,(target,d) in model.items():
                    key=(name,fee);old,nav=state.get(key,(np.r_[np.zeros(R.shape[1]-1),1.],1.))
                    scale,turn=trade(old,target,fee)
                    weights.append(dict(seed=seed,month=month,policy=name,fee=fee,**{f"w{j}":w for j,w in enumerate(target)},
                                        predicted_vol=float(np.std(R@target,ddof=0)*np.sqrt(TRADING_DAYS/HORIZON)),
                                        **d))
                    w=target.copy()
                    for day,r in enumerate(future):
                        gross=1+float(w@r);actual=gross*(scale if day==0 else 1.)
                        nav*=actual;w=w*(1+r)/gross
                        daily.append(dict(seed=seed,month=month,day=month*HORIZON+day,policy=name,fee=fee,
                            daily_return=actual-1,nav=nav,turnover=turn if day==0 else 0.,cost=1-scale if day==0 else 0.))
                    state[key]=(w,nav)
        print("Exp15 completed seed",seed,flush=True)
    d=pd.DataFrame(daily);w=pd.DataFrame(weights);s=pd.DataFrame(signalrows)
    rows=[]
    for (seed,policy,fee),g in d.groupby(["seed","policy","fee"],sort=False):
        r=perf(g);q=w[(w.seed==seed)&(w.policy==policy)&(w.fee==fee)]
        v=np.sort(g.daily_return.to_numpy())
        rows.append(dict(seed=seed,policy=policy,fee=fee,**r,Vol=float(g.daily_return.std()*np.sqrt(TRADING_DAYS)),
                Calmar=float(r["CAGR"]/-r["MDD"]) if r["MDD"]<0 else np.nan,
                CVaR99=float(-v[:max(1,int(np.ceil(.01*len(v))))].mean()),RiskWeight=float(1-q.w3.mean()),CashWeight=float(q.w3.mean())))
    m=pd.DataFrame(rows)
    agg=m.groupby(["policy","fee"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    assoc=[]
    for name in ("raw","log","shrink","macro","mean_kernel"):
        for (seed,asset),g in s.groupby(["seed","asset"]):
            for outcome in ("realized_return","realized_min","realized_vol"):
                rho=spearmanr(g[name],g[outcome]).statistic if g[name].nunique()>1 and g[outcome].nunique()>1 else np.nan
                assoc.append(dict(signal=name,seed=seed,asset=asset,outcome=outcome,rho=rho))
    a=pd.DataFrame(assoc)
    rng=np.random.default_rng(9515)
    pairs=[]
    for fee in fees:
        base=m[(m.policy=="Exp15_LogReward")&(m.fee==fee)].set_index("seed")
        for policy in m.policy.unique():
            if policy=="Exp15_LogReward":continue
            other=m[(m.policy==policy)&(m.fee==fee)].set_index("seed")
            for metric in ("CAGR","Sharpe","MDD","Turnover","TradingCost"):
                dif=(other[metric]-base[metric]).dropna().to_numpy()
                if len(dif):
                    sample=rng.choice(dif,(2000,len(dif)),replace=True).mean(axis=1)
                    pairs.append(dict(policy=policy,fee=fee,metric=metric,n=len(dif),
                        paired_mean=dif.mean(),ci_lo=np.quantile(sample,.025),ci_hi=np.quantile(sample,.975)))
    for frame,name in ((d,"daily.csv"),(w,"weights_and_solver.csv"),(s,"kernel_signals.csv"),(m,"metrics_by_seed.csv"),
                       (agg,"summary.csv"),(a,"signal_associations.csv"),(pd.DataFrame(pairs),"paired_policy_comparison.csv")):
        frame.to_csv(out/name,index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref=agg[np.isclose(agg.fee,min(fees,key=lambda x:abs(x-.001)))]
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for _,r in ref.iterrows():
        label=r.policy.replace("Exp15_","")
        axs[0].scatter(r.Turnover,r.Sharpe);axs[0].annotate(label,(r.Turnover,r.Sharpe),fontsize=8)
        axs[1].scatter(-r.MDD,r.CAGR);axs[1].annotate(label,(-r.MDD,r.CAGR),fontsize=8)
    axs[0].set(xlabel="Annual turnover",ylabel="Mean Sharpe");axs[1].set(xlabel="Mean drawdown magnitude",ylabel="Mean CAGR")
    fig.suptitle("Exp15 synthetic only: fee sensitivity and risk-return")
    fig.tight_layout();fig.savefig(out/"kernel_tradeoff.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for name,g in agg.groupby("policy"):ax.plot(g.fee,g.Sharpe,"o-",label=name.replace("Exp15_",""))
    ax.set(xlabel="Cost per dollar transacted",ylabel="Mean Sharpe",title="Synthetic policy fee sensitivity")
    ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(out/"fee_sensitivity.png",dpi=150);plt.close(fig)
    net=ref.sort_values("Sharpe",ascending=False)
    table=net[["policy","CAGR","Sharpe","MDD","CVaR95","RiskWeight","Turnover","TradingCost"]].to_string(index=False,float_format=lambda x:f"{x:.5f}")
    (out/"report.md").write_text(f"""# Exp15 — Pricing kernel reward with trading frictions

Synthetic European option market only. No historical options or actual order functionality.
{len(seeds)} prespecified independent seeds, {months} months per seed, 756-day initial fit; same stage1
market, seeded forecast and exact self-financing cost accounting. Cost levels {list(fees)}.
Long-only, risky asset cap 45%, full-investment incl cash. All constants frozen before evaluation.

Raw ratio reward is 0.015 max(Q(A)/P(A)-1,0), log ratio is Stage1 KernelReward,
defensive uses the opposite sign. A is monthly return < -5%. Conditional mean
kernel E_P[M|A] = discount Q(A)/P(A), so discount-normalized reward is algebraically
identical to RawRatio, not independent information. Clipped shrink caps ratios at
4x then shrinks towards 1 by 50%. Macro score uses five fixed economic state
bins and weighted crash/bear log ratios (60/40), with 0.001 pseudomass;
empty bins use floor/pseudomass and are not treated as measured probabilities.
Partial adjustment 0.5, deadband 1.5 percentage points; cap restored after drift.
CostAware minimizes CRRA loss minus linear log reward plus fee times L1 risky trading,
via exact epigraph constraints and analytic gradient; utility cost term is a first-order
approximation, trading execution in simulation uses exact self-financing fees.

## Mean across seeds, fee {float(net.fee.iloc[0]):.3%}
```
{table}
```

Compare per-seed paired differences and bootstrap intervals in paired_policy_comparison.csv;
intervals are unadjusted for multiple policy comparisons and exploration only.
Correlations are calculated within seed and asset, excluding constant signals; no causal claim.
Risk reduction may result from lower risky exposure, see Exp11; fewer trades are not automatically
higher net Sharpe. No hyperparameter search or held-out final candidate selection here.
Q is a state-price measure not a prediction; P-Q discrepancy is not P forecast error.
""",encoding="utf-8")
    write_inference(out)
    print(table,flush=True)
    return agg

def write_inference(out):
    """Additional paired sign-flip sensitivity, Holm across policy contrasts.

    Sign-flip assumes symmetric paired differences under the null. It is an
    exploratory check, not an exact test of a general mean-zero null.
    """
    out=Path(out)
    metrics=pd.read_csv(out/"metrics_by_seed.csv")
    rows=[];rng=np.random.default_rng(4515)
    for fee in metrics.fee.unique():
        bas=metrics[(metrics.policy=="Exp15_LogReward")&(metrics.fee==fee)].set_index("seed")
        for policy in metrics.policy.unique():
            if policy=="Exp15_LogReward":continue
            alt=metrics[(metrics.policy==policy)&(metrics.fee==fee)].set_index("seed")
            for metric in ("CAGR","Sharpe","MDD","Turnover"):
                d=(alt[metric]-bas[metric]).dropna().to_numpy()
                n=len(d)
                if not n:continue
                if n<=16:
                    signs=1-2*((np.arange(2**n,dtype=np.uint64)[:,None]>>np.arange(n,dtype=np.uint64))&1).astype(float)
                    pval=np.mean(np.abs(signs@d)>=abs(np.sum(d))-1e-14)
                    method="exact_sign_flip"
                else:
                    signs=rng.choice([-1.,1.],(8192,n))
                    pval=(1+np.count_nonzero(np.abs(signs@d)>=abs(np.sum(d))-1e-14))/(len(signs)+1)
                    method="MC_sign_flip"
                rows.append(dict(policy=policy,fee=fee,metric=metric,n=n,p_signflip=pval,method=method))
    df=pd.DataFrame(rows);df["p_holm"]=np.nan
    for (fee,metric),sub in df.groupby(["fee","metric"]):
        ordered=sub.sort_values("p_signflip")
        df.loc[ordered.index,"p_holm"]=np.minimum(1,np.maximum.accumulate(ordered.p_signflip.to_numpy()*np.arange(len(ordered),0,-1)))
    df.to_csv(out/"multiplicity.csv",index=False)
    paired=pd.read_csv(out/"paired_policy_comparison.csv")
    fee=min(metrics.fee.unique(),key=lambda x:abs(x-.001))
    selected=paired[(paired.fee==fee)&paired.policy.isin(["Exp15_MacroKernel","Exp15_Partial","Exp15_CostAware","EqualWeight"])&paired.metric.isin(["Sharpe","Turnover"])]
    merged=selected.merge(df[["policy","fee","metric","p_holm"]],on=["policy","fee","metric"],how="left")
    table=merged[["policy","metric","n","paired_mean","ci_lo","ci_hi","p_holm"]].to_string(index=False,float_format=lambda x:f"{x:.5f}")
    marker="## Paired inference and multiple comparisons"
    report=(out/"report.md").read_text(encoding="utf-8").split(marker)[0].rstrip()
    (out/"report.md").write_text(report+"\n\n"+marker+f" (fee {fee:.3%})\n\nPaired differences vs LogReward. Bootstrap confidence intervals are pointwise; sign-flip p-values with Holm adjustment across policy contrasts per metric and cost in multiplicity.csv. Sign-flip assumes symmetric null differences; exploratory only.\n\n```\n{table}\n```\n",encoding="utf-8")
    return df


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",nargs="+",type=int,default=DEFAULT_SEEDS)
    ap.add_argument("--months",type=int,default=24)
    ap.add_argument("--fees",nargs="+",type=float,default=[0.,.001,.003])
    ap.add_argument("--output",type=Path,default=Path("research_results_stage2")/"Exp15")
    a=ap.parse_args()
    if a.months<2 or len(set(a.seeds))!=len(a.seeds) or not all(0<=x<.1 for x in a.fees):ap.error("invalid config")
    run(a.output,a.seeds,a.months,tuple(sorted(set(a.fees))))

if __name__=="__main__":main()



