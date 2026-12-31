"""Exp17–20: regime diagnostics, independent seeds, past-only information-DRO.
Research only. Stage 1 files and results are not modified.
"""
from pathlib import Path
import argparse,json,os
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .stage2_market import forecasts2
from .stage2_core import Book,covariance,risky_mix,summarize,paired_bootstrap
from .policies import solve
from .synthetic import HORIZON,TRADING_DAYS

SIGNALS=("kl","cg_kl","js","down_kl","micro_kl","forecast_sd")
RADII={"DRO_rankKL":"kl","DRO_CG":"cg_kl","DRO_JS":"js","DRO_down":"down_kl",
       "DRO_micro":"micro_kl","DRO_vol":"forecast_sd","DRO_macro_micro":"macro_micro"}

def rank_radius(value,history,warmup=6):
    # Past-only empirical percentile; fixed neutral warm-up, nominal mean .03
    # when ranks are uniform. Actual means reported separately.
    a=np.asarray(history,dtype=float);a=a[np.isfinite(a)]
    if len(a)<warmup or not np.isfinite(value):return .03
    rank=(np.sum(a<value)+.5*np.sum(a==value)+.5)/(len(a)+1)
    return float(np.clip(.015+.03*rank,.015,.045))

def one_seed(args):
    seed,months,mode,phase,fee=args
    books={};daily=[];weights=[];signals_out=[];history={s:[] for s in SIGNALS}
    old_radius=.03
    for m,R,p,ss,td,dd,days,regime in forecasts2(seed,months,mode):
        cov=covariance(R,p);eq=np.full(R.shape[1],1/R.shape[1])
        mv,mvd=solve(R,p,"mv");crra,crrad=solve(R,p,"crra")
        fixed,fd=solve(R,p,"dro",radius=.03)
        targets={"EqualWeight":(eq,{}),"MV":(mv,mvd),"CRRA":(crra,crrad),
            "DRO_fixed":(fixed,fd),
            "Equal_fixedvol":risky_mix(eq,vol=.08*np.sqrt(HORIZON/TRADING_DAYS),cov=cov),
            "Equal_exposure_matched":risky_mix(eq,exposure=1-fixed[-1],cov=cov),
            "MV_exposure_matched":risky_mix(mv,exposure=1-fixed[-1],cov=cov),
            "Equal_vol_matched":risky_mix(eq,vol=np.sqrt(fixed@cov@fixed),cov=cov),
            "MV_vol_matched":risky_mix(mv,vol=np.sqrt(fixed@cov@fixed),cov=cov)}
        current={s:float(np.mean([z[s] for z in ss])) for s in SIGNALS}
        rad={s:rank_radius(current[s],history[s]) for s in SIGNALS}
        rad["macro_micro"]=(rad["cg_kl"]+rad["micro_kl"])/2
        for name,s in RADII.items():
            w,d=solve(R,p,"dro",radius=rad[s])
            targets[name]=(w,d)
            targets["EqualMatch_"+name]=risky_mix(eq,exposure=1-w[-1],cov=cov)
        # Exact stage1 mapping comparator, plus placebo using one-period lag.
        w,d=solve(R,p,"dro",radius=float(np.clip(.01+.5*current["kl"],.01,.15)))
        targets["DRO_stage1map"]=(w,d)
        targets["DRO_lagCG"]=solve(R,p,"dro",radius=old_radius)
        old_radius=rad["cg_kl"]
        # Separate macro and micro dynamic risk-aversion hypotheses.
        for name,s in [("CRRA_fullKL","kl"),("CRRA_macro","cg_kl"),("CRRA_micro","micro_kl")]:
            gamma=4*(1+min(3,10*current[s]))
            w,diag=solve(R,p,"crra",gamma=gamma);diag["gamma"]=gamma
            targets[name]=(w,diag)
        lograt=np.maximum(np.log(np.maximum([s["down_ratio"] for s in ss],1e-10)),0)
        targets["KernelReward"]=solve(R,p,"crra",asset_penalty=np.r_[-.015*lograt,0.])
        targets["KernelDefensive"]=solve(R,p,"crra",asset_penalty=np.r_[.015*lograt,0.])
        targets["DRO_tCopula"]=solve(*td,"dro",radius=.03)
        targets["DRO_dynamicCorr"]=solve(*dd,"dro",radius=.03)
        # Fixed partial adjustment ablation, based on actual drifted weights.
        for name,base in [("DRO_fixed_partial","DRO_fixed"),("DRO_CG_partial","DRO_CG")]:
            prior=books[name].w if name in books else np.r_[np.zeros(R.shape[1]-1),1.]
            tw,diag=targets[base]
            new=.5*prior+.5*tw
            cap=np.maximum(new[:-1]-.45,0);new[:-1]-=cap;new[-1]+=cap.sum()
            targets[name]=(new,dict(diag,adjustment=.5))
        # Only after targets are frozen append observed signals and outcome labels.
        for s in SIGNALS:history[s].append(current[s])
        for j,z in enumerate(ss):
            actual=days[:,j];c=np.cumprod(1+actual)-1
            signals_out.append(dict(z,phase=phase,mode=mode,regime=regime,
                future_return=float(c[-1]),future_vol=float(actual.std(ddof=1)*np.sqrt(TRADING_DAYS)),
                future_min=float(c.min()),future_cvar=float(-np.sort(actual)[:2].mean())))
        for name,(w,diag) in targets.items():
            book=books.setdefault(name,Book(R.shape[1],fee))
            rows,weight=book.step(w,days,m,seed,name,regime,cov,diag)
            daily.extend(dict(r,phase=phase,mode=mode) for r in rows)
            weights.append(dict(weight,phase=phase,mode=mode))
    return pd.DataFrame(daily),pd.DataFrame(weights),pd.DataFrame(signals_out)

def association(signal):
    rows=[]
    keys=("kl","reverse_kl","jeffreys","js","hellinger","wasserstein","wasserstein_std",
          "cg_kl","cg_js","micro_kl","down_kl","cg_share","down_ratio","forecast_sd")
    for (mode,asset),g in signal.groupby(["mode","asset"]):
        for s in keys:
            if s not in g:continue
            for y in ["future_return","future_vol","future_min","future_cvar"]:
                valid=g[[s,y]].replace([np.inf,-np.inf],np.nan).dropna()
                rho=spearmanr(valid[s],valid[y]).statistic if len(valid)>2 else np.nan
                rows.append(dict(mode=mode,asset=asset,signal=s,outcome=y,n=len(valid),rho=rho))
    return pd.DataFrame(rows)

def run(args):
    root=args.output;root.mkdir(parents=True,exist_ok=True)
    # Disjoint, predeclared seed sets. Both DGPs represented in each phase.
    jobs=[(1001+i,args.months,"regime" if i%2 else "stationary","exploration",args.fee) for i in range(args.explore)]
    jobs += [(2101+i,args.months,"regime" if i%2 else "stationary","final",args.fee) for i in range(args.final)]
    config=dict(months=args.months,explore=args.explore,final=args.final,fee=args.fee,workers=args.workers,
                seeds=[dict(seed=j[0],mode=j[2],phase=j[3]) for j in jobs],radius="past empirical rank nominal mean .03, [0.015,0.045], 6-period warmup",risk_cap=.45)
    (root/"config.json").write_text(json.dumps(config,indent=2),encoding="utf8")
    cache=root/"seed_cache";cache.mkdir(exist_ok=True)
    results=[]
    # Seed checkpoints allow rerunning an interrupted research batch.
    pending=[]
    for j in jobs:
        file=cache/f"{j[0]}_{j[1]}_{j[2]}_{j[3]}_{j[4]}.pkl"
        if file.exists():
            import pickle
            with file.open("rb") as f:results.append(pickle.load(f))
        else:pending.append((j,file))
    if pending:
        import pickle
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(one_seed,j):(j,file) for j,file in pending}
            for f in as_completed(futures):
                j,file=futures[f]
                result=f.result()
                tmp=file.with_suffix(".tmp")
                with tmp.open("wb") as stream:pickle.dump(result,stream)
                tmp.replace(file);results.append(result)
                print("finished",j[3],j[0],j[2],"paths",len(results),"/",len(jobs),flush=True)
    if not results:raise RuntimeError("No seeds")
    daily,weights,sig=[pd.concat([r[i] for r in results],ignore_index=True) for i in range(3)]
    daily=daily.sort_values(["phase","seed","policy","day"]);weights=weights.sort_values(["phase","seed","policy","month"])
    met=summarize(daily,("phase","mode","seed","policy"))
    final=met[met.phase=="final"]
    if final.empty:final=met
    summary=final.groupby("policy").mean(numeric_only=True).drop(columns=["seed"],errors="ignore").reset_index()
    rad=weights[weights.phase==final.phase.iloc[0]].groupby("policy").agg(mean_radius=("radius","mean"),mean_pred_vol=("predicted_vol","mean"))
    summary=summary.merge(rad,on="policy",how="left")
    # Regime segments are noncontiguous; pooled MDD is explicitly not a
    # chronological drawdown (report only average daily metrics).
    regime=summarize(daily[daily.phase==final.phase.iloc[0]],("mode","seed","regime","policy"))
    regime_summary=regime.groupby(["mode","regime","policy"]).agg(mean_daily_CVaR95=("CVaR95","mean"),
        mean_sharpe=("Sharpe","mean"),mean_ann_return=("CAGR","mean"),mean_risky=("RiskyWeight","mean"),
        mean_vol=("Volatility","mean"),n_paths=("seed","nunique"),days=("Days","sum")).reset_index()
    associations=association(sig[sig.phase==final.phase.iloc[0]])
    paired=paired_bootstrap(final,base="DRO_fixed")
    # Bonferroni simultaneous intervals: conservative handling of policy search.
    # The ordinary intervals remain exploratory; familywise interval computed
    # directly with same path bootstrap, on independent seed-level differences.
    rng=np.random.default_rng(83021);alpha=.05/max(1,len(paired))
    lo=[];hi=[]
    for _,r in paired.iterrows():
        x=final[final.policy==r.policy].set_index("seed")[r.metric]
        b=final[final.policy=="DRO_fixed"].set_index("seed")[r.metric]
        diff=(x-b).dropna().to_numpy();sim=diff[rng.integers(0,len(diff),size=(12000,len(diff)))].mean(1)
        lo.append(np.quantile(sim,alpha/2));hi.append(np.quantile(sim,1-alpha/2))
    paired["familywise_lo"]=lo;paired["familywise_hi"]=hi
    ablation=summary[summary.policy.str.startswith(("DRO_","CRRA_","Kernel"))].copy()
    # Verify pairing of risk exposure controls.
    for name in RADII:
        x=weights[weights.policy==name].set_index(["phase","seed","month"]).risky_target
        a=weights[weights.policy=="EqualMatch_"+name].set_index(["phase","seed","month"]).risky_target
        ablation.loc[ablation.policy==name,"matched_risk_max_gap"]=(x-a).abs().max()
    tables={"daily.csv":daily,"optimization_diagnostics.csv":weights,"signal_paths.csv":sig,
            "metrics_by_seed.csv":met,"stage2_policy_summary.csv":summary,
            "regime_performance.csv":regime_summary,"signal_associations.csv":associations,
            "paired_policy_comparison.csv":paired,"ablation_summary.csv":ablation}
    for name,df in tables.items():df.to_csv(root/name,index=False)
    # Independent experiment artifact folders, sharing exact same seed data.
    for num,files in {"17":["regime_performance.csv","signal_associations.csv"],"18":["metrics_by_seed.csv","paired_policy_comparison.csv"],
            "19":["stage2_policy_summary.csv","optimization_diagnostics.csv"],"20":["ablation_summary.csv","stage2_policy_summary.csv"]}.items():
        out=root/("Exp"+num);out.mkdir(exist_ok=True)
        for name in files:tables[name].to_csv(out/name,index=False)
    plots(root,summary,final,regime_summary,sig,paired)
    print(summary[["policy","CAGR","Sharpe","MDD","RiskyWeight","mean_radius"]].sort_values("Sharpe",ascending=False).to_string(index=False),flush=True)

def plots(root,summary,final,reg,sig,paired):
    focus=summary[~summary.policy.str.startswith("EqualMatch_")]
    fig,ax=plt.subplots(1,2,figsize=(14,6))
    for _,r in focus.iterrows():
        ax[0].scatter(-r.MDD,r.CAGR);ax[0].annotate(r.policy,(-r.MDD,r.CAGR),fontsize=6)
        ax[1].scatter(r.Turnover,r.Sharpe);ax[1].annotate(r.policy,(r.Turnover,r.Sharpe),fontsize=6)
    ax[0].set(xlabel="MDD magnitude",ylabel="CAGR");ax[1].set(xlabel="Turnover",ylabel="Sharpe")
    fig.tight_layout();fig.savefig(root/"Exp20"/"ablation.png",dpi=150);plt.close(fig)
    names=["EqualWeight","MV","DRO_fixed","DRO_CG","DRO_JS","DRO_vol","DRO_macro_micro"]
    f=final[final.policy.isin(names)]
    fig,ax=plt.subplots(figsize=(11,5));f.boxplot(column="Sharpe",by="policy",ax=ax,rot=20)
    fig.suptitle("");ax.set_title("Independent seed Sharpe");fig.tight_layout();fig.savefig(root/"Exp18"/"seed_distribution.png",dpi=150);plt.close(fig)
    a=paired[(paired.metric=="Sharpe")&paired.policy.isin(names)].sort_values("mean_difference")
    if len(a):
        fig,ax=plt.subplots(figsize=(8,4));ax.errorbar(a.mean_difference,np.arange(len(a)),xerr=[a.mean_difference-a.ci_low,a.ci_high-a.mean_difference],fmt="o")
        ax.axvline(0,color="gray");ax.set_yticks(np.arange(len(a)),a.policy);ax.set_title("Paired Sharpe difference vs fixed DRO, 95% path bootstrap");fig.tight_layout();fig.savefig(root/"Exp18"/"confidence_intervals.png",dpi=150);plt.close(fig)
    sub=reg[(reg["mode"]=="regime")&reg.policy.isin(names)]
    if len(sub):
        piv=sub.pivot(index="regime",columns="policy",values="mean_daily_CVaR95")
        fig,ax=plt.subplots(figsize=(11,6));piv.plot.bar(ax=ax);ax.set_ylabel("Daily CVaR95");ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(root/"Exp17"/"regime_risk.png",dpi=150);plt.close(fig)
    f=sig[(sig.phase==final.phase.iloc[0])&(sig.seed==final.seed.iloc[0])]
    if len(f):
        fig,ax=plt.subplots(figsize=(9,4));g=f.groupby("month")[["cg_kl","micro_kl"]].mean();g.plot.area(ax=ax,alpha=.7);ax.set_ylabel("KL components")
        fig.tight_layout();fig.savefig(root/"Exp19"/"kl_time_series.png",dpi=150);plt.close(fig)
    corr=sig[["kl","cg_kl","js","micro_kl","down_kl","forecast_sd","down_ratio","wasserstein"]].corr(method="spearman")
    fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm");ax.set_xticks(range(len(corr)),corr.columns,rotation=50,ha="right");ax.set_yticks(range(len(corr)),corr.index);fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(root/"Exp17"/"signal_correlation.png",dpi=150);plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--months",type=int,default=24);ap.add_argument("--explore",type=int,default=10)
    ap.add_argument("--final",type=int,default=30);ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--fee",type=float,default=.001);ap.add_argument("--output",type=Path,default=Path("research_results_stage2"))
    a=ap.parse_args()
    if a.months<1 or a.explore+a.final<1:ap.error("No research paths")
    run(a)
if __name__=="__main__":main()

