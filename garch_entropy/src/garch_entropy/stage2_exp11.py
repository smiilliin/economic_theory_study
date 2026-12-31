"""Exp11: ex-ante risk exposure matching, independent replay of stage 1."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .synthetic import forecasts, RF, TRADING_DAYS,HORIZON
from .policies import solve
from .stage2_core import Book,covariance,risky_mix,summarize,paired_bootstrap

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",type=int,nargs="+",default=[391,472,853])
    ap.add_argument("--months",type=int,default=48)
    ap.add_argument("--fee",type=float,default=.001)
    ap.add_argument("--output",type=Path,default=Path("research_results_stage2/Exp11"))
    a=ap.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
    daily=[];weights=[]
    for seed in a.seeds:
        books={}
        for m,R,p,signals,future in forecasts(seed,a.months):
            cov=covariance(R,p);eq=np.full(R.shape[1],1/R.shape[1])
            mv,mvd=solve(R,p,"mv")
            dro,dd=solve(R,p,"dro",radius=.03)
            exposure=1-dro[-1];vol=np.sqrt(max(0,dro@cov@dro))
            targets={"DRO_fixed":(dro,dd),"EqualWeight":(eq,{}),"MV":(mv,mvd),
                     "Equal_fixedvol":risky_mix(eq,vol=.08*np.sqrt(HORIZON/TRADING_DAYS),cov=cov)}
            for n,w in [("Equal",eq),("MV",mv)]:
                targets[n+"_exposure_matched"]=risky_mix(w,exposure=exposure,cov=cov)
                targets[n+"_vol_matched"]=risky_mix(w,vol=vol,cov=cov)
            for key,(target,diag) in targets.items():
                book=books.setdefault(key,Book(R.shape[1],a.fee))
                d,w=book.step(target,future,m,seed,key,"stage1",cov,diag)
                daily.extend(d);weights.append(w)
        print("Exp11 seed",seed,flush=True)
    d=pd.DataFrame(daily);w=pd.DataFrame(weights);m=summarize(d)
    baseline=w[w.policy=="DRO_fixed"].set_index(["seed","month"])
    match=w[w.policy.str.contains("matched")].copy()
    match["risk_gap"]=match.risky_target-baseline.risky_target.reindex(pd.MultiIndex.from_frame(match[["seed","month"]])).to_numpy()
    match["vol_gap"]=match.predicted_vol-baseline.predicted_vol.reindex(pd.MultiIndex.from_frame(match[["seed","month"]])).to_numpy()
    # Ex-post match: purely diagnostic, linear daily excess return scaled using full
    # realized path, not a feasible backtest or input to any target.
    post=[];rf=np.expm1(RF/TRADING_DAYS)
    for seed,g in d.groupby("seed"):
        b=g[g.policy=="DRO_fixed"].daily_return.to_numpy()
        for key in ["EqualWeight","MV"]:
            x=g[g.policy==key].daily_return.to_numpy()
            factor=np.std(b,ddof=1)/max(np.std(x,ddof=1),1e-12)
            z=rf+factor*(x-rf)
            post.append(dict(seed=seed,policy=key,scale=factor,realized_vol=np.std(z)*np.sqrt(TRADING_DAYS),
                CAGR=np.prod(1+z)**(TRADING_DAYS/len(z))-1,diagnostic_only=True))
    for f,n in [(d,"daily.csv"),(w,"weights.csv"),(m,"risk_matched_comparison.csv"),
        (match,"matching_diagnostics.csv"),(pd.DataFrame(post),"expost_vol_diagnostic.csv"),
        (paired_bootstrap(m),"paired_policy_comparison.csv")]:f.to_csv(out/n,index=False)
    avg=m.groupby("policy").mean(numeric_only=True)
    oldpath=Path("research_results/Exp10/weights_and_solver.csv")
    replay=None
    if oldpath.exists():
        old=pd.read_csv(oldpath).query("policy=='Exp07_DRO'").query("fee==@a.fee")
        joined=w[w.policy=="DRO_fixed"].merge(old,on=["seed","month"],suffixes=("_new","_old"))
        if len(joined):replay=max((joined[f"w{i}_new"]-joined[f"w{i}_old"]).abs().max() for i in range(4))
    cols=["CAGR","Sharpe","MDD","CVaR95","Volatility","RiskyWeight","Turnover"]
    avg.to_csv(out/"summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    avg.Sharpe.sort_values().plot.barh(ax=axes[0],title="Matched policy Sharpe")
    axes[1].scatter(avg.Volatility,avg.CAGR)
    for name,r in avg.iterrows():axes[1].annotate(name,(r.Volatility,r.CAGR),fontsize=7)
    axes[1].set(xlabel="Annual realized volatility",ylabel="CAGR")
    fig.tight_layout();fig.savefig(out/"risk_matched.png",dpi=160);plt.close(fig)
    gaps=match.groupby("policy")[["risk_gap","vol_gap","match_clipped"]].mean().to_string()
    (out/"report.md").write_text(f"# Exp11 — Risk exposure matching\n\nSynthetic stage 1 DGP, seeds {a.seeds}, {a.months} months. Independent replay max DRO target difference: {replay}. Cash-mixed benchmark sleeves scaled to DRO forecast risk or risky weight subject to cap; clips disclosed. Post-hoc realized-vol scaling is diagnostic only.\n\n```\n{avg[cols].to_string(float_format=lambda z:f'{z:.4f}')}\n\n{gaps}\n```\n",encoding="utf-8")
    print(avg[cols].to_string(float_format=lambda z:f"{z:.4f}"),flush=True)
if __name__=="__main__":main()

