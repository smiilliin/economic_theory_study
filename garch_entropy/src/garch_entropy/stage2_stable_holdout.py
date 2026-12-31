"""Exp19 follow-up: numerically stable coarse partition and W1 signal holdout.
New independent seed set chosen before evaluation, no tuning.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .stage2_market import forecasts2
from .stage2_core import Book,covariance,risky_mix,summarize,paired_bootstrap
from .stage2_regimes import rank_radius
from .policies import solve

KEYS={"DRO_quantileCG":"quantile_cg","DRO_standardCG":"standard_cg","DRO_quantileJS":"quantile_js","DRO_W1":"wasserstein","DRO_stdW1":"wasserstein_std"}
def seedrun(seed):
    mode="regime" if seed%2==0 else "stationary"
    books={};hist={k:[] for k in KEYS.values()};rows=[];weights=[]
    for m,R,p,ss,td,dd,days,regime in forecasts2(seed,12,mode):
        cov=covariance(R,p);eq=np.full(4,.25)
        specs={"EqualWeight":(eq,{}),"DRO_fixed":solve(R,p,"dro",radius=.03)}
        for name,k in KEYS.items():
            val=float(np.mean([s[k] for s in ss]))
            rad=rank_radius(val,hist[k]);hist[k].append(val)
            w,d=solve(R,p,"dro",radius=rad)
            specs[name]=(w,d)
            specs["EqualMatch_"+name]=risky_mix(eq,exposure=1-w[-1],cov=cov)
        for name,(w,d) in specs.items():
            b=books.setdefault(name,Book(4,.001))
            path,weight=b.step(w,days,m,seed,name,regime,cov,d);rows.extend(path);weights.append(weight)
    return summarize(pd.DataFrame(rows)),pd.DataFrame(weights)

def main():
    root=Path("research_results_stage2/Exp19/stable_holdout");root.mkdir(parents=True,exist_ok=True)
    import json
    (root/"config.json").write_text(json.dumps(dict(seeds=list(range(4101,4131)),months=12,fee=.001,range=[.015,.045],warmup=6),indent=2))
    results=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        fs={pool.submit(seedrun,s):s for s in range(4101,4131)}
        for f in as_completed(fs):
            results.append(f.result());print("stable holdout",len(results),"/30",flush=True)
    m,w=[pd.concat([r[j] for r in results],ignore_index=True) for j in [0,1]]
    a=m.groupby("policy").mean(numeric_only=True).reset_index()
    a=a.merge(w.groupby("policy").radius.mean().rename("mean_radius"),on="policy",how="left")
    m.to_csv(root/"metrics_by_seed.csv",index=False);w.to_csv(root/"optimization_diagnostics.csv",index=False);a.to_csv(root/"summary.csv",index=False)
    paired_bootstrap(m).to_csv(root/"paired_policy_comparison.csv",index=False)
    # Explicit same-risk baseline differences.
    comparisons=[]
    for name in KEYS:
        b=m[m.policy=="EqualMatch_"+name].copy();x=m[m.policy==name].copy()
        mm=pd.concat([x,b]);z=paired_bootstrap(mm,base="EqualMatch_"+name)
        comparisons.append(z)
    pd.concat(comparisons).to_csv(root/"paired_risk_matched.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5));a.sort_values("Sharpe").plot.barh(x="policy",y="Sharpe",ax=ax,legend=False)
    fig.tight_layout();fig.savefig(root/"sharpe.png",dpi=150);plt.close(fig)
    (root/"report.md").write_text("# Exp19 follow-up holdout\n\n30 new seeds 4101–4130, 12 months, fixed params. Quantile and standardized CG and W1 chosen for numerical stability demonstrated in Exp12–14, not because of policy performance. 6-period neutral warmup, past-only rank mapping. Synthetic only; compare risk-matched baselines and paired CIs.\n\n```\n"+a[["policy","CAGR","Sharpe","MDD","RiskyWeight","mean_radius"]].to_string(index=False)+"\n```\n",encoding="utf8")
    print(a[["policy","CAGR","Sharpe","MDD","RiskyWeight","mean_radius"]].to_string(index=False),flush=True)
if __name__=="__main__":main()

