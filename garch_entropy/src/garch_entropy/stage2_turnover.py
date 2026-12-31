"""Additional stage 2 Exp11 turnover budget matching, no new forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from .synthetic import market,HORIZON,RF,TRADING_DAYS
from .experiments import trade
from .stage2_core import Book,summarize
def run(root=Path("research_results_stage2/Exp11")):
    w=pd.read_csv(root/"weights.csv");d=pd.read_csv(root/"daily.csv")
    dd=d[d.policy=="DRO_fixed"];targets=w[w.policy.isin(["EqualWeight","MV","Equal_exposure_matched","MV_exposure_matched"])]
    rows=[];checks=[]
    for seed,g in targets.groupby("seed"):
        months=g.month.nunique();x,*rest=market(seed,months);warmup=rest[-1]
        for key,t in g.groupby("policy"):
            name=key+"_turnover_budget"; b=Book(4,float(t.fee.iloc[0]))
            for _,r in t.sort_values("month").iterrows():
                m=int(r.month); budget=float(dd[(dd.seed==seed)&(dd.month==m)].turnover.sum())
                desired=r[["w0","w1","w2","w3"]].to_numpy(float)
                current=b.w.copy()
                def vector(step):
                    a=current+step*(desired-current)
                    excess=np.maximum(a[:-1]-.45,0);a[:-1]-=excess;a[-1]+=excess.sum()
                    return a
                if trade(current,vector(1),b.fee)[1]<=budget:step=1.
                else:
                    lo,hi=0.,1.
                    for _ in range(40):
                        mid=(lo+hi)/2
                        if trade(current,vector(mid),b.fee)[1]<=budget:lo=mid
                        else:hi=mid
                    step=lo
                target=vector(step)
                start=warmup+m*HORIZON
                path=np.c_[np.expm1(x[start:start+HORIZON]),np.full(HORIZON,np.expm1(RF/TRADING_DAYS))]
                result,_=b.step(target,path,m,seed,name,"stage1",np.zeros((4,4)))
                rows.extend(result);actual=sum(z["turnover"] for z in result)
                checks.append(dict(seed=seed,month=m,policy=name,budget=budget,actual=actual,
                                   target_risk=1-target[-1],dro_risk=1-float(w[(w.seed==seed)&(w.month==m)&(w.policy=="DRO_fixed")].w3.iloc[0]),step=step))
    frame=pd.DataFrame(rows);summary=summarize(frame)
    summary.to_csv(root/"turnover_matched_comparison.csv",index=False)
    pd.DataFrame(checks).to_csv(root/"turnover_match_diagnostics.csv",index=False)
    # Report matched budget, not falsely claim equality where target exhausted.
    print(summary.groupby("policy")[["CAGR","Sharpe","MDD","RiskyWeight","Turnover"]].mean().to_string())
if __name__=="__main__":run()

