"""Shared stage 2 research evaluation, preserving the stage 1 modules."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from .experiments import trade
from .synthetic import RF,TRADING_DAYS

def covariance(R,p):
    x=R-p@R
    return (x*p[:,None]).T@x

def risky_mix(base, exposure=None, vol=None, cov=None, fallback=True):
    """Scale a normalized risky sleeve; maintain 45% cap and cash.
    Vol is conditional horizon SD. Infeasible match is clipped and disclosed.
    """
    a=np.maximum(np.asarray(base)[:-1],0)
    if a.sum()<1e-9:
        if not fallback: raise ValueError("Zero risky sleeve")
        a=np.ones_like(a)
    a=a/a.sum()
    maxrisk=min(1.,.45/a.max())
    unitvol=np.sqrt(max(0.,a@cov[:-1,:-1]@a)) if cov is not None else np.nan
    desired=float(exposure if exposure is not None else vol/max(unitvol,1e-15))
    risk=float(np.clip(desired,0,maxrisk))
    return np.r_[risk*a,1-risk],dict(match_desired=desired,match_achieved=risk,match_clipped=bool(abs(desired-risk)>1e-10))

class Book:
    def __init__(self,n,fee):
        self.w=np.r_[np.zeros(n-1),1.]
        self.nav=1.;self.fee=fee
    def step(self,target,future,month,seed,policy,regime,cov,diag=None):
        target=np.asarray(target,float).copy()
        if np.min(target)<-1e-7 or abs(target.sum()-1)>1e-6 or np.max(target[:-1])>.450001:
            raise ValueError("Bad target")
        # Same cost accounting as stage 1.
        scale,turn=trade(self.w,target,self.fee)
        self.w=target
        rows=[]
        for d,r in enumerate(future):
            pre_nav=self.nav
            gross=1+float(self.w@r)
            val=(scale if d==0 else 1)*gross
            self.nav*=val
            self.w=self.w*(1+r)/gross
            rows.append(dict(seed=seed,month=month,day=month*len(future)+d,policy=policy,regime=regime,
                daily_return=val-1,nav=self.nav,risky_weight=1-self.w[-1],cash_weight=self.w[-1],
                turnover=turn if d==0 else 0.,cost=1-scale if d==0 else 0.,
                cost_usd=(1-scale)*pre_nav if d==0 else 0.))
        weight=dict(seed=seed,month=month,policy=policy,regime=regime,fee=self.fee,
            risky_target=1-target[-1],predicted_vol=np.sqrt(max(0.,target@cov@target)),
            **{f"w{j}":v for j,v in enumerate(target)})
        if diag:weight.update(diag)
        return rows,weight

def metrics(d,regime=False):
    r=d.daily_return.to_numpy(); n=len(r)
    nav=np.r_[1,np.cumprod(1+r)]; rf=np.expm1(RF/TRADING_DAYS)
    exc=r-rf; vol=exc.std(ddof=1)*np.sqrt(TRADING_DAYS) if n>1 else np.nan
    down=np.sqrt(np.mean(np.minimum(exc,0)**2))*np.sqrt(TRADING_DAYS)
    cagr=nav[-1]**(TRADING_DAYS/n)-1
    mdd=np.min(nav/np.maximum.accumulate(nav)-1)
    return dict(CAGR=cagr,Sharpe=exc.mean()*TRADING_DAYS/vol if vol>1e-4 else np.nan,
        Sortino=exc.mean()*TRADING_DAYS/down if down>1e-4 else np.nan,
        Calmar=cagr/-mdd if mdd<-1e-8 else np.nan,MDD=mdd,
        CVaR95=-np.sort(r)[:max(1,math.ceil(.05*n))].mean(),
        CVaR99=-np.sort(r)[:max(1,math.ceil(.01*n))].mean(),
        Volatility=vol,RiskyWeight=d.risky_weight.mean(),CashWeight=d.cash_weight.mean(),
        Turnover=d.turnover.sum()*TRADING_DAYS/n,TradingCost=d.cost.sum(),CostNAV=d.cost_usd.sum(),Days=n)

def summarize(d,groups=("seed","policy")):
    rows=[]
    for key,g in d.groupby(list(groups),sort=False):
        rows.append(dict(zip(groups,key),**metrics(g)))
    return pd.DataFrame(rows)

def paired_bootstrap(m,base="DRO_fixed",metrics_list=("CAGR","Sharpe","MDD","CVaR95"),seed=411,nboot=3000):
    rng=np.random.default_rng(seed); rows=[]
    for key in sorted(m.policy.unique()):
        if key==base:continue
        for metric in metrics_list:
            a=m[m.policy==key].set_index("seed")[metric]
            b=m[m.policy==base].set_index("seed")[metric]
            d=(a-b).dropna().to_numpy()
            if len(d)<2:continue
            boot=d[rng.integers(0,len(d),size=(nboot,len(d)))].mean(1)
            # CI across independently seeded paths, not IID daily resampling.
            rows.append(dict(policy=key,baseline=base,metric=metric,n=len(d),mean_difference=d.mean(),
                ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),positive_fraction=np.mean(d>0)))
    return pd.DataFrame(rows)

