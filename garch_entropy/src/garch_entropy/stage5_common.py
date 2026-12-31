"""Stage5 common read-only historical inputs and Stage4 reproducibility check."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from .stage4_historical import ROOT, OUT as OLD, SNAP, PRICE,HIST,SYMS,load_prices,scheduled_prices,portfolio
from .stage3_physical import joint_marginal_scenarios
from .stage3_portfolio import validate_current

OUT=Path('research_results_stage5')
DISTS=('P','Arithmetic20','Geometric20','Macro20','MeanPreserving20','QFallback')
ASSETS=SYMS+['SGOV']
def setup():
    OUT.mkdir(exist_ok=True);(OUT/'.gitignore').write_text('*\n!.gitignore\n',encoding='utf8')
def hash_inputs():
    files=[OLD/f for f in ['intake.csv','calibration.csv','portfolio_summary.csv','portfolio_targets.csv','portfolio_daily.csv','forecast_scores.csv']]
    files += list(OLD.glob('distributions/*/*.csv'))+list(PRICE.glob('*.csv'))+[SNAP/'treasury_curve_raw.csv']
    dates=pd.read_csv(OLD/'intake.csv').query("status=='selected'").date
    files += [HIST/d/t/f for d in dates for t in SYMS for f in ['response.json','metadata.json','chain_normalized.csv']]
    rows=[]
    for f in sorted(set(files)):
        h=hashlib.sha256(f.read_bytes()).hexdigest()
        rows.append(dict(path=f.as_posix(),bytes=f.stat().st_size,sha256=h))
    return pd.DataFrame(rows)
def reproduce():
    setup();oldhash=hash_inputs();oldhash.to_csv(OUT/'input_manifest.csv',index=False)
    prices=load_prices();dates=scheduled_prices(prices);d=pd.read_csv(OLD/'calibration.csv')
    target,path,summary=portfolio(d,prices,dates)
    rows=[]
    for label,replayed,keys in [('portfolio_summary',summary,['policy','fee']),('portfolio_targets',target,['policy','date']),('portfolio_daily',path,['policy','fee','date'])]:
        orig=pd.read_csv(OLD/f'{label}.csv')
        merged=orig.merge(replayed,on=keys,suffixes=('_old','_new'),how='outer',indicator=True)
        columns=[c for c in orig.select_dtypes('number').columns if c in replayed and c not in keys]
        for c in columns:
            v=merged[c+'_old'].to_numpy(float);w=merged[c+'_new'].to_numpy(float)
            diff=np.abs(v-w);finite=np.isfinite(diff)
            rows.append(dict(dataset=label,column=c,n=len(merged),unmatched=int((merged._merge!='both').sum()),nan_mismatch=int((np.isnan(v)!=np.isnan(w)).sum()),max_abs_difference=float(diff[finite].max()) if finite.any() else 0.))
    # Independent schema, dates and Q acceptance checks for cached inputs.
    data=[]
    for r in d.itertuples():
        folder=OLD/'distributions'/r.date; f=pd.read_csv(folder/f'{r.ticker}.csv')
        chain=pd.read_csv(HIST/r.date/r.ticker/'chain_normalized.csv')
        assert chain.asof_valid.all() and (chain.requested_date==r.date).all()
        assert str(r.expiry) in set(chain.expiry.astype(str))
        assert bool(r.wide_feasible)==('Q' in f)
        assert np.all(np.diff(f.state)>0)
        for c in f.columns[1:]:
            assert np.isfinite(f[c]).all() and (f[c]>=0).all() and abs(f[c].sum()-1)<1e-7
        data.append(dict(date=r.date,ticker=r.ticker,expiry=r.expiry,n_contracts=len(chain),n_states=len(f),Q=bool(r.wide_feasible),quote_asof_valid=int(chain.asof_valid.sum())))
    checks=pd.DataFrame(rows);checks.to_csv(OUT/'stage4_reproduction_check.csv',index=False)
    pd.DataFrame(data).to_csv(OUT/'stage4_input_validation.csv',index=False)
    assert (checks.unmatched==0).all() and (checks.nan_mismatch==0).all() and checks.max_abs_difference.max()<1e-7
    assert oldhash.equals(hash_inputs())
    print("Stage4 reproduced",len(checks),"metrics; max diff",checks.max_abs_difference.max(),flush=True)
def load_contexts():
    from .stage5_fusion import mean_preserving
    prices=load_prices();d=pd.read_csv(OLD/'calibration.csv');dates=scheduled_prices(prices)
    close=pd.concat({t:prices[t].adj_close for t in ASSETS},axis=1).dropna()
    contexts=[]
    for i,date in enumerate(dates[:-1]):
        dt=str(date.date()); g=d[d.date==dt].set_index('ticker')
        if not set(SYMS)<=set(g.index):raise ValueError('missing planned cohort')
        D=int(g.D.iloc[0]); h=np.log(close.loc[:date,SYMS]).diff().dropna().tail(756).to_numpy()
        cash=float(np.expm1(np.log(close.loc[:date,'SGOV']).diff().dropna().tail(63).mean()*D))
        folder=OLD/'distributions'/dt; fs=[pd.read_csv(folder/f'{t}.csv') for t in SYMS]
        factors=[np.exp(float(g.loc[t,'dividend_yield_proxy'])*float(g.loc[t,'T'])) for t in SYMS]
        support=[]
        for f,a in zip(fs,factors):
            f=f.copy(); f.state*=a
            if 'Q' in f:
                mass,diag=mean_preserving(f.state.to_numpy(),f.P.to_numpy(),f.Q.to_numpy(),theta=.2,kind='geometric')
                if mass is None: raise RuntimeError('Mean preserving support failed: '+str(diag))
                f['MeanPreserving20']=mass
                f['QFallback']=f.Q
            support.append(f)
        # Supplementary, predeclared shrink-to-cross-sectional P mean, only on
        # Q-eligible assets. This keeps the missingness rule identical.
        cross=float(np.mean([f.state@f.P for f in support]))
        for f in support:
            if 'Q' not in f:continue
            s=f.state.to_numpy();p=f.P.to_numpy();q=f.Q.to_numpy();mu=float(s@p)
            target=.5*mu+.5*cross
            for label,b,kind,goal in [('MeanPreservingArithmetic20',q,'arithmetic',mu),('ShrinkPreservingGeo20',q,'geometric',target),('ShrinkPreservingArithmetic20',q,'arithmetic',target),('PShrink05',p,'geometric',target)]:
                mass,diag=mean_preserving(s,p,b,theta=.2,target=goal,kind=kind)
                if mass is None:raise RuntimeError('Supplementary fusion infeasible '+str(diag))
                f[label]=mass
        scenarios={}
        for name in DISTS+('MeanPreservingArithmetic20','ShrinkPreservingGeo20','ShrinkPreservingArithmetic20','PShrink05'):
            m=[(f.state.to_numpy(),f[name if name in f else 'P'].to_numpy()) for f in support]
            R,p,_=joint_marginal_scenarios(m,h,horizon=D,paths=4096,seed=702,cash_return=cash)
            scenarios[name]=(R,p)
        # historical empirical mean of prior non-overlapping horizon blocks only
        past=close.loc[:date,SYMS]
        block=past.pct_change(D).dropna().iloc[::-D]
        longmean=np.r_[block.mean().to_numpy(),cash]
        ex=close.index[close.index>date][0];end=close.index[close.index>dates[i+1]][0]
        coverage=sum('Q' in f for f in fs)
        contexts.append(dict(date=date,execution=ex,end=end,D=D,folder=folder,h=h,scenarios=scenarios,coverage=coverage,prior_mean=longmean,frames=support))
    return close,contexts
if __name__=='__main__':reproduce()
