"""Stage4: fixed-calendar retrospective historical Market Data pilot.
Research only: no trading or scheduled collection. Quotes cached privately.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, os, argparse, re
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from .stage3_analysis import parse_price
from .stage3_physical import physical_forecasts, joint_marginal_scenarios
from .stage3_q import corrected_quotes, parity_diagnostics, _hard
from .stage3_fusion import forecast_scores, geometric_fusion, arithmetic_fusion, macroscopic_fusion
from .stage3_portfolio import solve_target, empirical_ew, volatility_match, stats, trade
from .pq_engine import kl

SYMS=['MSFT','JPM','XOM','KO','JNJ','CAT']
ROOT=Path('research_results_stage3')
OUT=Path('research_results_stage4')
SNAP=ROOT/'snapshots/20261231T063108Z'
PRICE=ROOT/'Exp23/raw_prices'
HIST=ROOT/'historical_marketdata'
THETA=.20
def load_prices():
    return {t:parse_price(PRICE/f'{t}.csv') for t in SYMS+['SGOV']}
def scheduled_prices(prices):
    x=prices['MSFT'].index
    return x[(x>='2026-01-05')&(x<='2026-12-24')][::21]
def clean_chain(c,t):
    standard=c.optionSymbol.astype(str).str.fullmatch(re.escape(t)+r'\d{6}[CP]\d{8}')
    return c[standard & c.asof_valid & c.quality_valid & (c.strike>0)].copy()
def choose_expiry(date,frames,dates):
    # Choose closest to 21 sessions using listed expiries alone, not fit quality.
    choices=set.intersection(*(set(f.expiry) for f in frames.values()))
    choices=[(abs(len(dates[(dates>date)&(dates<=pd.Timestamp(x))])-21),x) for x in choices if pd.Timestamp(x)>date and pd.Timestamp(x)<=dates[-1]]
    return min(choices)[1] if choices else None
def price_grid(logs, strikes, broad):
    lo,hi=np.quantile(logs,[.001,.999])
    if broad:
        lo=min(lo,np.log(.60),np.log(min(strikes)*.9)) if len(strikes) else min(lo,np.log(.60))
        hi=max(hi,np.log(1.55),np.log(max(strikes)*1.1)) if len(strikes) else max(hi,np.log(1.55))
    # Uniform log nodes plus exact strike nodes, then equivalent histogram cells.
    s=np.exp(np.linspace(lo,hi,401))
    if broad:s=np.unique(np.r_[s,strikes[(strikes>=s[0])&(strikes<=s[-1])]])
    e=np.r_[s[0],(s[:-1]+s[1:])/2,s[-1]]
    counts=np.histogram(np.exp(np.clip(logs,-700,700)),e)[0].astype(float)
    p=counts+1e-6*np.diff(e)/np.diff(e).sum()*max(counts.sum(),1)
    p=p/p.sum()
    return s,p,counts.sum()/len(logs)
def run_forecast(task):
    date,t,expiry,seed=task
    date=pd.Timestamp(date); expiry=pd.Timestamp(expiry)
    prices=parse_price(PRICE/f'{t}.csv')
    c=pd.read_csv(HIST/str(date.date())/t/'chain_normalized.csv')
    c=clean_chain(c,t);c=c[c.expiry==str(expiry.date())].copy()
    hist=prices.loc[:date]; D=len(prices.loc[(prices.index>date)&(prices.index<=expiry)])
    T=(expiry-date).days/365
    row=dict(date=str(date.date()),ticker=t,expiry=str(expiry.date()),D=D,T=T,n_quality=len(c))
    if c.empty or D<10 or T<=0: raise ValueError('No usable chain/horizon')
    spot=float(c.underlyingPrice.median());row['spot']=spot
    stamps=pd.to_datetime(c.updated_utc,utc=True).dt.tz_convert('America/New_York')
    if stamps.dt.date.nunique()!=1 or stamps.dt.date.iloc[0]!=date.date() or not stamps.dt.hour.isin([13,16]).all():raise ValueError('Quote timestamp is not same-session closing snapshot')
    row['quote_timestamp']=str(stamps.iloc[0])
    if np.max(abs(c.underlyingPrice-spot))>0.005*spot or abs(float(hist.close.iloc[-1])/spot-1)>.01:raise ValueError('Option underlying does not match actual close')
    rates=pd.read_csv(SNAP/'treasury_curve_raw.csv');rates['date']=pd.to_datetime(rates.NEW_DATE)
    rr=rates[rates.date<date].sort_values('date').iloc[-1] if (rates.date<date).any() else rates[rates.date<=date].sort_values('date').iloc[-1]
    # Prior session Treasury curve guards reporting availability.
    r=float(np.log1p(np.interp(T*365,[30,45,60,90],[rr.BC_1MONTH,rr.BC_1_5MONTH,rr.BC_2MONTH,rr.BC_3MONTH])/100))
    dy=max(0.,float(hist.loc[hist.index>date-pd.Timedelta(days=365),'dividends'].fillna(0).sum()/spot))
    row.update(rate_cc=r,rate_date=str(rr.date.date()),dividend_yield_proxy=dy)
    fc=physical_forecasts(np.diff(np.log(hist.adj_close)),horizon=D,seed=seed,window=756,paths=24000,models=('StudentT_terminal',),log_dividend_adjustment=dy*T)['StudentT_terminal']
    if 'error' in fc:raise RuntimeError(fc['error'])
    logs=fc['logs']; base_s,base_p,ret=price_grid(logs,np.array([]),False)
    ncall=int(((c.side=='call')&(c.strike>spot)).sum());nput=int(((c.side=='put')&(c.strike<spot)).sum())
    row.update(otm_call=ncall,otm_put=nput,ordinary_retained=ret)
    # Model-dependent American correction; compare same corrected quotes under two supports.
    s,p,ret=price_grid(logs,np.array([]),True)
    q=None; ordinary=None; quote_df=None
    if len(c)>=10 and min(ncall,nput)>=3:
        quotes,carry=corrected_quotes(c,spot,T,r,dividend_yield=dy,method='tree',n_steps=80,max_quotes=16,parity_pairs=3,max_relative_spread=.30)
        z=quotes[quotes.selected.astype(bool)]
        row['corrected_quotes']=len(z)
        row['corrected_puts']=int((z.kind=='put').sum());row['corrected_calls']=int((z.kind=='call').sum())
        if min(row['corrected_puts'],row['corrected_calls'])>=3:
            k=z.strike_rel.to_numpy(float);kind=z.kind.to_numpy();bid=z.euro_bid.to_numpy(float);ask=z.euro_ask.to_numpy(float)
            fwd=carry['forward_rel']; discount=carry['discount']
            s,p,ret=price_grid(logs,k,True)
            ordinary,od,_=_hard(base_s,base_p,k,kind,bid,ask,fwd,discount)
            q,qd,qp=_hard(s,p,k,kind,bid,ask,fwd,discount)
            row.update(ordinary_feasible=ordinary is not None,wide_feasible=q is not None,wide_lp=qd.get('linear_feasible'),wide_error=str(qd.get('error','')),forward_error=qd.get('forward_error'),max_spread_violation=qd.get('max_spread_violation'),carry_forward=fwd,wide_retained=ret)
            if q is not None:
                row.update(kl=kl(q,p),q_outside_ordinary=float(q[(s<base_s[0])|(s>base_s[-1])].sum()))
                z=z.copy();z['fitted_european_price_rel']=qp;quote_df=z
    row['wide_feasible']=q is not None
    row['status']='hard_Q' if q is not None else ('insufficient_raw_OTM' if min(ncall,nput)<3 or len(c)<10 else ('insufficient_corrected_OTM' if min(row.get('corrected_puts',0),row.get('corrected_calls',0))<3 else 'hard_Q_infeasible'))
    pfile=pd.DataFrame({'state':s,'P':p})
    masses={'P':p}
    if q is not None:
        masses.update(Q=q,Geometric20=geometric_fusion(p,q,THETA),Arithmetic20=arithmetic_fusion(p,q,THETA),Macro20=macroscopic_fusion(s,p,q,THETA,'quantile'))
    for name,m in masses.items():pfile[name]=m
    out=OUT/'distributions'/str(date.date());out.mkdir(parents=True,exist_ok=True)
    pfile.to_csv(out/f'{t}.csv',index=False)
    if quote_df is not None:quote_df.to_csv(out/f'{t}_fit.csv',index=False)
    scores=[]
    # Outcome only accessed after the forecast has been constructed; exact expiry required.
    if expiry in prices.index and not (prices.loc[(prices.index>date)&(prices.index<=expiry),'stock_splits']!=0).any():
        actual=float(prices.loc[expiry,'close']/spot-1)
        for name,m in masses.items():
            scores.append(dict(date=row['date'],ticker=t,expiry=row['expiry'],model=name,actual=actual,**forecast_scores(s-1,m,actual,bin_edges=np.r_[s[0],(s[:-1]+s[1:])/2,s[-1]]-1)))
    return row,scores

def safe_run(task):
    try:return run_forecast(task)
    except Exception as e:return dict(date=task[0],ticker=task[1],expiry=task[2],wide_feasible=False,error=type(e).__name__+': '+str(e)),[]

def portfolio(diagnostics,prices,dates):
    # Monthly target policy based on available as-of marginal forecasts.
    # Missing Q uses P, never a soft Q. Execute NEXT completed close.
    # For risk-matching use P joint vol on the same date. Track all calendar
    # dates and skip entire cohort if any asset P is missing; no cherry-picking.
    close=pd.concat({t:prices[t].adj_close for t in SYMS+['SGOV']},axis=1).dropna()
    targets=[]; coverage=[]
    for d in dates:
        sdate=str(d.date());folder=OUT/'distributions'/sdate
        if not all((folder/f'{t}.csv').exists() for t in SYMS):continue
        rows=diagnostics[diagnostics.date==sdate].set_index('ticker')
        if not set(SYMS)<=set(rows.index) or not rows.loc[SYMS,'D'].notna().all():continue
        D=int(rows.D.iloc[0]); h=np.log(close.loc[:d,SYMS]).diff().dropna().tail(756).to_numpy()
        cash=float(np.expm1(np.log(close.loc[:d,'SGOV']).diff().dropna().tail(63).mean()*D))
        marg=[pd.read_csv(folder/f'{t}.csv') for t in SYMS]
        adjust=[np.exp(float(rows.loc[t,'dividend_yield_proxy'])*float(rows.loc[t,'T'])) for t in SYMS]
        def scenario(name):
            m=[(f.state.to_numpy()*a,f[name if name in f else 'P'].to_numpy()) for f,a in zip(marg,adjust)]
            return joint_marginal_scenarios(m,h,horizon=D,paths=4096,seed=702,cash_return=cash)[:2]
        RP,p=scenario('P'); n=RP.shape[1];w={'EqualWeight':empirical_ew(n)};match={}
        w['VolTarget12'],match['VolTarget12']=volatility_match(RP,p,.12*np.sqrt(D/252))
        for name,kind in [('P_MV','mv'),('P_CRRA','crra'),('P_Entropic','entropic'),('FixedDRO','dro')]:
            try:w[name]=solve_target(RP,p,kind)[0]
            except RuntimeError:pass
        for name in ['Geometric20','Arithmetic20','Macro20']:
            R,a=scenario(name); 
            try:
                w[name+'_CRRA']=solve_target(R,a,'crra')[0]
                w[name+'_matchedEW'],match[name+'_matchedEW']=volatility_match(RP,p,stats(RP,p,w[name+'_CRRA'])[1])
                if name=='Geometric20':w['Geometric20_Entropic']=solve_target(R,a,'entropic')[0]
            except RuntimeError:pass
        available=sum('Q' in f for f in marg)
        execution=close.index[close.index>d]
        if not len(execution):continue
        for policy,value in w.items():
            targets.append(dict(date=sdate,execution=str(execution[0].date()),policy=policy,Q_coverage=available,predicted_P_vol=stats(RP,p,value)[1],risky_weight=float(value[:-1].sum()),**match.get(policy,{}),**dict(zip(close.columns,value))))
        coverage.append((sdate,available))
    if not targets:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    target=pd.DataFrame(targets); allx=sorted(target.execution.unique())
    # Common date intersection across policies, no reset gaps; incomplete
    # periods are explicitly not compounded across missing calendar dates.
    drows=[]; summaries=[]
    planned=[str(close.index[close.index>d][0].date()) for d in dates if (close.index>d).any()]
    for policy,g in target.groupby('policy'):
        g=g.set_index('execution')
        for fee in [0,.0005,.001,.003]:
            nav=1.; prev=None; cur=np.r_[np.zeros(len(close.columns)-1),1.]; local=[]; missing=0
            for start,end in zip(planned,planned[1:]):
                if start not in g.index:missing+=1;break
                w=g.loc[start,close.columns].to_numpy(float)
                scale,turn=trade(cur,w,fee);nav*=scale
                holdings=nav*w; x=close.loc[start:end].div(close.loc[start]).to_numpy()
                vals=x@holdings
                for dt,v in zip(close.loc[start:end].index[1:],vals[1:]):
                    local.append(dict(date=str(dt.date()),policy=policy,fee=fee,nav=v,Q_coverage=int(g.loc[start,'Q_coverage']),turnover=turn if dt==close.loc[start:end].index[1] else 0.,transaction_cost=(1-scale) if dt==close.loc[start:end].index[1] else 0.))
                nav=float(vals[-1]);cur=(holdings*x[-1])/nav
            if not local:continue
            v=np.r_[1.,[j['nav'] for j in local]]; rets=np.diff(v)/v[:-1]; ann=np.sqrt(252)
            dd=v/np.maximum.accumulate(v)-1
            # Pilot <1y: no CAGR or reliable Sharpe inference; descriptive daily annualized ratio only.
            excess=rets-np.expm1(np.log(close.SGOV).diff().loc[pd.to_datetime([j['date'] for j in local])].to_numpy())
            summaries.append(dict(policy=policy,fee=fee,days=len(rets),period_return=v[-1]-1,mdd=dd.min(),daily_excess_sharpe=excess.mean()/excess.std(ddof=1)*ann if excess.std(ddof=1)>1e-10 else np.nan,sortino=excess.mean()/np.sqrt(np.mean(np.minimum(excess,0)**2))*ann if np.mean(np.minimum(excess,0)**2)>1e-20 else np.nan,cvar_95_daily=float(rets[rets<=np.quantile(rets,.05)].mean()),turnover=sum(j['turnover'] for j in local),transaction_cost_fraction_sum=sum(j['transaction_cost'] for j in local),missing_calendar=missing))
            drows+=local
    return target,pd.DataFrame(drows),pd.DataFrame(summaries)
def main():
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=3);args=a.parse_args()
    OUT.mkdir(exist_ok=True); (OUT/'.gitignore').write_text('*\n!.gitignore\n')
    prices=load_prices(); dates=scheduled_prices(prices); tasks=[]; intake=[]
    for i,d in enumerate(dates):
        folder=HIST/str(d.date())
        if not all((folder/t/'chain_normalized.csv').exists() for t in SYMS):
            intake.append(dict(date=str(d.date()),status='incomplete',expiry=''));continue
        frames={t:pd.read_csv(folder/t/'chain_normalized.csv') for t in SYMS}
        expiry=choose_expiry(d,frames,prices['MSFT'].index)
        intake.append(dict(date=str(d.date()),status='selected' if expiry else 'no_common_matured_expiry',expiry=expiry))
        if expiry:
            tasks.extend((str(d.date()),t,expiry,3900+i*10+j) for j,t in enumerate(SYMS))
    pd.DataFrame(intake).to_csv(OUT/'intake.csv',index=False)
    print('Tasks',len(tasks),flush=True)
    diags=[];scores=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row,ss in pool.map(safe_run,tasks):
            diags.append(row);scores+=ss; print(row['date'],row['ticker'],'hard Q',row['wide_feasible'],row.get('error',''),flush=True)
    diag=pd.DataFrame(diags);score=pd.DataFrame(scores)
    diag.to_csv(OUT/'calibration.csv',index=False);score.to_csv(OUT/'forecast_scores.csv',index=False)
    if len(score):
        matched=score.groupby(['date','ticker']).filter(lambda g:'Q' in set(g.model))
        matched.to_csv(OUT/'matched_scores.csv',index=False)
        if len(matched):matched.groupby('model').agg(n=('crps','size'),CRPS=('crps','mean'),brier=('brier','mean'),NLPD=('nlpd','mean'),var_breach=('var_exceedance','mean'),support=('support_breach','sum')).to_csv(OUT/'forecast_summary.csv')
    tar,path,res=portfolio(diag,prices,dates)
    tar.to_csv(OUT/'portfolio_targets.csv',index=False);path.to_csv(OUT/'portfolio_daily.csv',index=False);res.to_csv(OUT/'portfolio_summary.csv',index=False)
    print('DONE',len(diag),'accepted',int(diag.wide_feasible.sum()),flush=True)
if __name__=='__main__':main()
