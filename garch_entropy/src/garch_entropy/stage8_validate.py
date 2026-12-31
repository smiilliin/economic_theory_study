"""Stage8 native and matched-exposure evaluation using frozen operators."""
import json,time
import numpy as np
import pandas as pd
from .stage8_common import OUT,OLD6,OLD7,ASSETS,SYMS,MODELS,FEES,EXPOSURES,load_contexts,hashes
from .stage8_interface import ALL,CONTROLS,prospective_calibration,frozen_budgets,evaluate_observation
from .stage6_signals import build_signal_data
from .stage3_portfolio import trade

def calib_and_budget(ctx):
    panel=pd.read_csv(OLD7/'garch_risk_forecast_errors.csv')
    cached=pd.read_csv(OLD7/'variance_calibration_history.csv',usecols=['date','ticker','model','multiplier'])
    matched=pd.read_csv(OLD7/'Exp87/intercept_matched_forecasts.csv',usecols=['date','ticker','model','multiplier'])
    cached=pd.concat([cached,matched],ignore_index=True).drop_duplicates(['date','ticker','model'])
    signal=build_signal_data();cal={};bu={};rows=[];coef=[]
    for i,c in enumerate(ctx):
        date=str(c['date'].date())
        current=panel[panel.date==date].copy()
        forecasts,cf=prospective_calibration(panel,current)
        forecasts['date']=pd.to_datetime(forecasts.date).dt.strftime('%Y-%m-%d');coef.append(cf)
        forecasts=forecasts.merge(cached,on=['date','ticker','model'],suffixes=('','_old'),how='left',indicator=True)
        assert (forecasts._merge=='both').all()
        forecasts['abs_diff']=abs(forecasts.multiplier-forecasts.multiplier_old)
        if forecasts.abs_diff.max()>1e-8:raise RuntimeError('frozen calibration difference')
        cal[i]={m:g.set_index('ticker').loc[SYMS,'multiplier'].to_numpy(float) for m,g in forecasts.groupby('model')}
        b,zd=frozen_budgets(date,signal);bu[i]=b
        rows.append(forecasts)
    f=pd.concat(rows);f.to_csv(OUT/'prospective_factor_reproduction.csv',index=False)
    pd.concat(coef).to_csv(OUT/'prospective_calibration_coefficients.csv',index=False)
    return cal,bu,float(f.abs_diff.max())

def target_paths(close,ctx,cal,bu):
    out=[];diag=[]
    for model,s in ALL.items():
        for ex in EXPOSURES:
            for sizing in (['original','calibrated'] if s['risk_model']!='R0' and ex.startswith('vol') else ['original']):
                name='|'.join([model,ex,sizing]);last=None;last_ex=None
                for i,c in enumerate(ctx):
                    if last is None:current=np.r_[np.zeros(6),1.]
                    else:
                        current=last*(close.loc[c['date']].to_numpy()/close.loc[last_ex].to_numpy());current/=current.sum()
                    m=cal[i][s['risk_model']];b=bu[i]
                    start=time.perf_counter()
                    try:
                        z=evaluate_observation(c,model,m,b,current,ex,sizing)
                        w=z['target_weights'];d=z['diagnostic'];success=bool(d.get('success',True));error=''
                        if not success:raise RuntimeError('optimizer reported failure')
                    except Exception as exc:
                        success=False;error=type(exc).__name__+': '+str(exc)
                        baseline={'A2':'B1','A4':'B2','ERB':'B2','A7':'B2'}.get(s['kind'],model)
                        try:z=evaluate_observation(c,baseline,np.ones(6),bu[i],current,ex,'original');w=z['target_weights']
                        except Exception:w=np.r_[np.full(6,(1 if ex=='fixed100' else 6/7)/6),0 if ex=='fixed100' else 1/7];z={'variance_ratio':np.ones(6),'risk_budget':np.full(6,1/6),'original_covariance':c['Sigma'],'calibrated_covariance':c['Sigma'],'risky_exposure':w[:-1].sum()}
                        d={'error':error,'fallback':baseline,'success':False}
                    last=w.copy();last_ex=c['execution']
                    risk=w[:-1];S=z['original_covariance'];Sc=z['calibrated_covariance']
                    var=float(risk@S@risk);vc=float(risk@Sc@risk)
                    rc=risk*(S@risk)/var if var>1e-20 else np.full(6,np.nan)
                    rcc=risk*(Sc@risk)/vc if vc>1e-20 else np.full(6,np.nan)
                    row=dict(model=model,policy=name,exposure_policy=ex,sizing=sizing,native=bool(ex==s['outer'] and sizing=='original' and model in MODELS),risk_model=s['risk_model'],date=str(c['date'].date()),execution=str(c['execution'].date()),end=str(c['end'].date()),D=c['D'],success=success,error=error,Q_coverage=c['coverage'],risky_exposure=float(w[:-1].sum()),predicted_vol_original=np.sqrt(var)*np.sqrt(252/c['D']),predicted_vol_calibrated=np.sqrt(vc)*np.sqrt(252/c['D']),target_concentration=float(w@w),risk_contribution_concentration=float(rc@rc),calibrated_risk_contribution_concentration=float(rcc@rcc),max_target_risky_weight=float(max(risk)),outer_matched=d.get('outer_matched'),outer_error=d.get('outer_error'),**dict(zip(ASSETS,w)))
                    for j,a in enumerate(SYMS):
                        row['mult_'+a]=z['variance_ratio'][j];row['budget_'+a]=z['risk_budget'][j];row['RC_'+a]=rc[j];row['RC_calibrated_'+a]=rcc[j]
                    for j,a in enumerate(ASSETS):row['current_'+a]=current[j]
                    out.append(row)
                    diag.append(dict(policy=name,date=row['date'],success=success,s=round(time.perf_counter()-start,6),error=error,diagnostic=json.dumps(d,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x),ensure_ascii=False)))
    return pd.DataFrame(out),pd.DataFrame(diag)

def simulate(group,close,ctx,fee):
    group=group.sort_values('date');current=np.r_[np.zeros(6),1.];nav=1.;daily=[];feesum=turnsum=0.;maxerr=0.;max_drift=0.
    sgov=close.SGOV.pct_change()
    for j,(_,r) in enumerate(group.iterrows()):
        c=ctx[j];w=r[ASSETS].to_numpy(float);scale,turn=trade(current,w,fee)
        maxerr=max(maxerr,abs(scale+fee*turn-1));cost=nav*(1-scale);feesum+=cost;turnsum+=turn
        x=close.loc[c['execution']:c['end']].div(close.loc[c['execution']]).to_numpy();hold=nav*scale*w;values=x@hold;prev=nav
        for k,(dt,v) in enumerate(zip(close.loc[c['execution']:c['end']].index[1:],values[1:])):
            drift=hold*x[k+1]/v;max_drift=max(max_drift,float(max(drift[:-1])))
            daily.append(dict(model=r.model,policy=r.policy,exposure_policy=r.exposure_policy,sizing=r.sizing,native=r.native,fee=fee,date=str(dt.date()),cohort=r.date,nav=float(v),daily_return=float(v/prev-1),daily_sgov=float(sgov.loc[dt]),risky_exposure=float(drift[:-1].sum()),max_risky_weight=float(max(drift[:-1])),turnover=turn if k==0 else 0.,cost=cost if k==0 else 0.));prev=float(v)
        nav=float(values[-1]);current=hold*x[-1]/nav
    v=np.r_[1.,[z['nav'] for z in daily]];x=np.array([z['daily_return'] for z in daily]);ex=x-np.array([z['daily_sgov'] for z in daily])
    annual=nav**(252/len(x))-1.;mdd=float((v/np.maximum.accumulate(v)-1).min());down=np.mean(np.minimum(ex,0)**2)
    r=group.iloc[0];summ=dict(model=r.model,policy=r.policy,exposure_policy=r.exposure_policy,sizing=r.sizing,native=r.native,risk_model=r.risk_model,fee=fee,days=len(x),period_return=nav-1,cagr_annualized_extrapolation=annual,sharpe=float(ex.mean()/ex.std(ddof=1)*np.sqrt(252)) if ex.std(ddof=1)>1e-12 else np.nan,sortino=float(ex.mean()/np.sqrt(down)*np.sqrt(252)) if down>1e-20 else np.nan,mdd=mdd,annual_vol=float(x.std(ddof=1)*np.sqrt(252)),calmar_annualized_extrapolation=annual/abs(mdd) if mdd<0 else np.nan,daily_cvar=float(x[x<=np.quantile(x,.05)].mean()),turnover=turnsum,cumulative_cost_relative_initial=feesum,mean_risky_target=float(group.risky_exposure.mean()),mean_risky_realized=float(np.mean([z['risky_exposure'] for z in daily])),max_risky_target=float(group.max_target_risky_weight.max()),max_risky_drift=max_drift,risk_contribution_concentration=float(group.risk_contribution_concentration.mean()),calibrated_risk_contribution_concentration=float(group.calibrated_risk_contribution_concentration.mean()),weight_concentration=float(group.target_concentration.mean()),max_self_financing_error=maxerr,fallback_count=int((~group.success).sum()))
    return daily,summ
def compare_cached(t,p,d):
    audit=[]
    for model,s in MODELS.items():
        folder=OLD6 if s['stage']==6 else OLD7;orig=pd.read_csv(folder/'target_weights.csv',low_memory=False);orig=orig[orig.policy==s['policy']]
        fresh=t[(t.model==model)&t.native]
        match=fresh.merge(orig,on='date',suffixes=('','_old'))
        for a in ASSETS:audit.append(dict(model=model,table='target',metric=a,n=len(match),max_diff=float(abs(match[a]-match[a+'_old']).max()),missing=11-len(match)))
        pp=pd.read_csv(folder/'portfolio_summary.csv');orig=pp[(pp.policy==s['policy'])&pp.fee.isin(FEES[:-1])]
        fresh=p[(p.model==model)&p.native&p.fee.isin(FEES[:-1])]
        match=fresh.merge(orig,on='fee',suffixes=('','_old'))
        for a in ['period_return','sharpe','mdd','turnover']:audit.append(dict(model=model,table='summary',metric=a,n=len(match),max_diff=float(abs(match[a]-match[a+'_old']).max()),missing=4-len(match)))
        # Independent daily path reproduction of all 4 prior fees.
        old=pd.read_csv(folder/'portfolio_daily_returns.csv',usecols=['policy','fee','date','nav']);old=old[old.policy==s['policy']]
        f=d[(d.model==model)&d.native&d.fee.isin(FEES[:-1])]
        mm=f.merge(old,on=['fee','date'],suffixes=('','_old'))
        audit.append(dict(model=model,table='daily',metric='NAV',n=len(mm),max_diff=float(abs(mm.nav-mm.nav_old).max()),missing=924-len(mm)))
    a=pd.DataFrame(audit);a.to_csv(OUT/'model_reproduction_audit.csv',index=False)
    assert not a.missing.any() and a.max_diff.max()<1e-7
    return a
def main():
    close,ctx=load_contexts();cal,bu,err=calib_and_budget(ctx);print('prospective max factor difference',err,flush=True)
    t,diag=target_paths(close,ctx,cal,bu);t.to_csv(OUT/'target_weights.csv',index=False);diag.to_csv(OUT/'optimization_diagnostics.csv',index=False)
    rows=[];summary=[]
    for name,g in t.groupby('policy',sort=False):
        for fee in FEES:
            d,s=simulate(g,close,ctx,fee);rows+=d;summary.append(s)
    d=pd.DataFrame(rows);p=pd.DataFrame(summary);d.to_csv(OUT/'exposure_daily_returns.csv',index=False);p.to_csv(OUT/'exposure_matched_comparison.csv',index=False)
    p[p.native].to_csv(OUT/'representative_model_summary.csv',index=False)
    a=compare_cached(t,p,d);h=pd.read_csv(OUT/'frozen_input_hashes.csv');assert h.equals(hashes())
    print('exposure runs',len(p),'targets',len(t),'native max difference',a.max_diff.max(),'fallbacks',int((~t.success).sum()),flush=True)
if __name__=='__main__':main()
