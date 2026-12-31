"""Stage7 allocation comparison on local same-calendar P scenarios."""
import argparse,time,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .stage7_common import OUT,ASSETS,SYMS,load_contexts,setup,manifest
from .stage3_portfolio import trade
from .stage6_signals import build_signal_data,budget_for_date
from .stage7_allocate import allocate
from .stage7_transform import covariance_calibration,calibrate
FEES=(0.,.0005,.001,.003);FEE=.001
OUTERS=('fixed67','fixed100','vol8','vol12','vol16','cvar5')
PRIMARY=('R1','R2_down','R2_cvar','R3_down','R3_cvar','R4_down','R5','R6','R7','R1_qlike','R6_matched','R7_qlike')
INFO=('cg_kl_quantile','macro_kernel_down','down_prob_diff','fusion_cvar_delta')
CLOSE=CTX=CAL=BUDGETS=None
def spec(kind,cal='R0',outer='fixed67',outer_risk='original',budget='none',scenario='linear',variant='default',**kwargs):
    return dict(kind=kind,calibration=cal,exposure_policy=outer,outer_risk=outer_risk,budget_metric=budget,scenario_mode=scenario,variant=variant,**kwargs)
def pid(s):return '|'.join(str(s[k]) for k in ['kind','calibration','exposure_policy','outer_risk','budget_metric','scenario_mode','variant'])
def specs(model_ids):
    out=[]
    for ex in OUTERS:
        out += [spec(k,'R0',ex) for k in ['A0','A1','A3','A5']]
        out += [spec('A7','R0',ex,budget=m) for m in INFO]
        modes=['original'] if ex.startswith('fixed') else ['original','calibrated']
        for name in PRIMARY:
            if name not in model_ids:raise ValueError('Missing fixed representative '+name)
            for mode in modes:
                out += [spec(k,name,ex,mode) for k in (['A2','A4','A6'] if ex=='fixed67' or name in ['R2_down','R7'] else ['A2','A4'])]
                # Combined calibration + same signal budget for informative representatives.
                if name in ['R2_down','R3_down','R7']:out.append(spec('A8',name,ex,mode,budget='down_prob_diff'))
                if name in ['R2_cvar','R3_cvar','R7']:out.append(spec('A8',name,ex,mode,budget='fusion_cvar_delta'))
    for name in ['R3_down_qlike','R3_cvar_qlike','R4_down_qlike','R5_qlike','R6_qlike','R6_matched_qlike']:
        if name not in model_ids:raise ValueError('Missing QLIKE representative '+name)
        for ex,mode in [('fixed67','original'),('fixed100','original'),('vol12','original'),('vol12','calibrated')]:
            out.extend(spec(k,name,ex,mode,variant='qlike_compare') for k in ['A2','A4'])
    for name in sorted(model_ids):
        # All fixed alpha coefficients for the two designated downside signals.
        if name.startswith(('R2_down_a','R2_cvar_a')):
            out.extend(spec(k,name,variant='alpha_grid') for k in ['A2','A4'])
        # Predeclared R3_down/R7 shrinkage, bounded, smoothing and missingness
        # sensitivity from risk models, include every such single-axis variant.
        if name.startswith(('R3_down_','R7_')) and name not in PRIMARY and not name.startswith(('R7_qlike_','R3_down_qlike_')) and any(z in name.lower() for z in ['rho','clip','bound','smooth','missing','decay','indicator','zero','ridge','smear']):
            out.extend(spec(k,name,variant='calibration_sensitivity') for k in ['A2','A4'])
    if 'R2_down' in model_ids:
        out.extend(spec(k,'R2_down',scenario='log',variant='log_transform') for k in ['A2','A4','A6'])
        out.extend(spec(k,'R2_down','vol12','calibrated',scenario='log',variant='log_transform') for k in ['A2','A4','A6'])
        out.extend(spec(k,'R2_down',variant='corr_shrink_20',corr_shrink=.2) for k in ['A2','A4'])
    for name in ['Common0.8','Common1.25','Common2']:
        for ex in ['fixed67','vol12']:
            for mode in ['original'] if ex=='fixed67' else ['original','calibrated']:
                out.extend(spec(k,name,ex,mode,variant='common_scale') for k in ['A2','A4'])
    return list({pid(s):s for s in out}.values())
def multipliers(pred,ctx):
    p=pred.copy();p['date']=pd.to_datetime(p.date).dt.strftime('%Y-%m-%d')
    assert not p.duplicated(['date','ticker','model']).any()
    cal={}
    for name,g in p.groupby('model'):
        a=g.pivot(index='date',columns='ticker',values='multiplier').reindex(columns=SYMS)
        if not all(str(c['date'].date()) in a.index for c in ctx):raise ValueError(name+' missing cohort')
        ms=np.array([a.loc[str(c['date'].date())].to_numpy(float) for c in ctx])
        assert np.isfinite(ms).all() and (ms>0).all(),name
        cal[name]=ms
    for m in [.8,1.25,2.]:cal[f'Common{m:g}']=np.full((len(ctx),6),m)
    return cal
def budgets(ctx):
    data=build_signal_data();out={}
    for i,c in enumerate(ctx):
        out[i]={'none':np.full(6,1/6)}
        for metric in INFO:
            b,z=budget_for_date(str(c['date'].date()),metric=metric,transform='rank',eta=1.,direction='defensive',data=data)
            out[i][metric]=np.asarray(b,float)
    return out
def init(close,ctx,cal,bu):
    global CLOSE,CTX,CAL,BUDGETS
    CLOSE=close;CTX=ctx;CAL=cal;BUDGETS=bu
def tail_risk(R,p,w):
    z=R@w;mu=float(p@z);vol=float(np.sqrt(p@((z-mu)**2)))
    idx=np.argsort(z);x=z[idx];a=p[idx];m=np.minimum(a,np.maximum(.05-(np.cumsum(a)-a),0.))
    return vol,float(-m@x/.05)
def rc(S,w,b):
    a=w[:-1].sum()
    if a<1e-12:return np.full(6,np.nan),np.nan
    v=w[:-1]/a;l=v*(S@v);q=v@S@v
    ri=l/q if q>1e-16 else np.full(6,np.nan)
    return ri,float(np.abs(ri-b).sum())
def enc(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    return str(v)
def serial(z):return {k:v if isinstance(v,(str,int,float,bool,np.number,type(None))) else json.dumps(v,default=enc) for k,v in z.items()}
def run_policy(s):
    name=pid(s);rows=[];diag=[]
    for i,c in enumerate(CTX):
        m=CAL[s['calibration']][i];b=BUDGETS[i][s['budget_metric']]
        R=c['R'];p=c['p'];ex=s['exposure_policy'];a=1. if ex=='fixed100' else 6/7;outer='fixed' if ex.startswith('fixed') else ex
        start=time.perf_counter();success=True;error=''
        try:
            supplied=None
            if s['scenario_mode']=='log' or s.get('corr_shrink',0.):
                rt,td=calibrate(R,p,m,mode=s['scenario_mode'],corr_shrink=s.get('corr_shrink',0.))
                if rt is None:raise ValueError('explicit scenario variant infeasible without clipping: '+str(td))
                supplied=(rt,p)
            w,d=allocate(R,p,m,s['kind'],exposure=a,outer=outer,outer_risk=s['outer_risk'],horizon=c['D'],budget=b,cap=.30,scenario_transform=s['scenario_mode'],corr_shrink=s.get('corr_shrink',0.),calibrated_scenarios=supplied)
            w=np.asarray(w,float)
            if not np.isfinite(w).all() or w.min()<-1e-8 or w[:-1].max()>.3+1e-8 or abs(w.sum()-1)>1e-8:raise ValueError('infeasible target')
            if d.get('success')==False:raise RuntimeError('solver status unsuccessful')
            w=np.maximum(w,0);w/=w.sum()
        except Exception as exc:
            # Explicit prior-risk fallback preserving exposure rule; never
            # substitute invalid transformed scenarios silently.
            success=False;error=type(exc).__name__+': '+str(exc)
            fallback={'A2':'A1','A4':'A3','A6':'A5','A8':'A7'}.get(s['kind'],s['kind'])
            try:w,_=allocate(R,p,np.ones(6),fallback,exposure=a,outer=outer,outer_risk='original',horizon=c['D'],budget=b)
            except Exception:w=np.r_[np.full(6,a/6),1-a]
            d={'success':False,'fallback':fallback,'error':error}
        elapsed=time.perf_counter()-start
        S_orig=c['Sigma']
        applied_m=m if s['kind'] in ['A2','A4','A6','A8'] and success else np.ones(6)
        S_cal,cd=covariance_calibration(S_orig,applied_m,corr_shrink=s.get('corr_shrink',0.) if success else 0.)
        base_vol,base_cv=tail_risk(R,p,w)
        rv0,err0=rc(S_orig,w,b);rv1,err1=rc(S_cal,w,b)
        cal_vol=float(np.sqrt(max(w[:-1]@S_cal@w[:-1],0.)))
        # Realized risk in the actual next-close holding interval. Terminal
        # covariance forecast annualization is a proxy, not GARCH path QV.
        x=CLOSE.loc[c['execution']:c['end']].div(CLOSE.loc[c['execution']]).to_numpy()
        v=x@w;rets=np.diff(np.log(v));realvol=float(np.sqrt(252/len(rets)*np.sum(rets**2)))
        row=dict(policy=name,**s,date=str(c['date'].date()),execution=str(c['execution'].date()),end=str(c['end'].date()),D=c['D'],success=success,Q_coverage=c['coverage'],risky_exposure=float(w[:-1].sum()),original_vol=base_vol,corrected_covariance_vol=cal_vol,original_cvar=base_cv,realized_path_ann_vol=realvol,original_ann_terminal_vol=base_vol*np.sqrt(252/c['D']),calibrated_ann_terminal_vol=cal_vol*np.sqrt(252/c['D']),risk_budget_L1_orig=err0,risk_budget_L1_calib=err1,concentration=float(w@w),cap_active=int((w[:-1]>.3-1e-6).sum()),outer_matched=d.get('outer_matched',False),outer_error=d.get('outer_error',np.nan),scenario_invalid_count=d.get('scenario_invalid_count',np.nan),**dict(zip(ASSETS,w)))
        for j,t in enumerate(SYMS):
            row['mult_'+t]=m[j];row['applied_mult_'+t]=applied_m[j];row['RC_orig_'+t]=rv0[j];row['RC_calib_'+t]=rv1[j];row['budget_'+t]=b[j]
        rows.append(row);diag.append(dict(policy=name,date=row['date'],success=success,error=error,elapsed=elapsed,**{'solver_'+k:v for k,v in serial(d).items()},**{'cov_'+k:v for k,v in serial(cd).items()}))
    return rows,diag
def evaluate(rows,ctx,close,fee):
    wprev=np.r_[np.zeros(6),1.];nav=1.;daily=[];turnsum=costsum=0.;sgov=close.SGOV.pct_change();target_l1=[]
    for j,r in enumerate(rows):
        c=ctx[j];w=np.array([r[a] for a in ASSETS]);scale,turn=trade(wprev,w,fee)
        if abs(scale+fee*turn-1)>1e-8:raise RuntimeError('self-financing')
        target_l1.append(float(np.abs(w-wprev).sum()));cost=nav*(1-scale);costsum+=cost;turnsum+=turn
        holding=nav*scale*w;x=close.loc[c['execution']:c['end']].div(close.loc[c['execution']]).to_numpy();vals=x@holding;prev=nav
        for k,(dt,xv) in enumerate(zip(close.loc[c['execution']:c['end']].index[1:],vals[1:])):
            daily.append(dict(policy=r['policy'],kind=r['kind'],calibration=r['calibration'],fee=fee,date=str(dt.date()),cohort=r['date'],nav=float(xv),daily_return=float(xv/prev-1),daily_sgov=float(sgov.loc[dt]),turnover=turn if k==0 else 0.,cost=cost if k==0 else 0.));prev=float(xv)
        nav=float(vals[-1]);wprev=holding*x[-1]/nav
    vals=np.r_[1.,[x['nav'] for x in daily]];ret=np.array([x['daily_return'] for x in daily]);ex=ret-np.array([x['daily_sgov'] for x in daily]);down=np.mean(np.minimum(ex,0)**2)
    r=rows[0];m=pd.DataFrame(rows);out={k:r[k] for k in ['policy','kind','calibration','exposure_policy','outer_risk','budget_metric','scenario_mode','variant']}
    out.update(fee=fee,days=len(ret),period_return=nav-1,sharpe=float(ex.mean()/ex.std(ddof=1)*np.sqrt(252)) if ex.std(ddof=1)>1e-12 else np.nan,sortino=float(ex.mean()/np.sqrt(down)*np.sqrt(252)) if down>1e-20 else np.nan,annual_vol=float(ret.std(ddof=1)*np.sqrt(252)),mdd=float((vals/np.maximum.accumulate(vals)-1).min()),daily_cvar=float(ret[ret<=np.quantile(ret,.05)].mean()),turnover=turnsum,cumulative_cost_relative_initial=costsum,mean_risky_exposure=float(m.risky_exposure.mean()),mean_original_vol=float(m.original_vol.mean()),mean_corrected_vol=float(m.corrected_covariance_vol.mean()),mean_realized_path_vol=float(m.realized_path_ann_vol.mean()),original_proxy_rmse=float(np.sqrt(np.mean((m.original_ann_terminal_vol-m.realized_path_ann_vol)**2))),calibrated_proxy_rmse=float(np.sqrt(np.mean((m.calibrated_ann_terminal_vol-m.realized_path_ann_vol)**2))),risk_budget_L1_orig=float(m.risk_budget_L1_orig.mean()),risk_budget_L1_calib=float(m.risk_budget_L1_calib.mean()),mean_target_L1=float(np.mean(target_l1)),concentration=float(m.concentration.mean()),active_cap_mean=float(m.cap_active.mean()),success_rate=float(m.success.mean()),fallback_count=int((~m.success).sum()))
    return daily,out
def main():
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=4);a.add_argument('--matching-only',action='store_true');args=a.parse_args()
    setup();before=manifest();close,ctx=load_contexts();predfile=OUT/'variance_calibration_history.csv'
    if not predfile.exists():predfile=OUT/('variance_calibration_representatives.csv' if args.matching_only else 'variance_calibration_portfolio_inputs.csv')
    pred=pd.read_csv(predfile,low_memory=False);cal=multipliers(pred,ctx);bu=budgets(ctx)
    if args.matching_only:
        ss=[spec('A1'),spec('A2','R2_down'),spec('A3'),spec('A4','R2_down')]
        init(close,ctx,cal,bu);rows=[]
        for s in ss:t,z=run_policy(s);rows+=t
        pd.DataFrame(rows).to_csv(OUT/'stage7_matching_inputs.csv',index=False);print('matching',len(rows),flush=True);return
    ss=specs(set(cal))
    pd.DataFrame(ss).to_csv(OUT/'policy_specs.csv',index=False);print('portfolio configurations',len(ss),flush=True)
    tar=[];diag=[];summary=[];first=True
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(close,ctx,cal,bu)) as pool:
        for j,(rows,dx) in enumerate(pool.map(run_policy,ss,chunksize=1)):
            tar+=rows;diag+=dx;chunk=[]
            for fee in FEES:
                daily,summ=evaluate(rows,ctx,close,fee);chunk+=daily;summary.append(summ)
            pd.DataFrame(chunk).to_csv(OUT/'portfolio_daily_returns.csv',mode='w' if first else 'a',index=False,header=first);first=False
            if j%25==0 or j==len(ss)-1:print(j+1,'/',len(ss),rows[0]['policy'],'fallback',sum(not x['success'] for x in rows),flush=True)
    t=pd.DataFrame(tar);z=pd.DataFrame(diag);p=pd.DataFrame(summary)
    t.to_csv(OUT/'target_weights.csv',index=False);z.to_csv(OUT/'optimization_diagnostics.csv',index=False);p.to_csv(OUT/'portfolio_summary.csv',index=False)
    p[(p.variant=='default')].to_csv(OUT/'exposure_policy_matrix.csv',index=False)
    p[(p.kind.isin(['A1','A2','A3','A4','A7','A8']))&(p.exposure_policy=='fixed67')].to_csv(OUT/'calibration_vs_budgeting.csv',index=False)
    t[['policy','date','D','original_ann_terminal_vol','calibrated_ann_terminal_vol','realized_path_ann_vol','risky_exposure','success']].to_csv(OUT/'portfolio_risk_forecast_diagnostics.csv',index=False)
    assert before.equals(manifest())
    print('DONE',len(p),len(t),'success',int(t.success.sum()),flush=True)
if __name__=='__main__':main()
