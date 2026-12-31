"""Stage6 risk-only comparison. Fixed calendar, local caches, no broker/API."""
import argparse,math,time,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.optimize import brentq
from .stage6_common import OUT,STAGE4,OLD5,ASSETS,SYMS,load_contexts,manifest,setup
from .stage3_portfolio import trade
from .stage5_risk import allocate as prior_risk
FEE=.001;FEES=(0.,.0005,.001,.003)
METRICS=('raw_kl','cg_kl_quantile','js','wasserstein_std','down_kl','macro_kernel_down','down_prob_diff','fusion_cvar_delta')
REP=('cg_kl_quantile','macro_kernel_down')
EXPOSURES=('fixed67','fixed100','vol8','vol12','vol16','cvar5')
UNIFORM=np.full(6,1/6)
CLOSE=CTX=BUDGETS=None;CACHE={}
def spec(model,exposure='fixed67',metric='uniform',transform='rank',direction='defensive',eta=0.,placebo='none',variant='default',**kwargs):
    return dict(model=model,exposure_policy=exposure,metric=metric,transform=transform,direction=direction,eta=eta,placebo=placebo,variant=variant,**kwargs)
def pid(s):
    return '|'.join(map(str,[s['model'],s['exposure_policy'],s['metric'],s['transform'],s['direction'],f"eta{s['eta']:g}",s['placebo'],s['variant']]))
def specs():
    # Representative crossed exposure family, plus full signal grid at equal 6/7 risk.
    a=[]
    for ex in EXPOSURES:
        a.extend(spec(m,ex) for m in ['M0_EW','M1_MinVar','M2_RP','M3_ERB','M5_UERB'])
        for metric in REP:
            for direction in ['defensive','reward']:
                for m in ['M4_RP','M4_ERB','M5_IERB']:
                    a.append(spec(m,ex,metric,'rank',direction,1.))
    for metric in METRICS:
        for tr in ['rank','z']:
            for direction in ['defensive','reward']:
                for eta in [0.,.25,.5,1.,2.,4.]:
                    for m in ['M4_RP','M4_ERB']:
                        a.append(spec(m,'fixed67',metric,tr,direction,eta))
    # Risk-based control budgets, with full and matched Q masks.
    for metric in ['garch_vol','garch_cvar','realized_vol']:
        for mask in [False,True]:
            for direction in ['defensive','reward']:
                for m in ['M4_RP','M4_ERB']:
                    a.append(spec(m,'fixed67',metric,'rank',direction,1.,variant='control_masked' if mask else 'control_full',mask_q=mask))
    # Predeclared regularization/floor/anchor grid, not optimized to results.
    for m,metric,eta in [('M5_UERB','uniform',0.),('M5_IERB','cg_kl_quantile',1.)]:
        for alpha,beta in [(0,0),(.01,0),(.1,0),(1.,0),(0,.01),(0,.1),(0,1.),(.01,.01),(.1,.1),(1.,1.)]:
            a.append(spec(m,'fixed67',metric,'rank','defensive',eta,variant=f'a{alpha:g}_b{beta:g}',alpha=alpha,beta=beta,gamma=0.))
        for gamma in [0,1,10]:
            a.append(spec(m,'fixed67',metric,'rank','defensive',eta,variant=f'cost{gamma}',alpha=0.,beta=0.,gamma=gamma))
        for floor in [1e-8,1e-4]:
            a.append(spec(m,'fixed67',metric,'rank','defensive',eta,variant=f'floor{floor:.0e}',floor=floor))
        for reference in ['minvar','rp']:
            a.append(spec(m,'fixed67',metric,'rank','defensive',eta,variant=f'ref_{reference}',reference=reference))
            a.append(spec(m,'fixed67',metric,'rank','defensive',eta,variant=f'initial_{reference}',initial=reference))
        for fee in [0.,.0005,.003]:
            a.append(spec(m,'fixed67',metric,'rank','defensive',eta,variant=f'designfee{fee:.4f}',target_fee=fee))
    for metric in REP:
        for placebo in ['permute','delay','past_random','noise']:
            for seed in ([6024] if placebo=='delay' else list(range(6024,6034))):
                a.append(spec('M4_ERB','fixed67',metric,'rank','defensive',1.,placebo,variant=f'seed{seed}',seed=seed))
    for kind in ['convex','signed_l2','erb']:
        for metric,eta in [('uniform',0.),('cg_kl_quantile',1.)]:
            for centered in [True,False]:
                a.append(spec('CVaR_'+kind,'fixed67',metric,'rank','defensive',eta,variant='centered' if centered else 'raw',centered=centered))
    # Same spec can appear in representative and full grid. Retain exact once.
    return list({pid(s):s for s in a}.values())
def budget_key(s):
    return (s['metric'],s['transform'],s['direction'],s['eta'],s['placebo'],s.get('seed',6024),s.get('mask_q',False))
def build_budgets(ctx,ss):
    from .stage6_signals import build_signal_data,budget_for_date
    data=build_signal_data()
    keys={budget_key(s) for s in ss};budgets={}
    for i,c in enumerate(ctx):
        dt=str(c['date'].date());x={}
        for metric,tr,direction,eta,placebo,seed,mask in keys:
            if metric=='uniform':b=UNIFORM.copy();diag={'active':0,'budget_type':'uniform'}
            else:b,diag=budget_for_date(dt,metric=metric,transform=tr,direction=direction,eta=eta,placebo=placebo,seed=seed,mask_q=mask,data=data)
            b=np.asarray(b,float);assert b.shape==(6,) and np.all(b>0) and abs(b.sum()-1)<1e-10
            x[metric,tr,direction,eta,placebo,seed,mask]=(b,diag)
        budgets[i]=x
    return budgets
def init(close,ctx,bu):
    global CLOSE,CTX,BUDGETS,CACHE
    CLOSE=close;CTX=ctx;BUDGETS=bu;CACHE={}
def risk_values(c,w):
    z=c['R']@w;p=c['p'];mu=float(p@z);sd=float(np.sqrt(p@((z-mu)**2)))
    order=np.argsort(z);zz=z[order];pp=p[order]
    tail=np.minimum(pp,np.maximum(.05-(np.cumsum(pp)-pp),0.))
    return sd,float(-tail@zz/.05)
def entropy_metrics(S,w,b):
    a=w[:-1].sum()
    if a<=1e-12:return np.full(6,np.nan),np.nan,np.nan,np.nan,np.nan
    v=w[:-1]/a;u=v*(S@v);variance=v@S@v
    c=u/variance if variance>1e-16 else np.full(6,np.nan)
    l1=float(abs(c-b).sum());conc=float(c@c)
    if not np.isfinite(c).all() or (c<0).any():return c,np.nan,np.nan,l1,conc
    h=float(-np.sum(np.where(c>0,c*np.log(np.maximum(c,1e-300)),0.)))
    return c,h,float(rel_entr(c,b).sum()),l1,conc
def sleeve(c,i,s,b,a,current):
    from .stage6_erb import allocate as erb
    from .stage6_cvar import allocate as cvar
    model=s['model'];a=float(a)
    if a<1e-10:return np.r_[np.zeros(6),1.],{'success':True,'zero_exposure':True}
    isreg=model in ['M5_UERB','M5_IERB']
    # Static risk allocations depend only on covariance and b, so exact cache.
    key=(i,model,round(a,10),tuple(np.round(b,14)),s.get('centered',True))
    if not isreg and key in CACHE:return CACHE[key]
    if model=='M0_EW':w=np.r_[np.full(6,a/6),1-a];z={'success':True}
    elif model=='M1_MinVar':w,z=prior_risk(c['R'],c['p'],'minvar',exposure=a)
    elif model in ['M2_RP','M4_RP']:
        try:w,z=prior_risk(c['R'],c['p'],'riskparity',exposure=a,budget=b)
        except RuntimeError as exc:
            from .stage6_rp_retry import solve
            w,z=solve(c['Sigma'],b,exposure=a,cap=.30)
            z=dict(z,prior_solver_error=str(exc),solver_retry=True)
    elif model in ['M3_ERB','M4_ERB','M5_UERB','M5_IERB']:
        ref=UNIFORM.copy();ref_kind=s.get('reference','ew')
        if ref_kind in ('minvar','rp'):
            r,_=prior_risk(c['R'],c['p'],'minvar' if ref_kind=='minvar' else 'riskparity',exposure=a);ref=r[:-1]/a
        ini='reference';initkind=s.get('initial',None)
        if initkind:
            r,_=prior_risk(c['R'],c['p'],'minvar' if initkind=='minvar' else 'riskparity',exposure=a);ini=r[:-1]/a
        w,z=erb(c['Sigma'],b,exposure=a,current=current,reference=ref,alpha=s.get('alpha',.01 if isreg else 0.),beta=s.get('beta',.01 if isreg else 0.),gamma=s.get('gamma',1. if isreg else 0.),fee=s.get('target_fee',FEE),floor=s.get('floor',1e-6),cap=.30,starts=3,initial_anchor=ini)
    elif model.startswith('CVaR_'):
        w,z=cvar(c['R'],c['p'],b,exposure=a,kind=model[5:],centered=s.get('centered',True))
    else:raise ValueError(model)
    if not isreg:CACHE[key]=w,z
    return w,z
def target(c,i,s,b,current):
    ex=s['exposure_policy']
    if ex in ['fixed67','fixed100']:
        a=6/7 if ex=='fixed67' else 1.
        w,z=sleeve(c,i,s,b,a,current);return w,dict(z,outer_matched=True,outer_target=None,outer_error=0.,outer_status='fixed')
    targetrisk=(int(ex[3:])/100)*np.sqrt(c['D']/252) if ex.startswith('vol') else .05*np.sqrt(c['D']/21)
    idx=0 if ex.startswith('vol') else 1;local={}
    def get(a):
        a=float(a)
        if a not in local:
            w,z=sleeve(c,i,s,b,a,current);local[a]=(w,z,risk_values(c,w)[idx])
        return local[a]
    hi=get(1.)
    if hi[2]<=targetrisk+1e-8:
        w,z,r=hi;return w,dict(z,outer_target=targetrisk,outer_error=r-targetrisk,outer_matched=abs(r-targetrisk)<1e-6,outer_status='below_target_full_exposure')
    lo=get(0.)
    if lo[2]>targetrisk: return lo[0],dict(lo[1],outer_target=targetrisk,outer_error=lo[2]-targetrisk,outer_matched=False,outer_status='target_infeasible_at_cash')
    # Continuous root search with final cap enforced at each sleeve solve.
    a=brentq(lambda x:get(x)[2]-targetrisk,0.,1.,xtol=1e-6,maxiter=30)
    w,z,r=get(a);err=r-targetrisk
    if abs(err)>1e-5 or err>1e-6:
        feasible=[(x,wx,zx,rx) for x,(wx,zx,rx) in local.items() if rx<=targetrisk+1e-8]
        a,w,z,r=max(feasible,key=lambda x:x[0]);err=r-targetrisk
    return w,dict(z,outer_target=targetrisk,outer_error=err,outer_matched=abs(err)<1e-5,outer_status='matched' if abs(err)<1e-5 else 'under_target_feasible')
def jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
    return str(x)
def serial(d):return {k:v if isinstance(v,(str,int,float,bool,type(None),np.number)) else json.dumps(v,default=jsonable) for k,v in d.items()}
def run_policy(s):
    name=pid(s);fee=s.get('target_fee',FEE);nav=1.;cur_end=np.r_[np.zeros(6),1.];last=None;last_ex=None
    rows=[];diags=[]
    for i,c in enumerate(CTX):
        b,bdiag=BUDGETS[i][budget_key(s)]
        if last is None:current=cur_end.copy()
        else:
            current=last*(CLOSE.loc[c['date']].to_numpy()/CLOSE.loc[last_ex].to_numpy());current/=current.sum()
        start=time.perf_counter();err='';success=True
        try:
            w,z=target(c,i,s,b,current);w=np.asarray(w,float)
            if not np.isfinite(w).all() or w.min()<-1e-8 or w[:-1].max()>.3+1e-8 or abs(w.sum()-1)>1e-8:raise RuntimeError('target cap/simplex failure')
            if z.get('success')==False:raise RuntimeError('solver unsuccessful '+str(z.get('message','')))
            w=np.maximum(w,0);w/=w.sum()
        except Exception as e:
            success=False;err=type(e).__name__+': '+str(e);z={'success':False,'error':err,'fallback':'Uniform RP same fixed/risk exposure policy'}
            # Predeclared fail-safe Uniform RP, solving same outer target; if
            # even that fails, preserve fixed sleeve exposure and label fallback.
            try:w,_=target(c,i,dict(s,model='M2_RP'),UNIFORM,current)
            except Exception:w=np.r_[np.full(6,(1. if s['exposure_policy']=='fixed100' else 6/7)/6),0. if s['exposure_policy']=='fixed100' else 1/7]
        elapsed=time.perf_counter()-start
        rc,h,kl,l1,conc=entropy_metrics(c['Sigma'],w,b);sd,cv=risk_values(c,w)
        scale,turn=trade(cur_end,w,fee)
        x=CLOSE.loc[c['execution']:c['end']].div(CLOSE.loc[c['execution']]).to_numpy()
        holding=nav*scale*w;vals=x@holding;nav=float(vals[-1]);cur_end=holding*x[-1]/nav;last=w.copy();last_ex=c['execution']
        row=dict(policy=name,**s, date=str(c['date'].date()),execution=str(c['execution'].date()),end=str(c['end'].date()),target_design_fee=fee,Q_coverage=c['coverage'],success=success,vol=sd,cvar=cv,risky_exposure=float(w[:-1].sum()),risk_entropy=h,risk_entropy_normalized=h/np.log(6),risk_KL=kl,risk_budget_L1=l1,risk_concentration=conc,RC_sum=float(rc.sum()),RC_negative_count=int((rc<0).sum()),target_L1=float(abs(w-current).sum()),turnover_design_fee=turn,self_financing_error=abs(scale+fee*turn-1),outer_status=z.get('outer_status','fallback'),outer_matched=z.get('outer_matched',False),outer_error=z.get('outer_error',np.nan),**dict(zip(ASSETS,w)))
        for j,t in enumerate(SYMS):
            row['RC_'+t]=rc[j];row['budget_'+t]=b[j]
        for j,t in enumerate(ASSETS):row['current_'+t]=current[j]
        if s['model'].startswith('CVaR_'):
            cc=np.asarray(z.get('sleeve_risk_contributions',np.full(6,np.nan)),float)
            if len(cc)==6:
                for j,t in enumerate(SYMS):row['CVaR_RC_'+t]=cc[j]
                row['CVaR_RC_negative_count']=int((cc<0).sum())
                row['CVaR_RC_entropy']=z.get('entropy',np.nan)
                row['CVaR_RC_KL']=z.get('risk_kl',np.nan)
        rows.append(row);diags.append(dict(policy=name,date=row['date'],success=success,error=err,elapsed=elapsed,**{('solver_'+k):v for k,v in serial(z).items()},**{('signal_'+k):v for k,v in serial(bdiag).items()}))
    return rows,diags
def evaluate(rows,contexts,close,fee):
    wprev=np.r_[np.zeros(6),1.];wealth=1.;costsum=turnsum=0.;daily=[]
    sgov=close.SGOV.pct_change()
    for i,r in enumerate(rows):
        c=contexts[i];w=np.array([r[t] for t in ASSETS]);scale,turn=trade(wprev,w,fee)
        cost=wealth*(1-scale);costsum+=cost;turnsum+=turn
        holding=wealth*scale*w;x=close.loc[c['execution']:c['end']].div(close.loc[c['execution']]).to_numpy()
        vals=x@holding;prev=wealth
        for j,(dt,v) in enumerate(zip(close.loc[c['execution']:c['end']].index[1:],vals[1:])):
            daily.append(dict(policy=r['policy'],model=r['model'],fee=fee,date=str(dt.date()),cohort=r['date'],nav=float(v),daily_return=float(v/prev-1),daily_sgov=float(sgov.loc[dt]),turnover=turn if j==0 else 0.,cost=cost if j==0 else 0.));prev=float(v)
        wealth=float(vals[-1]);wprev=holding*x[-1]/wealth
    v=np.r_[1.,[r['nav'] for r in daily]];ret=np.array([r['daily_return'] for r in daily]);ex=ret-np.array([r['daily_sgov'] for r in daily]);down=np.mean(np.minimum(ex,0)**2)
    r=rows[0];m=pd.DataFrame(rows);keys=['policy','model','exposure_policy','metric','transform','direction','eta','placebo','variant','target_design_fee']
    z={k:r[k] for k in keys}
    for k in ['alpha','beta','gamma','floor','reference','initial','mask_q','seed','centered']:z[k]=r.get(k,np.nan)
    z.update(fee=fee,days=len(ret),period_return=wealth-1,sharpe=float(ex.mean()/ex.std(ddof=1)*np.sqrt(252)) if ex.std(ddof=1)>1e-12 else np.nan,sortino=float(ex.mean()/np.sqrt(down)*np.sqrt(252)) if down>1e-20 else np.nan,annual_vol=float(ret.std(ddof=1)*np.sqrt(252)),mdd=float((v/np.maximum.accumulate(v)-1).min()),daily_cvar=float(ret[ret<=np.quantile(ret,.05)].mean()),turnover=turnsum,cumulative_cost_relative_initial=costsum,risky_exposure=float(m.risky_exposure.mean()),risk_entropy=float(m.risk_entropy.mean()),risk_entropy_normalized=float(m.risk_entropy_normalized.mean()),risk_KL=float(m.risk_KL.mean()),risk_budget_L1=float(m.risk_budget_L1.mean()),risk_concentration=float(m.risk_concentration.mean()),target_L1=float(m.target_L1.mean()),success_rate=float(m.success.mean()),fallback_count=int((~m.success).sum()),negative_RC_dates=int((m.RC_negative_count>0).sum()),outer_matched_dates=int(m.outer_matched.sum()),mean_vol=float(m.vol.mean()),mean_cvar=float(m.cvar.mean()))
    return daily,z
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);ap.add_argument('--subset',choices=['all','representative'],default='all');args=ap.parse_args()
    setup();before=manifest();close,ctx=load_contexts();ss=specs()
    if args.subset=='representative':ss=[s for s in ss if s['variant']=='default' and s['metric'] in ('uniform',*REP) and s['eta'] in (0,1) and s['transform']=='rank']
    B=build_budgets(ctx,ss);pd.DataFrame(ss).to_csv(OUT/'policy_specs.csv',index=False)
    print('cases',len(ss),'budgets',len(B[0]),flush=True)
    tar=[];diag=[];summary=[];first=True
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(close,ctx,B)) as pool:
        for j,(rows,dx) in enumerate(pool.map(run_policy,ss,chunksize=1)):
            tar+=rows;diag+=dx;chunk=[]
            for fee in FEES:
                daily,summ=evaluate(rows,ctx,close,fee);chunk+=daily;summary.append(summ)
            pd.DataFrame(chunk).to_csv(OUT/'portfolio_daily_returns.csv',mode='w' if first else 'a',header=first,index=False);first=False
            if j%20==0 or j==len(ss)-1:print(j+1,'/',len(ss),rows[0]['policy'],'fail',sum(not x['success'] for x in rows),flush=True)
    t=pd.DataFrame(tar);d=pd.DataFrame(diag);p=pd.DataFrame(summary)
    t.to_csv(OUT/'target_weights.csv',index=False);d.to_csv(OUT/'optimization_diagnostics.csv',index=False);p.to_csv(OUT/'portfolio_summary.csv',index=False)
    p[p.metric!='uniform'].to_csv(OUT/'information_risk_budget_summary.csv',index=False)
    p[p.model.str.startswith('M5')].to_csv(OUT/'entropy_regularization_summary.csv',index=False)
    p[(p.variant=='default')&(p.eta.isin([0,1]))&(p.metric.isin(['uniform',*REP]))&(p['transform']=='rank')].to_csv(OUT/'exposure_policy_matrix.csv',index=False)
    p[p.placebo!='none'].to_csv(OUT/'placebo_results.csv',index=False)
    t[[c for c in t.columns if c in ['policy','date','model','risk_entropy','risk_entropy_normalized','risk_KL','risk_budget_L1','risk_concentration','RC_negative_count','risky_exposure']]].to_csv(OUT/'risk_entropy_history.csv',index=False)
    t[['policy','date','model']+[c for c in t if c.startswith(('RC_','budget_','CVaR_RC_'))]].to_csv(OUT/'risk_contribution_history.csv',index=False)
    assert before.equals(manifest())
    print('DONE',len(p),len(t),'success',int(t.success.sum()),'max self-financing',t.self_financing_error.max(),flush=True)
if __name__=='__main__':main()
