"""Stage5 allocation-operator cross experiment on immutable Stage4 inputs.
All policies fixed before evaluating metrics. No network or broker access.
"""
import argparse, json, math,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from .stage5_common import OUT,ASSETS,DISTS,load_contexts,hash_inputs,setup
from .stage3_portfolio import solve_target, empirical_ew, volatility_match, stats, trade,objective,CAP,GAMMA

FEES=(0.,.0005,.001,.003)
PRIMARY_FEE=.001
CTX=None;CLOSE=None;SIGNALS=None

def spec(d,a,variant='default',**kwargs):
    return dict(distribution=d,operator=a,variant=variant,**kwargs)
def build_specs():
    out=[spec('P','A00'),spec('P','A01')]
    for d in DISTS:
        out += [spec(d,a) for a in [f'A{i:02d}' for i in range(2,20)]]
    # Predeclared systematic sensitivity on P and geometric fusion, not winner-only.
    for d in ['P','Geometric20']:
        for ref in ['cross','long','common_premium','zero_premium']:
            for k in [0,.25,.5,.75,1.]:
                out.append(spec(d,'A11',f'{ref}_k{k:.2f}',ref=ref,kappa=k))
        for a in ['A12','A13','A14']:
            for strength in [0,.002,.01,.05,.20]:
                out.append(spec(d,a,f'lambda{strength:.3f}',alpha=strength,beta=strength))
        for ref in ['minvar','riskparity','vol']:
            out.append(spec(d,'A12',f'reference_{ref}',reference=ref))
        for floor in [1e-8,1e-4]:
            out.append(spec(d,'A14',f'floor{floor:.0e}',floor=floor))
        for a in ['A15','A16']:
            for strength in [.002,.05]:
                out.append(spec(d,a,f'prox{strength}',beta=strength))
        out += [spec(d,'A13','cost_only',kind='cost_only'),spec(d,'A13','partial_10',kind='partial',alpha=.10)]
        out += [spec(d,'A17','reward',direction='reward')]
        for outer in ['fixed','cvar','drawdown','info']:
            out += [spec(d,'A18',f'{outer}_rp',outer=outer)]
        for inner in ['equalweight','minimumvariance','cvar_budget','entropy']:
            out += [spec(d,'A18',f'vol_{inner}',inner=inner)]
        for radius in [0.,.003,.01]:
            out += [spec(d,'A19',f'radius{radius:.3f}',radius=radius)]
    for metric in ['cg_kl_quantile','js','wasserstein_std','down_kl','macro_kernel_down','down_prob_diff','fusion_cvar_delta']:
        for direction in ['defensive','reward']:
            out.append(spec('P','A17',f'{metric}_{direction}',metric=metric,direction=direction))
    for d in ['MeanPreservingArithmetic20','ShrinkPreservingGeo20','ShrinkPreservingArithmetic20','PShrink05']:
        for a in ['A02','A03','A04','A05','A06','A07','A08','A12','A18']:
            out.append(spec(d,a,'exploratory_fusion'))
    for d in ['P','Geometric20']:
        for a in ['A12','A13','A14','A15','A16']:
            for fee in [0.,.0005,.003]:
                out.append(spec(d,a,f'fee_design_{fee:.4f}',target_fee=fee))
    # label primary vs exploratory explicitly; only default specs count as representative.
    return out
def policy_id(s):return '|'.join([s['distribution'],s['operator'],s['variant']])
def greedy_linear(g,cap=.30):
    w=np.zeros(len(g));remain=1.
    for i in np.argsort(g):
        w[i]=min(remain,1. if i==len(g)-1 else cap);remain-=w[i]
    return w
def kkt_gap(R,p,w,kind,diag):
    if kind not in ('mv','crra','entropic','dro'):return np.nan
    x=np.r_[w,diag.get('eta',.1)] if kind=='dro' else w
    _,g=objective(x,R,p,kind)
    g=g[:len(w)]
    return float(max(0.,g@(w-greedy_linear(g))))
def ref_weights(R,p,s,D):
    from .stage5_risk import allocate
    ref=s.get('reference','ew')
    if ref=='ew':return empirical_ew(R.shape[1])
    if ref=='vol':return volatility_match(R,p,.12*np.sqrt(D/252))[0]
    return allocate(R,p,ref,exposure=6/7)[0]
def risk_metrics(R,p,w):
    z=R@w;mu=float(p@z);sd=float(np.sqrt(p@(z-mu)**2))
    order=np.argsort(z);zz=z[order];pp=p[order]
    tail=np.minimum(pp,np.maximum(.05-(np.cumsum(pp)-pp),0.))
    cvar=float(-tail@zz/.05)
    cov=(R-p@R).T@((R-p@R)*p[:,None])
    rc=w*(cov@w)/max(sd**2,1e-15)
    return mu,sd,cvar,rc
def weights(s,c,current,signals):
    from .stage5_entropy import allocate as entropy
    from .stage5_risk import allocate as risk
    from .stage5_budget import allocate as budget
    d=s['distribution'];op=s['operator'];R,p=c['scenarios'][d];D=c['D']
    if op=='A00':return empirical_ew(R.shape[1]),dict(success=True)
    if op=='A02':return volatility_match(R,p,.12*np.sqrt(D/252))
    if op in ('A03','A04','A05','A06'):
        kind={'A03':'mv','A04':'crra','A05':'entropic','A06':'dro'}[op]
        w,z=solve_target(R,p,kind);z['linearized_KKT_gap']=kkt_gap(R,p,w,kind,z);return w,z
    if op in ('A07','A08','A09','A10','A19'):
        kind={'A07':'minvar','A08':'riskparity','A09':'mincvar','A10':'cvarbudget','A19':'wasserstein'}[op]
        return risk(R,p,kind,exposure=6/7,radius=s.get('radius',.001))
    if op=='A11':
        mu=p@R;ref=s.get('ref','cross');k=s.get('kappa',.50)
        target=mu.copy()
        if ref=='cross':target[:-1]=mu[:-1].mean()
        elif ref=='long':target[:-1]=c['prior_mean'][:-1]
        elif ref=='common_premium':target[:-1]=mu[-1]+np.expm1(np.log(1.04)*D/252)
        elif ref=='zero_premium':target[:-1]=mu[-1]
        new=(1-k)*mu+k*target
        X=R+new-mu
        w,diag=solve_target(X,p,'mv');diag.update(kappa=k,mean_reference=ref,mean_shift_l2=float(np.linalg.norm(new-mu)),linearized_KKT_gap=kkt_gap(X,p,w,'mv',diag))
        return w,diag
    if op in ('A12','A13','A14','A15','A16'):
        kind=s.get('kind',{'A12':'reference','A13':'temporal','A14':'double','A15':'l1','A16':'l2'}[op])
        ref=ref_weights(R,p,s,D);a=s.get('alpha',.01);b=s.get('beta',.01)
        w,z=entropy(R,p,current,ref,kind,alpha=a,beta=b,fee=s.get('target_fee',PRIMARY_FEE),floor=s.get('floor',1e-6),gamma=4.)
        z['alpha']=a;z['beta']=b;z['reference']=s.get('reference','ew');z['floor']=s.get('floor',1e-6)
        return w,z
    if op=='A17':
        return budget(R,p,signals,history={'log_returns':c['h']},current=current,kind='info',direction=s.get('direction','defensive'),metric=s.get('metric','composite'),exposure=6/7,horizon=D)
    if op=='A18':
        return budget(R,p,signals,history={'log_returns':c['h']},current=current,kind='twolayer',direction=s.get('direction','defensive'),exposure_rule=s.get('outer','volatility'),inner=s.get('inner','riskparity'),exposure=6/7,horizon=D)
    raise ValueError(op)
def jsonable(v):
    if isinstance(v,(np.ndarray,)):return v.tolist()
    if isinstance(v,(np.integer,np.floating,np.bool_)):return v.item()
    return str(v)
def safe_diag(z):
    return {str(k):v if isinstance(v,(int,float,str,bool,type(None),np.number)) else json.dumps(v,default=jsonable,ensure_ascii=False) for k,v in z.items()}

def init(close,ctx,signals):
    global CLOSE,CTX,SIGNALS
    CLOSE=close;CTX=ctx;SIGNALS=signals

def run_policy(s):
    pid=policy_id(s);design_fee=s.get('target_fee',PRIMARY_FEE);w_end=np.r_[np.zeros(6),1.];nav=1.;last_w=None;last_execution=None;rows=[];diags=[];hist_w=[]
    for i,c in enumerate(CTX):
        R,p=c['scenarios'][s['distribution']]
        # Use prior post-trade holdings drifted to observation close, never next execution price.
        if last_w is None:cur_asof=w_end.copy()
        else:
            rv=CLOSE.loc[c['date']].to_numpy()/CLOSE.loc[last_execution].to_numpy()
            cur_asof=last_w*rv;cur_asof/=cur_asof.sum()
        t0=time.perf_counter();success=True;err=''
        try:
            if s['operator']=='A01':
                w=empirical_ew(7) if i==0 else w_end.copy();z=dict(success=True,buy_hold=True)
            else:w,z=weights(s,c,cur_asof,SIGNALS[i])
            w=np.asarray(w,float)
            if not np.isfinite(w).all() or np.min(w)<-1e-7 or abs(w.sum()-1)>1e-7 or (s['operator']!='A01' and w[:-1].max()>CAP+1e-7):
                raise ValueError('infeasible target: simplex/cap')
            if isinstance(z,dict) and z.get('success') is False:raise RuntimeError('solver returned unsuccessful '+str(z.get('message','')))
            w=np.maximum(w,0);w/=w.sum()
        except Exception as ex:
            success=False;err=f'{type(ex).__name__}: {ex}';w=empirical_ew(7);z=dict(success=False,fallback='EqualWeight',error=err)
        elapsed=time.perf_counter()-t0
        mu,sd,cv,rc=risk_metrics(R,p,w);_,sdP,cvP,rcP=risk_metrics(*c['scenarios']['P'],w)
        scale,turn=trade(w_end,w,design_fee)
        x=CLOSE.loc[c['execution']:c['end']].div(CLOSE.loc[c['execution']]).to_numpy();nav*=scale
        holdings=nav*w;vals=x@holdings
        w_end=holdings*x[-1]/vals[-1];nav=float(vals[-1]);last_w=w.copy();last_execution=c['execution']
        epsilon=1e-12; b=empirical_ew(len(w)); sm=(cur_asof+1e-6)/(1+len(w)*1e-6)
        row=dict(policy=pid,distribution=s['distribution'],operator=s['operator'],variant=s['variant'],date=str(c['date'].date()),execution=str(c['execution'].date()),end=str(c['end'].date()),Q_coverage=c['coverage'] if s['distribution']!='P' else 0,signal_Q_coverage=c['coverage'],success=success,mean=mu,vol=sd,cvar=cv,P_vol=sdP,P_cvar=cvP,risky_exposure=float(w[:-1].sum()),entropy=float(-np.sum(w*np.log(np.maximum(w,epsilon)))),concentration=float(w@w),reference_KL=float(rel_entr(w,b).sum()),current_KL=float(rel_entr(w,sm).sum()),target_L1=float(np.abs(w-cur_asof).sum()),active_cap=int((w[:-1]>=.3-1e-6).sum()),risk_contribution_variance=float(np.var(rcP[:-1])),target_design_fee=design_fee,turnover_design_fee=turn,self_financing_error=abs(scale+design_fee*turn-1),**dict(zip(ASSETS,w)))
        for a,r,a0 in zip(ASSETS,rcP,cur_asof):
            row['risk_contrib_'+a]=r;row['current_'+a]=a0
        rows.append(row);diags.append(dict(policy=pid,date=row['date'],success=success,error=err,elapsed=elapsed,**{('diag_'+k):v for k,v in safe_diag(z).items()}))
    return rows,diags
def evaluate_frozen(target,close,contexts,fee):
    # Freeze 10bp chosen targets and rerun exact fee ledger across common dates.
    # Temporal/fee-sensitive policies are not reoptimized for alternate fees.
    rows=[];summary=[];wealth=1.;cur=np.r_[np.zeros(6),1.];turnsum=costsum=0.
    sgov_daily=close.SGOV.pct_change();target=target.sort_values('execution');pid=target.policy.iloc[0]; failures=int((~target.success).sum())
    for i,(_,r) in enumerate(target.iterrows()):
        c=contexts[i];w=r[ASSETS].to_numpy(float)
        if r.operator=='A01' and i>0:w=cur.copy()
        scale,turn=trade(cur,w,fee)
        exact_error=abs(scale+fee*turn-1)
        if exact_error>1e-8:raise RuntimeError('self financing failed')
        cost=wealth*(1-scale);turnsum+=turn;costsum+=cost
        holdings=wealth*scale*w;x=close.loc[c['execution']:c['end']].div(close.loc[c['execution']]).to_numpy()
        vals=x@holdings
        prev=wealth
        for j,(dt,v) in enumerate(zip(close.loc[c['execution']:c['end']].index[1:],vals[1:])):
            rr=float(v/prev-1);prev=v
            rows.append(dict(policy=pid,distribution=r.distribution,operator=r.operator,variant=r.variant,fee=fee,date=str(dt.date()),cohort=r.date,nav=float(v),daily_return=rr,daily_sgov=float(sgov_daily.loc[dt]),turnover=turn if j==0 else 0.,cost=cost if j==0 else 0.,risky_exposure=r.risky_exposure,success=bool(r.success)))
        wealth=float(vals[-1]);cur=holdings*x[-1]/wealth
    v=np.r_[1.,[j['nav'] for j in rows]];ret=np.array([j['daily_return'] for j in rows]);ex=ret-np.array([j['daily_sgov'] for j in rows])
    down=np.mean(np.minimum(ex,0)**2)
    summary=dict(policy=pid,distribution=target.distribution.iloc[0],operator=target.operator.iloc[0],variant=target.variant.iloc[0],fee=fee,target_design_fee=float(target.target_design_fee.iloc[0]),days=len(ret),period_return=wealth-1,annual_vol=float(np.std(ret,ddof=1)*np.sqrt(252)),sharpe=float(np.mean(ex)/np.std(ex,ddof=1)*np.sqrt(252)) if np.std(ex,ddof=1)>1e-12 else np.nan,sortino=float(np.mean(ex)/np.sqrt(down)*np.sqrt(252)) if down>1e-20 else np.nan,mdd=float((v/np.maximum.accumulate(v)-1).min()),daily_cvar=float(ret[ret<=np.quantile(ret,.05)].mean()),turnover=turnsum,cost_relative_initial=costsum,average_risky_exposure=float(target.risky_exposure.mean()),average_cash=float(1-target.risky_exposure.mean()),target_entropy=float(target.entropy.mean()),target_concentration=float(target.concentration.mean()),target_L1=float(target.target_L1.mean()),mean_P_vol=float(target.P_vol.mean()),mean_P_cvar=float(target.P_cvar.mean()),mean_risk_contribution_variance=float(target.risk_contribution_variance.mean()),active_cap_mean=float(target.active_cap.mean()),optimization_success_rate=1.-failures/len(target),fallback_count=failures,Q_coverage_mean=float(target.Q_coverage.mean()),representative=bool(target.variant.iloc[0]=='default'))
    return rows,summary

def main():
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=3);a.add_argument('--subset',choices=['all','primary','shrink'],default='all');args=a.parse_args()
    setup()
    before=hash_inputs();close,ctx=load_contexts()
    from .stage5_budget import signals_for_date
    signals=[signals_for_date(str(c['date'].date()),folder='research_results_stage4') for c in ctx]
    specs=build_specs()
    if args.subset=='primary':specs=[s for s in specs if s['variant']=='default']
    elif args.subset=='shrink':specs=[s for s in specs if s['operator']=='A11']
    print('Policy cases',len(specs),flush=True)
    pd.DataFrame(specs).to_csv(OUT/'policy_specs.csv',index=False)
    targets=[];diags=[];daily=[];summary=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(close,ctx,signals)) as pool:
        for i,(rows,z) in enumerate(pool.map(run_policy,specs,chunksize=1)):
            targets+=rows;diags+=z; target=pd.DataFrame(rows)
            for fee in FEES:
                days,summ=evaluate_frozen(target,close,ctx,fee);daily+=days;summary.append(summ)
            if i%10==0 or i==len(specs)-1:
                print(i+1,'/',len(specs),rows[0]['policy'],'fallbacks',sum(not j['success'] for j in rows),flush=True)
    tar=pd.DataFrame(targets);diag=pd.DataFrame(diags);d=pd.DataFrame(daily);res=pd.DataFrame(summary)
    tar.to_csv(OUT/'target_weights.csv',index=False);diag.to_csv(OUT/'optimization_diagnostics.csv',index=False)
    d.to_csv(OUT/'portfolio_daily_returns.csv',index=False);res.to_csv(OUT/'portfolio_policy_summary.csv',index=False)
    res.to_csv(OUT/'transaction_cost_sensitivity.csv',index=False)
    res[res.representative].to_csv(OUT/'distribution_operator_matrix.csv',index=False)
    res[res.operator.isin(['A12','A13','A14','A15','A16'])].to_csv(OUT/'entropy_regularization_summary.csv',index=False)
    res[res.operator.isin(['A17','A18'])].to_csv(OUT/'risk_budget_summary.csv',index=False)
    res[res.operator=='A11'].to_csv(OUT/'shrinkage_summary.csv',index=False)
    assert before.equals(hash_inputs())
    print('DONE',len(res),len(d),len(diag),'max self financing',tar.self_financing_error.max(),flush=True)
if __name__=='__main__':main()
