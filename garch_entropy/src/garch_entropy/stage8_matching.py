"""Exp105: frozen model, held-fixed exposure, P risk, and exact traded-dollar controls.
Stage8 only; reuse immutable Stage5/6/7 kernels; no data acquisition.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .stage5_matching import (ASSETS,N,FEES,WTOL,VTOL,CTOL,TTOL,vertices,validate_weight,clean_weight,vol_gradient,
    risk_match,joint_budget,turnover_match,load_cohorts,advance)
from .stage6_matching import run_path,finish_diag,compare,common_pair,joint_original
from .stage7_matching import self_risk
from .stage5_risk import allocate as prior_risk
OUT=Path('research_results_stage8');PAIRS=[('M1','B1'),('M2','B2'),('M3','B1'),('M4','B2')]

def frozen_targets(cohorts,manifest):
    table={};mp={};records=[]
    models={m for p in PAIRS for m in p}
    for m in sorted(models):
        spec=manifest['models'][m];p=Path('research_results_stage'+str(spec['stage']))/'target_weights.csv'
        df=pd.read_csv(p,low_memory=False);x=df[df.policy.eq(spec['policy'])].set_index('date')
        if len(x)!=len(cohorts) or x.index.has_duplicates:raise ValueError('frozen target count '+m)
        for c in cohorts:
            date=c['date'];r=x.loc[date]
            if str(r.execution)[:10]!=str(c['execution'].date()):raise ValueError('frozen date mismatch '+m)
            w=r[ASSETS].to_numpy(float);a=float(w[:-1].sum())
            if not validate_weight(w,a):raise ValueError('invalid frozen target '+m)
            if m!='M1' and abs(a-6/7)>WTOL:raise ValueError('unexpected exposure '+m)
            table[m,date]=clean_weight(w,a)
            factors=np.ones(N)
            if m in ('M3','M4'):
                factors[:-1]=[r.get('applied_mult_'+t,r.get('mult_'+t,np.nan)) for t in ASSETS[:-1]]
                if not np.all(np.isfinite(factors)&(factors>0)):raise ValueError('missing calibration factors')
            mp[m,date]=np.sqrt(factors)
            records.append(dict(model=m,date=date,policy=spec['policy'],execution=str(c['execution'].date()),**dict(zip(ASSETS,w)),**{'variance_ratio_'+t:float(z) for t,z in zip(ASSETS,factors)}))
    return table,mp,pd.DataFrame(records)

def exposure_center(c,base,w,ref):
    a=float(ref[:-1].sum())
    if abs(w[:-1].sum()-a)<=WTOL:return clean_weight(w,a)
    if base!='B1':raise ValueError('undefined exposure rescaling for non-MinVar comparator')
    # Re-optimize with SAME prior Stage6 MinVar kernel, not scale unconstrained weights.
    target,z=prior_risk(c['R'],c['p'],'minvar',exposure=a)
    if not validate_weight(target,a):raise RuntimeError('infeasible exposure-matched MinVar')
    return clean_weight(target,a)

def diag(d,c,model,base,fee,label,rr,rb,tr,tb,w,ref,mp):
    z=finish_diag(d,c,base,fee,model,label,rr,rb,tr,tb,w,ref)
    z.update(model=model,baseline=base,horizon_days=c['D'],reference_period_log_return=np.log1p(rr),comparator_period_log_return=np.log1p(rb))
    return self_risk(z,c,w,ref,base,model,mp)

def summary(model,base,method,fee,ref,cmp,ds,kind):
    z=compare(model,base,method,fee,ref,cmp,ds,kind);z.update(model=model,baseline=base)
    for side in ('reference','comparator'):
        for risk in ('vol','cvar','self_predicted_vol','self_predicted_cvar'):
            key=side+'_'+risk;vals=np.array([d[key] for d in ds],float)
            z['mean_'+key]=vals.mean() if np.isfinite(vals).all() else np.nan
    return z

def bootstrap(d,block,seed=810112,nboot=4000):
    rows=[];groups=['model','baseline','comparator','fee']
    for key,g in d.groupby(groups):
        g=g.sort_values('date');x=(g.comparator_period_log_return-g.reference_period_log_return).to_numpy();n=len(x);good=g.matched.astype(bool).to_numpy()
        z=dict(zip(groups,key),block=block,n=n,matched_dates=int(good.sum()),metric='paired_period_log_return_comparator_minus_model',family='exact matched controls within fee')
        if n!=11 or not good.all() or key[2]=='JointVolCVaRUpperBudget':
            rows.append(dict(z,status='not_exact_or_not_equality_control',paired_mean=np.nan,ci_lo=np.nan,ci_hi=np.nan,p_raw=np.nan));continue
        rng=np.random.default_rng(seed);nb=int(np.ceil(n/block));idx=(rng.integers(n,size=(nboot,nb,1))+np.arange(block)[None,None,:])%n
        sample=x[idx.reshape(nboot,-1)[:,:n]].mean(1);mean=x.mean();pv=(1+np.sum(abs(sample-mean)>=abs(mean)))/(nboot+1)
        rows.append(dict(z,status='exploratory_exact',paired_mean=mean,ci_lo=np.quantile(sample,.025),ci_hi=np.quantile(sample,.975),p_raw=pv))
    r=pd.DataFrame(rows);r['p_holm']=np.nan
    for fee,g in r.dropna(subset=['p_raw']).groupby('fee'):
        order=g.sort_values('p_raw');r.loc[order.index,'p_holm']=np.minimum(1,np.maximum.accumulate(order.p_raw.to_numpy()*np.arange(len(order),0,-1)))
    return r

def run():
    manifest=json.loads((OUT/'frozen_model_manifest.json').read_text(encoding='utf8'));close,cohorts=load_cohorts();table,mp,raw=frozen_targets(cohorts,manifest)
    exp=OUT/'Exp105';exp.mkdir(exist_ok=True);raw.to_csv(exp/'frozen_input_targets.csv',index=False)
    rows=[];dsall=[];paths=[];start=np.r_[np.zeros(N-1),1.]
    for model,base in PAIRS:
        ref=[table[model,c['date']] for c in cohorts];centers=[exposure_center(c,base,table[base,c['date']],w) for c,w in zip(cohorts,ref)];static={}
        for j,c in enumerate(cohorts):
            w=ref[j];a=float(w[:-1].sum());V=vertices(a);u=centers[j];R,p,C=c['R'],c['p'],c['C']
            native=table[base,c['date']];err=float(native[:-1].sum()-a)
            z={'NativeOriginalExposure':(native,dict(metric='native_not_controlled',target_metric=a,actual_metric=float(native[:-1].sum()),matched=abs(err)<=WTOL,match_error=err)),
               'ExactExposure':(u,dict(metric='exposure',target_metric=a,actual_metric=float(u[:-1].sum()),matched=True,match_error=float(u[:-1].sum()-a)))}
            for k in ('vol','cvar'):z['Exact'+k.upper()+'_Exposure']=risk_match(k,R,p,C,w,a,u,V)
            z['JointVolCVaRUpperBudget']=joint_budget(R,p,C,w,a,u)
            for m,(x,d) in z.items():static[j,m]=(x,d)
        labels=[k[1] for k in static if k[0]==0]
        for fee in FEES:
            orig,rr,tr=run_path(close,cohorts,ref,model,model+'__Frozen',fee);paths+=orig
            for label in labels:
                w=[static[j,label][0] for j in range(len(cohorts))];local,rb,tb=run_path(close,cohorts,w,model,model+'__'+label,fee);paths+=local;ds=[]
                for j,c in enumerate(cohorts):ds.append(diag(static[j,label][1],c,model,base,fee,label,rr[j],rb[j],tr[j],tb[j],w[j],ref[j],mp))
                dsall+=ds;rows.append(summary(model,base,label,fee,orig,local,ds,ds[0]['metric']))
            for joint in (False,True):
                label='ExactJointVolTurnoverExposure' if joint else 'ExactTurnoverExposure';cur=start.copy();nav=1.;local=[];ds=[]
                for j,c in enumerate(cohorts):
                    a=float(ref[j][:-1].sum());V=vertices(a);u=centers[j]
                    if joint:w,d=joint_original(cur,a,fee,tr[j],c['C'],u,vol_gradient(c['C'],ref[j])[0],V)
                    else:w,d=turnover_match(cur,a,fee,tr[j],u,V)
                    cur,nav,r,t=advance(close,c,model+'__'+label,model,fee,w,cur,nav,local)
                    ds.append(diag(d,c,model,base,fee,label,rr[j],r,tr[j],t,w,ref[j],mp))
                paths+=local;dsall+=ds;rows.append(summary(model,base,label,fee,orig,local,ds,'joint volatility+turnover+exposure' if joint else 'turnover+exposure'))
                label='CommonJointVolTurnoverExposure' if joint else 'CommonTurnoverExposure';cr=start.copy();cb=start.copy();nr=nb=1.;rp=[];bp=[];ds=[]
                for j,c in enumerate(cohorts):
                    a=float(ref[j][:-1].sum());V=vertices(a);u=centers[j]
                    wr,wb,d=common_pair(cr,cb,a,fee,c['C'],ref[j],u,V,joint)
                    cr,nr,r,t=advance(close,c,model+'__'+label+'__ReferenceAdjusted',model,fee,wr,cr,nr,rp)
                    cb,nb,rb,tb=advance(close,c,model+'__'+label,model,fee,wb,cb,nb,bp)
                    ds.append(diag(d,c,model,base,fee,label,r,rb,t,tb,wb,wr,mp))
                paths+=rp+bp;dsall+=ds;rows.append(summary(model,base,label,fee,rp,bp,ds,'joint adjusted pair' if joint else 'turnover adjusted pair'))
            print(model,fee,'complete',flush=True)
    result=pd.DataFrame(rows);d=pd.DataFrame(dsall);daily=pd.DataFrame(paths)
    b=pd.concat([bootstrap(d,l) for l in (1,2,3,4)],ignore_index=True)
    for name,df in {'risk_turnover_matched_comparison':result,'risk_turnover_match_diagnostics':d,'exp105_daily_paths':daily,'exp105_paired_bootstrap':b}.items():
        df.to_csv(OUT/(name+'.csv'),index=False);df.to_csv(exp/(name+'.csv'),index=False)
    write_report(exp,result,d,daily,b)

def write_report(exp,r,d,daily,b):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(20,9),sharex=True);x=daily[np.isclose(daily.fee,.001)]
    for i,(m,base) in enumerate(PAIRS):
        for ax,labs in ((axes[0,i],['Frozen','NativeOriginalExposure','ExactExposure','ExactVOL_Exposure','ExactCVAR_Exposure']),
                        (axes[1,i],['Frozen','ExactTurnoverExposure','ExactJointVolTurnoverExposure','CommonJointVolTurnoverExposure'])):
            for label in labs:
                y=x[x.policy.eq(m+'__'+label)];ax.plot(pd.to_datetime(y.date),y.nav,label=label)
            ax.set_title(m+' vs '+base);ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.autofmt_xdate();fig.tight_layout();fig.savefig(exp/'matched_nav.png',dpi=140);plt.close(fig)
    lines=['# Exp105: frozen model exact risk / turnover controls','',
        'The frozen Stage6/7 policy targets are read from the manifest without parameter tuning. M1 uses its own ex ante volatility-8% target exposures; B1 is re-optimized at the same exposure using the original MinVar solver and cap, not arbitrarily scaled. Native B1 at 6/7 is shown separately and is not a common exposure control. M2 vs B2, M3 vs B1 and M4 vs B2 use fixed 6/7. All four fees (0/5/10/30bp), 11 observations and 231 actual daily next-close returns; common P horizon variance/CVaR measured using cached 4,096 scenarios. Calibrated own-model predicted risk is separate from common P risk, and realized risk comes from actual daily NAV. No future outcome enters optimization.',
        f'Exposure tolerance {WTOL:g}; exact horizon volatility {VTOL:g}; loss CVaR {CTOL:g}; self-financing turnover {TTOL:g}. Exact joint sign-cell intervals use convex minima, vertex maxima and independent root residual checks. Common matching selects a shared feasible turnover level, then exact overlap of variance intervals if present, adjusting both reference and comparator; lack of overlap only rules out that chosen level, not all possible turnover levels. Failed minimum certificates flagged, no globally nearest comparator guarantee. Joint upper risk budget is inequality, not equality.',
        'Bootstrap: 4000 circular paired date-block replications of log-return differences, seed810112, primary block3, lengths1/2/4 sensitivity; Holm within fees across exact control comparisons. Incomplete or nonexact rows excluded from inference; joint upper-budget excluded. Repeated sample, not independent validation.', '', '## 10bp (original comparator minus model)']
    for z in r[np.isclose(r.fee,.001)].itertuples():lines.append(f'- {z.model} vs {z.baseline} / {z.comparator}: {z.matched_periods}/{z.periods} ({z.status}); model {z.reference_period_return:+.4%}, comparator {z.comparator_period_return:+.4%}, difference {z.period_return_difference:+.4%}, Sharpe difference {z.sharpe_difference:+.4f}.')
    j=d[d.comparator.str.contains('JointVolTurnover')]
    lines+=['','## Feasibility audit',f'- Joint {int(j.matched.sum())}/{len(j)} exact; max vol residual {j.vol_error.abs().max():.3g}, turnover residual {j.turnover_error.abs().max():.3g}, uncertified sign-cell minima {j.minimum_solver_certified.eq(False).sum()}; common reference adjustment max L1 {j.target_adjustment_l1.max():.3g}.',f'- Exact exposure residual {d.loc[d.comparator.eq("ExactExposure"),"exposure_error"].abs().max():.3g}; P-vol residual {d.loc[d.comparator.eq("ExactVOL_Exposure"),"match_error"].abs().max():.3g}; P-CVaR residual {d.loc[d.comparator.eq("ExactCVAR_Exposure"),"match_error"].abs().max():.3g}.']
    (exp/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':run()
