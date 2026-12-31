"""Stage7 Exp98: paired exact P-risk and turnover controls on cached paths.
No acquisition or old-stage writes. All comparator targets selected before future returns.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .stage6_matching import (A,ASSETS,N,FEES,VTOL,CTOL,WTOL,TTOL,vertices,exposure_ew,
    vol_gradient,cvar_gradient,min_risk,risk_match,joint_budget,turnover_match,
    load_cohorts,advance,run_path,finish_diag,compare,common_pair,joint_original,target_table,matched_bootstrap)
OUT=Path('research_results_stage7')

def multiplier_table(path,cohorts,policies):
    if path is None:return {}
    df=pd.read_csv(path)
    if all('applied_mult_'+t in df for t in ASSETS[:-1]):
        df=df[['date','policy']+['applied_mult_'+t for t in ASSETS[:-1]]].rename(columns={'applied_mult_'+t:t for t in ASSETS[:-1]});df[ASSETS[-1]]=1.
    elif all('mult_'+t in df for t in ASSETS):
        df=df[['date','policy']+['mult_'+t for t in ASSETS]].rename(columns={'mult_'+t:t for t in ASSETS})
    elif all('mult_'+t in df for t in ASSETS[:-1]):
        df=df[['date','policy']+['mult_'+t for t in ASSETS[:-1]]].rename(columns={'mult_'+t:t for t in ASSETS[:-1]});df[ASSETS[-1]]=1.
    required={'date','policy',*ASSETS}
    if not required<=set(df):raise ValueError('multiplier table requires '+str(required))
    result={}
    for policy in policies:
        rows=df[df.policy==policy].set_index('date')
        if rows.index.has_duplicates:raise ValueError('duplicate multiplier date')
        for c in cohorts:
            date=c['date'];d=rows.loc[date,ASSETS].to_numpy(float)
            if not np.all(np.isfinite(d)&(d>0)) or abs(d[-1]-1)>1e-10:raise ValueError('invalid variance multipliers')
            result[policy,date]=np.sqrt(d)
    return result

def self_risk(d,c,w,ref,base,cal,mp):
    # Exactly the fixed-common-correlation terminal P covariance congruence.
    # Neither own-model prediction is used to match the reference or assess realized risk.
    for side,name,x in [('reference',cal,ref),('comparator',base,w)]:
        s=mp.get((name,c['date']))
        if s is None:
            d[side+'_self_predicted_vol']=np.nan;d[side+'_self_predicted_cvar']=np.nan
            d[side+'_self_risk_status']='missing_multiplier_table';continue
        C=c['C']*np.outer(s,s);R=c['R'];p=c['p'];mu=p@R
        rtilde=mu+(R-mu)*s
        d[side+'_self_predicted_vol']=vol_gradient(C,x)[0]
        if np.min(rtilde[:,:-1])<=-1:
            d[side+'_self_predicted_cvar']=np.nan;d[side+'_self_risk_status']='linear_scenario_support_violation'
        else:
            d[side+'_self_predicted_cvar']=cvar_gradient(rtilde,p,x)[0];d[side+'_self_risk_status']='congruence_and_mean_preserving_linear_scenario'
    return d

def diag(d,c,base,cal,fee,label,rr,rb,tr,tb,w,ref,mp):
    z=finish_diag(d,c,base,fee,cal,label,rr,rb,tr,tb,w,ref)
    z['original_policy']=base;z['calibrated_policy']=cal
    z['horizon_days']=c['D']
    return self_risk(z,c,w,ref,base,cal,mp)

def summarize(cal,base,method,fee,ref,cmp,ds,kind):
    z=compare(cal,base,method,fee,ref,cmp,ds,kind)
    z['original_policy']=base;z['calibrated_policy']=cal
    for side in ('reference','comparator'):
        for risk in ('vol','cvar','self_predicted_vol','self_predicted_cvar'):
            key=side+'_'+risk
            vals=np.array([d[key] for d in ds],float)
            z['mean_'+key]=float(vals.mean()) if np.isfinite(vals).all() else np.nan
    return z

def main():
    p=argparse.ArgumentParser();p.add_argument('--targets',type=Path,default=OUT/'stage7_matching_inputs.csv')
    p.add_argument('--pair',nargs=2,action='append',required=True,metavar=('CALIBRATED','ORIGINAL'))
    p.add_argument('--variance-multipliers',type=Path);args=p.parse_args()
    OUT.mkdir(exist_ok=True);exp=OUT/'Exp98';exp.mkdir(exist_ok=True)
    close,cohorts=load_cohorts();names=list(dict.fromkeys(n for pair in args.pair for n in pair));table=target_table(args.targets,cohorts,names)
    mp=multiplier_table(args.variance_multipliers or args.targets,cohorts,names);V=vertices(A)
    riskrows=[];turrows=[];rd=[];td=[];paths=[];origlabels={};start=np.r_[np.zeros(N-1),1.]
    for cal,base in args.pair:
        refs=[table[(cal,c['date'])] for c in cohorts];static={}
        for j,c in enumerate(cohorts):
            ref=refs[j];u=table[(base,c['date'])];R,p,C=c['R'],c['p'],c['C']
            matches={'OriginalFixedExposure':(u,dict(metric='exposure',target_metric=A,actual_metric=float(u[:-1].sum()),matched=True,match_error=float(u[:-1].sum()-A)))}
            for kind in ('vol','cvar'):
                w,d=risk_match(kind,R,p,C,ref,A,u,V);matches['Exact'+kind.upper()+'_FixedExposure']=(w,d)
            matches['JointVolCVaRUpperBudget']=joint_budget(R,p,C,ref,A,u)
            for m,pair in matches.items():static[j,m]=pair
        methods=[k[1] for k in static if k[0]==0]
        for fee in FEES:
            lab=cal+'__UnmodifiedCalibrated';origlabels[cal]=lab
            orig,orig_returns,orig_turns=run_path(close,cohorts,refs,cal,lab,fee);paths+=orig
            for method in methods:
                ws=[static[j,method][0] for j in range(len(cohorts))]
                path,returns,turns=run_path(close,cohorts,ws,cal,cal+'__'+base+'__'+method,fee);paths+=path;ds=[]
                for j,c in enumerate(cohorts):
                    d=static[j,method][1];w=ws[j]
                    ds.append(diag(d,c,base,cal,fee,method,orig_returns[j],returns[j],orig_turns[j],turns[j],w,refs[j],mp))
                rd+=ds;riskrows.append(summarize(cal,base,method,fee,orig,path,ds,ds[0]['metric']))
            for joint in (False,True):
                label='OriginalJointVolTurnoverMatched' if joint else 'OriginalTurnoverMatched'
                cur=start.copy();nav=1.;local=[];ds=[]
                for j,c in enumerate(cohorts):
                    ref=refs[j];u=table[base,c['date']];desired=orig_turns[j]
                    if joint:w,d=joint_original(cur,A,fee,desired,c['C'],u,vol_gradient(c['C'],ref)[0],V)
                    else:w,d=turnover_match(cur,A,fee,desired,u,V)
                    cur,nav,r,t=advance(close,c,cal+'__'+base+'__'+label,cal,fee,w,cur,nav,local)
                    ds.append(diag(d,c,base,cal,fee,label,orig_returns[j],r,desired,t,w,ref,mp))
                paths+=local;td+=ds;turrows.append(summarize(cal,base,label,fee,orig,local,ds,'joint volatility+turnover+exposure' if joint else 'turnover+exposure'))
                label='CommonJointVolTurnoverMatched' if joint else 'CommonTurnoverMatched'
                cr=start.copy();cb=start.copy();nr=nb=1.;rp=[];bp=[];ds=[]
                for j,c in enumerate(cohorts):
                    ref=refs[j];u=table[base,c['date']];wr,wb,d=common_pair(cr,cb,A,fee,c['C'],ref,u,V,joint)
                    cr,nr,rr,tr=advance(close,c,cal+'__'+base+'__'+label+'__AdjustedCalibrated',cal,fee,wr,cr,nr,rp)
                    cb,nb,rb,tb=advance(close,c,cal+'__'+base+'__'+label,cal,fee,wb,cb,nb,bp)
                    ds.append(diag(d,c,base,cal,fee,label,rr,rb,tr,tb,wb,wr,mp))
                paths+=rp+bp;td+=ds;turrows.append(summarize(cal,base,label,fee,rp,bp,ds,'joint adjusted pair' if joint else 'turnover adjusted pair'))
            print(cal,fee,'complete',flush=True)
    risk,turn,rdiag,tdiag,daily=map(pd.DataFrame,(riskrows,turrows,rd,td,paths))
    boots=pd.concat([matched_bootstrap(rdiag,tdiag,block=b,seed=9806) for b in (1,2,3,4)],ignore_index=True)
    boots['original_policy']=boots.uniform_policy;boots['calibrated_policy']=boots.reference_policy
    files={'risk_matched_comparison':risk,'turnover_matched_comparison':turn,'risk_match_diagnostics':rdiag,'turnover_match_diagnostics':tdiag,'exp98_daily_paths':daily,'exp98_paired_bootstrap':boots}
    for name,x in files.items():
        x.to_csv(OUT/f'{name}.csv',index=False);x.to_csv(exp/f'{name}.csv',index=False)
    write_report(exp,risk,turn,rdiag,tdiag,daily,boots,args.pair)

def write_report(exp,risk,turn,rd,td,daily,boots,pairs):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,len(pairs),figsize=(7*len(pairs),8),sharex=True,squeeze=False)
    x=daily[np.isclose(daily.fee,.001)]
    for i,(cal,base) in enumerate(pairs):
        prefix=cal+'__'+base+'__'
        for ax,labs in ((axes[0,i],['OriginalFixedExposure','ExactVOL_FixedExposure','ExactCVAR_FixedExposure']),
                        (axes[1,i],['OriginalTurnoverMatched','OriginalJointVolTurnoverMatched','CommonJointVolTurnoverMatched','CommonJointVolTurnoverMatched__AdjustedCalibrated'])):
            for key in [cal+'__UnmodifiedCalibrated']+[prefix+l for l in labs]:
                y=x[x.policy==key];ax.plot(pd.to_datetime(y.date),y.nav,label=key.removeprefix(prefix).removeprefix(cal+'__'))
            ax.legend(fontsize=7);ax.grid(alpha=.25);ax.set_title(base.split('|')[0]);ax.axhline(1,color='gray',lw=.5)
    fig.autofmt_xdate();fig.tight_layout();fig.savefig(exp/'matched_nav.png',dpi=140);plt.close(fig)
    lines=['# Exp98: exact risk and turnover matching','',
        'Representative calibrated policy reference versus original same operator. All fixed exposure 6/7. Same 11 cached P cohorts, 4096 common Gaussian copula scenarios seed702 and 231 actual next-close daily closes; 0/5/10/30 bp paid on traded dollars including cash. Targets frozen across fees. No future returns enter match construction. Previously explored pilot; no independent validation.',
        f'Exact equality tolerances: exposure {WTOL:g}, horizon common P volatility {VTOL:g}, loss 5% CVaR {CTOL:g}, turnover {TTOL:g}. Common P terminal-return covariance is not conditional path variance nor model-specific risk; own predicted scaled terminal covariance and mean-preserving P scenario CVaR are reported separately when the variance multiplier file is provided. Realized risk from actual daily path is separate. Joint upper-risk budget is inequality, not equality.',
        'Exact joint controls enumerate buy/sell sign-cell volatility intervals. Common pair matches both sides at a selected shared feasible turnover, can modify the reference, and does not assert infeasibility across every possible shared turnover if chosen-level intervals fail. SLSQP minima without certificates remain flagged; root residuals checked independently. Closest-original is a local solution, not a globally optimal certificate.',
        '','## 10 bp (original comparator minus calibrated reference)']
    for row in pd.concat([risk,turn])[lambda z:np.isclose(z.fee,.001)].itertuples():
        lines.append(f'- {row.calibrated_policy} / {row.comparator}: {row.matched_periods}/{row.periods} controls ({row.status}); calibrated {row.reference_period_return:+.4%}, original comparator {row.comparator_period_return:+.4%}, diff {row.period_return_difference:+.4%}, Sharpe diff {row.sharpe_difference:+.4f}.')
    joint=td[td.comparator.str.contains('Joint')]
    lines+=['','## Numerical audit',f'- Common P exposure residual max {rd.exposure_error.abs().max():.3g}; exact P vol residual {rd.loc[rd.comparator.eq("ExactVOL_FixedExposure"),"match_error"].abs().max():.3g}; exact P CVaR residual {rd.loc[rd.comparator.eq("ExactCVAR_FixedExposure"),"match_error"].abs().max():.3g}.',
        f'- Joint control max vol error {joint.vol_error.abs().max():.3g}, turnover {joint.turnover_error.abs().max():.3g}; nonexact joint rows {int((~joint.matched.astype(bool)).sum())}/{len(joint)}, uncertified minima {int(joint.minimum_solver_certified.eq(False).sum())}; reference adjustment max L1 {td.target_adjustment_l1.max():.3g}.',
        '- Exploratory paired circular date blocks of length 3 and 4,000 replications, Holm across matched comparator families per fee; block lengths 1,2,4 sensitivity. Do not relink nonexact or incomplete controls. No causal option-value claim or prospective forecast improvement inferred from NAV.']
    (exp/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':main()



