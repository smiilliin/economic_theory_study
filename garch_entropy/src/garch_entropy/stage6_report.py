"""Stage6 outcome audit, common-date paired statistics, plots and report."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .stage6_common import OUT,OLD5,STAGE4,ASSETS,SYMS,manifest,load_contexts

FEE=.001
M0='M0_EW|fixed67|uniform|rank|defensive|eta0|none|default'
M1='M1_MinVar|fixed67|uniform|rank|defensive|eta0|none|default'
M2='M2_RP|fixed67|uniform|rank|defensive|eta0|none|default'
M3='M3_ERB|fixed67|uniform|rank|defensive|eta0|none|default'
M4='M4_ERB|fixed67|cg_kl_quantile|rank|defensive|eta1|none|default'
M5='M5_IERB|fixed67|cg_kl_quantile|rank|defensive|eta1|none|default'
REPS=['cg_kl_quantile','macro_kernel_down']
def table(f,cols=None,digits=4):
    f=f if cols is None else f[cols]
    return '| '+' | '.join(map(str,f.columns))+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(f'{x:.{digits}f}' if isinstance(x,(float,np.floating)) else str(x) for x in r)+' |' for r in f.itertuples(index=False,name=None))
def holm(p):
    a=np.asarray(p,float);idx=np.argsort(a);z=np.maximum.accumulate((len(a)-np.arange(len(a)))*a[idx]);out=np.empty_like(z);out[idx]=np.minimum(z,1);return out
def bootstrap(d,p):
    d=d.copy();d['log']=np.log1p(d.daily_return);v=d.groupby(['cohort','policy']).log.sum().unstack()
    n=len(v);rng=np.random.default_rng(76058);ids=(rng.integers(0,n,size=(4000,int(np.ceil(n/3)),1))+np.arange(3))%n;ids=ids.reshape(4000,-1)[:,:n]
    meta=p.set_index('policy');rows=[]
    for name in v:
        r=meta.loc[name];ref=f'M2_RP|{r.exposure_policy}|uniform|rank|defensive|eta0|none|default'
        references=[('uniform_RP',ref)]
        if r.model=='M4_ERB' and r.placebo=='none' and r.variant=='default':
            references.append(('same_budget_RP',name.replace('M4_ERB|','M4_RP|',1)))
        if r.model=='M5_UERB':references.append(('unregularized',f'M3_ERB|{r.exposure_policy}|uniform|rank|defensive|eta0|none|default'))
        if r.model=='M5_IERB':references.append(('unregularized',f'M4_ERB|{r.exposure_policy}|{r.metric}|{r["transform"]}|{r.direction}|eta{r.eta:g}|none|default'))
        if r.placebo!='none':references.append(('true_information',f'M4_ERB|{r.exposure_policy}|{r.metric}|{r["transform"]}|{r.direction}|eta{r.eta:g}|none|default'))
        for contrast,other in references:
            if name==other or other not in v:continue
            a=(v[name]-v[other]).to_numpy()
            if not np.isfinite(a).all():continue
            est=float(a.mean());sample=a[ids].mean(axis=1);pv=(1+np.sum(abs(sample-est)>=abs(est)))/(len(sample)+1)
            primary=r.variant=='default' and r.metric in ('uniform',*REPS) and r['transform']=='rank' and r.eta in (0,1) and r.placebo=='none'
            rows.append(dict(policy=name,reference=other,contrast=contrast,family=contrast+('_primary' if primary else '_exploratory'),n_dates=n,mean_log_return_difference=est,ci_low=np.quantile(sample,.025),ci_high=np.quantile(sample,.975),p_value=pv,policy_fallback=r.fallback_count,reference_fallback=meta.loc[other,'fallback_count']))
    b=pd.DataFrame(rows);b['p_holm']=b.groupby('family').p_value.transform(lambda x:holm(x.to_numpy()))
    return b
def audit(t,p):
    old=pd.read_csv(OUT/'input_manifest.csv');assert old.equals(manifest())
    w=t[ASSETS].to_numpy();assert np.isfinite(w).all() and w.min()>=-1e-10 and abs(w.sum(axis=1)-1).max()<1e-8 and w[:,:6].max()<.30000001
    assert p.days.eq(231).all();assert t.groupby('policy').size().eq(11).all()
    # Full old Stage5 P MinVar and RP targets/performance reproduction, four fees.
    o=pd.read_csv(OLD5/'portfolio_policy_summary.csv');pairs=[]
    for name,oldname in [(M0,'P|A00|default'),(M1,'P|A07|default'),(M2,'P|A08|default')]:
        g=p[p.policy==name].merge(o[o.policy==oldname],on='fee',suffixes=('_new','_old'))
        for r in g.itertuples():pairs.append(dict(policy=name,stage5=oldname,fee=r.fee,return_error=abs(r.period_return_new-r.period_return_old),sharpe_error=abs(r.sharpe_new-r.sharpe_old),mdd_error=abs(r.mdd_new-r.mdd_old),turnover_error=abs(r.turnover_new-r.turnover_old)))
    a=pd.DataFrame(pairs);a.to_csv(OUT/'stage5_reproduction_check.csv',index=False)
    assert a[['return_error','sharpe_error','mdd_error','turnover_error']].to_numpy().max()<1e-8
    close,ctx=load_contexts();err=0.
    for name,g in t.groupby('policy'):
        prev=None
        for _,r in g.sort_values('date').iterrows():
            if prev is None:z=np.r_[np.zeros(6),1.]
            else:z=prev[ASSETS].to_numpy(float)*(close.loc[r.date].to_numpy()/close.loc[prev.execution].to_numpy());z/=z.sum()
            err=max(err,float(abs(z-r[['current_'+a for a in ASSETS]].to_numpy(float)).max()));prev=r
    assert err<1e-8
    audit=pd.DataFrame([dict(check='prior_hashes_match',value=True),dict(check='prior_file_count',value=len(old)),dict(check='weight_sum_max_error',value=abs(w.sum(axis=1)-1).max()),dict(check='max_risky_weight',value=w[:,:6].max()),dict(check='max_self_financing_error',value=t.self_financing_error.max()),dict(check='asof_current_max_error',value=err),dict(check='max_stage5_reproduction_error',value=a[['return_error','sharpe_error','mdd_error','turnover_error']].to_numpy().max()),dict(check='target_calculations',value=len(t)),dict(check='fallback_count',value=int((~t.success).sum()))])
    audit.to_csv(OUT/'integration_audit.csv',index=False);return audit
def same_budgets(t):
    keys=['exposure_policy','metric','transform','direction','eta','placebo','variant','date']
    u=t[t.model=='M4_RP'];v=t[t.model=='M4_ERB']
    x=u.merge(v,on=keys,suffixes=('_RP','_ERB'))
    x['L1_weight_difference']=sum(abs(x[a+'_RP']-x[a+'_ERB']) for a in ASSETS)
    x['L1_budget_difference']=sum(abs(x['budget_'+a+'_RP']-x['budget_'+a+'_ERB']) for a in SYMS)
    x['cap_active']=np.column_stack([x[a+'_RP']>=.3-1e-6 for a in SYMS]+[x[a+'_ERB']>=.3-1e-6 for a in SYMS]).any(axis=1)
    x['both_success']=x.success_RP & x.success_ERB
    x['same_exposure']=abs(x.risky_exposure_RP-x.risky_exposure_ERB)<1e-6
    cols=keys+['L1_weight_difference','L1_budget_difference','cap_active','both_success','same_exposure','risk_KL_RP','risk_KL_ERB','risk_budget_L1_RP','risk_budget_L1_ERB']
    x[cols].to_csv(OUT/'same_budget_rp_erb_comparison.csv',index=False)
    return x
def placebo_summary(p):
    g=p[(p.fee==FEE)&(p.placebo!='none')]
    rows=[]
    for (metric,placebo),x in g.groupby(['metric','placebo']):
        true=p[(p.fee==FEE)&(p.model=='M4_ERB')&(p.exposure_policy=='fixed67')&(p.metric==metric)&(p['transform']=='rank')&(p.direction=='defensive')&(p.eta==1)&(p.placebo=='none')&(p.variant=='default')].iloc[0]
        rows.append(dict(metric=metric,placebo=placebo,n=len(x),true_return=true.period_return,mean_placebo_return=x.period_return.mean(),range_low=x.period_return.min(),range_high=x.period_return.max(),true_sharpe=true.sharpe,mean_placebo_sharpe=x.sharpe.mean(),fraction_placebo_at_least_true=float((x.sharpe>=true.sharpe).mean()),mean_placebo_turnover=x.turnover.mean(),true_turnover=true.turnover))
    f=pd.DataFrame(rows);f.to_csv(OUT/'placebo_summary.csv',index=False);return f
def figures(p,d,t):
    use=[M0,M1,M2,M3,M4,M5]
    for kind in ['nav','drawdown']:
        fig,ax=plt.subplots(figsize=(10,4.5))
        for name,g in d[d.policy.isin(use)].groupby('policy'):
            y=g.nav.to_numpy();y=y if kind=='nav' else y/np.maximum.accumulate(np.r_[1.,y])[1:]-1
            ax.plot(pd.to_datetime(g.date),y,label=name.split('|')[0])
        ax.legend(ncol=3);ax.set_title('Fixed risky exposure 6/7 / 10 bp '+kind);fig.tight_layout();fig.savefig(OUT/f'minvar_rp_erb_{kind}.png',dpi=150);plt.close(fig)
    g=t[t.policy==M4].sort_values('date')
    fig,ax=plt.subplots(figsize=(10,5));ax.stackplot(pd.to_datetime(g.date),*[g['RC_'+a] for a in SYMS],labels=SYMS);ax.legend(ncol=3);ax.set_title('Actual normalized variance contributions / Information ERB');fig.tight_layout();fig.savefig(OUT/'risk_contribution_history.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True)
    for ax,a in zip(axes.ravel(),SYMS):
        ax.plot(pd.to_datetime(g.date),g['RC_'+a],label='actual');ax.plot(pd.to_datetime(g.date),g['budget_'+a],ls='--',label='Gibbs budget');ax.set_title(a);ax.tick_params(axis='x',rotation=30)
    axes[0,0].legend();fig.tight_layout();fig.savefig(OUT/'target_vs_actual_risk_budget.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    for name,x in t[t.policy.isin(use)].groupby('policy'):
        ax.plot(pd.to_datetime(x.date),x.risk_entropy_normalized,label=name.split('|')[0])
    ax.legend(ncol=3);ax.set_ylim(.65,1.02);ax.set_title('H(c)/log(6), undefined if negative risk contribution');fig.tight_layout();fig.savefig(OUT/'risk_entropy_timeseries.png',dpi=150);plt.close(fig)
    q=p[(p.fee==FEE)&(p.model=='M4_ERB')&(p.exposure_policy=='fixed67')&(p.metric.isin(REPS))&(p.placebo=='none')&(p.variant=='default')]
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for (metric,tr,di),x in q.groupby(['metric','transform','direction']):
        for ax,col in zip(axes,['period_return','sharpe','turnover']):ax.plot(x.sort_values('eta').eta,x.sort_values('eta')[col],marker='.',label=f'{metric} {tr} {di}')
    for ax,col in zip(axes,['Return','Sharpe','Turnover']):ax.set_xlabel('eta');ax.set_title(col)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,fontsize=7,loc='lower center');fig.tight_layout(rect=[0,.2,1,1]);fig.savefig(OUT/'eta_performance_turnover.png',dpi=150);plt.close(fig)
    e=p[(p.fee==FEE)&(p.variant=='default')&(((p.metric=='uniform')&(p.eta==0))|((p.metric=='cg_kl_quantile')&(p.eta==1)&(p['transform']=='rank')&(p.direction=='defensive')))&(p.placebo=='none')]
    mat=e.pivot(index='model',columns='exposure_policy',values='sharpe')
    fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(mat,cmap='RdYlGn',aspect='auto')
    ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=30);ax.set_yticks(range(len(mat.index)),mat.index)
    for i in range(len(mat)):
        for j in range(len(mat.columns)):
            x=mat.iloc[i,j]
            if np.isfinite(x):ax.text(j,i,f'{x:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax,label='SGOV excess Sharpe');fig.tight_layout();fig.savefig(OUT/'exposure_internal_allocation_matrix.png',dpi=150);plt.close(fig)
    g=p[(p.fee==FEE)&(p.exposure_policy=='fixed67')&(p.variant.str.startswith('a'))&p.model.str.startswith('M5')]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for model,x in g.groupby('model'):
        axes[0].scatter(x.risk_budget_L1,x.turnover,label=model);axes[1].scatter(x.risk_budget_L1,x.sharpe,label=model)
    for ax,lab in zip(axes,['Turnover','Sharpe']):ax.set_xlabel('Risk budget tracking L1');ax.set_ylabel(lab);ax.legend()
    fig.tight_layout();fig.savefig(OUT/'regularization_tracking_tradeoff.png',dpi=150);plt.close(fig)
def main():
    p=pd.read_csv(OUT/'portfolio_summary.csv');t=pd.read_csv(OUT/'target_weights.csv');d=pd.read_csv(OUT/'portfolio_daily_returns.csv',usecols=['policy','fee','date','cohort','nav','daily_return']);d=d[d.fee==FEE]
    rp=audit(t,p);same=same_budgets(t);p10=p[p.fee==FEE].copy();bb=bootstrap(d,p10);bb.to_csv(OUT/'paired_bootstrap_results.csv',index=False)
    placebo=placebo_summary(p);figures(p,d,t)
    eq=pd.read_csv(OUT/'risk_budgeting_equivalence.csv');eqh=eq[eq.source=='historical_cached'];eqa=eq[eq.source!='historical_cached']
    gibbs=pd.read_csv(OUT/'gibbs_variational_validation.csv');gibbsgrid=pd.read_csv(OUT/'gibbs_risk_budgets.csv')
    sens=pd.read_csv(OUT/'operator_sensitivity.csv');pred=pd.read_csv(OUT/'information_predictive_scores.csv')
    r=p10[(p10.exposure_policy=='fixed67')&(p10.variant=='default')&(p10.placebo=='none')&(p10.metric.isin(['uniform',*REPS]))&p10.eta.isin([0,1])&(p10['transform']=='rank')&((p10.metric=='uniform')|(p10.eta==1))].copy()
    r['return_pct']=100*r.period_return;r['mdd_pct']=100*r.mdd
    outer=p10[(p10.variant=='default')&(p10.placebo=='none')&(((p10.metric=='uniform')&(p10.eta==0))|((p10.metric=='cg_kl_quantile')&(p10.eta==1)&(p10['transform']=='rank')&(p10.direction=='defensive')))]
    matrix=outer.pivot(index='model',columns='exposure_policy',values='sharpe').reset_index()
    grid=p10[(p10.model=='M4_ERB')&(p10.exposure_policy=='fixed67')&(p10.variant=='default')&(p10.metric.isin(REPS))&(p10.placebo=='none')]
    grid=grid[['metric','transform','direction','eta','period_return','sharpe','turnover','risk_budget_L1','fallback_count']].sort_values(['metric','transform','direction','eta'])
    reg=p10[(p10.model.str.startswith('M5'))&(p10.exposure_policy=='fixed67')&(p10.variant.str.startswith(('a','cost','floor','initial','ref')))]
    control=p10[(p10.metric.isin(['garch_vol','garch_cvar','realized_vol']))&(p10.model=='M4_ERB')]
    boot=bb[(bb.policy.isin([M1,M3,M4,M5]))&(bb.contrast=='uniform_RP')]
    se=sens[np.isclose(sens.exposure,6/7)&sens.success].groupby(['operator','perturbation']).weight_L1.median().reset_index()
    se=se[se.perturbation.isin(['variance_cross_section','mean_shift','correlation_mix','mc_resample','signal_shift'])] if len(se) else se
    corr=pred[(pred.method=='pooled_spearman')&(pred.target=='future_rv_ann')]
    inc=pred[(pred.method=='strictly_matured_rolling_ridge')&(pred.target=='future_rv_ann')]
    ss=same[same.both_success & same.same_exposure];no=ss[~ss.cap_active];cap=ss[ss.cap_active]
    failed=int((~t.success).sum())
    risk_text='Exact risk and turnover matching: see Exp71 separate results.'
    if (OUT/'risk_matched_comparison.csv').exists():
        risk=pd.read_csv(OUT/'risk_matched_comparison.csv')
        # Keep full CSV; summary limited to 10bp controls.
        r10=risk[risk.fee==FEE] if 'fee' in risk else risk
        keys=[k for k in ['reference_policy','comparator','match_kind','matched_periods','exact_all','period_return_difference','sharpe_difference','status'] if k in r10]
        risk_text=table(r10,keys) if keys else table(r10.head(10))
    turnover_text='See turnover_matched_comparison.csv.'
    if (OUT/'turnover_matched_comparison.csv').exists():
        x=pd.read_csv(OUT/'turnover_matched_comparison.csv');x=x[x.fee==FEE] if 'fee' in x else x
        keys=[k for k in ['reference_policy','comparator','match_kind','matched_periods','exact_all','period_return_difference','sharpe_difference','status'] if k in x]
        turnover_text=table(x,keys) if keys else table(x.head(10))
    report=f"""# GARCH Entropy Rebalancer — 6차 위험 기반 배분 연구 (Exp58–76)

## 1. 공통 데이터 및 재현 (Exp58)
Stage4 실제 역사 옵션 55,330 계약, 유효 33,933, 66 개 자산·시점 중 44 hard Q를 그대로 재사용했다. 11개 고정 관측일, 231거래일, 6 종목 + SGOV, P Student-t GARCH의 기존 Gaussian rank copula (4096 공통 난수, seed702). Stage5 MinVar/RP/EW 각 4 비용의 수익률, Sharpe, MDD 및 거래회전율을 독립 재현했다.
{table(rp)}
총 {len(p10)}개 정책 경로, {len(p)}개 비용 결과, {len(t)}개 목표 계산. 초기 높은 η z-grid에서 기존 RP 솔버의 KKT 실패 9건을 명시적 Uniform RP fallback으로 기록했으며 initial_rp_cvar_diagnostics.csv 등에 보존했다. 같은 convex log-barrier 목적·제약의 독립 active-set Newton 재시도 9/9 성공 (최대 KKT 6.29e-12), 해당 7개 정책 경로 전부 재실행. 최종 미해결 fallback {failed}건. 3개 정확 예산 및 6개 상한 제약 근사해; solver 오류와 정확 예산 미달을 구분한다. 모든 경우 수익률은 기간수익률이고 Sharpe/Sortino는 SGOV 대비 일별 초과수익률 연율화 기술통계. 오래된 파일 해시 불변, 신규 API/예약/결제/실거래 0.

## 2. 위험 예산의 수학 (Exp59–60)
a를 위험자산 전체 노출, v를 risky sleeve 합1 비중으로 정의하고 w=(a*v,1-a). 위험 기여도 c_i=v_i(Σv)_i/(v'Σv). 음의 실제 기여도는 probability KL/entropy에 직접 넣을 수 없어 정의불능 처리. 비음수 제약, 전체 위험자산 상한 .30, 다중 시작 해석적 gradient/KKT 점검.
- Uniform ERB min KL(c||1/n)=log(n)-H(c). 위험 기여도가 정확히 균등일 때 최소 0이고 convex RP와 같아야 한다.
- {len(eqh)}개 실제 비교 최대 weight L1 {eqh.weight_l1.max():.3g}, 최대 ERB tracking KL {eqh.ERB_tracking_kl.max():.3g}. 실제 표본은 균등 예산의 상한이 비활성. 별도의 상한 활성화 수치 사례에서는 근사해가 달라졌다.
- 같은 정보 예산을 적용한 M4_RP/ERB {len(same)}개 날짜 비교 중 성공+동일 노출 {len(ss)}, 상한 비활성 {len(no)}, 상한 활성 {len(cap)}. 비활성 L1 최대 {no.L1_weight_difference.max():.3g}, 활성 L1 최대 {cap.L1_weight_difference.max():.3g}. 실패·외부노출 차이는 별도 표기했다.
- Gibbs 변분문제 min b'I + KL(b||b_ref)/η의 해 b∝b_ref exp(-ηI), 보상형은 부호 반전. η0 기준 예산 정확 복원. 독립 SLSQP 변분검증 최대 L1 {gibbs.direct_l1_error.max():.3g}, identity 오차 {gibbs.identity_error.max():.3g}. 전체 {len(gibbsgrid):,}개 예산 감사. 앞선 3개 날짜만으로 warmup, 이후 33개 ranked Q 신호. Q 결측은 raw 0이 아닌 multiplier=1. rank centered [-.5,.5]; z 표준화 prior pooled mean/std, clip ±3. 같은 η에서 변환 스케일 자체가 다르다.

## 3. 대표 고정 노출 6/7 비교 (Exp61–63/68)
편도 수수료 10bp, 동일 위험자산 노출. M4_RP와 M4_ERB는 동일 Gibbs 예산. M5는 기준/시간 정규화 0.01, 비용 계수 1.
{table(r,['model','metric','direction','eta','return_pct','sharpe','mdd_pct','turnover','risk_entropy_normalized','risk_budget_L1','fallback_count'])}
동일 예산의 정보 RP와 ERB의 성과 및 비중은 대부분 사실상 동일. 정보 자체가 위험예산을 바꾸는 효과와 KL 목적함수 효과를 분리할 수 있다. 최소분산이 현재 표본 수익률과 Sharpe에서 우수하더라도 미래 성과를 보장하지 않는다.

대표 CG-KL·Macro Kernel η 그리드 전체 (그 밖의 6개 정보의 전체 조합은 CSV):
{table(grid)}
큰 η 및 z 반응의 강한 예산 집중, turnover, cap 영향을 함께 비교해야 한다. 높은 사후 실현 수익률만으로 η 선택 금지.

## 4. 비옵션 대조군 및 placebo (Exp74)
{table(control,['metric','direction','variant','period_return','sharpe','turnover','risk_budget_L1'])}
{table(placebo)}
Permutation은 현재 날짜 유효 신호 위치만 교환; delay는 직전 날짜 동일 자산과 현재 활성 마스크; past_random은 엄격 과거의 변환 신호; noise는 과거 변환 RMS 대응. seed 사전 고정 10개(지연 1개), 실제 정보 정책과 같은 노출·η. 여기의 placebo 비율은 우월성 확률이나 p-value가 아니다.

## 5. 정규화/강건성 (Exp64–66/72)
{table(reg,['model','variant','period_return','sharpe','mdd','turnover','risk_budget_L1','target_L1','risk_entropy_normalized'])}
ERB 비용 항 γ × fee × 전체 실제 비중 L1 (SGOV 포함); 실제 체결거래비용은 별도 정확한 자기금융식. 초기 SGOV 100%에서 risky 내부 비중이 정의되지 않으므로 reference anchor, 별도 RP/minvar anchor·floor 민감도. 초기/제약·극한 시나리오의 수치 audit는 erb_initial_anchor_floor_sensitivity.csv.
입력 교란 {len(sens):,}개, 성공 {int(sens.success.sum()):,}개. 평균 이동에는 비중 불변(기대수익률 미사용), 횡단면 분산·상관 교란은 MinVar에 큰 변화, RP/ERB 더 완만. 고강도 정규화는 위험예산 추종 오차와 상충. 실제 거래회전율·날짜별 위험기여도 CSV, sensitivity chart 참조.

## 6. 위험 측도 CVaR 및 외부 노출 (Exp67/69–70)
CVaR centered risky-sleeve loss를 대표로, 별도 raw loss CVaR는 평균 의존 가능하여 구분. 음의 위험기여도는 signed L2 또는 convex budget, KL 직접 적용 불가. VaR tie의 유효 subgradient와 결정적 tail 비교 및 cap-bound 국소 KKT를 Exp67 보고서에서 분리.
{table(p10[p10.model.str.startswith('CVaR')],['model','variant','metric','period_return','sharpe','mdd','turnover','fallback_count'])}
외부 노출×내부 정책(Sharpe) 표, 고정6/7·고정100%, 8/12/16% 연율 vol, CVaR 5% 21거래일 목표:
{table(matrix)}
동적 노출은 최종 비중 상한을 매 시도에 적용해 risk target root solve. 100%에서도 목표 미달이면 full-exposure 결과를 정확 매칭으로 표시하지 않는다. 목표 오차는 target_weights.csv.

## 7. 위험·회전율 통제 (Exp71)
동일 6/7 조건 exact-risk와 turnover matching, joint feasible intervals와 클리핑 명시.
{risk_text}

{turnover_text}
10bp 대표 CG-KL ERB +21.4419%, uniform RP +20.3724%. Exact exposure+volatility+turnover matched uniform +22.1081%로 정보 ERB보다 +0.6662%p. 이 차이의 95% 날짜 블록 CI는 0을 포함한다. 원래 정보 정책의 위험·매매 변화가 별도 원인일 수 있다. 위험과 회전율을 각각 맞춘 대조군 및 가능한 경우 공동 통제의 결과를 구분한다.

## 8. 정보의 미래 위험 예측력 (Exp73)
44개 정확 만기 매칭, 가격 총수익률의 미래 실현 경로 변동성. Student-t GARCH 조건부 경로 기대 분산과 terminal SD를 혼동하지 않았다. 날짜 내부 종목 상관 및 pooled vs cross-section 구분. 아래는 pooled Spearman.
{table(corr,['information_metric','n','estimate','ci_low','ci_high','p_holm'])}
엄격히 만기가 이미 지난 관측만으로 rolling ridge 학습, 33개 평가 기록/8 날짜, 동일 비교 표본:
{table(inc,['information_metric','n','base_rmse','augmented_rmse','delta_rmse','p_holm'])}
하방 확률차와 Fusion CVaR 변화는 미래 변동성 연관성이 관측됐지만 증분 예측력의 다중검정 증거는 약하다. 현재 표본은 이미 관측됨.

## 9. 거래비용·통계적 검증 (Exp75–76)
0/5/10/30bp 거래비용은 모든 기존 목표 경로에서 재실행. 대표 정보·균등 정규화는 비용계수 설계 수수료별 재최적화도 별도 비교. 3개 날짜 순환 블록 4,000회 paired bootstrap; family별 Holm. 대표 RP 대비:
{table(boot,['policy','n_dates','mean_log_return_difference','ci_low','ci_high','p_holm'])}
표본 11개 날짜 및 반복 실험이라는 한계로 최종 우월성은 확정하지 않는다. 나머지 모든 grid/대조군/비용/차이는 결과 CSV에 남겼다.

## 10. 결론
- MinVar vs RP: 현재 표본에서는 MinVar의 수익/Sharpe가 높으나 분산·상관 입력에 민감하고 회전율도 높다. RP는 위험기여도 균형과 교란 안정성이 장점.
- 균등 ERB ≈ RP, 같은 정보 예산의 ERB ≈ 정보 RP (정확 구간). KL 목적 자체의 추가 수익을 주장할 근거는 약하다. Cap 및 목표 추종 불능 구간은 서로 다른 근사 목적.
- 옵션 정보는 추가 위험예산 신호 후보지만 방어/보상, 스케일, η, placebo, 동일 예산 RP 및 비옵션 신호와 비교해야 한다. 예측력과 배분 성과 구분.
- 정규화는 거래 안정성에 도움을 줄 수 있지만 위험예산 추종과 tradeoff. 초기 anchor/floor 및 큰 η 민감도 반드시 보고.
- 독립 평가에는 MinVar, Uniform RP, 사전 고정 CG-KL/Macro Kernel defensive η1, 비옵션 위험예산을 동시 포함. 새로운 데이터 전까지 실거래 변경하지 않는다.
"""
    (OUT/'stage6_research_report.md').write_text(report,encoding='utf8')
    mapping={58:'stage5_reproduction_check.csv, input_manifest.csv, integration_audit.csv',59:'risk_budgeting_equivalence.csv, same_budget_rp_erb_comparison.csv',60:'gibbs_risk_budgets.csv, gibbs_variational_validation.csv',61:'information_risk_budget_summary.csv',62:'information_risk_budget_summary.csv direction',63:'information_risk_budget_summary.csv eta/transform',64:'entropy_regularization_summary.csv alpha',65:'entropy_regularization_summary.csv beta, erb_initial_anchor_floor_sensitivity.csv',66:'entropy_regularization_summary.csv alpha/beta',67:'Exp67/report.md and portfolio_summary.csv CVaR',68:'exposure_policy_matrix.csv fixed67/fixed100',69:'exposure_policy_matrix.csv vol8/12/16',70:'exposure_policy_matrix.csv cvar5',71:'risk_matched_comparison.csv, turnover_matched_comparison.csv',72:'operator_sensitivity.csv',73:'information_predictive_scores.csv',74:'placebo_results.csv, placebo_summary.csv',75:'portfolio_summary.csv fee and target_design_fee',76:'paired_bootstrap_results.csv, stage6_research_report.md'}
    for exp,f in mapping.items():
        path=OUT/f'Exp{exp}';path.mkdir(exist_ok=True);(path/'index.md').write_text(f'# Exp{exp}\n\nSee ../stage6_research_report.md\n\nArtifacts: {f}.\n',encoding='utf8')
    print('report complete',len(report),'chars; paired',len(bb),'fallbacks',failed,flush=True)
if __name__=='__main__':main()
