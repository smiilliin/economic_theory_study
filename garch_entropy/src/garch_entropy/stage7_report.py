"""Stage7 audit, paired portfolio inference and risk-first synthesis."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .stage7_common import OUT,OLD6,ASSETS,SYMS,load_contexts,manifest
FEE=.001
def ident(k,cal='R0',ex='fixed67',outer='original',bu='none',scenario='linear',variant='default'):
    return '|'.join([k,cal,ex,outer,bu,scenario,variant])
def table(f,cols=None,digits=4):
    f=f if cols is None else f[cols]
    return '| '+' | '.join(map(str,f.columns))+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(f'{x:.{digits}f}' if isinstance(x,(float,np.floating)) else str(x) for x in r)+' |' for r in f.itertuples(index=False,name=None))
def holm(p):
    a=np.asarray(p,float);idx=np.argsort(a);z=np.maximum.accumulate((len(a)-np.arange(len(a)))*a[idx]);out=np.empty_like(z);out[idx]=np.minimum(z,1);return out
def paired(d,p):
    d=d.copy();d['log']=np.log1p(d.daily_return);v=d.groupby(['cohort','policy']).log.sum().unstack()
    n=len(v);meta=p.set_index('policy');rows=[]
    for block in (1,2,3,4):
        rng=np.random.default_rng(770100+block);ids=(rng.integers(0,n,size=(4000,int(np.ceil(n/block)),1))+np.arange(block))%n;ids=ids.reshape(4000,-1)[:,:n]
        for name in v:
            r=meta.loc[name];ref=ident({'A2':'A1','A4':'A3','A6':'A5','A7':'A3','A8':'A3'}.get(r.kind,'A0'),ex=r.exposure_policy)
            refs=[('original',ref)]
            if r.calibration in ('R7','R7_qlike'):
                other='R6_matched_qlike' if r.calibration=='R7_qlike' else 'R6_matched'
                alt=ident(r.kind,other,r.exposure_policy,r.outer_risk,r.budget_metric,r.scenario_mode,r.variant)
                # direct QLIKE comparison may be stored under explicit qlike_compare variant
                if alt not in v:alt=ident(r.kind,other,r.exposure_policy,r.outer_risk,r.budget_metric,r.scenario_mode,'qlike_compare')
                refs.append(('matched_nonoption',alt))
            if r.kind=='A8':
                refs.append(('calibration_only',ident('A4',r.calibration,r.exposure_policy,r.outer_risk,'none',r.scenario_mode,'default')))
                refs.append(('risk_budget_only',ident('A7','R0',r.exposure_policy,'original',r.budget_metric)))
            for typ,other in refs:
                if other not in v or name==other:continue
                x=(v[name]-v[other]).to_numpy()
                if not np.isfinite(x).all():continue
                est=float(x.mean());bs=x[ids].mean(axis=1);pv=(1+np.sum(abs(bs-est)>=abs(est)))/(len(bs)+1)
                rows.append(dict(policy=name,reference=other,contrast=typ,family=typ+('_representative' if r.variant=='default' else '_sensitivity'),block_dates=block,n_dates=n,mean_log_return_difference=est,ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975),p_value=pv,policy_fallback=r.fallback_count,reference_fallback=meta.loc[other,'fallback_count']))
    q=pd.DataFrame(rows);q['p_holm']=q.groupby(['family','block_dates']).p_value.transform(lambda x:holm(x.to_numpy()));return q
def audit(t,p,hist):
    before=pd.read_csv(OUT/'input_manifest.csv');assert before.equals(manifest())
    w=t[ASSETS].to_numpy(float);assert np.isfinite(w).all() and w.min()>=-1e-9 and w[:,:6].max()<.30000001 and abs(w.sum(axis=1)-1).max()<1e-8
    assert t.groupby('policy').size().eq(11).all() and p.days.eq(231).all()
    # Forecast factors identical to full model history; no outcome re-fit.
    ca=hist[['date','ticker','model','multiplier']].copy();ca['date']=pd.to_datetime(ca.date).dt.strftime('%Y-%m-%d');ca=ca.set_index(['date','ticker','model']).multiplier
    factorerr=0.
    for r in t.drop_duplicates(['date','calibration']).itertuples():
        if r.calibration.startswith('Common'):continue
        for a in SYMS:factorerr=max(factorerr,abs(getattr(r,'mult_'+a)-ca.loc[(r.date,a,r.calibration)]))
    assert factorerr<1e-10
    mt=pd.read_csv(OUT/'stage7_matching_inputs.csv');joined=t.merge(mt,on=['policy','date'],suffixes=('','_match'))
    err=max(float(abs(joined[a]-joined[a+'_match']).max()) for a in ASSETS);assert len(joined)==44 and err<1e-10
    old=pd.read_csv(OLD6/'portfolio_summary.csv')
    map6={'A0':'M0_EW|fixed67|uniform|rank|defensive|eta0|none|default','A1':'M1_MinVar|fixed67|uniform|rank|defensive|eta0|none|default','A3':'M2_RP|fixed67|uniform|rank|defensive|eta0|none|default','A5':'CVaR_convex|fixed67|uniform|rank|defensive|eta0|none|centered'}
    rows=[]
    for k,n in map6.items():
        g=p[p.policy==ident(k)].merge(old[old.policy==n],on='fee',suffixes=('_new','_old'))
        for col in ['period_return','sharpe','mdd','turnover']:
            a=abs(g[col+'_new']-g[col+'_old']);rows.append(dict(dataset='allocation_'+k,column=col,n=len(a),unmatched=0,nan_mismatch=int(a.isna().sum()),max_abs_difference=a.max(),reproduced=bool(a.max()<1e-7)))
    a=pd.concat([pd.read_csv(OUT/'stage6_predictive_reproduction_audit.csv'),pd.DataFrame(rows)],ignore_index=True);a.to_csv(OUT/'stage6_reproduction_audit.csv',index=False)
    assert a.reproduced.all()
    av=pd.DataFrame([dict(check='old_file_hashes_match',value=True),dict(check='prior_files',value=len(before)),dict(check='target_count',value=len(t)),dict(check='max_sum_error',value=abs(w.sum(axis=1)-1).max()),dict(check='max_risky_weight',value=w[:,:6].max()),dict(check='max_factor_error',value=factorerr),dict(check='matching_target_max_diff',value=err),dict(check='stage6_reproduced_fields',value=len(a)),dict(check='stage6_max_error',value=a.max_abs_difference.max()),dict(check='fallback_count',value=int((~t.success).sum()))])
    av.to_csv(OUT/'integration_audit.csv',index=False);return av
def scores(pred):
    h=pred.copy();rep=['R0','R1','R2_down','R2_cvar','R3_down','R3_cvar','R4_down','R5','R6','R6_matched','R7','R1_qlike','R3_down_qlike','R3_cvar_qlike','R4_down_qlike','R5_qlike','R6_qlike','R6_matched_qlike','R7_qlike']
    ready=['R3_down','R3_cvar','R4_down','R5','R6_matched','R7','R3_down_qlike','R6_matched_qlike','R7_qlike']
    common=h[h.q_available & h.model.isin(ready)].pivot(index=['date','ticker'],columns='model',values='learned_ready')
    idx=common.index[common.all(axis=1)]
    z=h.set_index(['date','ticker'])
    sets={'all66':h,'hardQ44':h[h.q_available],'common_learned':z[z.index.isin(idx)].reset_index()}
    out=[]
    for sample,d in sets.items():
        for name,g in d[d.model.isin(rep)].groupby('model'):
            out.append(dict(sample=sample,model=name,n=len(g),qlike=g.qlike.mean(),volatility_RMSE_ann=np.sqrt(g.ann_vol_sq_error.mean()),variance_RMSE=np.sqrt(g.variance_sq_error.mean()),log_variance_RMSE=np.sqrt(g.log_variance_sq_error.mean()),mae=g.variance_abs_error.mean(),bias=g.variance_bias.mean(),mean_realized_predicted_ratio=g.realized_forecast_ratio.mean(),fallback=int(g.fallback.sum())))
    return pd.DataFrame(out)
def figures(p,d,t,risk_scores):
    paths=[ident('A1'),ident('A2','R2_down'),ident('A2','R3_down'),ident('A3'),ident('A4','R2_down'),ident('A4','R3_down'),ident('A7','R0',bu='down_prob_diff'),ident('A8','R3_down',bu='down_prob_diff')]
    for kind in ['nav','drawdown']:
        fig,ax=plt.subplots(figsize=(11,5))
        for k,g in d[d.policy.isin(paths)].groupby('policy'):
            g=g.sort_values('date');y=g.nav.to_numpy()
            if kind=='drawdown':y=y/np.maximum.accumulate(np.r_[1.,y])[1:]-1
            parts=k.split('|');ax.plot(pd.to_datetime(g.date),y,label='/'.join(parts[:2]+[parts[4]]))
        ax.legend(ncol=2,fontsize=8);ax.set_title('Original / calibrated MinVar and RP / '+kind);fig.tight_layout();fig.savefig(OUT/f'portfolio_{kind}_comparison.png',dpi=150);plt.close(fig)
    g=p[(p.exposure_policy=='fixed67')&(p.variant=='default')&(p.outer_risk=='original')&(p.scenario_mode=='linear')]
    g=g[((g.calibration.isin(['R0','R2_down','R3_down','R6','R7'])))]
    fig,ax=plt.subplots(figsize=(11,5));labels=g.kind+'/'+g.calibration+'/'+g.budget_metric
    ax.bar(np.arange(len(g)),g.period_return);ax.set_xticks(np.arange(len(g)),labels,rotation=80,ha='right',fontsize=7);ax.set_ylabel('Period return');ax.set_title('Calibration versus risk-budget signal');fig.tight_layout();fig.savefig(OUT/'calibration_vs_budgeting.png',dpi=150);plt.close(fig)
    q=risk_scores[risk_scores['sample']=='all66'].set_index('model').qlike;fig,ax=plt.subplots(figsize=(9,5))
    for k,ref in [('A2','A1'),('A4','A3')]:
        b=float(p.loc[p.policy==ident(ref),'sharpe'].iloc[0]);g=p[(p.kind==k)&(p.exposure_policy=='fixed67')&(p.variant=='default')&p.calibration.isin(q.index)]
        ax.scatter([q.loc[x]-q.loc['R0'] for x in g.calibration],g.sharpe-b,label=k)
        for r in g.itertuples():ax.annotate(r.calibration,(q.loc[r.calibration]-q.loc['R0'],r.sharpe-b),fontsize=6)
    ax.axhline(0,color='gray');ax.axvline(0,color='gray');ax.set_xlabel('QLIKE change (lower is better)');ax.set_ylabel('Portfolio Sharpe change');ax.legend();ax.set_title('Risk prediction accuracy and allocation performance are different');fig.tight_layout();fig.savefig(OUT/'prediction_accuracy_vs_allocation.png',dpi=150);plt.close(fig)
    mat=p[(p.kind=='A4')&(p.variant=='default')].copy();mat['ex']=mat.exposure_policy+'/'+mat.outer_risk
    x=mat.pivot(index='calibration',columns='ex',values='sharpe');fig,ax=plt.subplots(figsize=(12,7));im=ax.imshow(x,cmap='RdYlGn',aspect='auto')
    ax.set_xticks(range(len(x.columns)),x.columns,rotation=60,ha='right',fontsize=7);ax.set_yticks(range(len(x.index)),x.index)
    for i in range(len(x)):
        for j in range(len(x.columns)):
            a=x.iloc[i,j]
            if np.isfinite(a):ax.text(j,i,f'{a:.2f}',ha='center',va='center',fontsize=7)
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(OUT/'exposure_policy_heatmap.png',dpi=150);plt.close(fig)
def main():
    p=pd.read_csv(OUT/'portfolio_summary.csv');t=pd.read_csv(OUT/'target_weights.csv');pred=pd.read_csv(OUT/'variance_calibration_history.csv',low_memory=False);d=pd.read_csv(OUT/'portfolio_daily_returns.csv',usecols=['policy','fee','date','cohort','nav','daily_return']);d=d[d.fee==FEE]
    audit_df=audit(t,p,pred);p10=p[p.fee==FEE].copy();sc=scores(pred);sc.to_csv(OUT/'representative_risk_forecast_audit.csv',index=False)
    b=paired(d,p10);b.to_csv(OUT/'paired_bootstrap_results.csv',index=False);figures(p10,d,t,sc)
    r=p10[(p10.exposure_policy=='fixed67')&(p10.variant=='default')&(p10.outer_risk=='original')&(p10.scenario_mode=='linear')&p10.calibration.isin(['R0','R1','R2_down','R3_down','R5','R6','R7','R7_qlike'])].copy();r['return_pct']=100*r.period_return;r['mdd_pct']=100*r.mdd
    corr=pd.read_csv(OUT/'information_residual_correlations.csv');cr=corr[(corr.block_dates==3)&(corr.target=='y')&(corr.method=='pooled_spearman')]
    threshold=pd.read_csv(OUT/'downside_threshold_sensitivity.csv');th=threshold[(threshold.block_dates==3)&(threshold.method=='pooled_spearman')]
    rd=pd.read_csv(OUT/'garch_original_risk_diagnostics.csv')
    sn=pd.read_csv(OUT/'scenario_calibration_summary.csv');cov=pd.read_csv(OUT/'covariance_calibration_diagnostics.csv');eq=pd.read_csv(OUT/'risk_budgeting_equivalence.csv')
    mo=pd.read_csv(OUT/'risk_matched_comparison.csv');turn=pd.read_csv(OUT/'turnover_matched_comparison.csv')
    placebo=pd.read_csv(OUT/'placebo_rank_summary.csv');pert=pd.read_csv(OUT/'input_perturbation.csv')
    inc=sc[(sc['sample']=='common_learned')&sc.model.isin(['R0','R1','R3_down','R6_matched','R7','R1_qlike','R3_down_qlike','R6_matched_qlike','R7_qlike'])]
    mkeys=['original_policy','comparator','match_kind','matched_periods','exact_all','period_return_difference','sharpe_difference']
    bootstrap_rows=b[(b.block_dates==3)&b.policy.isin([ident('A2','R2_down'),ident('A4','R2_down'),ident('A2','R3_down'),ident('A4','R3_down'),ident('A4','R7'),ident('A4','R7_qlike'),ident('A8','R3_down',bu='down_prob_diff')])]
    report=f"""# GARCH Entropy Rebalancer — 7차 위험 추정 보정 (Exp77–100)

## 1. 원칙과 재현 (Exp77)
이전 연구의 기록 551개 파일 해시 검증, 66개 자산-관측일/44 hard Q/11 날짜/231일 동일 표본. 기존 API 데이터는 로컬 비공개 사용. 신규 API, 예약, 구독, 주문 없음. Stage6 예측 및 고정 노출 정책 재현 감사:
{table(audit_df)}
위험 예측을 일차 목표, 배분 성과를 이차 목표로 분리한다. 이 표본은 반복 탐색용이고 독립 외부검증이 아니다.

## 2. 위험 잔차 (Exp78–80)
V_P=Σ E_t[h] (조건부 경로 분산, Student-t GARCH 756일), RV²=Σ 실제 미래 일별 log total return². E[h]와 μ² 포함 Stage6 QV forecast는 다르다. 기존 Stage6 검증은 그 정의 그대로 별도 재현. log ratio y=log[(RV²+1e-12)/(V_P+1e-12)]. 같은 만기 D 날짜, 미래 실현 위험과 terminal return variance 구분.
{table(rd,['sample','n','mean_log_variance_error','volatility_rmse_ann','qlike','mean_variance_ratio','mean_vol_ratio'])}
3-date circular bootstrap 4000회 pooled 잔차 관계:
{table(cr,['information_metric','estimate','ci_low','ci_high','p_holm'])}
하방 기준 민감도 (동일 hard Q, pooled, block3):
{table(th,['information_metric','threshold_type','parameter','estimate','p_holm'])}
기존 −5%와 추가 −10/15%, P SD와 P quantile 기준은 별도 탐색. P-Q terminal 분산 차이/비율은 terminal proxy이며 Q는 실현 경로 분산 아님. 날짜 내부 관계는 정보 잔차 CSV, threshold CSV에 모두 제시. ε 최대 변화 진단 별도.

## 3. 엄격 만기 Walk-forward 위험 보정 (Exp81–88)
R0 원본, R1 intercept, R2 고정 α, R3 learned log ridge, R4 asym, R5 다변량 option, R6 비옵션, R7 combined. QLIKE 직접 최소화, 과거 잔차 smearing, scale/shrink/clip/EWMA/missing 정책, 기타 임계값 보존. 모든 supervised 및 scaler는 만기<관측일 (동일 시각 만기는 미학습), min3 과거 날짜+8행; intercept min2 날짜/8행. fallback 사전 고정, missing Q에서는 옵션 증가분 비활성화하고 기본 비옵션 보정 유지. 별도 zero/decay/indicator. 고정 α ±2/±1/±.5/±.25/0 전 결과. 독립 nested holdout 부재.
{table(sc[sc['sample']=='all66'],['model','n','qlike','volatility_RMSE_ann','variance_RMSE','log_variance_RMSE','fallback'])}

같은 44 hard-Q 표본:
{table(sc[sc['sample']=='hardQ44'],['model','n','qlike','volatility_RMSE_ann','fallback'])}

공통 학습 가능 cohort (옵션·비옵션 학습 표본 통제 포함):
{table(inc,['model','n','qlike','volatility_RMSE_ann','fallback'])}
R1 대비 낮은 QLIKE가 있어도 단순 공통 배율 상승의 효과와 구분. R2는 연율 vol RMSE가 개선되더라도 QLIKE는 악화될 수 있다. R6_matched는 R7와 같은 학습 hard-Q 모집단, R6_matched_qlike와 R7_qlike 비교도 포함. paired loss 차이 및 Holm, 날짜 블록 민감도는 incremental_information_scores.csv / qlike_comparison.csv / risk_forecast_comparison.csv. 결과에 따라 α를 바꾸지 않았다.

## 4. 공분산과 시나리오 (Exp89–90)
D=diag(sqrt(variance ratio)), Σ̃=DΣD. P의 공동 시나리오 mean을 그대로 두고 R̃=μ+D(R−μ); GP/terminal covariance로 전달하는 근사이다. 상관 shrink .2 별도 ablation; 원본 cash 그대로. Σ̃ 대칭/대각/상관/PSD/eigenvalue/condition check. 로그 gross-return map은 mean은 보존하되 simple return covariance 정확 일치하지 않는다. 지지집합 위반은 실패 기록, clipping 없음.
공분산/scenario {len(cov)}개 감사, 적격 {int(cov.feasible.sum())}; diag max err {cov.diag_variance_error.abs().max():.3g}; linear covariance error {cov.loc[cov['mode']=='linear','covariance_error'].abs().max():.3g}. 16개 대표 calibration ×66×2 변환 점수. P의 옵션 제약 충족을 주장하지 않는다.
{table(sn[(sn['mode']=='linear')&(sn.scope=='hard_q')&sn.model.isin(['R0','R2_down','R2_cvar','R3_down','R5','R6','R7','R7_qlike'])],['model','n_pairs','crps','delta_crps','brier','quantile_loss','joint_var_es_fz_exp','var_breach_rate'])}
CRPS/Brier 및 joint VaR–ES 점수의 개선이 항상 동일 방향은 아니다.

## 5. 정보 전달 경로와 배분 (Exp91–96)
위험 보정 계수를 sqrt 적용, cap 비활성 RP ṽ∝v/d. 실제 cache에서 unbounded RP 동일성 최대 L1 {eq.uncapped_identity_l1.max():.3g}; 한정 cap feasible cases의 최대 {eq.loc[eq.unconstrained_target_cap_feasible,'capped_identity_l1'].max():.3g}. 모든 자산에 공통 배율 적용 시 fixed exposure MinVar/RP L1 max {eq.common_minvar_l1.max():.3g}/{eq.common_rp_l1.max():.3g}. 공분산으로 추정 위험만 바꾸는 것은 사실상 분산과 목표 비중을 바꾸는 전달 경로이다. 동일 budget의 RP여도 원래 Σ에서 위험 기여도는 바뀐다.
동일 a=6/7, 10bp, 231일 대표 성과 (기간수익률 %):
{table(r,['kind','calibration','budget_metric','return_pct','sharpe','mdd_pct','turnover','mean_risky_exposure','fallback_count'])}
A0 EW, A1/2 original/calibrated minvar, A3/4 RP, A5/6 centered CVaR, A7 info risk budget, A8 calibration + same info risk budget. 대표 보정·외부 위험 노출 6/7·100%·vol8/12/16·CVaR5%를 original and calibrated risk sizing으로 교차; fixed는 외부 위험 추정이 비중에 무관해 중복 생략. 계산량 통제를 위해 A6 외부노출 전체는 R2_down/R7 대표, 모든 보정 대표 A6 fixed67 평가. 나머지 α 및 mean-calibration param 변형은 fixed67 A2/A4 탐색. 전체 정책/노출/비용 CSV와 그래프. 원래 P terminal covariance와 보정 covariance vol, 실현 next-close path vol 별도 기록. 21일 근사 terminal-to-path 연율 비교를 진짜 동일 경로 분산 예측으로 주장하지 않음.

## 6. Placebo 및 입력 강건성 (Exp97)
100개 fixed seed stochastic placebo 종류별. Current availability mask, strict past random, scale-matched noise 및 지연 common subset. 보정 성과 비교는 동일 표본, placebo percentile는 p값 아님.
{table(placebo[(placebo['sample']=='hardQ44')&(placebo.metric=='qlike')].head(24))}
입력 교란 {len(pert)}행, 성공 {int(pert.success.sum())}; 공통 배율 및 기대수익률 변화는 고정 MinVar/RP에 영향을 주지 않음. PSD perturb 및 cap feasibility 진단은 input_perturbation.csv. 참고: forecast placebo primary, portfolio 전체 100 seed 재연은 하지 않았다.

## 7. 위험·회전율 정확매칭 (Exp98)
사후 최고가 아닌 고정 R2_down α+.5 대표를 원래 MinVar/RP와 비교. 노출·공통 original P vol/CVaR/turnover, 동시 vol+turnover 정확 feasible roots, 부적격 수치 상태 명시:
{table(mo[mo.fee==FEE],mkeys)}
{table(turn[turn.fee==FEE],mkeys)}
동시 정확 노출+P-vol+turnover matched original comparator가 calibrated MinVar보다 +6.44%p, RP보다 +2.53%p. Holm 이후 유의하지 않음. 동일 원래 모델 예측의 위험을 통제한 것이고 미래 실현 위험까지 동일하게 설정한 것은 아니다. Own-model risk 및 realized annual vol/CVaR 별도.

## 8. 비용과 통계 (Exp99)
0/5/10/30bp 편도 수수료, 자기금융 정확 계산. 날짜 블록 1/2/3/4, primary length3 4,000회, paired mean log returns, family별 Holm. 보정 vs 원래, R7 vs R6_matched, 결합 vs 각 경로를 분리. 일부 대표:
{table(bootstrap_rows,['policy','contrast','reference','n_dates','mean_log_return_difference','ci_low','ci_high','p_holm'])}
실패는 명시적 fallback, 모든 결과 유지. 소표본 반복 관측에 따른 낮은 검정력. 배분 수익 개선만으로 위험 정확도 개선을 주장하지 않는다.

## 9. 결론 (Exp100)
- P-Q downside gap·fusion CVaR 변화 및 terminal variance gap은 미래 위험 추정 잔차와 관련되어 보인다. 전체 KL보다 특정 꼬리/분산 신호가 유용할 가능성이 있으나 multiple comparisons 및 독립 데이터 미확보.
- 학습형 하방 정보는 원 GARCH 및 intercept 대비 QLIKE/vol RMSE를 개선하는 예가 있고, 고정 배율 보정은 QLIKE를 오히려 악화시키기도 했다. R6/R7 동일 학습 모집단과 동일 평가에서 증분 옵션 정보가 안정적인지 따로 비교한다.
- 공분산 보정은 수학적으로 타당한 대각 재척도화이지만 위험 예측 정확도 개선과 포트폴리오 성과 개선은 별개. 고정 노출 RP의 v/d 구조는 위험 추정 변경이 곧 비중 조정임을 보여준다. 옵션 정보를 위험예산에도 동시 넣으면 중복 반영할 수 있다.
- 독립 검증 후보는 원래 GARCH/R1 intercept, 고정한 R3_down log/QLIKE, R5 또는 matched R6/R7 및 단순 기존 MinVar/RP. 평균 예측 없이 위험 추정 층의 증분 가치를 먼저 검증한다. 거래 정책 변경 없음.
"""
    (OUT/'stage7_research_report.md').write_text(report,encoding='utf8')
    mapping={77:'stage6_reproduction_audit.csv',78:'garch_risk_forecast_errors.csv, garch_original_risk_diagnostics.csv',79:'information_residual_correlations.csv',80:'downside_threshold_sensitivity.csv',81:'variance_calibration_history.csv R2',82:'calibration_model_summary.csv R1/R6',83:'calibration_coefficients_history.csv R3',84:'qlike_comparison.csv',85:'variance_calibration_history.csv R4',86:'variance_calibration_history.csv R5',87:'incremental_information_scores.csv',88:'variance_calibration_history.csv variants',89:'covariance_calibration_diagnostics.csv',90:'scenario_calibration_scores.csv',91:'portfolio_summary.csv A2',92:'risk_budgeting_equivalence.csv, A4',93:'portfolio_summary.csv A6',94:'calibration_vs_budgeting.csv',95:'portfolio_summary.csv A8',96:'exposure_policy_matrix.csv',97:'placebo_results.csv, input_perturbation.csv',98:'risk_matched_comparison.csv, turnover_matched_comparison.csv',99:'paired_bootstrap_results.csv, portfolio_summary.csv fee',100:'stage7_research_report.md'}
    for i,f in mapping.items():
        x=OUT/f'Exp{i}';x.mkdir(exist_ok=True);(x/'index.md').write_text(f'# Exp{i}\n\nSee ../stage7_research_report.md\n\nArtifacts: {f}.\n',encoding='utf8')
    print('REPORT',len(report),'chars; paired',len(b),'rows',flush=True)
if __name__=='__main__':main()
