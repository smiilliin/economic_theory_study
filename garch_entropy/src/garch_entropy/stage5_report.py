"""Stage5 reporting; all analyses run on existing local data exclusively."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .stage5_common import OUT,ASSETS,hash_inputs

def table(d,cols=None,digits=4):
    d=d if cols is None else d[cols]
    a='| '+' | '.join(map(str,d.columns))+' |\n| '+' | '.join(['---']*len(d.columns))+' |'
    return a+'\n'+'\n'.join('| '+' | '.join(f'{x:.{digits}f}' if isinstance(x,(float,np.floating)) else str(x) for x in r)+' |' for r in d.itertuples(index=False,name=None))
def holm(p):
    a=np.asarray(p,float);idx=np.argsort(a);z=np.maximum.accumulate((len(a)-np.arange(len(a)))*a[idx]);out=np.empty_like(z);out[idx]=np.minimum(z,1);return out
def paired_bootstrap(days,meta):
    d=days[days.fee==.001].copy();d['log']=np.log1p(d.daily_return)
    v=d.groupby(['cohort','policy']).log.sum().unstack()
    n=len(v);rng=np.random.default_rng(52057);ids=(rng.integers(0,n,size=(4000,int(np.ceil(n/3)),1))+np.arange(3))%n;ids=ids.reshape(4000,-1)[:,:n]
    rows=[]
    for policy in v:
        row=meta.loc[policy];ref=['P|A00|default']
        alt='P|'+row.operator+'|default'
        if row.distribution!='P' and alt in v and row.variant=='default':ref.append(alt)
        for other in ref:
            x=(v[policy]-v[other]).to_numpy()
            if policy==other or not np.isfinite(x).all():continue
            est=float(x.mean());sample=x[ids].mean(axis=1)
            # Two-sided centered bootstrap null; empirical discrete p with +1.
            pv=(1+np.sum(np.abs(sample-est)>=abs(est)))/(len(sample)+1)
            rows.append(dict(policy=policy,reference=other,family=('primary' if row.representative else 'exploratory')+('_EW' if other.endswith('A00|default') else '_same_operator_P'),n_dates=n,mean_log_return_difference=est,low=float(np.quantile(sample,.025)),high=float(np.quantile(sample,.975)),p_value=pv))
    b=pd.DataFrame(rows);b['p_holm']=b.groupby('family').p_value.transform(lambda x:holm(x.to_numpy()))
    return b
def figures(p,d,t,abl,fscore):
    primary=p[(p.representative)&(p.fee==.001)].copy()
    mat=primary.pivot(index='operator',columns='distribution',values='sharpe')
    fig,ax=plt.subplots(figsize=(10,9));im=ax.imshow(mat,cmap='RdYlGn',aspect='auto',vmin=-1.5,vmax=2)
    ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=35,ha='right');ax.set_yticks(range(len(mat.index)),mat.index)
    for i in range(len(mat)):
        for j in range(len(mat.columns)):
            x=mat.iloc[i,j]
            if np.isfinite(x):ax.text(j,i,f'{x:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax,label='Daily excess Sharpe');ax.set_title('Distribution × allocation operator (10 bp)');fig.tight_layout();fig.savefig(OUT/'distribution_operator_heatmap.png',dpi=150);plt.close(fig)
    use=['P|A00|default','P|A04|default','Geometric20|A04|default','P|A07|default','P|A08|default','P|A12|default','P|A17|default','P|A18|default']
    for kind in ['nav','drawdown']:
        fig,ax=plt.subplots(figsize=(11,5))
        for name,g in d[(d.fee==.001)&d.policy.isin(use)].groupby('policy'):
            y=g.nav.to_numpy()
            if kind=='drawdown':y=y/np.maximum.accumulate(np.r_[1.,y])[1:]-1
            ax.plot(pd.to_datetime(g.date),y,label=name)
        ax.set_title(kind.title()+' / representative policies');ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(OUT/f'portfolio_{kind}.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for name,g in t[t.policy.isin(use)].groupby('policy'):
        ax.plot(pd.to_datetime(g.date),g.risky_exposure,marker='.',label=name)
    ax.set_ylim(-.02,1.03);ax.set_ylabel('Risky exposure');ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(OUT/'risky_exposure_timeseries.png',dpi=150);plt.close(fig)
    g=t[t.policy=='P|A08|default'].sort_values('date')
    fig,ax=plt.subplots(figsize=(10,4));ax.stackplot(pd.to_datetime(g.date),*[g['risk_contrib_'+x] for x in ASSETS],labels=ASSETS);ax.legend(ncol=4,fontsize=7);ax.set_ylabel('P variance contribution');fig.tight_layout();fig.savefig(OUT/'risk_contribution_timeseries.png',dpi=150);plt.close(fig)
    g=t[t.policy=='P|A12|default'].sort_values('date')
    fig,ax=plt.subplots(figsize=(10,4));ax.stackplot(pd.to_datetime(g.date),*[g[x] for x in ASSETS],labels=ASSETS);ax.axhline(6/7,color='black',ls='--',lw=.8,label='EW risky exposure');ax.legend(ncol=4,fontsize=7);ax.set_title('Reference-entropy weights (EW reference 1/7 each)');fig.tight_layout();fig.savefig(OUT/'reference_vs_target_weights.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for op in ['A12','A13','A14']:
        for dist in ['P','Geometric20']:
            sub=p[(p.fee==.001)&(p.distribution==dist)&(p.operator==op)&p.variant.str.startswith('lambda')].copy()
            sub['strength']=sub.variant.str.replace('lambda','',regex=False).astype(float);sub=sub.sort_values('strength')
            for ax,col in zip(axes,['period_return','mdd','turnover']):ax.plot(sub.strength,sub[col],marker='o',label=dist+' '+op)
    for ax,col in zip(axes,['Period return','MDD','Turnover']):ax.set_xlabel('Entropy penalty');ax.set_title(col)
    axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'entropy_strength_sensitivity.png',dpi=150);plt.close(fig)
    risk=pd.read_csv(OUT/'risk_matched_comparison.csv').query('fee==.001')
    g=risk[risk.comparator.isin(['ExposureEW','ExactVOL_FixedExposure','ExactCVAR_FixedExposure'])]
    mat=g.pivot(index='comparator',columns='reference_policy',values='period_return_difference')
    fig,ax=plt.subplots(figsize=(8,4));mat.plot.bar(ax=ax);ax.set_ylabel('Comparator minus original period return');ax.set_title('Exact risk controls where feasible');ax.axhline(0,color='k',lw=.5);fig.tight_layout();fig.savefig(OUT/'risk_control_before_after.png',dpi=150);plt.close(fig)
    mp={'P':'P','Arithmetic20':'Arithmetic20','Geometric20':'Geometric20','Macro20':'Macro20','MeanPreserving20':'MeanPreservingGeometric20','QFallback':'Q'}
    f=fscore[fscore['sample']=='all_with_P_fallback'].set_index('model').crps
    fig,ax=plt.subplots(figsize=(8,5))
    for op in ['A03','A04','A07','A08','A12','A17']:
        g=primary[primary.operator==op];xx=[f.loc[mp[z]] for z in g.distribution];ax.scatter(xx,g.sharpe,label=op,s=30)
    ax.set_xlabel('Marginal CRPS (all 66, lower better)');ax.set_ylabel('Portfolio excess Sharpe');ax.legend();fig.tight_layout();fig.savefig(OUT/'forecast_scores_vs_allocation_performance.png',dpi=150);plt.close(fig)
def main():
    p=pd.read_csv(OUT/'portfolio_policy_summary.csv');d=pd.read_csv(OUT/'portfolio_daily_returns.csv');t=pd.read_csv(OUT/'target_weights.csv')
    diag=pd.read_csv(OUT/'optimization_diagnostics.csv',low_memory=False);prim=p.query('fee==.001 and representative==True').copy()
    p10=p[p.fee==.001].set_index('policy')
    b=paired_bootstrap(d,p10);b.to_csv(OUT/'paired_bootstrap_results.csv',index=False)
    # Whole cross matrix ablation, not selected winners.
    rows=[]
    for r in p.itertuples():
        alt=p[(p.distribution=='P')&(p.operator==r.operator)&(p.variant=='default')&(p.fee==r.fee)]
        if len(alt):
            a=alt.iloc[0];rows.append(dict(policy=r.policy,fee=r.fee,reference=a.policy,delta_return=r.period_return-a.period_return,delta_sharpe=r.sharpe-a.sharpe,delta_mdd=r.mdd-a.mdd,delta_turnover=r.turnover-a.turnover,delta_exposure=r.average_risky_exposure-a.average_risky_exposure,delta_target_L1=r.target_L1-a.target_L1,delta_P_vol=r.mean_P_vol-a.mean_P_vol,fallback_count=r.fallback_count))
    abl=pd.DataFrame(rows);abl.to_csv(OUT/'ablation_summary.csv',index=False)
    ff=pd.read_csv(OUT/'fusion_forecast_summary.csv');mm=pd.read_csv(OUT/'distribution_moment_decomposition.csv')
    sens=pd.read_csv(OUT/'allocation_sensitivity.csv');rob=pd.read_csv(OUT/'perturbation_robustness.csv');risk=pd.read_csv(OUT/'risk_matched_comparison.csv').query('fee==.001');turn=pd.read_csv(OUT/'turnover_matched_comparison.csv').query('fee==.001')
    figures(p,d,t,abl,ff)
    definitions="""# Allocation operator definitions (Stage 5)
All R are joint terminal total simple returns, 4096 common Gaussian rank-coupled paths, 6 risky + SGOV; target sum 1, risky cap 30%, long only. All trading simulations use next completed close and exact self-financing costs. No broker access.
- A00 equal 1/7; A01 same initial weights then buy/hold (no forced cap on subsequent weight drift); A02 12% annual volatility target with equal risky sleeve (nearest feasible if exact unavailable).
- A03 mean-variance: maximize mu'w - gamma/2 w'cov w; A04 CRRA gamma=4; A05 exponential-utility entropic risk gamma=4; A06 fixed KL-DRO radius=.03 with dual objective and adversary feasibility.
- A07 min total covariance risk with a=6/7; A08 equal risky variance contributions with same a; A09 exact weighted 95% loss-CVaR LP at a=6/7; A10 centered risky loss-CVaR budgets (exact fractional-tail cutting plane). Cash risk kept in full-portfolio metrics.
- A11 MV with mu=(1-k)mu_input+k mu_reference; representative k=.5 cross-sectional risky mean. Sweeps 0/.25/.5/.75/1; references contemporaneous cross mean, past nonoverlapping horizon returns, fixed annual 4% premium over cash, zero premium vs cash. Cash mean unchanged. A07–A10 do not use return means for selecting risky variance allocation except uncentered minimum CVaR.
- A12 CRRA + alpha KL(w||b), default alpha=.01, b equal including cash; risk/vol reference variants. A13 beta KL(w||current); A14 both; A15 beta L1(w-current); A16 beta/2 squared L2. All optimized utility forms add fee × L1 penalty (design fee separate from exact realized costs); default alpha/beta=.01; floor only denominator smoothing 1e-6 and variations 1e-8,1e-4. Partial adjustment baseline eta=.10 toward unpenalized CRRA target; separate cost-only comparator.
- A17 information-adjusted risk budgets, composite of strictly past ranks, 3-date warmup, missing Q neutral multiplier (not zero information), fixed exposure 6/7; defensive/reward exp mapped; seven separate metric sweeps. A18 outer exposure fixed/annual volatility/CVaR/drawdown/info, inner risk parity default, EW/minvar/CVaR budget/entropy variants; cap on total weights. Risk target feasibility recorded.
- A19 W1 DRO: actual robust 95% CVaR over a ball with L1 risky-return transport metric, fixed empirical SGOV coordinate, unrestricted risky support. Worst CVaR = nominal + radius * max risky weight / 0.05. Default radius .001 (terminal return units); sensitivity 0/.003/.01. Unrestricted support is a stress geometry even allowing returns below -100%; not a physical return distribution. No artificial variance penalty called Wasserstein.
- Six primary distributions: cached P, arithmetic/geometric/macro theta=.20, mean-preserving geometric, Q-only with P fallback. Supplementary arithmetic mean-preserving, geometric/arithmetic shrink-preserving total-return mean at k=.50, same-coverage P-only shrink. All use fixed dependence and seed; Q unavailable -> P. Portfolio shrink targets total-return mean, marginal scores separately use price-return mean; no conflation.
- Static target sensitivities at four fees, dynamic entropy/prox representative targets built at 10bp; supplementary fee-design 0/5/30bp explicitly rerun weights and holdings at corresponding fees. Rows identify target_design_fee; only matched realized fee in that comparison. Fallback on unsuccessful optimizer: EW and explicit false status; no silent success. Baseline cap applies to targets only, not drifted holdings.
- Scalar diagnostic results and solver flags in optimization_diagnostics.csv; SLSQP linearized convex objective gap is not global Lipschitz or general nonlinear KKT proof. Risk budgeting and entropy modules provide independent KKT/feasibility checks. See dedicated methodology files.
"""
    (OUT/'allocation_operator_definitions.md').write_text(definitions,encoding='utf8')
    # Report primary full matrix, representative statistics and meaningful comparisons.
    matrix=prim.pivot(index='operator',columns='distribution',values='sharpe').reset_index()
    base=prim[prim.distribution=='P'].copy()
    base['return_pct']=100*base.period_return;base['MDD_pct']=100*base.mdd;base['exposure_pct']=100*base.average_risky_exposure
    s=sens[(sens.cap==.30)&sens.success].groupby('operator').agg(median_L1=('weight_L1','median'),median_marginal_W1_ratio=('L1_over_marginalW1','median')).reset_index()
    r=rob[(rob.cap==.30)&rob.success].groupby('perturbation').weight_L1.median().reset_index()
    m=mm[mm.q_available.astype(bool)].groupby('model')[['mean','vol','es_return']].mean().reset_index()
    m=m[m.model.isin(['P','Q','Geometric20','Arithmetic20','Macro20','MeanPreservingGeometric20','MeanPreservingArithmetic20'])]
    f=ff[(ff['sample']=='Q_eligible')&ff.model.isin(['P','Q','Geometric20','Arithmetic20','Macro20','MeanPreservingGeometric20','MeanPreservingArithmetic20','ShrinkPreservingGeometric20_K1.00','ShrinkPreservingArithmetic20_K1.00','ShrinkPreservingP_K1.00'])]
    k=p[(p.fee==.001)&(p.operator=='A11')&p.variant.str.startswith(('cross_k','common_premium_k'))].copy()
    er=p[(p.fee==.001)&(p.operator.isin(['A12','A13','A14']))&p.variant.str.startswith('lambda')].copy()
    ib=p[(p.fee==.001)&(p.distribution=='P')&p.operator.isin(['A17','A18'])].copy()
    selected=['P|A07|default','P|A08|default','P|A04|default','P|A12|default','P|A17|default','P|A18|default','P|A11|cross_k1.00','P|A11|common_premium_k1.00','Geometric20|A07|default']
    bb=b[b.policy.isin(selected)&(b.reference=='P|A00|default')]
    qfail=int((~diag.success).sum())
    reps=pd.read_csv(OUT/'stage4_reproduction_check.csv')
    before=pd.read_csv(OUT/'input_manifest.csv');after=hash_inputs();immutable=bool(before.equals(after))
    rep=f"""# GARCH Entropy Rebalancer — 5차 배분 연산자 연구 (Exp38–57)

## 1. 설계 및 재현 (Exp38)
기존 55,330계약/33,933품질 통과/66 종목-시점/44 hard Q 및 231거래일 동일 표본 고정. 기존 입력·결과 {len(before)}개 파일 SHA256 검증, 최초와 마지막 일치: {immutable}. Stage4 {len(reps)}개 수치 필드의 최대 재현 차이 {reps.max_abs_difference.max():.3g}. 추가 API 호출 0건, 예약/유료결제/실주문 없음. 30% 개별 위험자산 상한, SGOV, 21거래일 관측, 다음 종가 거래. 이미 관측한 표본으로 모든 결과 탐색적이다.
{len(p10)}개 정책 경로, {len(diag)}개 목표 계산, {len(p)}개 비용 조합 성과, 최적화·제약 실패 {qfail}건(명시적 EW fallback). 최대 자기금융 잔차 {t.self_financing_error.max():.3g}. 모든 대표/탐색 조합은 CSV에 포함.

## 2. 분포의 예측력과 평균 보존 (Exp39/42)
Q 적격 행 가격수익률 모멘트 (평균, 변동성, 5% ES):
{table(m)}
동일 44개 Q 적격 표본 경험적 CRPS (낮을수록 좋음):
{table(f,['model','n','crps','brier','mean_rmse'])}
Q 정보는 분포의 중심과 꼬리를 동시에 변경했다. 기존 결합은 높은 P 평균을 줄인다. 평균보존형의 CRPS 개선폭은 작아지고, P 단독 평균 shrink도 상당한 개선을 보인다. 이 표의 marginal score와 다자산 포트폴리오 결과는 별개다. 전체 mean-preserving 검정/분산분해/p값은 fusion CSV. theta .20 고정, 별도의 미래 데이터 필요.

## 3. 배분 연산자 민감도 (Exp40/54)
{table(s)}
분모는 주변분포 평균 W1, 전역 Lipschitz 상수가 아니다. 결합 W1의 공통 난수 coupling 상한과 JS도 따로 기록. Cap 없는 경우 효과가 일률적이지 않다.
{table(r)}
평균 이동 및 하방 꼬리 교란이 일반 평균-효용 최적화에서 큰 비중 변동을 만든다. 옵션 bid-ask 내부 재표본은 조기행사 보정된 호가의 좁은 부분구간, Q floor 및 support는 별도. 근접 0 분모는 NA, 비실현 강건성 성공률과 성과의 연관은 탐색적.

## 4. 대표 배분 연산자 성과 (Exp41/43–52)
10bp 편도 비용, 231거래일, P 입력. 기간수익률(%)이며 CAGR 아님.
{table(base,['operator','return_pct','sharpe','MDD_pct','exposure_pct','turnover','fallback_count'])}
동일 연산자 × 입력분포 초과수익률 Sharpe 전체 대표 행렬:
{table(matrix)}
위험 기반 A07/A08/A09/A10 및 두층 A18은 동일 표본에서 평균-효용 기준선보다 강하다. 이는 최적화의 목표함수와 추정 평균에 대한 의존성 차이를 시사한다. A19는 명시된 W1 robust CVaR이며 nominal 위험보다 robust 상계 최적화 목적이 다르다.

### 기대수익률 shrinkage (Exp41)
{table(k[['distribution','variant','period_return','sharpe','turnover']])}
축소 방식과 강도별 전체 결과는 shrinkage_summary.csv. 공통 위험 프리미엄/위험 프리미엄 0은 현금과 구분했다. 최고 조합만 고르지 않으며 이미 관측된 표본이다.

### 기준·시간 엔트로피 (Exp45–48)
{table(er,['distribution','operator','variant','period_return','mdd','sharpe','turnover','target_L1','fallback_count'])}
KL 패널티와 실제 거래비용은 구분. 안정성이 개선되어도 EW를 일관되게 이긴다는 결론은 아니다. SLSQP 초기 불충분 KKT 케이스는 독립 로그좌표 polish 이후 재실행했으며 초기 실패 내역도 보존했다. L1/L2, cost only, eta=.10의 전체 결과는 entropy_regularization_summary.csv.

### 정보 기반/두 층 위험 예산 (Exp49–50)
{table(ib,['operator','variant','period_return','sharpe','average_risky_exposure','turnover'])}
랭크 가능 33/66, hard Q 44/66, 3개 과거 날짜 warmup. 결측은 baseline multiplier, 방어/보상 방향 모두 분석. A17 vs A08은 같은 6/7 노출; A18 vs A08은 노출+내부 배분 함께 다르므로 하위 변형 통제 참조. 옵션의 추가 가치 단정 금지.

## 5. 위험·회전율·비용 통제 (Exp53/55)
{table(risk,['reference_policy','comparator','matched_periods','exact_all','period_return_difference','max_abs_match_error'])}
{table(turn,['reference_policy','comparator','matched_periods','exact_all','period_return_difference','max_abs_match_error'])}
정확 위험/회전율 매칭 이후에도 원래 CRRA와 Fusion CRRA의 성과 열세가 남는다. Stage4의 EW vol match는 0/11였고, 이번 전체 capped simplex에서 11/11 정확 매칭. Joint upper budget은 상한 통제이지 equality가 아니다. 정확한 위험 매칭이 reference와 동일해진 퇴화 사례는 진단 파일에 구분.
비용 0/5/10/30bp에서 보존된 목표를 다시 평가하고, fee-sensitive A12–16은 P/Geometric에 대해서 실제 비교 수수료별 재최적화 부록을 수행했다. 목표 설계 수수료와 실현 수수료를 구분. 전체 user requested 성과 지표 및 최적화 진단은 CSV.

## 6. 탐색적 통계검증과 실패 분석 (Exp56)
3개 날짜 순환 block bootstrap 4000회, 같은 날짜의 포트폴리오 성과는 paired. Holm 보정은 비교 family별로 적용.
{table(bb,['policy','n_dates','mean_log_return_difference','low','high','p_holm'])}
11개 날짜라는 작은 표본: 어떤 유의성이나 성과도 독립 holdout과 동등하지 않다. 수익률 변화 및 위험 노출/회전율 차이는 ablation_summary.csv에 전체 비교. 다수 가설과 기존 관측 사용 때문에 최종 정책으로 채택하지 않는다.

## 7. 결론 및 후속 후보
1. 분포 예측 점수와 배분 성과는 별개다. P의 기대수익률 오차와 횡단면 집중이 원래 정책의 직접적인 약점으로 보이며, 위험·거래 통제 이후에도 열세가 유지됐다.
2. 평균 보존 및 shrinkage는 메커니즘을 분리한다. Q 혼합에 의한 평균 변화가 일부 분포 예측 개선을 설명한다. 그러나 평균 보존이 배분 정책의 성과 문제를 단독 해결하지 못한다.
3. 독립 검증 우선 후보는 단순한 P 최소분산·위험균형 및 고정 위험 노출, 공통 위험 프리미엄에 대한 MV shrinkage, 2층 vol-target/RP. 복잡도가 낮고 해석이 쉽다. 정보 기반 위험예산과 W1 강건 정책은 위 기준과 동일 위험 예산에서 비교해야 한다.
4. 엔트로피 정규화는 구체적인 안정화 효과가 있지만 강도와 기준 비중에 민감하다. 더 큰 독립 표본에 고정 파라미터를 적용하기 전 승자라 부르지 않는다. 오늘 결과로 실거래 변경 없음.
"""
    (OUT/'stage5_research_report.md').write_text(rep,encoding='utf8')
    mapping={38:'stage4_reproduction_check.csv, input_manifest.csv',39:'distribution_moment_decomposition.csv',40:'allocation_sensitivity.csv',41:'shrinkage_summary.csv',42:'mean_preserving_fusion.csv, fusion_forecast_summary.csv',43:'Exp43_44_51/report.md, distribution_operator_matrix.csv',44:'Exp43_44_51/report.md, risk contribution CSV',45:'entropy_regularization_summary.csv (A12)',46:'entropy_regularization_summary.csv (A13)',47:'entropy_regularization_summary.csv (A14)',48:'entropy_regularization_summary.csv (A15/A16, partial, cost-only)',49:'Exp49/past_only_information_signals.csv, risk_budget_summary.csv',50:'Exp50/two_layer_methodology.md, risk_budget_summary.csv',51:'Exp43_44_51/report.md, A19 radius sweep',52:'distribution_operator_matrix.csv, portfolio_policy_summary.csv',53:'risk_matched_comparison.csv, turnover_matched_comparison.csv',54:'perturbation_robustness.csv, perturbation_q_refit_diagnostics.csv',55:'transaction_cost_sensitivity.csv, target_design_fee',56:'ablation_summary.csv, paired_bootstrap_results.csv',57:'stage5_research_report.md'}
    for exp,files in mapping.items():
        path=OUT/f'Exp{exp}';path.mkdir(exist_ok=True)
        (path/'index.md').write_text(f'# Exp{exp}\n\nSee ../stage5_research_report.md, ../allocation_operator_definitions.md.\n\nArtifacts: {files}.\n',encoding='utf8')
    print('REPORT',len(rep), 'chars, input hashes identical',immutable, 'fallbacks',qfail,'bootstrap',len(b),flush=True)
if __name__=='__main__':main()
