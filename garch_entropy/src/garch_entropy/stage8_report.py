"""Stage8 frozen validation report, independent axes (no total ranking)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .stage8_common import OUT,MODELS,hashes
REP=['M1','M2','M3','M4']
def table(f,cols=None):
    f=f if cols is None else f[cols]
    return '| '+' | '.join(map(str,f.columns))+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(f'{x:.4f}' if isinstance(x,(float,np.floating)) else str(x) for x in r)+' |' for r in f.itertuples(index=False,name=None))
def holm(p):
    a=np.asarray(p,float);idx=np.argsort(a);z=np.maximum.accumulate((len(a)-np.arange(len(a)))*a[idx]);o=np.empty_like(z);o[idx]=np.minimum(z,1);return o
def control_pairs(d):
    x=d[(d.fee==.001)&(d.exposure_policy=='fixed67')&(d.sizing=='original')].copy();x['log']=np.log1p(x.daily_return)
    v=x.groupby(['cohort','model']).log.sum().unstack();n=len(v);rows=[]
    for block in [1,2,3,4]:
        rng=np.random.default_rng(810112);ids=(rng.integers(0,n,(4000,int(np.ceil(n/block)),1))+np.arange(block))%n;ids=ids.reshape(4000,-1)[:,:n]
        for m,c in [('M3','C3'),('M3','C5'),('M3','C7'),('M4','C4'),('M4','C6'),('M4','C8')]:
            a=(v[m]-v[c]).to_numpy();est=a.mean();bs=a[ids].mean(axis=1)
            rows.append(dict(model=m,reference=c,block=block,replicates=4000,n=n,delta=est,ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975),p_boot_centered=(1+(abs(bs-est)>=abs(est)).sum())/(len(bs)+1),family='fixed67_calibration_controls'))
    f=pd.DataFrame(rows);f['p_holm']=f.groupby('block').p_boot_centered.transform(lambda x:holm(x.to_numpy()));f.to_csv(OUT/'portfolio_control_comparisons.csv',index=False);return f
def figures(d,p,native):
    for mode in ['nav','drawdown']:
        fig,ax=plt.subplots(figsize=(11,5))
        for model,g in d[(d.fee==.001)&d.native].groupby('model'):
            g=g.sort_values('date');v=g.nav.to_numpy();y=v if mode=='nav' else v/np.maximum.accumulate(np.r_[1.,v])[1:]-1
            ax.plot(pd.to_datetime(g.date),y,label=model)
        ax.legend(ncol=3);ax.set_title('Frozen native models / 10 bp / same 231 sessions '+mode)
        fig.tight_layout();fig.savefig(OUT/('representative_cumulative_returns.png' if mode=='nav' else 'representative_drawdowns.png'),dpi=150);plt.close(fig)
    for x,y,fn in [('annual_vol','period_return','return_vs_risk.png'),('turnover','sharpe','turnover_vs_sharpe.png')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for r in native.itertuples():
            ax.scatter(getattr(r,x),getattr(r,y));ax.annotate(r.model,(getattr(r,x),getattr(r,y)),xytext=(3,4),textcoords='offset points')
        ax.set_xlabel(x);ax.set_ylabel(y);ax.set_title('Frozen native models / exploratory sample')
        fig.tight_layout();fig.savefig(OUT/fn,dpi=150);plt.close(fig)
    g=p[(p.fee==.001)&p.model.isin(list(MODELS))]
    x=g.assign(key=g.exposure_policy+'/'+g.sizing).pivot(index='model',columns='key',values='sharpe')
    fig,ax=plt.subplots(figsize=(10,6));im=ax.imshow(x,cmap='RdYlGn',aspect='auto');ax.set_xticks(range(len(x.columns)),x.columns,rotation=35,ha='right');ax.set_yticks(range(len(x.index)),x.index)
    for i in range(len(x)):
        for j in range(len(x.columns)):
            if np.isfinite(x.iloc[i,j]):ax.text(j,i,f'{x.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax);ax.set_title('Common exposure rules: SGOV excess Sharpe');fig.tight_layout();fig.savefig(OUT/'exposure_matched_matrix.png',dpi=150);plt.close(fig)
def main():
    p=pd.read_csv(OUT/'exposure_matched_comparison.csv');d=pd.read_csv(OUT/'exposure_daily_returns.csv');native=p[p.native&(p.fee==.001)].copy()
    rf=pd.read_csv(OUT/'risk_forecast_validation.csv');fi=pd.read_csv(OUT/'forecast_incremental_validation.csv')
    lc=pd.read_csv(OUT/'loo_paired_contrasts.csv');period=pd.read_csv(OUT/'period_contribution.csv')
    robust=pd.read_csv(OUT/'input_robustness.csv');delay=pd.read_csv(OUT/'execution_delay_stress.csv')
    match=pd.read_csv(OUT/'risk_turnover_matched_comparison.csv');boot=pd.read_csv(OUT/'paired_bootstrap_results.csv')
    ct=control_pairs(d)
    common=pd.read_csv(OUT/'exposure_paired_bootstrap.csv')
    pd.concat([boot.assign(evaluation='native_portfolio'),ct.assign(evaluation='controlled_portfolio'),fi.assign(evaluation='risk_forecast'),common.assign(evaluation='common_exposure_portfolio')],ignore_index=True,sort=False).to_csv(OUT/'incremental_information_validation.csv',index=False)
    figures(d,p,native);rows=[]
    for model in MODELS:
        n=native[native.model==model].iloc[0];riskmodel=MODELS[model]['risk_model']
        r=rf[(rf.model==riskmodel)&(rf['sample']=='all66')].iloc[0]
        a=lc[(lc.model==model)&(lc.training_mode=='strict_refit')&(lc.fee==.001)];a=a[a.benchmark=={'M1':'B1','M2':'B2','M3':'B1','M4':'B2'}.get(model,'B0')];periodm=period[period.model_id==model]
        e=delay[(delay.frozen_model==model)&(delay.fee==.005)&(delay.delay==0)].iloc[0];z=delay[(delay.frozen_model==model)&(delay.fee==.001)&(delay.delay==2)].iloc[0]
        dep=robust[(robust.model==model)&robust.success&(robust.exposure_policy==MODELS[model]['outer'])&(~robust.perturbation.str.contains('baseline|identity',case=False,regex=True))]
        complexity={'B0':'equal weights','B1':'GARCH covariance+MinVar','B2':'GARCH covariance+RP','B3':'GARCH+centered CVaR','M1':'GARCH+MinVar+outer vol8','M2':'GARCH+Q+CG-KL past rank+ERB','M3':'GARCH+Q+strict matured learned QLIKE+MinVar','M4':'GARCH+Q+strict matured learned QLIKE+RP','C2':'GARCH+Q+CG-KL ranks+convex RP'}[model]
        evidence={'M1':'sizing-only, higher native Sharpe but lower period return','M2':'same-budget RP equivalent; exact vol+turnover removes apparent advantage','M3':'risk loss improvement on learned subset, portfolio increment unproven','M4':'shares M3 forecast, allocation increment unproven'}.get(model,'benchmark/control')
        rows.append(dict(model=model,risk_model=riskmodel,qlike_all66=r.QLIKE,ann_vol_RMSE_all66=r.annualized_volatility_RMSE,stein_all66=r.stein_loss,frobenius_all66=r.relative_frobenius,period_return=n.period_return,sharpe=n.sharpe,mdd=n.mdd,annual_vol=n.annual_vol,turnover=n.turnover,fee_cost=n.cumulative_cost_relative_initial,mean_risky_exposure=n.mean_risky_target,robustness_median_weight_L1=dep.weight_L1.median(),loo_strict_positive_sharpe_count=int((a.delta_sharpe>1e-7).sum()) if len(a) else np.nan,loo_strict_sharpe_mean_difference=a.delta_sharpe.mean() if len(a) else np.nan,period_positive_vs_reference=int((periodm.log_diff_vs_reference>1e-8).sum()) if periodm.log_diff_vs_reference.notna().any() else np.nan,sharpe_fee50=e.sharpe,sharpe_delay2=z.sharpe,model_complexity=complexity,option_incremental_evidence=evidence))
    sc=pd.DataFrame(rows);sc.to_csv(OUT/'model_validation_scorecard.csv',index=False)
    audits=pd.read_csv(OUT/'model_reproduction_audit.csv');old=pd.read_csv(OUT/'frozen_input_hashes.csv');assert old.equals(hashes())
    t=pd.read_csv(OUT/'target_weights.csv');assert t.success.all()
    strict_lc=lc[(lc.training_mode=='strict_refit')&(lc.fee==.001)&lc.model.isin(REP)].copy();strict_lc=strict_lc[strict_lc.benchmark==strict_lc.model.map({'M1':'B1','M2':'B2','M3':'B1','M4':'B2'})]
    ls=strict_lc.groupby('model').agg(positive=('delta_sharpe',lambda a:(a>1e-7).sum()),mean_delta=('delta_sharpe','mean'),minimum_delta=('delta_sharpe','min'),maximum_delta=('delta_sharpe','max')).reset_index()
    i=fi[(fi.block==3)&(fi.loss=='qlike')&(fi['sample'].isin(['all66','common33']))]
    exposure=p[(p.fee==.001)&p.model.isin(list(MODELS))].assign(key=lambda x:x.exposure_policy+'/'+x.sizing).pivot(index='model',columns='key',values='sharpe').reset_index()
    m=match[(match.fee==.001)]
    n=native.copy();n['return_pct']=n.period_return*100;n['mdd_pct']=n.mdd*100;n['mean_exposure_pct']=n.mean_risky_target*100
    stress=delay[(delay.frozen_model.isin(REP+['B1','B2']))&(((delay.fee==.001)&delay.delay.isin([0,1,2]))|((delay.fee==.005)&(delay.delay==0)))]
    report=f"""# GARCH Entropy Rebalancer — 8차 대표 모델 동결 검증 (Exp101–112)

## 1. 사전 동결 및 재현 (Exp101)
대표 네 모델과 기준 모델의 기존 코드/정확 정책 ID/설정, 687개 파일 해시를 먼저 frozen_model_manifest.json에 기록했다. 동결 이후 변경·파라미터 최적화 없음. 별도 동결 대조군 C3–C8은 상수 및 비옵션 보정이며 후보 교체에 사용하지 않는다. NaN 센티넬만 null로 바꾼 strict JSON 표현도 별도 보존. 신규 API 요청/자동예약/유료구독/실주문 없음.
대표 모델 9경로(B0–B3/M1–M4/C2) 기존 4비용의 목표·NAV·회전율 재현 {len(audits)}개 검사, 최대 차이 {audits.max_diff.max():.3g}. 원래 동결 input hashes 전체 일치. 미래 결과 미입력 prospective interface에서 원래 multiplier 최대 차이 0.0. 동일 외부 노출 및 추가 대조군까지 {len(p)}개 비용조합/{len(t)}개 목표, optimizer fallback {int((~t.success).sum())}.
11개 날짜/231 거래일, 44 hard Q·66자산시점, 기존 탐색 표본. 독립 외부검증 아님.

## 2. 위험 예측 (Exp102/110)
동결 R3_down_qlike: Stage7 동일 QLIKE log-link, ridge1, strict matured expiry<as-of, 3 날짜/8관측 학습 warmup, 하방 확률차 표준화. Q 없음 또는 학습 부족 시 기존 R1_qlike 공통 보정, 초기 R0. 별도 상수 보정 R1/R1_qlike 및 matched intercept, 비옵션 matched comparator.
{table(rf,['sample','model','n','QLIKE','annualized_volatility_RMSE','variance_RMSE','log_variance_RMSE','mean_variance_bias','mean_realized_forecast_ratio','stein_loss','relative_frobenius','fallback_count'])}
33개 학습 공통 코호트 R3 vs 동일 hard-Q 학습 상수 QLIKE 개선. 전체 66개 배포 코호트에서는 동일 우위를 robust하게 증명하지 못함.
{table(i,['sample','model','reference','comparison','delta','ci_low','ci_high','p_holm'])}
Stein과 Frobenius의 개선이 항상 동일하지 않다. 실제 경로 공분산은 원래 P 상관구조를 경로 marginals와 결합한 명시적 proxy, Q terminal covariance를 actual path라고 주장하지 않는다. 126개 감사 필드 일치. 위험 예측과 포트폴리오 별도.

## 3. 동결 원형 결과 (Exp103)
편도 10bp, 231거래일. CAGR/Calmar는 252/231 연율화 외삽(1년 실현수익률 아님).
{table(n,['model','exposure_policy','return_pct','sharpe','sortino','mdd_pct','annual_vol','cagr_annualized_extrapolation','calmar_annualized_extrapolation','daily_cvar','turnover','cumulative_cost_relative_initial','mean_exposure_pct','max_risky_target','max_risky_drift','risk_contribution_concentration','weight_concentration'])}
M1은 8% 목표 sizing, 실현 vol이 목표와 정확히 같다는 주장이 아니다. 위험 노출이 낮아 수익률은 B1보다 낮고 Sharpe와 MDD는 좋았다. M2와 conventional C2는 같은 정보 예산에서 사실상 동일. M3/M4의 보정계수 동일, 배분 성과는 기준보다 낮음.

## 4. 동일 외부 위험 노출 (Exp104)
고정 6/7·100%, vol8/12, 공통 원본 위험 sizing과 own-calibrated sizing 분리:
{table(exposure)}
동일 exposure policy에서 M1=B1. 고정 노출에선 M1의 내부 배분 추가 정보가 없다. M3/M4의 common vs own sizing 차이는 위험 추정치의 노출 경로 효과다. 상수 및 비옵션 대조군:
{table(p[(p.fee==.001)&(p.exposure_policy=='fixed67')&p.model.isin(['C3','C4','C5','C6','C7','C8'])],['model','risk_model','period_return','sharpe','mdd','turnover'])}
fixed67 block3 paired 대조군:
{table(ct[ct.block==3],['model','reference','delta','ci_low','ci_high','p_holm'])}

## 5. 위험·거래회전율 통제 (Exp105)
동일 노출 및 공통 원본 covariance forecast vol·CVaR와 turnover, 동시 vol/turnover. 자체보정 위험과 실제 실현 위험도 따로 보고. exact_all false인 원래 native 비교는 통제 비교 아님.
{table(m,['model','baseline','comparator','matched_periods','exact_all','period_return_difference','sharpe_difference'])}
M1 실제 노출에 맞춰 B1을 같은 cap으로 재해결하면 완전히 같은 성과. M2/M3/M4 fixed67·P vol·turnover 동시 대조군 각각 +.6662/+1.9150/+.5170%p 우세, Holm 이후 유의하지 않았다. 정보 자체의 수익 효과 입증 실패.

## 6. 종목 및 기간 의존성 (Exp106–107)
6개 종목 하나씩 제외, 엄격 재학습(제외 데이터 제거) 및 기존 full fit 유지 별도. 동일 30% 상한, 같은 4096 시나리오의 열 제거, 5종목+SGOV. 480 결과 및 1,320 targets, 0 optimizer 실패. 10bp strict LOO Sharpe 차이:
{table(ls)}
M1/M2 6/6 대응 기준보다 높은 Sharpe. M3/M4 1/6. 겹치는 기간/자산 표본이므로 독립 검증 아님. 기간 기여: M2 vs B2 9/11 양의 log차, 어느 1기간을 빼도 누적 log차 양수; M1 native vs B1 3/11 (노출 차이), 모든 LOO 음의 수익 차. 제외는 로그 기여 집계, 누락된 구간을 잇는 허위 연속 NAV/CAGR 없음. 사전 prior63 EW trend 11개 모두 상승, as-of 하락장 검증 불가능. 고변동 6·저변동 4·warmup1. 사후 상승/하락 8/3은 설명적일 뿐. 전체 regime_performance.csv.

## 7. 입력 교란 (Exp108)
{len(robust):,}개 입력 교란 중 {int(robust.success.sum()):,} 성공. 8개 불가 옵션 행은 hard Q 재적합 실패(57/60 feasible), Q를 만들어서 채우지 않았다. Q support/floor/미국형 보정 호가 내부 interval 재적합 분리. 모든 PSD 검증.
M1 native 공통분산 ±20% 반응은 전체 노출 조정에서 기인; 동일 fixed67에서 공통배율 불변. M1/MinVar 횡단면 분산 교란 민감, RP·ERB 상대 안정. M2 CG-KL와 M3/M4 Q 결측·신호·보정 계수 교란은 CSV. 현재비중 고정 anchor turnover 추정치와 실제 실행 turnover 구분.

## 8. 비용과 실행지연 (Exp109)
0/5/10/30/50bp, 원래 다음 종가와 추가 1/2일 실제 거래일 종가 지연. 동일 시작·종료, 초기 지연 SGOV, 날짜 연장 금지. 135 경로, NAV 독립 재현 max 3.06e-14. 가상 실행이지 실제 체결 아님.
{table(stress,['frozen_model','fee_bps','delay','period_return','sharpe','mdd','turnover'])}
지연1일이 일부 우연히 개선되어도 지연의 인과적 이점 아님. 비용·지연 결과에 따라 대표 모델 변경 금지.

## 9. 통계 및 평가축 (Exp110–112)
4000번 날짜 단위 circular block bootstrap 길이1/2/3/4; 대표 길이3, family별 Holm, native contrast:
{table(boot[boot.block==3],['model','reference','estimate_mean_period_log_diff','ci_low','ci_high','positive_periods','p_holm'])}
11 날짜의 제한적 표본, 모두 유의하지 않다. 동일 외부 sizing secondary contrasts 보정도 유의하지 않았다. incremental_information_validation.csv 위험예측/원형·공통 포트폴리오/추가 대조군 구분. 
독립적인 8 평가축 scorecard(종합점수 없음):
{table(sc[sc.model.isin(REP)],['model','qlike_all66','sharpe','mdd','robustness_median_weight_L1','loo_strict_positive_sharpe_count','turnover','sharpe_fee50','sharpe_delay2','model_complexity','option_incremental_evidence'])}
- M1: 현재 원형 Sharpe/MDD 우수, 종목 제외에서 일관된 risk-adjusted advantage. B1 내부 정책과 동일, 이점은 sizing. 하락장 검증 부족.
- M2: 정보예산 방어형 작은 성과 개선·LOO 강건성. conventional RP 같은 예산이면 사실상 동일, 정확 위험+turnover 매칭 뒤 우위 소실.
- M3/M4: QLIKE 위험 예측 유망하지만 종목 제외 및 대응 배분성과 안정적 우위 없음. 같은 위험 보정, MinVar/RP 구조 차이만 남김.
- 최종 후보 교체 없음. 다음 독립 표본에서 네 모델과 기준을 동결 평가. 
"""
    (OUT/'stage8_validation_report.md').write_text(report,encoding='utf8')
    mapping={101:'frozen_model_manifest.json, model_reproduction_audit.csv, prospective_factor_reproduction.csv',102:'risk_forecast_validation.csv, forecast_reproduction_audit.csv',103:'representative_model_summary.csv',104:'exposure_matched_comparison.csv',105:'risk_turnover_matched_comparison.csv',106:'leave_one_asset_out.csv, loo_paired_contrasts.csv',107:'period_contribution.csv, period_loo.csv, regime_performance.csv',108:'input_robustness.csv, input_robustness_q_refits.csv',109:'transaction_cost_stress.csv, execution_delay_stress.csv',110:'incremental_information_validation.csv',111:'paired_bootstrap_results.csv, forecast_paired_bootstrap.csv, exposure_paired_bootstrap.csv',112:'stage8_validation_report.md, model_validation_scorecard.csv, independent_validation_protocol.md'}
    for i,f in mapping.items():
        x=OUT/f'Exp{i}';x.mkdir(exist_ok=True);(x/'index.md').write_text(f'# Exp{i}\n\nSee ../stage8_validation_report.md\n\nArtifacts: {f}\n',encoding='utf8')
    print('REPORT',len(report),'chars; old input hashes match',old.equals(hashes()),flush=True)
if __name__=='__main__':main()
