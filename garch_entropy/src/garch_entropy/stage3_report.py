"""Write the current Stage 3 report, keeping unavailable metrics explicitly absent."""
from pathlib import Path
import pandas as pd
import numpy as np
import shutil,json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .stage3_analysis import latest_snapshot

def run(root=Path("research_results_stage3")):
    root=Path(root);snap=latest_snapshot(root);analysis=snap/"analysis"
    md=json.loads((snap/"metadata.json").read_text(encoding="utf8"))
    quality=pd.read_csv(snap/"option_chain_quality.csv");u=pd.read_csv(snap/"universe_selection.csv")
    s=pd.read_csv(analysis/"calibration_status.csv")
    spx=pd.read_csv(root/"Exp25"/"actual_spx_european_q_diagnostics.csv")
    spxext=spx[spx.support=="quote_cover_extended"]
    physical=pd.read_csv(root/"Exp23"/"forecast_evaluation_p_only.csv")
    joint=pd.read_csv(root/"Exp28"/"joint_comparison.csv")
    pending=pd.read_csv(root/"forecast_evaluation.csv")
    cohort=pd.read_csv(root/"portfolio_observations.csv")
    for name in ["option_chain_quality.csv","universe_selection.csv"]:shutil.copyfile(snap/name,root/name)
    for name in ["physical_distribution.csv","risk_neutral_distribution.csv","pricing_kernel.csv",
                 "divergence_timeseries.csv","fusion_distribution.csv","calibration_status.csv"]:
        shutil.copyfile(analysis/name,root/name)
    for file in ["portfolio_policy_summary.csv","risk_matched_comparison.csv","optimization_diagnostics.csv"]:
        parts=[]
        for kind,folder in [("monthly","portfolio"),("weekly","portfolio_weekly")]:
            p=analysis/folder/file
            if p.exists():
                rows=pd.read_csv(p);rows["cadence"]=kind;parts.append(rows)
        if parts:pd.concat(parts,ignore_index=True).to_csv(root/file,index=False)
    for i in range(21,38):(root/f"Exp{i}").mkdir(exist_ok=True)
    for name in ["option_chain_quality.csv","universe_selection.csv"]:
        shutil.copyfile(snap/name,root/"Exp22"/name)
    shutil.copyfile(analysis/"calibration_status.csv",root/"Exp25"/"calibration_status.csv")
    # Plot actual quoted SPX intervals and explicitly soft-only fitted prices.
    opts=pd.read_csv(root/"Exp25"/"actual_spx_european_option_fits.csv")
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for axis,(expiry,g) in zip(ax,opts[opts.support=="quote_cover_extended"].groupby("expiry")):
        g=g[g.selected.astype(str).str.lower().isin(["true","1"])].sort_values("strike")
        mid=(g.bid+g.ask)/2
        axis.errorbar(g.strike,mid,yerr=(g.ask-g.bid)/2,fmt=".",label="Observed bid/ask")
        axis.scatter(g.strike,g.soft_fitted_price_rel*g.spot,marker="x",label="Soft diagnostic")
        axis.set(title=str(expiry)+"; no accepted hard Q",xlabel="Strike",ylabel="Index points");axis.legend(fontsize=7)
    fig.tight_layout();fig.savefig(root/"Exp25"/"actual_spx_soft_quote_fit.png",dpi=150);plt.close(fig)
    # P-only density plot, no false Q line on a blocked chain.
    d=pd.read_csv(analysis/"physical_distribution.csv")
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for t,ax in zip(["MSFT","JPM","XOM","KO","JNJ","CAT"],axes.ravel()):
        g=d[d.ticker==t];expiry=g.loc[(g.horizon_trading_days-21).abs().idxmin(),"expiry"];g=g[g.expiry==expiry]
        ax.plot(g.state,g.physical_mass/np.gradient(g.state));ax.set(title=f"{t}: P only {expiry}",xlabel="Terminal price / spot")
    fig.tight_layout();fig.savefig(root/"Exp23"/"actual_snapshot_P_only.png",dpi=150);plt.close(fig)
    # Data gates, not missing values disguised as zero returns.
    for i,txt in {21:"공식 데이터 소스 11개 비교, AAPL 공개 과거 데모 검증, 후보 과거 체인은 인증 필요.",
                  22:"실제 현재 옵션 체인 유동성 평가; 24개 만기 및 6개 위험자산 품질 탈락.",
                  29:"Geometric probability fusion 및 수학 검증 완료. 유효한 실제 Q로 결합 평가 보류.",
                  30:"Arithmetic versus geometric fusion 구현. 실제 비교는 유효 Q와 만기 실현값 필요.",
                  31:"거시적 조건부 P 유지 결합 구현. 실제 Q 미확보.",
                  32:"과거 관측만 이용한 동적 theta/만기 성숙 손실 기반 선택 구현. 성능 미검증.",
                  33:"실제 주가 P-only walk-forward는 Exp23 참조. 미래 옵션 결합 예측 점수는 24개 P 예측 만기 대기, fusion 평가 보류.",
                  34:"P-only 가상 목표 M00–M05, BuyHold 생성. 실제 성과 보류.",
                  35:"M10–M14 fusion 최적화 구현; 실제 적격 Q 없으므로 비활성화.",
                  36:"주간/월간 가상 계획, 비용 0/5/10/30bps, 위험 및 회전율 매칭. 실현 비교 없음.",
                  37:"현 시점 실제 수익률 및 위험 노출 통제 정책 성과는 평가 불가; 향후 원장 관측 필요."}.items():
        (root/f"Exp{i}"/"report.md").write_text(f"# Exp{i}\n\n{txt}\n\n상세: ../stage3_research_report.md\n",encoding="utf8")
    qcount=int(quality.calibration_candidate.astype(str).str.lower().eq("true").sum())
    selected=int(u[(u.asset_role=="risk")&u.selected.astype(str).str.lower().eq("true")].shape[0])
    avail=f"""# Stage 3 데이터 가용성

- 실제 현재 옵션: snapshot {snap.name}, {int(quality.raw_count.sum()):,} 계약, {int(quality.valid_count.sum()):,} 필터 통과, {qcount}/{len(quality)} 만기 적격. Bid/ask 개별 시각 미공개. 최근 거래일 시각을 호가 시각으로 바꾸지 않음.
- 연구 위험자산 확정: {selected}/6. 실제 옵션 연구 대상으로 확정 불가, P-only 예비 6종목은 유지.
- 실제 9개 자산의 일별 조정주가: 1529행씩(2020~2026-12-30) 및 Exp23의 별도 장기 데이터.
- 실제 SPXW 유럽형 PM 체인: 3개 만기, 유효 호가 1274개. 일반 P 지지집합/quote-cover 지지집합의 선형 제약 모두 불가능. 확장 grid의 9개 조합은 hard fit 가능했으나 사후 지지집합 탐색이므로 진단 전용; 별도 soft fit도 진단만.
- 역사적 옵션: MarketData.app AAPL 무료 공개 demo 12건(2026-12-24)만 확인. 후보 종목 historical as-of 체인은 인증되지 않아 없음. AAPL도 표본 부적격이며 별도 스키마 확인. yfinance의 현재 체인을 과거 데이터로 전환하지 않음.
- 자동수집 예약은 사용자 요청으로 해제·확인했다. 수동 연구 실행 코드만 보존하며 날짜·휴장·중복 검사 제공. 미관측일은 대체 금지. 구독/계정 생성 없음.
- 미래 예측: {len(pending)}개 P 기록, 상태 {pending.status.value_counts().to_dict()}; 가상 포트폴리오 {len(cohort)}행, 상태 {cohort.status.value_counts().to_dict()}. 아직 어느 행도 미래 예측/투자 성과로 계산하지 않음.
- 공급원 무료 계정이 필요하면 개인적으로 MarketData.app Free Forever API 토큰을 발급받고 로컬 환경변수 MARKETDATA_TOKEN으로 설정. 원본은 개인 로컬 연구용; 라이선스 제한에 따라 public Git에 저장하지 않음.
"""
    (root/"data_availability_report.md").write_text(avail,encoding="utf8")
    table=quality[["ticker","expiry","target_trading_days","raw_count","valid_count","otm_put_count","otm_call_count","calibration_candidate"]]
    spxtab=spxext[["expiry","forward","parity_pair_count","q_selected","linear_feasible","soft_spread_violation"]].copy()
    spxtab["soft_max_violation_index_points"]=spxext.soft_spread_violation*spxext.spot
    # Preserve separate true historical P-only out-of-sample diagnostics.
    p_summary=pd.read_csv(root/"Exp23"/"forecast_evaluation_p_only_summary.csv")
    report=f"""# GARCH Entropy Rebalancer — 3차 실제 시장 연구 종합

2026-12-31 실제 자료 검색, 현재 스냅샷, 실증 가능한 P-only 실행, 전향적 연구 시스템.
Exp00~20 기존 연구 코드는 변경하지 않았다. 역사적 Q 데이터 미확보 상태에서 29~37의 수익률을 만들지 않았다.

## 1. 자료 확보와 후보 품질 (Exp21–22)
{avail}
공급원 비교: [option_data_source_comparison.md](option_data_source_comparison.md).
```
{table.to_string(index=False)}
```

## 2. 실제 P 및 결합분포 (Exp23, Exp28)
9자산 실제 일별 조정주가; 504/756/1260일, 5/21/63일 및 Gaussian, t, 절단/tempered innovation, GJR/EGARCH 비교.
127/128 P 추정 성공, JNJ hard-truncated likelihood infeasible 1건 기록.
독립적인 실제 주가 P-only 96개 비중첩 예측에서 평균 CRPS 약 .04904, VaR5% 위반율 12.5%.
이것은 옵션 융합 연구 결과가 아닌 순수 GARCH 검증이며 실제 미래 가격분포 평가와 구별한다.
```
{p_summary.to_string(index=False,float_format=lambda x:f"{x:.5f}")}
```
6자산 756일, 같은 주변분포에 대한 결합 의존구조별 예상 21일 변동성 및 동시 하락.
```
{joint[["method","vol_equal_risky_return","prob_at_least_three_down5","cvar95"]].to_string(index=False,float_format=lambda x:f"{x:.5f}")}
```
DCC는 추정한 one-step 상관을 만기까지 고정한 근사, 주변분포만으로 결합 Q는 정해지지 않는다.

## 3. 미국형 보정 및 실제 Q 제약 (Exp24–27)
OTM 근사, binomial cash-dividend premium correction, uniform-price MaxEnt, GARCH-relative entropy, soft constraint 구현.
합성 수학 검증만으로 실제 호가 적합을 주장하지 않는다. 후보 데이터의 24개 모든 만기가 사전 품질 기준 미달로 Q를 생성하지 않았다.
SPXW European PM 별도 검증: parity forward 교집합은 세 만기 모두 비어 있지 않았으나
일반 prior support와 quote-cover grid 6개 모두 selected bid-ask + forward 선형계획 문제에서 infeasible.
이는 해당 유한 격자/지지집합 조건 하의 결론이며 실제 시장 차익거래 증명이 아니다.
탐색적으로 지지집합을 1.02/1.10/1.20배 확장하고 정확한 strike nodes를 포함했을 때에는 3개 만기×2개 floor 및 MaxEnt의 9개 경우 모두 엄격한 가격·선도 제약을 충족했다. 일반 경험적 지지집합 밖 Q 질량은 만기별 약 0.29%, 1.05%, 1.88%였다. 이는 사후 지지집합 선택이므로 portfolio/Fusion에 투입하지 않았다. 원래 실패를 시장 차익거래라고 부를 수 없다.
Soft fit은 forward를 맞출 수 있어도 bid-ask를 위반하고, Q로 승인하지 않았다.
```
{spxtab.to_string(index=False,float_format=lambda x:f"{x:.8g}")}
```
다른 지지집합/사전 floor 기반 탐색 결과도 Exp26에서 원래 모델과 분리해 해석.
SPX dividend carry는 parity implied proxy이며 실제 예정 배당 수익률 검증이 아니다.
Hard Q 승인 0건이므로 실제 기업 간 pricing kernel 비교 및 P-Q 발산 시계열은 보류. 공란 CSV는 0이라는 값이 아니라 자료 없음.

## 4. Fusion 모형 (Exp29–33)
기하혼합, 산술혼합, fixed/quantile macro fusion, 증감 방향 과거 정보 매핑, 성숙된 proper-score 기반 선택을 구현했다.
고정 theta grid = 0/.05/.10/.20/.35/.50/1. Macro theta=1은 Q의 bin mass만 맞추고 bin 내부 P 조건부 모양 유지.
geometric 공통 지지, arithmetic 지지 합집합. 예측 점수: NLPD/CRPS/PIT/Brier/VaR/ES, 관측 이전의 예측 기록 및 해시 확인.
실제 Q 승인 0이어서 Fusion 성과 검정은 보류; P-only 24개 미래 관측을 기록했고 아직 만기 오지 않음.
지연/자산교환/순열 placebo는 충분한 실제 시계열이 확보된 후 적용하며 데이터 없는 상태에서 결과를 만들지 않는다.

## 5. 포트폴리오 (Exp34–37)
Long-only, 위험자산 각각 max 30%, SGOV, 0/5/10/30bps, full/partial .1,.25,.5/deadband/cost-aware.
M00–M05와 BuyHold만 현재 실제 P를 바탕으로 가상 목표를 산출, M06–M14는 유효 옵션 신호가 없으므로 제외.
월간 21/주간 5거래일 가상 관측 {len(cohort)}행 모두 미성숙. 위험/변동성/회전율 매칭은 가상 목표 기준이며 실제 성과 차이는 없음.
실현가격 도착 때만 평가하며, 서로 독립적으로 SGOV에서 초기화된 코호트를 연속 포트폴리오로 복리 연결하지 않는다.
따라서 실제 CAGR, Sharpe, MDD, 위험 매칭 후 성과는 N/A. 투자 주문 기능 없음.

## 6. 다음 실행
1. 미국 정규장에 수동 연구 실행하여 더 신뢰할 만한 호가 확보. 다음 정규장 현재 체인도 역사적 옵션으로 간주하지 않는다.
2. 후보 역사적 호가를 원한다면 MarketData.app 무료 계정 토큰을 로컬에서 권한 부여한 뒤 1일 표본부터 확인; credit 및 보존 조건 준수. 실제 ≥수개월/충분한 비중첩 만기 데이터 확보 전 fusion/포트폴리오 우위 검증 금지.
3. SPX 실제 제약의 지지집합 민감도와 보정의 모델 의존성을 계속 구분. 미국형 모델 보정 정확도 및 quote as-of 타이밍 필요.
"""
    (root/"stage3_research_report.md").write_text(report,encoding="utf8")
    print("Wrote",root/"stage3_research_report.md")
if __name__=="__main__":run()


