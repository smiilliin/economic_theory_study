"""Derive per-experiment artifacts from a single shared evaluation run."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOTES={
"01":"Mean-variance: baseline; compare all other hypotheses with equal-weight and MV.",
"02":"CRRA: exact scenario utility, not just covariance. Similarity to MV can arise at short horizons.",
"03":"Entropic risk: exponential certainty equivalent, asymmetric loss sensitivity.",
"04":"P-Q return premium reduces to excess expected return under exact dividend-free forward. Small differences reflect discrete joint scenarios.",
"05":"Pricing-kernel downside probability ratio: defensive and risk-reward hypotheses tested separately. Correlations are descriptive only.",
"06":"Dynamic risk aversion: full KL vs binary + within-downside KL; marginal KL depends on truncation.",
"07":"Fixed radius joint KL-DRO. Smaller drawdowns may simply reflect larger cash allocations.",
"08":"Dynamic radius KL-DRO; marginal divergence is a calibration signal, not a joint divergence.",
"09":"Partial adjustment: fixed vs KL-dependent adjustment toward dynamic-DRO targets. Compare net costs and risk."}

def export(root):
    root=Path(root); src=root/"Exp10"
    daily=pd.read_csv(src/"daily.csv")
    weights=pd.read_csv(src/"weights_and_solver.csv")
    metrics=pd.read_csv(src/"metrics_by_seed.csv")
    summary=pd.read_csv(src/"summary.csv")
    signals=pd.read_csv(src/"pq_diagnostics.csv")
    cost=float(metrics.fee.max())
    net=summary[(summary.fee==cost)&(~summary.policy.str.startswith("Sensitivity"))]
    for i,note in NOTES.items():
        out=root/("Exp"+i);out.mkdir(exist_ok=True)
        for df,name in [(daily,"daily.csv"),(weights,"weights_and_solver.csv"),(metrics,"metrics_by_seed.csv"),(summary,"summary.csv")]:
            df[df.policy.str.startswith("Exp"+i)].to_csv(out/name,index=False)
        sub=net[net.policy.str.startswith("Exp"+i)]
        rows=sub[["policy","CAGR_mean","Sharpe_mean","MDD_mean","CVaR95_mean","Turnover_mean"]]
        (out/"report.md").write_text(f"# Exp{i}\n\nSynthetic market only. {note}\n\nNet averages:\n\n```\n{rows.to_string(index=False,float_format=lambda x:f'{x:.5f}')}\n```\n\nCommon calibration: ../Exp10/pq_diagnostics.csv. Shared methodology: ../Exp10/report.md.\nIndependent replay: uv run python -m garch_entropy.experiments --exp {i}\n",encoding="utf-8")
        fig,ax=plt.subplots(figsize=(8,4))
        plot=daily[(daily.seed==daily.seed.iloc[0])&(daily.fee==cost)]
        for label,g in plot[plot.policy.str.startswith("Exp"+i)|(plot.policy=="EqualWeight")].groupby("policy"):
            ax.plot(g.day,g.nav,label=label)
        ax.set(title=f"Exp{i}: synthetic seed {daily.seed.iloc[0]}",xlabel="Day",ylabel="NAV")
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/"nav.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,7))
    order=net.sort_values("Sharpe_mean") 
    axes[0].barh(order.policy,order.Sharpe_mean,color="#497e87")
    axes[0].set(title="Mean net Sharpe (all seeds)",xlabel="Sharpe")
    axes[1].scatter(-net.MDD_mean,net.CAGR_mean)
    for _,r in net.iterrows():
        axes[1].annotate(r.policy.split("_")[0],(-r.MDD_mean,r.CAGR_mean),fontsize=8)
    axes[1].set(title="Return vs drawdown",xlabel="Mean maximum drawdown magnitude",ylabel="Mean CAGR")
    fig.tight_layout();fig.savefig(src/"comparison.png",dpi=160);plt.close(fig)
    s=pd.read_csv(root/"Exp00"/"sensitivity.csv") if (root/"Exp00"/"sensitivity.csv").exists() else None
    if s is not None:
        fig,ax=plt.subplots(figsize=(7,4))
        for n,g in s.groupby("n_states"):
            ax.plot(g.cutoff,g.kl,"o-",label=str(n)+" bins")
        ax.set(xscale="log",yscale="log",xlabel="Truncation probability per tail",ylabel="KL(Q||P)",title="Sensitivity to support truncation")
        ax.legend();fig.tight_layout();fig.savefig(root/"Exp00"/"tail_sensitivity.png",dpi=160);plt.close(fig)
    rows=[]
    for _,r in net.sort_values("Sharpe_mean",ascending=False).iterrows():
        rows.append(f"| {r.policy} | {r.CAGR_mean:.2%} | {r.Sharpe_mean:.3f} | {r.MDD_mean:.2%} | {r.CVaR95_mean:.2%} | {r.Turnover_mean:.3f} |")
    best=net.loc[net.Sharpe_mean.idxmax()]
    dro=net[net.policy=="Exp07_DRO"].iloc[0]; dyn=net[net.policy=="Exp08_DynamicDRO"].iloc[0]
    mv=net[net.policy=="Exp01_MV"].iloc[0]; fixed=net[net.policy=="Exp09_FixedPartial"].iloc[0]
    partial=net[net.policy=="Exp09_DynamicPartial"].iloc[0]
    drows=weights[weights.radius.notna()] if "radius" in weights else pd.DataFrame()
    table="\n".join(rows)
    qtext=f"합성 옵션 {len(signals)}개 자산-시점 캘리브레이션 중 {int(signals.feasible.sum())}개 가격 제약 충족. 최대 선도가격 절대오차 {signals.forward_error.abs().max():.3g}, 최대 bid-ask 위반 {signals.max_spread_violation.max():.3g}."
    support=f"Exp00 KL 범위 {s.kl.min():.6f}~{s.kl.max():.6f} ({s.kl.max()/s.kl.min():.1f}배), {int(s.feasible.sum())}/{len(s)} 가격제약 충족." if s is not None else "Exp00 별도 실행 필요."
    text=f"""# GARCH Entropy Rebalancer — 1차 연구 종합

**합성 데이터 실험**. 실제 과거 옵션 체인이나 실제 수익률 백테스트로 해석하면 안 된다.
3개 위험자산, 무위험자산 3% 연속복리; {metrics.seed.nunique()}개 시드, 시드별 {daily.month.nunique()}개월, 756일 초기 학습 후
21거래일씩 순차 평가. 매수·매도 모두 거래비용 {cost:.2%}, 위험자산별 최대 45%.

## 추정 엔진
{qtext}
{support}
동일한 옵션 가격 제약을 충족해도 P의 상태공간 절단 방식에 따라 KL 값은 크게 변한다.
따라서 동적 위험회피 또는 DRO 반경에 원시 KL을 직접 쓰는 방법은 신중히 검증해야 한다.

## 정책 비교 (시드 평균)
| 정책 | CAGR | Sharpe | MDD | 일간 CVaR95 | 연환산 거래회전율 |
|---|---:|---:|---:|---:|---:|
{table}

## 결론
- 평균 Sharpe 최상: {best.policy} ({best.Sharpe_mean:.3f}). 본 합성 실험에서의 결과만 의미한다.
- 고정 반경 DRO는 MV 대비 평균 MDD {mv.MDD_mean:.2%} → {dro.MDD_mean:.2%},
  CAGR {mv.CAGR_mean:.2%} → {dro.CAGR_mean:.2%}. 하방 위험 감소와 수익 희생을 함께 봐야 한다.
- 동적 반경 DRO: CAGR {dyn.CAGR_mean:.2%}, Sharpe {dyn.Sharpe_mean:.3f}, MDD {dyn.MDD_mean:.2%}.
  고정 반경보다 모든 지표가 개선된 것은 아니다.
- 부분조정: 고정/동적 평균 회전율 {fixed.Turnover_mean:.3f}/{partial.Turnover_mean:.3f},
  Sharpe {fixed.Sharpe_mean:.3f}/{partial.Sharpe_mean:.3f}. 동적 조정 우위는 입증되지 않았다.
- 정확한 선도 제약 아래 Exp04는 기존 초과수익률 기준과 본질적으로 같다.
- 하방 Q/P 비율의 위험신호/보상신호 가설은 signal_associations.csv와 Exp05 양쪽 정책 결과로 비교했다.
  소규모 시드 실험으로 인과 또는 예측 유의성을 주장하지 않는다.
- 민감도 정책은 첫 시드에서만 수행했으므로 전체 시드 평균 순위에서 제외했다.
- DRO radius는 marginal KL 평균을 그대로 joint KL이라고 간주하지 않고 사전 정의한 함수로 매핑한다.

## 수치 검증
정책별 최적화 진단 {len(weights)}행 중 {int(weights.success.sum())}행 성공(동일 목표의 gross/net 중복 포함).
DRO 최대 반경 초과 {(drows.adversary_kl-drows.radius).max():.3g}, 최대 primal/dual 차이 {(drows.dual_bound-drows.worst_loss).abs().max():.3g}.
Exp00/Exp10 상세 보고서와 CSV 참조.

## 다음 검증
실제 시장 적용 전 P의 꼬리 모델(절단 vs tempered Student-t 등), 무조건부 고정 변동성/현금 비중 매칭과
DRO 비교, 더 많은 독립 시드·regime 및 t-copula/DCC-GARCH 비교,
시점별 실제 유럽형 옵션 체인 또는 조기행사 보정된 미국형 체인 수집과 유동성·bid-ask 제약.
Q는 미래 실제 확률이 아니고 KL은 예측오차가 아니다. 투자 주문 코드는 없다.
"""
    (root/"RESEARCH_SUMMARY.md").write_text(text,encoding="utf-8")

if __name__=="__main__":
    import sys
    export(Path(sys.argv[1] if len(sys.argv)>1 else "research_results"))


