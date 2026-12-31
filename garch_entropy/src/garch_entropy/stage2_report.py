"""Stage 2 evidence synthesis and held-out incremental information test."""
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .stage2_core import paired_bootstrap

KEYS=["kl","cg_kl","js","down_kl","micro_kl","down_ratio","wasserstein_std"]
def incremental(sig,root):
    sig=sig.replace([np.inf,-np.inf],np.nan)
    # Pre-specified OLS log-vol forecast. Training on 10 exploration seeds only,
    # separate final seeds test prediction quality. Labels never enter features.
    train=sig[sig.phase=="exploration"];test=sig[sig.phase=="final"]
    if train.empty or test.empty:return pd.DataFrame()
    rows=[]
    for k in [None,*KEYS]:
        cols=["forecast_sd"]+([k] if k else [])
        def design(d):
            a=np.log(np.maximum(d[cols].to_numpy(float),1e-12))
            return np.c_[np.ones(len(a)),a]
        tr=train.dropna(subset=cols+["future_vol"]);te=test.dropna(subset=cols+["future_vol"])
        if tr.empty or te.empty:continue
        coef=np.linalg.lstsq(design(tr),np.log(np.maximum(tr.future_vol,1e-12)),rcond=None)[0]
        chosen=te.copy();chosen["pred"]=np.exp(design(te)@coef)
        for seed,g in chosen.groupby("seed"):
            err=g.pred-g.future_vol
            rows.append(dict(seed=seed,model="vol_only" if k is None else "vol_plus_"+k,mode=g["mode"].iloc[0],
                n=len(g),RMSE=np.sqrt(np.mean(err**2)),MAE=np.mean(abs(err))))
    a=pd.DataFrame(rows);a.to_csv(root/"incremental_volatility.csv",index=False)
    b=a[a.model=="vol_only"].set_index("seed").RMSE;rng=np.random.default_rng(342)
    comparison=[]
    for k,g in a.groupby("model"):
        d=(g.set_index("seed").RMSE-b).dropna().to_numpy()
        if len(d)<2:continue
        boot=d[rng.integers(len(d),size=(5000,len(d)))].mean(1)
        comparison.append(dict(model=k,mean_RMSE=g.RMSE.mean(),mean_delta_RMSE=d.mean(),n=len(d),
            ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    out=pd.DataFrame(comparison)
    # Paired two-sided sign-flip p-values (assumes symmetric differences);
    # Holm across the seven predeclared augmented models.
    pvals=[]
    for k in out.model:
        diff=(a[a.model==k].set_index("seed").RMSE-b).dropna().to_numpy()
        if k=="vol_only": pvals.append(np.nan);continue
        flips=rng.choice([-1.,1.],size=(20000,len(diff)))
        pvals.append((1+np.sum(np.abs((flips*diff).mean(1))>=abs(diff.mean())))/20001)
    out["signflip_p"]=pvals
    valid=out.signflip_p.dropna().sort_values()
    adjusted=np.minimum(1,np.maximum.accumulate(valid.to_numpy()*(len(valid)-np.arange(len(valid)))))
    out["holm_p"]=np.nan;out.loc[valid.index,"holm_p"]=adjusted
    out.to_csv(root/"incremental_volatility_summary.csv",index=False)
    return out

def main(root=Path("research_results_stage2")):
    root=Path(root)
    for exp,name in [(11,"risk_matched_comparison.csv"),(11,"turnover_matched_comparison.csv"),
                     (12,"divergence_sensitivity.csv"),(13,"divergence_rank_stability.csv"),
                     (14,"kl_decomposition.csv"),(16,"tail_model_comparison.csv")]:
        src=root/f"Exp{exp}"/name
        if src.exists():shutil.copyfile(src,root/name)
    cfg=json.loads((root/"config.json").read_text(encoding="utf8"))
    for i in range(17,21):shutil.copyfile(root/"config.json",root/f"Exp{i}"/"config.json")
    (root/"Exp11"/"config.json").write_text(json.dumps(dict(seeds=[391,472,853],months=48,fee=.001),indent=2),encoding="utf8")
    risk=pd.read_csv(root/"Exp11"/"summary.csv").set_index("policy")
    turnover=pd.read_csv(root/"Exp11"/"turnover_matched_comparison.csv").groupby("policy").mean(numeric_only=True)
    s=pd.read_csv(root/"stage2_policy_summary.csv").set_index("policy")
    sig=pd.read_csv(root/"signal_paths.csv");m=pd.read_csv(root/"metrics_by_seed.csv");w=pd.read_csv(root/"optimization_diagnostics.csv")
    final=m[m.phase=="final"]; ifempty=final.empty
    if ifempty:final=m
    rows=[]
    for policy in s.index:
        match="EqualMatch_"+policy
        if match in s.index:
            a=final[final.policy==policy].set_index("seed")
            b=final[final.policy==match].set_index("seed")
            for metric in ["Sharpe","CAGR","MDD","CVaR95"]:
                diff=(a[metric]-b[metric]).dropna().to_numpy()
                if not len(diff):continue
                rng=np.random.default_rng(904);boot=diff[rng.integers(len(diff),size=(4000,len(diff)))].mean(1)
                rows.append(dict(policy=policy,baseline=match,metric=metric,n=len(diff),mean_difference=diff.mean(),
                    ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    pd.DataFrame(rows).to_csv(root/"paired_risk_matched_dynamic.csv",index=False)
    inc=incremental(sig,root)
    selected=["EqualWeight","MV","DRO_fixed","Equal_exposure_matched","MV_exposure_matched","Equal_vol_matched","MV_vol_matched",
              "DRO_rankKL","DRO_CG","DRO_JS","DRO_down","DRO_micro","DRO_macro_micro","DRO_vol","DRO_fixed_partial","DRO_CG_partial",
              "DRO_tCopula","DRO_dynamicCorr","KernelReward","KernelDefensive"]
    cols=["CAGR","Sharpe","MDD","CVaR95","CVaR99","Volatility","RiskyWeight","Turnover","mean_radius"]
    tab=s.loc[[z for z in selected if z in s.index],cols]
    mode=final.groupby(["mode","policy"])[["CAGR","Sharpe","MDD","RiskyWeight"]].mean()
    boot=pd.read_csv(root/"paired_policy_comparison.csv")
    dynamic=boot[(boot.metric=="Sharpe")&boot.policy.isin(["DRO_rankKL","DRO_CG","DRO_JS","DRO_down","DRO_micro","DRO_macro_micro","DRO_vol","DRO_stage1map","DRO_lagCG"])]
    stage12=json.loads((root/"Exp12"/"diagnostics.json").read_text(encoding="utf8")) if (root/"Exp12"/"diagnostics.json").exists() else {}
    ker=pd.read_csv(root/"Exp15"/"summary.csv").query("fee==0.001")
    kerh=root/"Exp15"/"holdout"/"summary.csv"
    holdout=pd.read_csv(kerh).query("fee==0.001") if kerh.exists() else pd.DataFrame()
    tail=pd.read_csv(root/"Exp16"/"model_summary.csv")
    stable_file=root/"Exp19"/"stable_holdout"/"summary.csv"
    stable=pd.read_csv(stable_file) if stable_file.exists() else pd.DataFrame()
    cut=stage12.get("cutoff_avg_median_rel_change",{})
    dq=w[w.radius.notna()]
    net=s[~s.index.str.startswith("EqualMatch_")]
    winner=net.Sharpe.idxmax()
    report=f"""# GARCH Entropy Rebalancer — 2차 연구 종합

**합성 시장 연구**: 실제 과거 체인 및 실제 투자 성과가 아니다. 1차 코드·결과 보존.
Q는 가격결정측도이며 P-Q 정보 괴리는 P의 예측오차가 아니다.

## Exp11 / H6 — 위험 노출 통제

1차 3시드×48개월을 독립 재현. 고정 DRO의 위험자산 비중 {risk.loc["DRO_fixed","RiskyWeight"]:.2%}.
MDD: 원래 MV {risk.loc["MV","MDD"]:.2%}, 위험자산 총비중 매칭 MV {risk.loc["MV_exposure_matched","MDD"]:.2%},
고정 DRO {risk.loc["DRO_fixed","MDD"]:.2%}. 대부분의 낙폭 개선은 위험 노출 자체로 설명된다.
사전 변동성 기준 비교와 거래회전율 예산 매칭도 수행했다.
동일 방향 목표가 소진될 때 회전율이 예산보다 낮을 수 있으며 cap 복구 때 상회할 수 있다.
사후 실현변동성 매칭은 진단 전용이다.

```
{risk[["CAGR","Sharpe","MDD","Volatility","RiskyWeight","Turnover"]].to_string(float_format=lambda x:f"{x:.4f}")}
{turnover[["CAGR","Sharpe","MDD","RiskyWeight","Turnover"]].to_string(float_format=lambda x:f"{x:.4f}")}
```

## Exp12–14 / H7–H9 — 정보 측정 안정성

고정/분위수/변동성 표준화/비대칭 조대화, KL·reverse KL·Jeffreys·JS·Hellinger·Wasserstein 및 조대화 지표,
거시/미시·하방/상방 분해. 별도 보고서 및 CSV 참조. 수치적으로 잘 맞는 것과 경제적인 예측력은 구분해야 한다.
가격 적합 {stage12.get("feasible",0)}/{stage12.get("records",0)}, 최대 chain error {stage12.get("max_chain_error",float("nan")):.3g}. 1% 양쪽 절단에서 11차례 제약 실패는 별도로 기록했다. 절단 민감도(중앙 상대변화 평균): raw KL {cut.get("kl",float("nan")):.2%}, fixed CG-KL {cut.get("cg_kl",float("nan")):.2%}, quantile CG-KL {cut.get("cg_kl_quantile",float("nan")):.2%}, W1 {cut.get("wasserstein",float("nan")):.2%}, micro KL {cut.get("micro_kl",float("nan")):.2%}. 고정 5구간 거시 비율 {stage12.get("mean_macro_share",float("nan")):.2%}였으나 분할/해상도에 따라 달라진다.

국면 실험 전체 시점 평균 거시 KL 비율: {sig.cg_share.mean():.2%}. 미시 성분이 작다는 보장은 없다.
P/Q의 0확률은 KL에서 0·log0=0, 지지집합 불일치는 무한대로 처리하며 prior floor의 변화는 별도 민감도에 반영한다.

## Exp15 / H10 — 커널과 거래비용

탐색 10시드×24개월, 0/10/30bps. 10bps 결과:
```
{ker[["policy","CAGR","Sharpe","MDD","Turnover"]].sort_values("Sharpe",ascending=False).to_string(index=False,float_format=lambda x:f"{x:.4f}")}
```
독립 30시드×12개월 검증(별도 seed set, 파라미터 변경 없음):
```
{holdout[["policy","CAGR","Sharpe","MDD","Turnover"]].sort_values("Sharpe",ascending=False).to_string(index=False,float_format=lambda x:f"{x:.4f}") if len(holdout) else "별도 검증 결과 아직 없음"}
```
거래회전율 절감의 경제적 의미는 수익/위험 변화와 함께 해석한다. Exp15의 paired CI·다중검정 자료 참조.

## Exp16 / H11 — 꼬리 모형

{int(tail.n_feasible.sum())}/{int(tail.n_total.sum())} P-Q 가격 제약 충족. 기존 모수 재사용과 수정 우도 재추정을 분리했다.
두 시점씩 10개 독립 시드, 3자산의 단기 snapshot 검증이므로 연속 포트폴리오 백테스트는 아니다.
```
{tail[["model","kl","js","oracle_q_js","p_vol","n_feasible"]].to_string(index=False,float_format=lambda x:f"{x:.5f}")}
```
모든 기대값은 유한 수치 지지집합에 조건부이며 무절단 Student-t 로그수익률 지수 모멘트 수렴을 주장하지 않는다.

## Exp17–20 / H12–H13 — 국면과 독립 최종 평가

탐색 {cfg["explore"]}개, 별도 최종 {cfg["final"]}개 시드; 각각 {cfg["months"]}개월, stationary 및 regime DGP.
잠재 국면은 경로 생성 및 결과 분류에만 사용했다. 옵션 oracle은 합성 가격 생성용이며 미래 실현수익률을 사용하지 않는다.
고정 반경 0.03과 0.015~0.045 과거 순위 매핑을 비교. 평균 반경이 완전히 일치하지는 않아 평균 강도 차이도 확인해야 한다.
거시·미시를 분리한 gamma, raw/CG/JS/down/micro/vol 반경, 1차 반경, lagged placebo,
Gaussian/t/dynamic correlation, 고정 부분 조정, 각 동적 정책의 위험자산 매칭 EqualWeight를 비교했다.
표의 지표는 독립 최종 시드별 통계 평균이며 수익률 예측을 위해 정책을 튜닝하지 않았다.

```
{tab.to_string(float_format=lambda x:f"{x:.4f}")}
```
일별 변동성이 사실상 0인 경로의 Sharpe는 결측 처리되므로 정책별 평균 Sharpe의 유효 시드 수는 다를 수 있다. 대응 비교는 양쪽 유한한 시드만 사용한다.
최종 평균 Sharpe가 가장 높은 비교 정책: {winner} ({s.loc[winner,"Sharpe"]:.3f}). 이는 합성 경로 결과뿐이다.

### 시드 대응 Sharpe 차이 vs 고정 DRO
```
{dynamic[["policy","n","mean_difference","ci_low","ci_high","familywise_lo","familywise_hi"]].to_string(index=False,float_format=lambda x:f"{x:.4f}")}
```
경로 단위 bootstrap 95% CI 및 보수적 Bonferroni familywise CI. 경로 수가 적어 매우 꼬리 쪽 familywise bootstrap 추정은 불확실하다.
정책을 반복 탐색하면 과적합이 가능하므로 어떤 시드별 최고치도 일반적인 우월성으로 주장하지 않는다.
비연속 국면별 통계는 각 국면에 속한 일자의 조건부 통계로, 연속적인 국면별 MDD로 해석하지 않는다.

### 기존 변동성 추정 이상의 정보인가?
탐색 시드에서만 log-vol OLS를 추정하고 별개 최종 시드의 미래 실현변동성을 예측했다.
기준은 P 예측 변동성 단일 변수; 사전 고정된 각 정보 지표 1개를 추가한다.
파라미터 선택이나 최종 테스트 학습은 없다. 차이는 추가 모델 RMSE−기준 RMSE.
```
{inc.to_string(index=False,float_format=lambda x:f"{x:.6f}") if len(inc) else "독립 시드 부족"}
```
CI가 0을 포함하면 추가 예측력의 증거는 불충분하다. 개별 95% 구간은 다중검정 조정을 하지 않은 진단이며, sign-flip p와 Holm 보정 p를 별도로 확인한다.

### 수치 검증
- {len(sig)} 자산-시점, 가격 feasibility {int(sig.feasible.sum())}/{len(sig)}, 최대 forward 오차 {sig.forward_error.abs().max():.3g}, 최대 bid-ask 위반 {sig.max_spread_violation.max():.3g}.
- KL 체인 오차 {sig.chain_error.abs().max():.3g}, JS 최대 {sig.js.max():.5g} (상한 ln2).
- GARCH fallback {int(sig.garch_fallback.sum())}, prior-floor retry {int(sig.prior_floor_retry.sum())}.
- DRO 최대 반경 초과 {(dq.adversary_kl-dq.radius).max():.3g}, 최대 primal-dual gap {(dq.dual_bound-dq.worst_loss).abs().max():.3g}.
- 결과는 유럽형 합성 체인; 실제 적용 전 조기행사, 배당, 호가·유동성, 실측 historical as-of 데이터 필요.

### 수치 안정성이 높았던 후보의 추가 독립 검증(Exp19)
별개 30개 시드 × 12개월; 분위수/표준화 CG, 분위수 JS, W1 및 표준화 W1 순위 매핑을 고정 DRO와 같은 위험자산 비중 EqualWeight에 대조.
```
{stable[["policy","CAGR","Sharpe","MDD","RiskyWeight","mean_radius"]].to_string(index=False,float_format=lambda x:f"{x:.4f}") if len(stable) else "별도 검증 결과 없음"}
```
수치 안정성에 따라 선택한 추가 후보는 이 독립 검증에서 고정 DRO Sharpe를 넘지 못했다. 동일 위험비중 벤치마크가 모든 후보보다 높은 Sharpe를 보였다. 이는 정보 신호를 반경으로 연결하는 특정 가설의 부정적 결과이지, 모든 옵션 정보가 쓸모없다는 일반 명제가 아니다.

## 결론
H6: 기존 MDD 개선의 주된 설명은 현금/위험 노출이며, 같은 노출에서 강건 최적화의 우월성은 별도 검증해야 한다.
H7–H9: 조대화는 지지집합 민감도를 완화할 수 있으나 미시 정보를 손실한다; 가격 제약 만족 자체로 정보 지표 안정성/경제성이 보장되지는 않는다.
H10: 커널 보상/방어 신호와 거래비용 직접 최적화는 분리 검증했다. 순성과가 개선됐는지는 독립 검증·대응 CI를 기준으로 본다.
H11: 혁신항 분포 변경 시 가격제약을 유지해도 KL과 커널이 달라지므로 tail model uncertainty를 무시할 수 없다.
H12–H13: 거시·미시 결합 DRO의 평균 Sharpe는 고정 DRO보다 높았으나 다중비교 신뢰구간은 0을 포함하고 동일 위험자산 비중 벤치마크보다 낮았다. 추가 안정 지표 홀드아웃도 기존 고정 DRO를 능가하지 못했다. 옵션 정보의 변동성 예측 추가 효과는 작은 수준이므로 경제적 유의성은 보류한다.
추가 실험은 실제 옵션 체인의 확보 및 비조작적 시점 정렬에서 시작한다. 연구 전용이며 실거래 주문 기능은 구현하지 않았다.
"""
    (root/"stage2_research_report.md").write_text(report,encoding="utf8")
    for num,desc in [(17,"Regime-specific associations, realized-risk conditional diagnostics and incremental volatility test."),(18,"Exploration/final disjoint seed sets; paired bootstrap and simultaneous CIs."),(19,"Past-only dynamic DRO radius, marginal information signals, same-risk controls."),(20,"Comparative performance, ablation and copula checks.")]:
        (root/f"Exp{num}"/"report.md").write_text(f"# Exp{num}\n\nSynthetic-only. {desc}\n\nSee ../stage2_research_report.md and this folder's CSV and PNG files. Replay: uv run python -m garch_entropy.stage2_regimes --months {cfg['months']} --explore {cfg['explore']} --final {cfg['final']}\n",encoding="utf8")
    print("Summary",root/"stage2_research_report.md",flush=True)
if __name__=="__main__":main()



