# UMIX Rebalancer — Research Framework

## 1. 프로젝트 개요

UMIX는 시나리오 기반 효용 최적화로 목표 포트폴리오를 산출하고, 위험관리 및 실행 규칙을 적용해 포트폴리오 경로를 연구하는 프로젝트다.

이 저장소의 범위는 **연구 모델, 역사적 백테스트, 통계적 평가 및 재현 가능한 실험 산출물**이다. 브로커 API 연결이나 실제 주문 실행은 포함하지 않는다.

현재 연구 구조는 세 계층으로 구분한다.

1. **UMIX target engine**: Experiment 05의 rolling UMIX가 자산별 원시 목표 비중을 생성한다.
2. **Base adjustment and risk cap**: Experiment 09에서 채택한 partial adjustment \(\eta=0.10\)을 사용하고, Experiment 10의 12% Static Volatility Cap을 기준 위험관리 모델(M2)로 둔다.
3. **Risk-control overlay**: Experiment 14에서 검증한 Risk-Target Deadband(M8)를 M2와 비교한다.

현재 유력한 개선 후보는 **Exp14 M8 Risk-Target Deadband**다. 다만 M8은 연구상 유력 후보이지, 모든 시장·자산군에서 검증된 보편적 최적 모델은 아니다. M2는 계속 기준 모델로 보존한다.

---

## 2. 현재 대표 연구 모델

### 2.1 기초 UMIX 모델

기초 목표 비중은 Experiment 05의 rolling UMIX에서 생성한다. 대표 조정 정책은 Experiment 09에서 선택한 M2 fixed partial adjustment다.

\[
w_t^{base}=(1-\eta)w_{t-1}+\eta w_t^{UMIX},
\qquad \eta=0.10
\]

- `M7_Exp09_M2_Fixed_eta_0.10`: Exp05 rolling UMIX target에 Exp09의 \(\eta=0.10\) 조정을 적용한 기초 대표 모델.
- Exp09의 성과는 Exp09에서 사용한 공통 목표 비중 경로에 대한 결과다. 이를 Exp05 또는 Exp14의 성과로 혼동하지 않는다.
- Exp05/Exp09의 원본 구현은 후속 위험관리 실험에서 기초 엔진으로 재사용한다.

### 2.2 기준 위험관리 모델 M2

Experiment 10의 M2는 기초 UMIX 모델에 12% 연환산 변동성 상한을 적용한다.

\[
k_t^{M2}=\min\left(1,\frac{\sigma^*}{\hat\sigma_t}\right),
\qquad \sigma^*=12\%
\]

위험자산 노출은 필요할 때 축소하며, 남는 자금은 `BOXX_PROXY`에 배분한다. 레버리지는 사용하지 않는다.

### 2.3 Exp14 M8

현재 Exp14에서 선택된 M8은 다음 정책이다.

`M8_RiskTargetDeadband_delta_0.040_rho_0.50`

M2가 계산한 위험 스케일을 목표로 추적하되, 작은 회복 방향 조정은 Deadband 안에서 보류한다. 위험 축소는 즉시 반영한다.

- Deadband \(\delta=0.040\)
- Recovery speed \(\rho=0.50\)
- M2의 위험 스케일이 현재 스케일보다 낮으면 즉시 축소
- 목표 스케일로의 회복 차이가 Deadband 이하이면 현재 스케일 유지
- 회복 차이가 Deadband를 초과하면 목표를 향해 부분 회복

이 정책은 위험 임계값을 벗어날 때까지 회복을 지연시키는 기존 Threshold Hysteresis와 다르다. M8은 M2의 위험 목표 경로를 직접 추적하는 no-trade/deadband 계열의 제어 방식이다.

**현재 운용 연구 기준**
- 기준 모델: M2 Static Volatility Cap 12%
- 유력 개선 후보: Exp14 M8 Risk-Target Deadband
- M6 Static Cap: M8과 위험 수준을 맞춘 정적 비교군
- 실제 계좌 보유량이나 주문을 의미하지 않으며, 모두 연구용 목표 비중이다.

---

## 3. 연구 질문

핵심 연구 질문은 다음과 같다.

> Can a risk-target deadband reduce recurring portfolio turnover and transaction costs while preserving an equivalent realized-risk profile?

즉, M2와 동등한 위험 예산을 유지하면서 작은 목표 조정을 억제하면 반복 거래회전율과 거래비용을 줄일 수 있는가?

거래량이 낮아진 것만으로 성공이라고 판단하지 않는다. 위험자산 비중을 과도하게 줄여 거래가 감소한 경우와, 위험 수준을 유지하면서 불필요한 조정을 줄인 경우를 구분한다.

---

## 4. 실험 이력 및 핵심 결과

### Experiment 05 — UMIX target generation

- Rolling UMIX 효용 최적화로 목표 비중 생성.
- 부분 조정 계수별 포트폴리오 경로와 turnover 비교.
- Exp09에서 선택한 \(\eta=0.10\)을 기초 대표 조정 정책으로 채택.
- 대표 모델 이름: `M7_Exp09_M2_Fixed_eta_0.10`.

### Experiment 09 — Execution policy comparison

동일한 목표 비중 경로에서 Full Adjustment, Fixed Partial Adjustment, Fixed No-Trade 및 Turnover-Matched No-Trade를 비교했다.

10 bps 결과에서 M2 Fixed \(\eta=0.10\)은 M4 Turnover-Matched No-Trade보다 높은 CAGR과 Sharpe를 기록했다. M4의 OOS turnover는 M2보다 약 9% 높았고, paired bootstrap은 M4의 성과 우월성을 뒷받침하지 않았다.

결론: 낮은 고정 partial adjustment를 강한 기준선으로 유지하고, no-trade 방식의 추가 가치는 후속 실험에서 다시 검증한다.

### Experiment 10 — Static Volatility Cap

기초 UMIX에 15%, 12%, 10% 변동성 상한을 적용했다.

| 모델 | CAGR | Volatility | Sharpe | MDD | CVaR95 |
|---|---:|---:|---:|---:|---:|
| M0 Original | 13.97% | 15.24% | 0.935 | -32.12% | -2.26% |
| M1 Static 15% | 13.02% | 13.16% | 0.996 | -19.92% | -1.95% |
| M2 Static 12% | 11.88% | 11.79% | 1.011 | -18.50% | -1.74% |
| M3 Static 10% | 10.55% | 10.24% | 1.031 | -15.58% | -1.51% |

변동성 상한은 실현 변동성과 꼬리위험을 낮췄지만, 더 엄격한 상한은 CAGR을 낮추는 trade-off를 보였다. M2 12%를 후속 위험관리 연구의 기준 모델로 사용한다.

### Experiment 11 — Threshold Hysteresis

- 진입 기준 12%, 이탈 기준 10%.
- Protected / Recovery 상태 분리.
- 위험 축소는 즉시 적용하고 Recovery는 점진적으로 진행.

거래회전율 감소가 관찰됐지만 위험자산 노출도 함께 크게 감소했다. 따라서 히스테리시스 자체의 거래 효율 개선과 단순한 위험 축소 효과를 분리하지 못했다.

### Experiment 12 — Risk-Budget Upper-Bound Constrained Hysteresis

위험 상한 제약만으로 정책을 선택한 결과, 선택 정책의 위험자산 평균 비중이 M2보다 크게 낮아졌다. 거래비용도 감소했지만 동일 위험 수준에서의 효율 개선이라고 해석할 수 없었다.

핵심 교훈: 위험 상한만 두면 지나치게 보수적인 정책이 선택될 수 있다. 위험 예산을 단순히 넘지 않는 것뿐 아니라 기준 모델과의 위험 동등성을 확인해야 한다.

### Experiment 13 — Risk-Budget-Matched Hysteresis

RV63 평균과 P95에 양방향 ±5% 매칭을 적용하고 CVaR95 악화 상한을 두었다. 20개 Threshold Hysteresis 후보 중 적격 정책은 없었다.

- M7 적격 후보: 0개
- Static Cap 적격 후보: 존재
- OOS M6/M7 비교 및 Bootstrap: 정책 미선정으로 생성되지 않음

이는 기존 Threshold Hysteresis 구현이 평균 위험 노출을 충분히 회복하지 못했음을 보여준다. 가설 전체를 기각한 것은 아니지만, 해당 파라미터·상태전이 설계는 M2 대체 후보로 채택하지 않았다.

### Experiment 14 — Hysteresis Mechanism Re-design

Exp14는 두 제어 계열을 비교했다.

- M7: Threshold Hysteresis
- M8: Risk-Target Deadband

Calibration/OOS는 시간 순서대로 60%/40%로 분리했다. 위험 예산은 M2 대비 RV63 평균 ±5%, RV63 P95 ±5%, CVaR95 절대 손실 최대 5% 악화로 정의했다. 정책 선택은 Calibration에서만 수행하고 OOS에서는 동결했다.

**선정 결과**
- M6: `M6_StaticCap_11.75pct`
- M8: `M8_RiskTargetDeadband_delta_0.040_rho_0.50`
- Calibration: 2012-02-21 ~ 2021-01-12 (2,239 observations)
- OOS: 2021-01-13 ~ 2026-12-22 (1,493 observations)

**OOS 위험 및 성과**

| 지표 | M2 | M6 Static | M8 Deadband |
|---|---:|---:|---:|
| RV63 mean | 10.883% | 10.754% | 10.611% |
| RV63 P95 | 15.724% | 15.396% | 15.474% |
| CVaR95 | -1.573% | -1.553% | -1.535% |
| CAGR | 9.911% | 9.857% | 9.764% |
| Sharpe | 0.895 | 0.901 | 0.902 |
| Annualized volatility | 11.271% | 11.125% | 11.002% |
| MDD | -14.598% | -14.291% | -14.217% |

M6와 M8은 OOS에서 M2 대비 사전 위험 매칭 기준을 모두 통과했다. M8의 CAGR은 M6보다 약 0.0935%p 낮았으나, paired bootstrap 신뢰구간은 0을 포함했다. 따라서 M8의 수익률 열위가 통계적으로 확정됐다고 볼 수 없다.

**OOS 반복 거래회전율 및 비용**

| 지표 | M6 Static | M8 Deadband | M8 변화 |
|---|---:|---:|---:|
| Mean recurring weekly turnover | 3.571% | 3.113% | -12.8% |
| Total recurring one-way turnover | 11.033 | 9.619 | -12.8% |
| Recurring transaction cost | 110.33 bps | 96.19 bps | -14.14 bps |

OOS 최초 경계 진입 거래는 반복 turnover에서 분리한다. 최초 경계 turnover는 M6 1.330%, M8 1.573%였다. 따라서 위의 12.8% 감소는 최초 진입 거래를 제외한 반복 거래 기준이며, 총 운용비용을 해석할 때는 최초 진입 비용도 별도로 고려해야 한다.

**주간 turnover paired block bootstrap**

309 paired weeks, 5,000 repetitions.

| Block length | M8−M6 평균 주간 turnover 차이 | 95% CI |
|---:|---:|---:|
| 10주 | -0.4576%p | [-0.5888, -0.3327]%p |
| 20주 | -0.4576%p | [-0.6010, -0.3122]%p |
| 40주 | -0.4576%p | [-0.6147, -0.2847]%p |

세 블록 길이 모두 신뢰구간이 0 아래에 있어 반복 turnover 감소가 통계적으로 유의한 결과를 보였다. Bootstrap 표본에서 차이가 음수였던 비율은 100%였으나, 이는 5,000회 재표집에서 관측된 비율이지 실제 확률이 수학적으로 100%라는 뜻은 아니다.

**Exp14 판정**

Exp14는 현재까지의 연구 중 처음으로 다음 세 조건을 함께 만족하는 결과를 얻었다.

1. M8의 OOS 위험 프로파일이 M2 기준 위험 예산과 동등한 범위에 있음.
2. M8의 반복 주간 turnover가 M6보다 약 12.8% 낮음.
3. 반복 turnover 감소의 paired block bootstrap 95% 신뢰구간이 세 블록 길이 모두 0 아래에 있음.

따라서 M8은 유력한 개선 후보로 승격한다. 다만 선택된 Deadband \(\delta=0.040\)은 사전 탐색 범위의 상단 경계다. 더 넓은 범위에서의 안정성, 다른 시장 구간 및 다른 자산 universe에서의 일반화는 추가 검증이 필요하다.

**보고서 주의:** 현재 Exp14 산출물의 `oos_paired_block_bootstrap.csv` 비교 라벨은 `M7_minus_M6`로 기록되어 있을 수 있다. 선택 요약의 실제 모델이 `M8_RiskTargetDeadband...`인지 확인해 비교 대상을 명시해야 한다. 모델 라벨 불일치는 결과 해석 전에 정정한다.

---

## 5. 통계 및 위험 평가 원칙

- Calibration/OOS는 시간 순서를 보존해 분리한다.
- 정책 파라미터는 Calibration에서만 선정하고 OOS에서 재조정하지 않는다.
- 위험 동등성은 평균 위험자산 비중만으로 판단하지 않는다. RV63 평균, RV63 P95, CVaR95를 함께 사용한다.
- OOS 위험 매칭 결과는 사후 진단이며, 정책 재선정에 사용하지 않는다.
- 일별 성과 비교는 날짜별 paired moving-block bootstrap으로 평가한다.
- 거래회전율 차이는 주간 turnover 시계열을 별도로 paired block bootstrap한다.
- Bootstrap의 0.0000 또는 1.0000은 유한한 재표집 횟수에서 관측된 비율이다.
- 최초 OOS 경계 진입 거래와 반복 거래회전율을 분리해 보고한다.
- 거래비용은 one-way turnover × 비용 가정(bps)으로 계산한다. 결과 수익률이 이미 거래비용 차감 후라면 비용을 다시 차감하지 않는다.
- 위험 매칭 제약을 만족하는 후보가 없으면 `NO_FEASIBLE_POLICY`로 보고한다. 사후적으로 허용 오차를 넓혀 성공으로 바꾸지 않는다.

---

## 6. 실행 방법

### 6.1 프로젝트 파일

프로젝트 루트에 다음 파일을 둔다.

```text
project/
├── main_umix.py
├── umix_experiment_05.py
├── umix_experiment_10.py
├── umix_experiment_14.py
├── umix_exp02_adjusted_prices.csv
└── README.md
```

`umix_exp02_adjusted_prices.csv`에는 Exp10이 요구하는 가격 열이 있어야 한다.

- Exp05의 위험자산 목록
- `BIL`
- `BOXX`

Exp10은 이 조정가격 캐시에서 자산 수익률을 재구성한다. `main_umix.py`는 매 실행마다 Yahoo Finance에서 가격을 새로 내려받지 않는다. 가격 갱신이 필요하면 프로젝트의 데이터 갱신 절차를 먼저 실행하고, 사용한 데이터 기간을 기록한다.

### 6.2 설치

```powershell
uv add numpy pandas yfinance matplotlib
```

프로젝트의 Exp05/Exp10 코드가 요구하는 추가 패키지가 있다면 해당 환경에 설치한다.

### 6.3 실행

```powershell
uv run python main_umix.py
```

`main_umix.py`는 다음 순서로 동작한다.

1. Exp10의 조정가격 캐시를 읽어 수익률을 재구성한다.
2. Exp14 전체 후보군을 실행한다.
3. Calibration에서 M6/M8 위험 매칭 및 정책 선정을 수행한다.
4. 선택된 정책을 고정해 OOS 평가 및 Bootstrap을 수행한다.
5. 최신 리밸런싱 날짜의 선택된 M8 목표 비중을 출력한다.
6. M2, M6, M8의 OOS 성과·위험·turnover를 출력한다.

최신 실행에서 M8 Deadband가 선정되지 않으면 `main_umix.py`는 다른 정책을 M8이라고 잘못 표시하지 않고 오류를 발생시킨다. 이 경우 `calibration_hysteresis_selection.csv`와 `selected_policy_summary.csv`를 확인한다.

이 실행은 연구용 백테스트다. 브로커 API 연결, 계좌 조회, 주문 제출은 수행하지 않는다.

---

## 7. Exp14 산출물

기본 출력 폴더: `umix_exp14_results/`

| 파일 | 내용 |
|---|---|
| `selected_policy_summary.csv` | M6/M8 선정 결과, 파라미터, 기간 |
| `oos_model_metrics.csv` | M2/M6/M8 OOS 성과와 turnover |
| `oos_risk_match_diagnostics.csv` | OOS 위험 예산 매칭 진단 |
| `oos_paired_block_bootstrap.csv` | 일별 성과 차이 paired bootstrap |
| `oos_paired_turnover_bootstrap.csv` | 주간 turnover 차이 paired bootstrap |
| `turnover_costs.csv` | 리밸런싱별 turnover 및 추정 비용 |
| `risk_exposure.csv` | 위험 스케일, 위험자산 및 현금 비중 진단 |
| `target_weights.csv` | 각 모델의 리밸런싱 목표 비중 |
| `daily_returns_oos_comparison.csv` | OOS 일별 수익률 비교 |
| `realized_volatility_63.csv` | 63일 실현 변동성 경로 |
| `calibration_static_selection.csv` | Static Cap 후보의 Calibration 평가 |
| `calibration_hysteresis_selection.csv` | Threshold/Deadband 후보의 Calibration 평가 |
| `calibration_risk_turnover_frontier.png` | Calibration 위험-회전율 frontier |
| `oos_wealth_comparison.png` | 선택 모델 OOS 누적 자산 경로 |

---

## 8. 다음 연구 과제

1. **Deadband 상단 경계 확장:** Exp14의 \(\delta=0.040\)이 탐색 범위 상단에서 선택됐다. 사전에 정의한 새 실험으로 더 넓은 Deadband 영역의 위험 매칭과 turnover trade-off를 확인한다.
2. **Walk-forward 재검증:** 단일 60/40 split의 선택 결과가 다른 시점에서도 재현되는지 평가한다.
3. **시장 국면별 안정성:** 상승·하락·고변동성 구간별 turnover 감소와 위험 예산 유지 여부를 분석한다.
4. **비용 모형 개선:** bid-ask spread, 유동성, 주문 크기, 시장충격, 세금 및 환전 비용을 단계적으로 반영한다.
5. **자산 universe 일반화:** 현재 universe 외의 자산군에서도 M8의 효과가 유지되는지 확인한다.
6. **비교 라벨 및 재현성 감사:** 산출물의 모델 이름, 선택 요약, Bootstrap 비교 대상이 일치하는지 자동 검증한다.

M8은 현 단계의 유력 후보지만, 추가 검증 전까지 M2를 삭제하거나 기준 모델에서 제외하지 않는다.

---

## 9. 연구 범위 및 주요 소스

- `umix_experiment_05.py`: Rolling UMIX 목표 비중 생성 및 partial-adjustment 모델.
- `umix_experiment_10.py`: 12% Static Volatility Cap 및 조정가격 캐시 기반 수익률 구성.
- `umix_experiment_14.py`: Threshold Hysteresis와 Risk-Target Deadband 비교, Calibration/OOS 평가 및 Bootstrap.
- `main_umix.py`: Exp14 실행, M8 선정 확인, 최신 M8 연구 목표 비중과 OOS 결과 출력.
- `README.md`: 연구 질문, 실험 이력, 결과 및 재현 절차.

이 프로젝트는 연구·백테스트 전용이며 실제 증권 계좌 주문을 실행하지 않는다.
