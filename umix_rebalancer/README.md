# UMIX Rebalancer

## 프로젝트 개요

UMIX는 시나리오 기반 효용 최적화로 목표 포트폴리오를 산출하고, 목표 비중을 시간에 걸쳐 조정하는 동학을 연구하는 프로젝트다. 이 저장소의 범위는 **연구 모델, 백테스트, 통계적 평가 및 재현 가능한 실험 산출물**이다. 브로커 API 연결이나 실제 주문 실행 프레임워크는 연구 범위에 포함하지 않는다.

이 문서는 Experiment 05의 UMIX 목표 비중·관성 모델과 Experiment 09의 실행 정책 비교를 연결한다. 프로젝트의 대표 모델은 **Experiment 05의 M0_Rolling_UMIX 목표 비중 생성 + Experiment 09에서 선정한 M2 고정 부분 조정(η=0.10)** 조합이며, Experiment 05에서는 `M7_Exp09_M2_Fixed_eta_0.10`으로 구현한다. Exp 09에서 관찰된 성과는 해당 실험의 공통 목표 비중 경로에 대한 결과이므로, Exp 05의 M7 성과로 간주하지 않는다. 대표 조합의 Exp 05 성과는 M7을 포함한 Exp 05 백테스트를 실행해 별도로 확인한다.

---


## 대표 모델: Rolling UMIX + Experiment 09 M2

Experiment 05는 UMIX 효용 선택으로 원시 목표 비중을 산출하고 관성 계수 η를 적용해 실제 포트폴리오 경로를 시뮬레이션한다. Experiment 09는 Experiment 06에서 생성한 공통 목표 비중 경로를 고정한 상태에서 실행 정책만 비교했으며, 그 비교에서 M2(η=0.10)를 기준 정책으로 선택했다.

따라서 연구의 대표 모델은 다음과 같이 정의한다.

- `M7_Exp09_M2_Fixed_eta_0.10`: Experiment 05의 rolling UMIX 목표 비중에 Experiment 09 M2의 고정 η=0.10을 적용하는 연구 비교군.
- 매 리밸런싱 시점의 원시 UMIX 선택 비중을 `w_umix`, 직전 보유 비중을 `w_current`라 하면:

  ```text
  w_M7 = 0.90 * w_current + 0.10 * w_umix
  ```

- 초기 현금 상태에서 첫 투자 시점은 기존 Experiment 05 모델들과 동일하게 최초 목표 포트폴리오에 진입한다. 이후 리밸런싱부터 10% 부분 조정을 적용한다.
- 거래비용, 자산 수익률에 따른 비중 drift, 평가 기간 및 시나리오 생성은 Experiment 05의 기존 공통 규칙을 유지한다.

**성과 해석:** Experiment 09의 OOS 성과(예: 10 bps CAGR 11.42%)는 Exp 09의 공통 목표 비중 경로에 대한 결과다. 이를 Exp 05의 M7 성과로 옮겨 적을 수 없다. M7의 CAGR, Sharpe, turnover 등은 Experiment 05를 재실행해 산출한다. M0은 UMIX 원시 목표 비중 생성 기준 모델이며, M7은 그 목표에 Exp 09에서 선정한 조정 정책을 결합한 프로젝트 대표 모델이다.

---

## 1. 연구 질문과 문제 설정

최적화 엔진은 매 리밸런싱 시점마다 현재 보유 비중과 다른 목표 비중을 제시할 수 있다. 그러나 목표 비중을 매번 전부 따라가면 다음 문제가 생긴다.

- 목표 비중이 조금만 바뀌어도 반복적으로 거래하게 된다.
- 잦은 거래는 수수료와 스프레드 등 거래비용을 누적시킨다.
- 추정 오차나 단기 잡음에 민감하게 반응하면 포트폴리오가 불필요하게 흔들릴 수 있다.

이를 완화하는 대표적인 방법이 **partial adjustment**와 **no-trade region**이다.

Partial adjustment는 현재 보유 비중에서 목표 비중으로 한 번에 이동하지 않고 일부만 이동한다.

```text
w_new = (1 - eta) * w_current + eta * w_target
0 <= eta <= 1
```

- `eta = 1`: 목표 비중으로 전량 조정
- `eta = 0.25`: 목표 비중과의 차이 중 25%만 조정
- `eta = 0.10`: 목표 비중과의 차이 중 10%만 조정

No-trade region은 목표 비중과 현재 비중 사이의 거리가 임계값 이하라면 거래하지 않고, 임계값을 초과한 부분만 조정하는 방식이다. 이번 실험에서는 비중 차이의 총변동거리(total variation)를 기준으로 거래 여부를 결정한다.

핵심 연구 질문은 다음과 같다.

> No-trade region이 단순히 거래량을 줄이는 것을 넘어, 동일한 수준의 turnover를 갖는 partial-adjustment 정책보다 추가적인 성과를 제공하는가?

따라서 거래량이 서로 다른 정책의 수익률만 비교하지 않고, **거래량을 맞춘 비교군**을 별도로 구성한다.

---

## 2. 연구 파이프라인

Experiment 09는 앞선 Experiment 06에서 생성한 수익률 및 목표 비중 시계열을 입력으로 사용한다.

```text
시장 가격 데이터
      │
      ▼
수익률 데이터 및 UMIX 목표 비중 생성
(Experiment 06 산출물)
      │
      ├── experiment06_input_returns.csv
      └── common_target_weights.csv
      │
      ▼
Experiment 09: 실행 규칙 비교
      │
      ├── Full adjustment
      ├── Fixed partial adjustment
      ├── Fixed no-trade threshold
      └── Walk-forward turnover-matched no-trade
      │
      ▼
거래비용별 OOS 성과 평가
      │
      ├── CAGR / Sharpe / Sortino
      ├── MDD / CVaR
      ├── Turnover 및 추정 거래비용
      └── Paired moving-block bootstrap
      │
      ▼
결과 CSV 및 그래프
```

Experiment 09는 목표 비중을 새로 최적화하는 실험이 아니다. Experiment 06에서 주어진 동일한 목표 비중 경로를 각 실행 정책에 적용하여 **실행 규칙 자체의 차이**를 비교한다.

---

## 3. Experiment 09 설계

### 3.1 비교 정책

| 모델 | 실행 규칙 | 목적 |
|---|---|---|
| M0 Full Adjustment | `eta=1.00` | 목표 비중을 전부 따라가는 기준선 |
| M1 Fixed Partial Adjustment | `eta=0.25` | 중간 수준의 부분 조정 기준선 |
| M2 Fixed Partial Adjustment | `eta=0.10` | 낮은 turnover의 핵심 비교 기준선 |
| M3 Fixed No-Trade | 사전 지정 `delta=0.01` | 고정 임계값 방식의 성능 확인 |
| M4 Turnover-Matched No-Trade | 학습 구간에서 M2의 turnover에 맞춰 `delta`를 보정 | No-trade 규칙의 추가 효과 검증 |

M4의 임계값은 수익률을 최대화하도록 선택하지 않는다. 각 학습 구간에서 M2(`eta=0.10`)의 평균 one-way turnover를 재현하도록 보정한다. 따라서 M4와 M2의 비교는 거래량 차이로 인한 효과를 줄이고, 실행 규칙의 차이를 살펴보려는 설계다.

### 3.2 Walk-forward 검증

- 학습 구간: 756 거래일
- 테스트 구간: 126 거래일
- 검증 폴드: 24개
- 각 폴드에서 학습 구간으로 `delta`를 보정한 뒤, 다음 테스트 구간에 적용
- OOS 전체 구간은 2015-02-23부터 2026-12-21까지이며, 저장된 fold 표 기준 2,977 거래일

각 테스트 구간의 임계값은 해당 테스트 구간의 미래 수익률을 사용하지 않고 직전 학습 구간에서만 선택한다. 테스트 구간이 끝나면 다음 학습 창으로 이동해 다시 보정한다.

### 3.3 거래비용 민감도

거래비용은 0, 5, 10, 20, 30 bps를 적용했다. 주요 통계 비교는 사전에 지정한 **10 bps**를 기준으로 한다.

### 3.4 거래 및 수익률 계산 규칙

모든 정책에 동일한 실행 관례를 적용했다.

1. 주간 리밸런싱 시점에 목표 비중을 적용한다.
2. one-way turnover는 다음과 같이 계산한다.

   ```text
   TO_t = 0.5 * sum_i(abs(w_new[i,t] - w_current[i,t]))
   ```
3. 리밸런싱 시점에 거래비용을 한 번 차감한다.
4. 주간 블록 안에서는 자산 수익률에 따라 보유 비중이 자연스럽게 drift한다.
5. OOS 시작 시점의 초기 자본은 현금으로 두어 모든 정책이 동일한 초기 상태에서 출발한다.

이 공통 규칙은 정책별 비교가 서로 다른 비용 계산 방식이나 초기 보유 상태 때문에 왜곡되는 것을 방지하기 위한 것이다.

### 3.5 통계적 비교

10 bps에서 M4와 M2의 일별 수익률을 날짜별로 짝지어 로그수익률 차이를 계산하고, moving-block bootstrap으로 불확실성을 평가했다.

- 비교: M4 Turnover-Matched No-Trade − M2 Fixed `eta=0.10`
- 블록 길이: 10, 20, 40 거래일
- 반복 횟수: 각 블록 길이별 5,000회
- 관심 값: 연율화 로그수익률 차이, 95% 신뢰구간, 차이가 양수일 확률

시계열 수익률의 자기상관과 군집적 변동성을 고려하기 위해 일별 관측치를 독립적으로 재표집하지 않고 연속 블록 단위로 재표집한다.

---

## 4. Experiment 09 결과

### 4.1 핵심 결과: 거래비용 10 bps

| 지표 | M2 Fixed `eta=0.10` | M4 Turnover-Matched No-Trade |
|---|---:|---:|
| CAGR | **11.42%** | 10.93% |
| Sharpe (무위험수익률 0 가정) | **0.771** | 0.752 |
| 연율화 변동성 | 15.62% | **15.37%** |
| 최대 낙폭(MDD) | **-32.28%** | -32.41% |
| CVaR 95% | -2.35% | **-2.32%** |
| 평균 주간 one-way turnover | **2.681%** | 2.924% |
| 누적 one-way turnover | **16.570** | 18.067 |
| 리밸런싱 횟수 | 618 | 618 |

CAGR과 Sharpe는 M2가 더 높았다. M4는 연율화 변동성과 CVaR에서 소폭 낮은 값을 보였지만, MDD는 M2보다 근소하게 나빴다. 따라서 M4가 전반적인 위험조정 성과에서 M2를 앞섰다고 말하기 어렵다.

특히 M4의 OOS 평균 turnover는 M2보다 약 9.0% 높다. 학습 구간에서 turnover를 맞췄더라도 테스트 구간에서 완전히 같은 turnover가 보장되지는 않는다는 점이 확인된다.

### 4.2 거래비용 민감도: CAGR

| 거래비용 | M2 Fixed `eta=0.10` | M4 Turnover-Matched No-Trade |
|---:|---:|---:|
| 0 bps | 11.57% | 11.10% |
| 5 bps | 11.49% | 11.01% |
| 10 bps | 11.42% | 10.93% |
| 20 bps | 11.26% | 10.76% |
| 30 bps | 11.10% | 10.59% |

확인된 모든 거래비용 수준에서 M2의 CAGR이 M4보다 높았다. 거래비용이 커질수록 두 정책의 CAGR은 모두 하락했으며, 이 실험에서는 turnover-matched no-trade가 낮은 고정 eta보다 거래비용에 더 강한 성과를 보이지 않았다.

### 4.3 Turnover matching 진단

- OOS M2 평균 one-way turnover: 2.681%
- OOS M4 평균 one-way turnover: 2.924%
- 상대적 평균 turnover 차이: 약 +9.04%
- 누적 turnover 차이: M4가 약 1.497 높음
- 학습 폴드별 최대 turnover matching 오차: 약 1.38%

학습 구간에서는 M2의 turnover를 비교적 정밀하게 맞췄지만, OOS에서는 시장 경로와 목표 비중 변화가 달라지면서 차이가 커졌다. 즉, 학습 구간에서 turnover를 일치시킨 것이 OOS turnover의 완전한 일치를 의미하지는 않는다.

### 4.4 Paired moving-block bootstrap

10 bps에서 M4−M2의 연율화 로그수익률 차이는 세 블록 길이 모두 **-0.004407**이었다.

| 블록 길이 | 95% 신뢰구간 | 양의 차이일 bootstrap 비율 |
|---:|---:|---:|
| 10일 | [-0.013862, 0.004373] | 0.845 |
| 20일 | [-0.014433, 0.005057] | 0.828 |
| 40일 | [-0.015203, 0.004978] | 0.828 |

세 신뢰구간 모두 0을 포함한다. 따라서 M4가 M2보다 우월하다는 통계적 근거는 확인되지 않았다. 관측된 차이의 방향은 오히려 M2에 유리하지만, 이 결과만으로 M2의 통계적 우월성이 확정되었다고 해석해서도 안 된다.

---

## 5. 결론 및 해석

### 결론 1 — 작은 고정 eta만으로도 거래량을 크게 줄일 수 있다

M0의 평균 one-way turnover는 27.07%였지만, M2(`eta=0.10`)는 2.68%였다. 목표 비중으로 전량 이동하는 방식보다 거래량을 크게 낮추면서도 이번 OOS 구간에서 더 높은 CAGR과 Sharpe를 기록했다.

### 결론 2 — No-trade region의 추가적인 성과 개선은 입증되지 않았다

거래량 차이를 통제하기 위해 M4의 임계값을 walk-forward 방식으로 보정했지만, OOS 성과는 M2보다 낮았다. Paired bootstrap에서도 M4의 우월성을 뒷받침하는 결과는 나오지 않았다.

따라서 이번 실험의 핵심 결론은 **no-trade region이 partial adjustment보다 본질적으로 우월하다는 가설을 지지하지 않는다**는 것이다. 적어도 현재의 목표 비중 경로, 임계값 정의, 보정 방식 및 표본 구간에서는 낮은 고정 eta가 더 단순하고 경쟁력 있는 실행 규칙이었다.

### 결론 3 — 거래량 통제는 학습 구간과 OOS 구간을 구분해서 평가해야 한다

학습 구간의 turnover matching 오차는 작았지만 OOS에서는 M4의 turnover가 M2보다 약 9% 높았다. 따라서 정책 간 성과 비교에서 학습 구간의 turnover 일치만 제시해서는 부족하다. OOS turnover 차이도 반드시 함께 보고해야 한다.

### 실무적 시사점

현재 실험 결과만 놓고 보면, 복잡한 no-trade threshold를 추가하기보다 `eta=0.10`과 같은 낮은 고정 partial-adjustment를 기본 기준선으로 유지하는 편이 합리적이다. 다만 이는 과거 표본에 대한 실험 결과이지 미래 성과의 보장이 아니다. 실제 적용 전에는 다른 목표 비중 생성 방식, 더 다양한 시장 구간, 세금·스프레드·최소 주문 단위 등을 포함한 추가 검증이 필요하다.

---

## 6. 한계와 다음 실험 과제

1. **목표 비중 경로 의존성**: Experiment 09는 Experiment 06의 공통 목표 비중을 입력으로 사용한다. 다른 최적화 엔진이나 자산군에서도 같은 결과가 나오는지는 확인되지 않았다.
2. **거래비용 모형의 단순화**: bps 기반 비용은 실제 bid-ask spread, 시장충격, 주문 크기, 유동성, 세금 및 환전 비용을 완전히 반영하지 않는다.
3. **OOS turnover mismatch**: 학습 구간에서 turnover를 맞춰도 OOS turnover는 달라질 수 있다. 다음 단계에서는 OOS turnover를 더 엄격히 통제하는 설계나 비용-성과 곡선 비교가 유용하다.
4. **임계값의 경제적 의미**: `delta`는 목표 비중과 현재 비중의 잔여 총변동거리 기준이다. 이를 주문 금액, 최소 주문 단위 또는 자산별 유동성에 연계하는 것은 별도 연구가 필요하다.
5. **표본 외 일반화**: 24개 walk-forward fold를 사용했지만, 하나의 자산 universe와 하나의 목표 비중 생성 절차에 기반한다. 다른 universe와 기간에서 재현성을 확인해야 한다.

후속 실험은 낮은 고정 eta를 강한 기준선으로 유지하고, no-trade region이 실제 주문 제약이나 자산별 거래비용이 존재하는 상황에서 추가 가치를 제공하는지 검증하는 방향이 적절하다.

---

## 7. 재현 및 산출물

### Experiment 09 입력

기본 설정은 다음 입력 파일을 사용한다.

```text
umix_exp06_results/
├── experiment06_input_returns.csv
└── common_target_weights.csv
```

### Experiment 09 출력

실행 결과는 `umix_exp09_results/`에 저장된다. 주요 파일은 다음과 같다.

| 파일 | 내용 |
|---|---|
| `walk_forward_folds.csv` | 학습/테스트 구간 정의 |
| `delta_calibration_candidates.csv` | 폴드별 임계값 후보와 turnover matching 오차 |
| `turnover_matched_delta_history.csv` | 폴드별 최종 선택 임계값 이력 |
| `oos_model_metrics.csv` | 모델·거래비용별 OOS 성과 및 turnover 지표 |
| `oos_daily_returns_*.csv` | 거래비용별 일별 OOS 수익률 |
| `oos_wealth_paths_*.csv` | 거래비용별 누적 자산 경로 |
| `turnover_match_diagnostics.csv` | M2와 M4의 OOS turnover 비교 |
| `primary_paired_block_bootstrap.csv` | 10 bps 핵심 비교의 paired bootstrap 결과 |
| `paired_model_comparisons.csv` | 비용 수준별 기준 모델과의 비교 |

Experiment 09 스크립트의 설정값, 입력 파일명 및 출력 디렉터리는 `umix_experiment_09_revised.py`의 `Config`에서 관리한다. 프로젝트에 저장된 실제 스크립트 파일명과 위치에 맞춰 실행 경로를 지정한다.

### Experiment 05 실행 및 현재 UMIX 목표 비중 확인

프로젝트 루트에서 `main_umix.py`를 실행한다. 이 실행 파일은 기존 연구 코드인 `umix_experiment_05.py`를 가져와 Yahoo Finance의 최신 조정 종가 데이터를 갱신한 뒤 Experiment 05 백테스트를 수행한다. 연구 모델과 백테스트 로직은 `umix_experiment_05.py`에 그대로 유지하고, `main_umix.py`는 실행과 결과 출력만 담당한다.

```text
프로젝트 루트/
├── main_umix.py
├── umix_experiment_05.py
├── (기존 Experiment 02~04 데이터 및 결과 폴더)
└── umix_exp05_results/       # 실행 후 생성
```

필수 패키지 설치 및 실행:

```powershell
uv add numpy pandas yfinance matplotlib
uv run python main_umix.py
```

`main_umix.py`는 실행이 끝나면 다음 내용을 터미널에 출력한다.

- **대표 모델 목표 비중**: `M7_Exp09_M2_Fixed_eta_0.10`의 최신 리밸런싱 날짜 기준 비중. 이는 M0 Rolling UMIX 목표에 η=0.10 부분 조정을 적용한 값
- **백테스트 결과**: Experiment 05의 M0–M7 모델별 CAGR, Sharpe, 변동성, 최대 낙폭, CVaR 및 turnover 지표
- **산출물 위치**: `umix_exp05_results/` 아래의 결과 CSV와 그래프

대표 모델 목표 비중은 백테스트에서 생성된 `target_weights.csv`의 최신 날짜 행에서 M7 열을 읽어 출력한다. 이는 현재 계좌 보유량이나 실제 주문을 의미하지 않으며, 연구 모델이 계산한 목표 비중이다. 백테스트 지표 역시 실행 시점에 갱신된 데이터와 설정에 따른 연구 결과다.

HMM 기반 기능을 사용하려면 다음 패키지도 설치한다.

```powershell
uv add hmmlearn
```

Experiment 05 결과는 `umix_exp05_results/`에 생성된다. 이 실행은 Experiment 05의 목표 비중 및 백테스트 결과만 출력하며, Experiment 09의 별도 OOS 비교를 자동 실행하지 않는다.

---

## 8. 연구 요약

이번 연구에서 중요한 발견은 리밸런싱을 덜 하는 것 자체보다 **어떤 규칙으로 거래를 줄였는지, 그리고 그 효과가 거래량을 통제한 비교에서도 남는지**를 구분해야 한다는 점이다.

Experiment 09에서는 낮은 고정 partial-adjustment(`eta=0.10`)가 full adjustment보다 거래량을 크게 낮췄고, OOS CAGR과 Sharpe도 더 높았다. 반면 학습 구간에서 turnover를 맞춘 no-trade region은 OOS에서 더 높은 turnover를 기록했으며, CAGR과 Sharpe 모두 M2를 넘지 못했다. Paired bootstrap의 신뢰구간도 0을 포함했다.

따라서 현재까지의 증거는 **단순한 저강도 partial adjustment를 우선 기준선으로 삼고, no-trade region의 추가 가치는 실제 거래 제약을 반영한 후속 실험에서 다시 검증해야 한다**는 결론을 지지한다.


## 연구 범위 및 실행 파일

- `umix_experiment_05.py`: UMIX 목표 비중 생성 및 관성 모델 비교. 프로젝트 대표 모델은 `M7_Exp09_M2_Fixed_eta_0.10`이다.
- `umix_experiment_09_revised.py`: Experiment 06 공통 목표 비중 경로에 대한 M0–M4 실행 정책 비교 및 walk-forward 검증.
- `UMIX_README.md`: 연구 설계, 실험 결과 및 해석.

이 연구 프로젝트는 백테스트와 분석 산출물을 생성한다. 실제 증권 계좌 주문을 제출하는 기능은 포함하지 않는다.
