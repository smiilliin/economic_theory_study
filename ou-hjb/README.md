# ou-hjb

CRRA 포트폴리오 제어 문제의 HJB 수치해법과 학습 기반 정책을 단계별로 실험하는 프로젝트입니다. `main0`부터 `main9`까지는 서로 다른 가정과 수치 방법을 비교하는 별도 실행 모듈입니다. 실험 결과와 모델 파일은 주로 `results/<실험명>/` 아래에 저장됩니다.

## 시작하기

Python 3.13 이상과 [uv](https://docs.astral.sh/uv/)를 사용합니다.

```powershell
uv sync
uv run main8
```

`uv run mainN`은 해당 실험을 실행합니다. 데이터 다운로드가 필요한 포트폴리오 실험은 최초 실행 시 인터넷 연결이 필요합니다. 가격 데이터는 조정 종가를 사용합니다. 저장된 데이터가 있는 실험은 해당 파일을 재사용할 수 있습니다.

## 실험 안내

| 명령 | 내용 | 일반적인 결과 위치 |
|---|---|---|
| `uv run main0` | Ornstein–Uhlenbeck 상태 과정의 HJB 제어 예제. 유한차분으로 가치함수와 피드백 제어를 구하고 무제어·제어 경로를 비교합니다. | 코드에서 설정 |
| `uv run main1` | 단일 위험자산 CRRA 포트폴리오. 정책 반복으로 HJB를 풀고 Merton 정적 비중과 포트폴리오 경로를 비교합니다. | 코드에서 설정 |
| `uv run main2` | 3개 위험자산의 simplex 상태공간에서 CRRA HJB와 제약된 제어를 계산하는 초기 수치해법 실험입니다. | 코드에서 설정 |
| `uv run main3` | 과거 수익률에서 월별 평균·공분산을 추정하고 매월 HJB 정책으로 백테스트하는 실험입니다. | `results/main3/` |
| `uv run main4` | main3의 3자산 HJB/백테스트 구조를 정리하고 체크포인트 재개를 지원합니다. 기본 자산은 V, KO, LIN입니다. | `results/main4/` |
| `uv run main5 --mode ...` | HJB Teacher가 파라미터 시나리오별 정책 데이터를 만들고 MLP Student가 정책을 학습합니다. 백테스트에서는 월별 시장 추정과 주간 Student 정책 적용을 사용합니다. | `src/ou_hjb/results/main5/` |
| `uv run main6 --mode ...` | main5 Student에 Bayesian 평균 추정과 GARCH(1,1) 변동성 추정을 연결합니다. 월별 시장 추정, 주간 정책 적용, 진단 그래프를 저장합니다. | `results/main6/` |
| `uv run python -m ou_hjb.main6_ablation` | main6 시장 입력의 Bayesian/GARCH 구성 요소를 비교하는 ablation 실험입니다. | `results/main6_ablation/` |
| `uv run main7` | 단일 위험자산 CRRA 문제에서 가치함수 대신 제어 정책을 직접 학습하는 trajectory optimization 실험입니다. | `results/main7/` |
| `uv run main8` | 단일 위험자산 CRRA reduced-HJB 잔차를 학습하는 가치함수 네트워크입니다. 별도 검증 결과와 그래프를 저장합니다. | `results/main8/` |
| `uv run main8-portfolio` | main8 가치 네트워크를 3개 위험자산 V, KO, LIN 포트폴리오에 적용합니다. main6 저장 시장 추정치를 사용하고 2020년 이후를 백테스트합니다. | `results/main8_portfolio/` |
| `uv run main8-boxx` | 다자산 CRRA 가치 네트워크와 BOXX 고정수익률 현금 비중을 이용하는 포트폴리오 실험입니다. 기본값은 `main8_boxx.py`의 `BoxxConfig`에 있습니다. | `results/main8_boxx/` |
| `uv run main9 ...` | 사용자 지정 위험자산 포트폴리오입니다. BOXX를 잔여 현금 자산으로 포함하거나 일반 현금으로 둘 수 있으며 성과 지표도 저장합니다. | `results/main9/` |

### main5 / main6 실행 모드

main5와 main6은 Teacher 데이터 생성, Student 학습, 백테스트를 나누어 실행할 수 있습니다.

```powershell
uv run main5 --mode generate --scenarios 24
uv run main5 --mode train
uv run main5 --mode backtest

uv run main6 --mode generate --scenarios 24
uv run main6 --mode train
uv run main6 --mode backtest
```

백테스트 전에 Teacher 데이터와 Student 모델이 필요합니다. `--mode backtest`가 기본 모드이므로 모델을 아직 만들지 않았다면 먼저 `generate`, `train`을 실행하세요.

## 모델 구성

### CRRA 포트폴리오 HJB

다자산 실험의 상태는 위험자산 비중 벡터 `w`이며, `w_i >= 0`, `sum(w) <= 1`을 만족합니다. 남은 비중은 현금 자산입니다. 포트폴리오 수익과 상태 제어를 결합하고, HJB 해법 또는 학습된 가치함수에서 주어진 상태의 제어 정책을 구합니다. `gamma`, 할인율, 제어 비용 등 경제 파라미터는 각 실험의 설정 클래스에서 확인할 수 있습니다.

### Teacher–Student와 Bayesian–GARCH

main5에서는 main4 HJB를 Teacher로 사용해 여러 시장 시나리오의 정책을 만들고 Student MLP가 이를 근사합니다. main6은 Student 구조를 유지하면서 월별 시장 추정값을 추가합니다.

- 자산별 일별 수익률에 GARCH(1,1)을 적합하고 다음 기간 조건부 변동성을 예측합니다.
- GARCH 조건부 분산을 관측 분산으로 쓰는 Normal–Normal 업데이트로 평균수익률의 posterior mean과 posterior 표준편차를 계산합니다.
- GARCH 변동성과 rolling correlation을 결합해 공분산 행렬을 구성합니다.
- 월별로 시장 파라미터를 갱신하고 주간으로 Student 정책을 적용합니다. 실제 백테스트 중에는 매월 HJB를 다시 풀지 않습니다.

### main9 사용자 지정 포트폴리오

기본 위험자산 목록은 설정의 `Main9Config.tickers`에서 바꾸거나 실행 옵션 `--tickers`로 전달할 수 있습니다. 기본 현금 비중은 20%이며, 기본 위험자산 비중은 나머지 80%를 동일 분배합니다. `--initial-weights`를 지정하면 각 위험자산의 시작 비중을 직접 전달합니다.

```powershell
# V, KO, LIN, VOO와 일반 현금
uv run main9 --tickers V KO LIN VOO

# 같은 위험자산에 BOXX 잔여 현금을 적용 (기본 연 수익률 3%)
uv run main9 --tickers V KO LIN VOO --include-boxx

# BOXX 수익률과 시작 비중 지정
uv run main9 --tickers V KO LIN VOO `
  --initial-weights 0.20 0.20 0.20 0.20 `
  --include-boxx --boxx-annual-return 0.03

# BOXX 없이 현금 수익률을 0%로 설정
uv run main9 --tickers V KO LIN VOO --exclude-boxx --cash-annual-return 0
```

`--initial-weights`는 `--tickers` 순서와 같은 순서로 한 값씩 전달합니다. 위험자산 비중 합은 1 이하여야 하며, BOXX 또는 현금 비중은 나머지로 계산합니다. BOXX를 켜면 실제 상장일 이전에도 설정한 상수 수익률을 적용합니다. 실험 가정이며 BOXX의 실제 과거 수익률을 재구성하는 방식은 아닙니다.

main9은 성과 요약에 누적 수익률, CAGR, 연환산 산술수익률, 연환산 변동성, Sharpe, Sortino, 최대 낙폭, Calmar, 양수 수익일 비율, 최고·최저 일간 수익률을 기록합니다. Sharpe와 Sortino의 기준 수익률은 BOXX 사용 시 BOXX 설정 수익률, 미사용 시 현금 설정 수익률입니다.

```powershell
uv run main9 --help
```

## 결과 파일

백테스트 실험은 해당 `results/` 하위 폴더에 설정, 시장 파라미터, 일별 자산가치, 주간 비중, 요약 JSON을 기록합니다. main6, main8 계열, main9은 Matplotlib PNG 그래프도 생성합니다. 주요 파일은 다음과 같습니다.

- `daily_portfolio.csv`: 일별 포트폴리오 가치·수익률·비중
- `weekly_allocations.csv`: 주간 정책 적용 후 비중과 제어량
- `monthly_parameters.csv`: 월별 시장 입력값
- `monthly_bayesian_garch.csv`: Bayesian posterior와 GARCH 진단
- `backtest_summary.json`: 성과 및 실행 요약
- Matplotlib PNG: 성과, drawdown, 배분, 수익률, 추정 진단, dashboard 그래프. PNG 저장 위치는 실험에 따라 결과 폴더 바로 아래이거나 `figures/` 하위입니다.

각 실험이 저장하는 파일은 조금씩 다릅니다. 실제 출력 항목은 실행 설정과 해당 실험의 저장 모듈을 기준으로 확인하세요.

main5는 현재 코드에서 패키지 내부 `src/ou_hjb/results/main5/`를 사용합니다. 다른 최신 실험은 프로젝트 루트의 `results/` 아래에 저장하는 경우가 많으므로 결과를 찾을 때 각 실험의 기본 출력 경로를 확인하세요.

## 주요 의존성

- NumPy, pandas, SciPy: 수치 계산 및 데이터 처리
- PyTorch, scikit-learn: 학습 기반 가치함수와 정책
- `arch`: GARCH 추정
- Matplotlib: 결과 시각화
- yfinance: 역사적 가격 데이터 수집

실거래 주문 기능은 포함하지 않습니다.

uv run main9 --tickers V KO TMO MMM LIN --initial-weights 0.20 0.20 0.10 0.15 0.15 --include-boxx