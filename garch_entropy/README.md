# GARCH Entropy Rebalancer

Research-only portfolio allocation and P-Q information study. The active result is **Stage 8 (Exp101-112)**, with frozen models and a prospective-validation interface. No brokerage, orders, data collection schedule, or paid subscription is enabled.

## Current results

The following paths refer to local, private research artifacts. Licensed raw option chains, cached market data, and generated reports/plots are not distributed in this repository. A fresh checkout requires an authorized local dataset to run the historical pilot and data-dependent tests. Synthetic validation does not require that dataset.

- [Stage 8 validation report](research_results_stage8/stage8_validation_report.md)
- [Representative model comparison](research_results_stage8/representative_model_summary.csv)
- [Frozen model definitions](research_results_stage8/frozen_model_manifest_strict.json)
- [Independent validation protocol](research_results_stage8/independent_validation_protocol.md)
- [Reproduction commands](STAGE8_README.md)

The existing 231-session pilot is exploratory, not an independent holdout. Vol-targeted MinVar (M1), CG-KL information risk budgeting (M2), option-calibrated MinVar (M3), and option-calibrated risk parity (M4) are frozen; no retuning on the old observations.

## Folder structure after cleanup

- `research_results_stage8/`: complete final experiment, tables, graphs and reports.
- `research_results_stage3/`, `research_results_stage4/`: immutable historical prices, option chains, Treasury input and P/Q distributions needed for reproduction.
- `research_results_stage6/`, `research_results_stage7/`: only the cached model and forecast comparisons needed by Stage 8.
- `src/`, `tests/`: original research source and regression tests retained for provenance and model dependencies.
- `_archive/stage1_to7_exploration.zip`: verified original earlier exploratory output files (782 files); excluded from version control. Includes original paths and per-file SHA-256 records. It is local/private and should not be redistributed.
- `_archive/README_stage1.md`: original root README.

All 687 frozen input hashes remain verifiable from live files plus ZIP member bytes. Older exploratory runs are not the active workflow. Their archived output can be restored at its original paths when needed. To inspect the archive: `python -m zipfile -l _archive/stage1_to7_exploration.zip`. Do not overwrite any newer output during restoration.

Run from this project directory. Set BLAS threads to one and use the existing uv environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
uv run python -B -m unittest discover -s tests -v
```

No additional API calls are required for the historical validation. Q is a pricing measure, not the physical future distribution; P-Q KL is not a direct forecasting error.

## CG-KL ERB + 8% volatility target

Run the dedicated offline experiment without re-running the full Stage8 suite:

```powershell
uv run python -B -m garch_entropy.erb_vol8_backtest
```

Representative results (231 trading sessions; 10 bp per side, retrospective):

| Policy | Period return | Sharpe | MDD |
|---|---:|---:|---:|
| CG-KL ERB + Vol 8% | 17.88% | 1.925 | -3.78% |
| MinVar + Vol 8% | 20.89% | 2.027 | -3.64% |
| Risk Parity + Vol 8% | 16.94% | 1.833 | -3.96% |
| CG-KL ERB, fixed 6/7 | 21.44% | 1.874 | -5.43% |

The coupled policy attained 7.58% realized annual volatility. No independent out-of-sample superiority is established.

Outputs in `research_results_erb_vol8/`: summary, daily returns, target weights and risk budgets, PNG and exact Stage8 replay audit. Default fees are 0, 5, 10, 30 and 50 bp per side. The model uses the same frozen rank signal (eta=1), ERB allocation and original P covariance, targets 8% annualized forecast volatility without leverage, and caps final individual risky weights at 30%. Comparison includes Vol 8% MinVar, Vol 8% uniform RP, and fixed 6/7 ERB.

Current CLI uses the cached 2026 pilot (11 observations, 44 accepted Q, 231 sessions). The `run_backtest` function accepts future independently prepared contexts and timestamped signal panels using the same frozen six-risky-asset universe; the existing 2026 loader is not a generic historical-data downloader.

For separate new-data collection, the existing manual `stage3_history` importer uses Market Data historical quotes with explicit requested dates and saves raw responses locally. Never substitute synthetic Q or today's chain for missing historical Q. For free historical-only options, the prior closing chain becomes available next trading session at 09:30 ET; execution may be modeled at that next close. No API calls or scheduled collection are performed by this backtest.
