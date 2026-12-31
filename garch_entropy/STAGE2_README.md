# GARCH Entropy Rebalancer, stage 2

All experiments use synthetic data. No actual orders. Existing stage 1 modules and results have not been changed. Run from the original project root with its uv environment.

## Reproduce
```powershell
uv run python -m garch_entropy.stage2_exp11
uv run python -m garch_entropy.stage2_divergence
uv run python -m garch_entropy.stage2_kernel
uv run python -m garch_entropy.stage2_tail
uv run python -m garch_entropy.stage2_regimes --months 24 --explore 10 --final 30 --workers 3
uv run python -m unittest discover -s tests -v
```

Outputs: research_results_stage2/Exp11..Exp20. Exp12–14 share the same sensitivity grid and Exp17–20 share the same seeded market paths, so each group executes in a common entry point to prevent mismatched paths or quotes. All experiments write separate artifacts; no output overwrites stage 1.

Exp11 uses exactly the original 3 stage-1 seeds and 48 months; risk exposure, forecast volatility and ex-post realized-vol diagnostic are separate. Exp12–14 compare information measures, resolution and chain-law decomposition. Exp15 studies reward/defensive kernels and transaction-cost-aware utility, Exp16 tests alternate tails and separate likelihood refits. Exp17–20 use separate exploratory and final seeds, both stationary and switching synthetic GARCH paths. The policies never consume latent regime labels: only evaluation uses them. Cash and risky-weight-matched benchmarks are included, plus a fixed volatility target. Gaussian, t rank copula and trailing dynamic correlation are model ablations, not joint Q estimation. All dynamic radius rules use prior observations only and the same nominal radius range; realized mean radius may differ. Bootstrap CIs resample independent paths; exploratory comparisons are not causal, and multiplicity is explicitly considered.

The 2차 report summarizes quantitative evidence and limitations. This is not investment advice or a real backtest.


Additional runs:
```powershell
uv run python -m garch_entropy.stage2_turnover
uv run python -m garch_entropy.stage2_stable_holdout
uv run python -m garch_entropy.stage2_report
```
Stable-metric holdout uses 30 new seeds (4101–4130, 12 months) selected independently of the earlier evaluation; only numerically robust metric candidates are tested.
