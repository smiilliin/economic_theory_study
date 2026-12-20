# Rebalancer utility experiments

The current study compares multi-week CRRA and log-utility portfolio objectives.

- `uv run main0` compares daily, 4-week, and 13-week terminal-wealth utility.
- `uv run main1` Monte Carlo searches mixtures of 4-week CRRA and log utility. It retains at least 90% of pure-log CAGR, then selects the eligible mix with the smallest maximum drawdown.

Both experiments use the same weekly walk-forward data, 10 bps one-way trading cost, 126-trading-day exponential history weighting, 50% per-asset cap, and 40% single-factor covariance shrinkage. CRRA uses 100% mean shrinkage; log utility uses 50%. Results are cached under `cache/`.

- `uv run main2` runs the 10-year Monte Carlo utility-mixture experiment and plots pure log, the selected mix, and pure CRRA wealth and drawdown.

The 10-year run extends BOXX returns before its first listing date using the constant geometric daily growth rate measured over its available observed history. This synthetic segment is an assumption and uses BOXX's full observed sample to estimate that rate.
