# Stage 5 — allocation-operator research

All data are existing Stage 4 private research caches. No API requests, scheduling, subscriptions or order execution. Never publish raw vendor data. Prior Stage 1–4 results are immutable; input hashes and reproduction are recorded.

Run from garch_entropy:
    uv run python -m garch_entropy.stage5_common
    uv run python -m garch_entropy.stage5_fusion
    uv run python -m garch_entropy.stage5_sensitivity
    uv run python -m garch_entropy.stage5_risk
    uv run python -m garch_entropy.stage5_budget
    uv run python -m garch_entropy.stage5_matching
    uv run python -m garch_entropy.stage5_matrix --workers 4
    uv run python -m garch_entropy.stage5_report
    uv run python -m garch_entropy.stage5_audit
    uv run python -m unittest discover -s tests -v

For performance on Windows, set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1. All outputs are under research_results_stage5, including Exp38–57 indexes and the final report.
The matrix includes all 20 primary operator definitions, 6 distributions, prespecified parameter grids plus exploratory fusion variants and alternate fee designs. The data have already been observed and do not constitute a new independent holdout. 
