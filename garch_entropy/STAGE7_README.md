# Stage 7 — Option information risk calibration (Exp77–100)

All inputs are cached Stage4–6 local research files. No API requests, subscriptions, scheduling or orders. All 551 prior input hashes preserved. From garch_entropy set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1:
    uv run python -m garch_entropy.stage7_common
    uv run python -m garch_entropy.stage7_panel
    uv run python -m garch_entropy.stage7_calibration
    uv run python -m garch_entropy.stage7_transform
    uv run python -m garch_entropy.stage7_allocate
    uv run python -m garch_entropy.stage7_robustness
    uv run python -m garch_entropy.stage7_matrix --matching-only
    uv run python -m garch_entropy.stage7_matching
    uv run python -m garch_entropy.stage7_matrix --workers 4
    uv run python -m garch_entropy.stage7_report
    uv run python -m garch_entropy.stage7_path_covariance
    uv run python -m unittest discover -s tests -v

All results are under research_results_stage7. Portfolio input model IDs were fixed before comparing returns; matrix factors verified exactly against all final fitted risk predictions. Repeated exploration with no independent holdout. No change to actual trading.
