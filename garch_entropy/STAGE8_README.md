# Stage 8 — Frozen validation

Frozen manifest and input hashes are already saved; do not overwrite. The Stage8 freeze command is intended to run once before any validation on a new experiment. No API, schedule, subscription or order feature.

From garch_entropy, set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1.
    uv run python -m garch_entropy.stage8_forecast
    uv run python -m garch_entropy.stage8_validate
    uv run python -m garch_entropy.stage8_loo
    uv run python -m garch_entropy.stage8_robustness
    uv run python -m garch_entropy.stage8_execution
    uv run python -m garch_entropy.stage8_matching
    uv run python -m garch_entropy.stage8_periods
    uv run python -m garch_entropy.stage8_report
    uv run python -m unittest discover -s tests -v

All result tables and plots in research_results_stage8. For future independent evaluation, follow independent_validation_protocol.md and use stage8_interface.py. The current repeated 231-session sample is not independent evidence. No candidate selection by outcome.

## Archived exploratory outputs

Prior output files not used directly by Stage8 are stored in the local, ignored `_archive/stage1_to7_exploration.zip`. Stage8's frozen audit reads the actual archived bytes for missing archived members. All active Stage8 outputs, raw cohort data, prior cached comparison paths, frozen manifest, code and tests remain in place. See README.md for the archive layout.
