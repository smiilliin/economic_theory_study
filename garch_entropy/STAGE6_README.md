# Stage 6 — Risk based allocation operators (Exp58–76)
Read-only cached Stage4/5 inputs. No API requests, scheduled tasks, subscription or live orders. All original hashes checked. Run in garch_entropy with OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1.
    uv run python -m garch_entropy.stage6_common
    uv run python -m garch_entropy.stage6_erb
    uv run python -m garch_entropy.stage6_signals
    uv run python -m garch_entropy.stage6_cvar
    uv run python -m garch_entropy.stage6_predictive
    uv run python -m garch_entropy.stage6_sensitivity
    uv run python -m garch_entropy.stage6_matrix --workers 4
    uv run python -m garch_entropy.stage6_matching
    uv run python -m garch_entropy.stage6_report
    uv run python -m unittest discover -s tests -v
The final matrix includes robust independent RP retry logic for the 9 initial high-eta failures. Initial failed-path traces and separate retry certificate are preserved. Results are under research_results_stage6; see stage6_research_report.md. This is a repeated exploratory historical pilot, not independent OOS.
