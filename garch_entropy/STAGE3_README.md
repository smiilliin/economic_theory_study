# Stage 3 — actual-market research only

Stage 1/2 source and results preserved. No broker integration, order submission or paid data subscription.

## Run
```powershell
uv run python -m garch_entropy.stage3_data
uv run python -m garch_entropy.stage3_analysis
uv run python -m garch_entropy.stage3_prospective
uv run python -m garch_entropy.stage3_daily --dry-run
uv run python -m garch_entropy.stage3_report
uv run python -m unittest discover -s tests -v
```

**Automatic collection is NOT scheduled (removed at user request).** The optional research-only scripts remain unregistered; run a collection manually via stage3_data or stage3_daily --force. Missed observations are never backdated. Manual force observations outside the preferred window remain quality-gated.

Optional Market Data account requires your own authorized token (not created here). Set MARKETDATA_TOKEN in your local environment, check credit availability and provider license, then:
```powershell
uv run python -m garch_entropy.stage3_history --date 2026-12-24 --symbols MSFT JPM
```
This only collects a specified actual historical chain for validation, not a claimed historical P-Q backtest. No credentials are printed or saved in the raw archive. Current stage3 results are locally private and ignored by Git; historical license and derivative data restrictions must be reviewed before sharing.

Run stage3_physical for Exp23/28 and stage3_q --verify-math for math-only tests; actual SPXW validation is separate from equity universe. Fusion and portfolio modules are available when hard Q passes quality and mathematical checks. Stored ex-ante future forecast hashes and cohort ledger prevent accidental recalibration/claim of historical results. Actual results in research_results_stage3/stage3_research_report.md; empty CSVs represent unavailable data.


