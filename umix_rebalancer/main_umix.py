from __future__ import annotations

from pathlib import Path
import warnings

import pandas as pd

import umix_experiment_14 as exp14

OUTPUT_DIR = Path("umix_exp14_results")
SUMMARY_FILE = OUTPUT_DIR / "selected_policy_summary.csv"
OOS_METRICS_FILE = OUTPUT_DIR / "oos_model_metrics.csv"
TARGET_WEIGHTS_FILE = OUTPUT_DIR / "target_weights.csv"

# This is the M8 policy selected in the completed Exp14 run.
# The backtest still re-runs calibration and selection; this constant is a
# guard against silently presenting a different policy as M8.
EXPECTED_M8_PREFIX = "M8_RiskTargetDeadband_"


def read_selected_policy() -> pd.Series:
    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(f"Missing Exp14 selection summary: {SUMMARY_FILE}")

    summary = pd.read_csv(SUMMARY_FILE)
    if summary.empty:
        raise RuntimeError("selected_policy_summary.csv is empty.")

    row = summary.iloc[-1]
    selected_model = str(row.get("m7_selected_model", ""))
    selected_family = str(row.get("m7_selected_family", ""))

    if not selected_model or selected_model == "NONE":
        raise RuntimeError(
            "Exp14 did not select a feasible risk-matched hysteresis policy. "
            "No M8 target weights will be presented."
        )

    if selected_family != "deadband" or not selected_model.startswith(
        EXPECTED_M8_PREFIX
    ):
        raise RuntimeError(
            "The latest Exp14 calibration did not select an M8 Deadband policy. "
            f"Selected policy: {selected_model!r} (family={selected_family!r}). "
            "Do not label another policy as M8. Inspect calibration_hysteresis_selection.csv."
        )

    return row


def print_target_weights(selected_model: str) -> None:
    if not TARGET_WEIGHTS_FILE.exists():
        raise FileNotFoundError(f"Missing target weights: {TARGET_WEIGHTS_FILE}")

    weights = pd.read_csv(TARGET_WEIGHTS_FILE, index_col=0, parse_dates=True)
    if weights.empty:
        raise RuntimeError("target_weights.csv contains no target weights.")

    latest_date = weights.index.max()
    row = weights.loc[latest_date]
    assets = list(exp14.RETURN_COLUMNS)

    columns = {asset: f"{selected_model}_{asset}" for asset in assets}
    missing = [column for column in columns.values() if column not in row.index]
    if missing:
        raise RuntimeError(
            "Selected M8 target columns are missing from target_weights.csv: "
            f"{missing}"
        )

    target = pd.Series(
        {asset: float(row[column]) for asset, column in columns.items()},
        dtype=float,
    )
    target = target[target.abs() > 1e-10].sort_values(ascending=False)

    print("\n" + "=" * 82)
    print("UMIX M8 — LATEST RESEARCH TARGET WEIGHTS")
    print("=" * 82)
    print(f"Latest rebalance date : {latest_date.date()}")
    print(f"Selected policy       : {selected_model}")
    print("\nASSET                 TARGET WEIGHT")
    print("-" * 46)
    for asset, weight in target.items():
        print(f"{asset:<22} {weight:>10.2%}")
    print("-" * 46)
    print(f"{'TOTAL':<22} {target.sum():>10.2%}")

    if abs(float(target.sum()) - 1.0) > 1e-6:
        raise RuntimeError(f"M8 target weights do not sum to 100%: {target.sum():.8f}")


def print_oos_results(selected_model: str) -> None:
    if not OOS_METRICS_FILE.exists():
        raise FileNotFoundError(f"Missing OOS metrics: {OOS_METRICS_FILE}")

    metrics = pd.read_csv(OOS_METRICS_FILE, index_col=0)
    required_models = [
        "M2_VolTarget_12pct",
        str(pd.read_csv(SUMMARY_FILE).iloc[-1]["m6_selected_model"]),
        selected_model,
    ]
    missing_models = [model for model in required_models if model not in metrics.index]
    if missing_models:
        raise RuntimeError(f"Missing expected OOS model rows: {missing_models}")

    columns = [
        "cagr",
        "sharpe_0rf",
        "annualized_volatility",
        "max_drawdown",
        "cvar_95",
        "rv63_mean",
        "rv63_p95",
        "oos_initial_boundary_turnover",
        "oos_mean_recurring_weekly_turnover",
        "oos_total_recurring_one_way_turnover",
        "oos_recurring_cost_bps",
    ]
    available = [column for column in columns if column in metrics.columns]

    print("\n" + "=" * 110)
    print("EXP14 — OUT-OF-SAMPLE COMPARISON")
    print("=" * 110)
    print(
        metrics.loc[required_models, available].to_string(
            float_format=lambda value: f"{value:,.5f}"
        )
    )


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)

    print("=" * 86)
    print("UMIX — EXP14 M8 RISK-TARGET DEADBAND")
    print("=" * 86)
    print("Research only : No broker connection and no live order execution.")
    print(f"Price input   : {exp14.exp10.PRICE_FILE.resolve()}")
    print(f"Output folder : {OUTPUT_DIR.resolve()}")

    # Exp14 rebuilds the same return series from the adjusted-price cache used
    # by Exp10, then reruns calibration, policy selection, and frozen OOS tests.
    returns = exp14.exp10.load_returns()
    if returns.empty:
        raise RuntimeError("No valid return observations were loaded.")

    print(
        f"Data period   : {returns.index.min().date()} -> {returns.index.max().date()}"
    )
    print(f"Observations  : {len(returns):,}")
    print(f"Assets        : {list(returns.columns)}")
    print("\nRunning the complete Exp14 candidate suite and OOS evaluation...")
    exp14.run_backtest(returns)

    selected = read_selected_policy()
    selected_model = str(selected["m7_selected_model"])

    print_target_weights(selected_model)
    print_oos_results(selected_model)

    print("\nKey result files:")
    for filename in [
        "selected_policy_summary.csv",
        "oos_model_metrics.csv",
        "oos_risk_match_diagnostics.csv",
        "oos_paired_block_bootstrap.csv",
        "oos_paired_turnover_bootstrap.csv",
        "turnover_costs.csv",
        "target_weights.csv",
        "risk_exposure.csv",
        "oos_wealth_comparison.png",
    ]:
        path = OUTPUT_DIR / filename
        if path.exists():
            print(f" - {path}")

    print(
        "\nNote: the selected M8 policy is a research target, not current account holdings."
    )


if __name__ == "__main__":
    main()
