from __future__ import annotations

from pathlib import Path
import warnings

import pandas as pd

import umix_experiment_05 as exp05

OUTPUT_DIR = Path("umix_exp05_results")
REPRESENTATIVE_MODEL = "M7_Exp09_M2_Fixed_eta_0.10"


def print_current_umix_weights() -> None:
    path = OUTPUT_DIR / "target_weights.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing backtest output: {path}")

    weights = pd.read_csv(path, index_col=0, parse_dates=True)
    if weights.empty:
        raise RuntimeError("target_weights.csv contains no target weights.")

    latest_date = weights.index.max()
    row = weights.loc[latest_date]

    # Representative model: rolling UMIX target with Exp 09 M2 partial adjustment (eta=0.10).
    columns = {
        asset: f"{REPRESENTATIVE_MODEL}_{asset}"
        for asset in exp05.ASSETS + ["BOXX_PROXY"]
    }
    missing = [column for column in columns.values() if column not in row.index]
    if missing:
        raise RuntimeError(f"Missing UMIX target columns: {missing}")

    target = pd.Series({asset: float(row[column]) for asset, column in columns.items()})
    target = target[target.abs() > 1e-10].sort_values(ascending=False)

    print("\n" + "=" * 78)
    print("REPRESENTATIVE UMIX MODEL — TARGET WEIGHTS")
    print("=" * 78)
    print(f"Latest rebalance date : {latest_date.date()}")
    print("Model                 : M0_Rolling_UMIX + Exp09 M2 (eta=0.10)")
    print("\nASSET                 TARGET WEIGHT")
    print("-" * 42)
    for asset, weight in target.items():
        print(f"{asset:<20} {weight:>10.2%}")
    print("-" * 42)
    print(f"{'TOTAL':<20} {target.sum():>10.2%}")


def print_backtest_results() -> None:
    path = OUTPUT_DIR / "model_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing backtest output: {path}")

    metrics = pd.read_csv(path, index_col=0)
    preferred = [
        "cagr",
        "sharpe_0rf",
        "annualized_volatility",
        "max_drawdown",
        "cvar_95",
        "mean_weekly_turnover",
        "total_one_way_turnover",
    ]
    available = [column for column in preferred if column in metrics.columns]

    print("\n" + "=" * 100)
    print("UMIX EXPERIMENT 05 — BACKTEST RESULTS")
    print("=" * 100)
    print(metrics[available].to_string(float_format=lambda x: f"{x:,.4f}"))
    print("\nFull result files:")
    for filename in [
        "model_metrics.csv",
        "daily_returns.csv",
        "wealth_paths.csv",
        "target_weights.csv",
        "weight_stability_metrics.csv",
        "experiment05_wealth.png",
        "experiment05_eta.png",
    ]:
        result_path = OUTPUT_DIR / filename
        if result_path.exists():
            print(f" - {result_path}")


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUTPUT_DIR.mkdir(exist_ok=True)

    cfg = exp05.Config()
    # Fetch fresh Yahoo Finance history instead of reusing older experiment inputs/cache.
    exp05.FORCE_DOWNLOAD = True
    print("=" * 78)
    print("UMIX — CURRENT TARGET + HISTORICAL BACKTEST")
    print("=" * 78)
    print("Data source : Fresh Yahoo Finance adjusted-price download")
    print("Broker/API  : Not used")
    print(f"Transaction cost in backtest: {cfg.transaction_cost_bps:.1f} bps")

    returns, _ = exp05.load_returns()
    if returns.empty:
        raise RuntimeError("No valid return observations were loaded.")

    print(f"Data period : {returns.index.min().date()} -> {returns.index.max().date()}")
    print(f"Observations: {len(returns):,}")
    print(f"Assets      : {list(returns.columns)}")

    # Re-run the existing Experiment 05 model suite without modifying its source.
    returns.to_csv(OUTPUT_DIR / "experiment05_input_returns.csv")
    exp05.run_backtest(returns, cfg)

    print_current_umix_weights()
    print_backtest_results()


if __name__ == "__main__":
    main()
