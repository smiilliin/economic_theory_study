"""Three-asset monthly-GARCH portfolio using a conditional CRRA value network."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .engine8.portfolio_backtest import run_portfolio_backtest
from .engine8.portfolio_config import CFG_PORTFOLIO
from .engine8.portfolio_data import load_portfolio_data
from .engine8.portfolio_optimizer import (
    train_portfolio_value_network,
    validate_market_scenarios,
)
from .engine8.portfolio_visualization import save_portfolio_outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and backtest the 3-asset main8 CRRA value network."
    )
    parser.add_argument("--iterations", type=int, default=CFG_PORTFOLIO.max_iterations)
    parser.add_argument("--output-dir", type=Path, default=CFG_PORTFOLIO.output_dir)
    parser.add_argument("--backtest-start", default=CFG_PORTFOLIO.backtest_start)
    args = parser.parse_args()
    cfg = replace(
        CFG_PORTFOLIO,
        max_iterations=args.iterations,
        output_dir=args.output_dir,
        backtest_start=args.backtest_start,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_portfolio_data(cfg)

    print("Experiment: main8 three-asset CRRA value-network portfolio")
    print("Assets:", ", ".join(cfg.tickers))
    print(
        "Market inputs: rolling historical annual mean + saved one-step GARCH vol "
        "+ trailing sample correlation"
    )
    print(
        f"No-lookahead split: train={len(data.train_markets)} months "
        f"({cfg.train_start} to {cfg.train_end}), "
        f"validation={len(data.validation_markets)} months "
        f"({cfg.train_end} to {cfg.validation_end}), "
        f"backtest={len(data.backtest_daily)} sessions from {cfg.backtest_start}"
    )
    print(f"Output: {cfg.output_dir.resolve()}")

    model, history, training_info = train_portfolio_value_network(
        data.train_markets, data.validation_markets, cfg
    )
    validation_rows = validate_market_scenarios(
        model, data.validation_markets, cfg
    )
    backtest = run_portfolio_backtest(model, data, training_info, cfg)
    save_portfolio_outputs(
        model,
        data,
        history,
        validation_rows,
        backtest,
        training_info,
        cfg,
    )
    summary = backtest["summary"]
    print(f"Final wealth: {summary['final_wealth']:,.2f}")
    print(f"Buy-and-hold wealth: {summary['final_benchmark_wealth']:,.2f}")
    print(f"Monthly market updates: {summary['monthly_parameter_updates']}")
    print(f"Weekly policy updates: {summary['weekly_policy_updates']}")
    print(f"Monthly HJB solves: {summary['monthly_hjb_solves']}")
    print(f"Validation residual RMS: {training_info['best_validation_hjb_residual_rms']:.6g}")
    print("Saved to:", cfg.output_dir.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

