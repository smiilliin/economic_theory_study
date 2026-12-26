from __future__ import annotations

import json
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .portfolio_config import PortfolioConfig
from .portfolio_data import PortfolioData
from .portfolio_network import PortfolioValueNetwork


def _market_split(data: PortfolioData, cfg: PortfolioConfig) -> pd.DataFrame:
    frame = data.markets.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["split"] = "backtest"
    frame.loc[
        (frame.date >= pd.Timestamp(cfg.train_start))
        & (frame.date < pd.Timestamp(cfg.train_end)),
        "split",
    ] = "train"
    frame.loc[
        (frame.date >= pd.Timestamp(cfg.train_end))
        & (frame.date < pd.Timestamp(cfg.validation_end)),
        "split",
    ] = "validation"
    return frame


def save_portfolio_outputs(
    model: PortfolioValueNetwork,
    data: PortfolioData,
    history: list[dict],
    validation_rows: list[dict],
    backtest: dict,
    training_info: dict,
    cfg: PortfolioConfig,
) -> None:
    output_dir = cfg.output_dir
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    scenario_frame = _market_split(data, cfg)
    scenario_frame.to_csv(output_dir / "market_scenarios.csv", index=False)
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(
        output_dir / "validation_results.csv", index=False
    )
    backtest["daily_portfolio"].to_csv(output_dir / "daily_portfolio.csv", index=False)
    backtest["weekly_allocations"].to_csv(
        output_dir / "weekly_allocations.csv", index=False
    )
    backtest["monthly_parameters"].to_csv(
        output_dir / "monthly_parameters.csv", index=False
    )

    means = data.train_markets[[f"mu_{ticker}" for ticker in cfg.tickers]].to_numpy(float)
    vols = data.train_markets[[f"garch_vol_{ticker}" for ticker in cfg.tickers]].to_numpy(float)
    summary = dict(backtest["summary"])
    summary.update(
        {
            "training_market_start": str(data.train_markets.date.min().date()),
            "training_market_end": str(data.train_markets.date.max().date()),
            "validation_market_start": str(data.validation_markets.date.min().date()),
            "validation_market_end": str(data.validation_markets.date.max().date()),
            "validation_months": int(len(validation_rows)),
            "validation_residual_rms_mean": float(
                np.mean([row["hjb_residual_rms"] for row in validation_rows])
            ),
            "historical_mean_training_mean": means.mean(axis=0).tolist(),
            "historical_mean_training_std": means.std(axis=0).tolist(),
            "garch_vol_training_mean": vols.mean(axis=0).tolist(),
            "garch_vol_training_std": vols.std(axis=0).tolist(),
            "backtest_seconds": backtest["backtest_seconds"],
        }
    )
    config_data = {
        key: str(value) if key in {"output_dir", "source_dir"} else value
        for key, value in asdict(cfg).items()
    }
    config_data["market_mean_source"] = "main6 monthly_bayesian_garch.historical_mean_annual"
    config_data["market_volatility_source"] = "main6 monthly_bayesian_garch.garch_next_vol_annual"
    config_data["correlation_source"] = "rolling sample correlation from saved daily returns"
    config_data["market_split"] = {
        "train": [cfg.train_start, cfg.train_end],
        "validation": [cfg.train_end, cfg.validation_end],
        "backtest": [cfg.backtest_start, None],
    }
    (output_dir / "config.json").write_text(
        json.dumps(config_data, indent=2, allow_nan=False), encoding="utf-8"
    )
    summary["training"] = training_info
    (output_dir / "backtest_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "market_center": model.market_center.detach().cpu(),
            "market_scale": model.market_scale.detach().cpu(),
            "config": config_data,
        },
        output_dir / "portfolio_value_network.pt",
    )

    daily = backtest["daily_portfolio"]
    dates = pd.to_datetime(daily.date)
    weights = [daily[f"weight_{ticker}"].to_numpy(float) for ticker in cfg.tickers]
    cash = daily.cash_weight.to_numpy(float)
    wealth = daily.wealth.to_numpy(float)
    benchmark = daily.benchmark_wealth.to_numpy(float)
    drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
    portfolio_returns = daily.portfolio_return.to_numpy(float)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(dates, wealth, label="Value network portfolio")
    ax.plot(dates, benchmark, label="Buy and hold")
    ax.axhline(cfg.initial_wealth, color="black", linestyle="--", label="Initial wealth")
    ax.set(title="Portfolio Performance", xlabel="Date", ylabel="Wealth")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "portfolio_performance.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.fill_between(dates, drawdown, 0.0, alpha=0.35, color="tab:red")
    ax.plot(dates, drawdown, color="tab:red", linewidth=0.8)
    ax.axhline(drawdown.min(), color="black", linestyle="--", label=f"MDD {drawdown.min():.1%}")
    ax.set(title="Portfolio Drawdown", xlabel="Date", ylabel="Drawdown")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "drawdown.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stackplot(dates, *weights, cash, labels=[*cfg.tickers, "Cash"])
    ax.set(title="Asset Allocation", xlabel="Date", ylabel="Portfolio weight", ylim=(0, 1))
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(figure_dir / "asset_allocation.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(dates, portfolio_returns, linewidth=0.8, label="Daily portfolio return")
    ax.axhline(0.0, color="black", linewidth=0.7)
    ax.set(title="Portfolio Returns", xlabel="Date", ylabel="Return")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "portfolio_returns.png", dpi=160)
    plt.close(fig)

    monthly = backtest["monthly_parameters"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for ticker in cfg.tickers:
        axes[0].plot(monthly.date, monthly[f"historical_mean_{ticker}"], label=ticker)
        axes[1].plot(monthly.date, monthly[f"garch_vol_{ticker}"], label=ticker)
    axes[0].set(title="Historical Mean Inputs", ylabel="Annualized mean")
    axes[1].set(title="GARCH Volatility Inputs", xlabel="Date", ylabel="Annualized volatility")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(figure_dir / "market_diagnostics.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    axes = axes.ravel()
    axes[0].plot(dates, wealth, label="Strategy")
    axes[0].plot(dates, benchmark, label="Buy and hold")
    axes[0].axhline(cfg.initial_wealth, color="black", linestyle="--")
    axes[0].set_title("Wealth")
    axes[0].legend()
    axes[1].fill_between(dates, drawdown, 0.0, alpha=0.3, color="tab:red")
    axes[1].set_title("Drawdown")
    axes[2].stackplot(dates, *weights, cash, labels=[*cfg.tickers, "Cash"])
    axes[2].set_title("Allocation")
    axes[2].legend(ncol=2)
    axes[3].plot(dates, portfolio_returns, linewidth=0.7)
    axes[3].set_title("Daily returns")
    for ticker in cfg.tickers:
        axes[4].plot(monthly.date, monthly[f"historical_mean_{ticker}"], label=ticker)
        axes[5].plot(monthly.date, monthly[f"garch_vol_{ticker}"], label=ticker)
    axes[4].set_title("Historical mean inputs")
    axes[5].set_title("GARCH volatility inputs")
    axes[4].legend(ncol=3)
    axes[5].legend(ncol=3)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figure_dir / "dashboard.png", dpi=160)
    plt.close(fig)

