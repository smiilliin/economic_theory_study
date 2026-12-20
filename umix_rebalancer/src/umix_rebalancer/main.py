from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

from .experiment import (
    ExperimentConfig,
    block_utility_backtest,
    monte_carlo_block_utility_mix,
    summarize,
)


def load_returns(period: str = "10y", interval: str = "1d") -> pd.DataFrame:
    tickers = ["V", "KO", "MMM", "TMO", "KMI", "LIN", "BOXX"]
    data_dir = Path(__file__).resolve().parents[2] / "cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    series = []
    for ticker in tickers:
        path = data_dir / f"{ticker}_{period}_{interval}.pkl"
        prices = (
            pd.read_pickle(path)
            if path.exists()
            else yf.download(
                ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
            )
        )
        if not path.exists():
            prices.to_pickle(path)
        close = prices["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        series.append(close.rename(ticker).pct_change())
    returns = pd.concat(series, axis=1)
    boxx_observed = returns["BOXX"].dropna()
    if boxx_observed.empty:
        raise ValueError("BOXX has no observed returns; cannot estimate its constant growth rate")
    boxx_daily_growth = float(np.expm1(np.log1p(boxx_observed).mean()))
    before_listing = returns.index < boxx_observed.index[0]
    returns.loc[before_listing, "BOXX"] = boxx_daily_growth
    returns = returns.dropna()
    print(
        "Synthetic pre-listing BOXX return: "
        f"{boxx_daily_growth:.5%} per trading day, "
        f"{(1 + boxx_daily_growth) ** 252 - 1:.2%} annualized; "
        f"based on observed period {boxx_observed.index[0].date()} to "
        f"{boxx_observed.index[-1].date()}."
    )
    return returns


def main0() -> None:
    returns = load_returns()
    config = ExperimentConfig(n_simulations=250)
    rows = []
    paths = {}
    for objective, mean_shrink in (("crra", 1.0), ("log", 0.5)):
        for label, horizon in (("daily", 1), ("4_week", 20), ("13_week", 65)):
            name = f"{objective}_{label}"
            path, _ = block_utility_backtest(
                returns,
                objective,
                horizon,
                config,
                mean_shrinkage=mean_shrink,
                covariance_shrinkage=0.4,
                covariance_target="single_factor",
            )
            paths[name] = path
            rows.append({"strategy": name, **summarize(path)})
    performance = pd.DataFrame(rows).set_index("strategy")
    output_path = (
        Path(__file__).resolve().parents[2] / "cache" / "block_utility_performance.csv"
    )
    performance.to_csv(output_path, float_format="%.6f")
    print("Daily, 4-week, and 13-week terminal-wealth utility:")
    print(performance.round(3).to_string())
    _plot_paths("Block-horizon CRRA/log utility", paths)


def main1() -> None:
    returns = load_returns()
    results, paths = monte_carlo_block_utility_mix(
        returns,
        ExperimentConfig(n_simulations=250),
        horizon_days=20,
        n_mixtures=100,
        seed=9090,
    )
    eligible = results[results["eligible_90pct_log_cagr"]]
    pool = eligible if not eligible.empty else results
    selected_alpha = float(
        pool.sort_values(
            ["max_drawdown", "sharpe_0rf"], ascending=[False, False]
        ).index[0]
    )
    results["selected_candidate"] = results.index == selected_alpha
    output_path = (
        Path(__file__).resolve().parents[2] / "cache" / "block_utility_monte_carlo.csv"
    )
    results.to_csv(output_path, float_format="%.6f")
    print(f"Selected mix: CRRA={selected_alpha:.3f}, log={1-selected_alpha:.3f}")
    print(results.loc[sorted(set([0.0, 1.0, selected_alpha]))].round(3).to_string())
    _plot_paths(
        "4-week CRRA/log utility mix",
        {
            "pure_log": paths[0.0],
            "selected_mix": paths[selected_alpha],
            "pure_crra": paths[1.0],
        },
    )


def main2() -> None:
    """Plot the selected 4-week utility mix over the extended 10-year history."""
    returns = load_returns(period="10y")
    results, paths = monte_carlo_block_utility_mix(
        returns,
        ExperimentConfig(n_simulations=250),
        horizon_days=20,
        n_mixtures=100,
        seed=9090,
    )
    eligible = results[results["eligible_90pct_log_cagr"]]
    pool = eligible if not eligible.empty else results
    selected_alpha = float(
        pool.sort_values(
            ["max_drawdown", "sharpe_0rf"], ascending=[False, False]
        ).index[0]
    )
    print(f"Selected mix: CRRA={selected_alpha:.3f}, log={1-selected_alpha:.3f}")
    print(results.loc[sorted(set([0.0, 1.0, selected_alpha]))].round(3).to_string())
    _plot_paths(
        "10-year 4-week CRRA/log utility mix (synthetic pre-listing BOXX)",
        {
            "pure_log": paths[0.0],
            "selected_mix": paths[selected_alpha],
            "pure_crra": paths[1.0],
        },
    )


def _plot_paths(title: str, paths: dict[str, pd.Series]) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for name, path in paths.items():
        wealth = (1 + path).cumprod()
        axes[0].plot(wealth.index, wealth, label=name)
        axes[1].plot(wealth.index, wealth / wealth.cummax() - 1, label=name)
    axes[0].set_ylabel("Growth of $1")
    axes[1].set_ylabel("Drawdown")
    axes[1].set_xlabel("Date")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle(title)
    figure.tight_layout()
    plt.show()
