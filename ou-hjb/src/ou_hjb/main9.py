"""Customizable multi-asset CRRA value-network portfolio (default V/KO/LIN/VOO).

The residual allocation may optionally be treated as BOXX with a constant
annual yield. When disabled, residual cash earns the configured cash rate.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import main8_boxx as engine
from .engine7.config import Engine7Config


@dataclass(frozen=True)
class Main9Config(Engine7Config):
    gamma: float = 2.0
    tickers: tuple[str, ...] = ("V", "KO", "LIN", "VOO")
    include_boxx: bool = False
    boxx_ticker: str = "BOXX"
    boxx_annual_return: float = 0.03
    cash_annual_return: float = 0.0
    output_dir: Path = Path(__file__).resolve().parents[2] / "results" / "main9"
    start_date: str = "2010-01-01"
    end_date: str | None = "2026-12-25"
    train_start: str = "2010-01-01"
    train_end: str = "2018-01-01"
    validation_end: str = "2019-01-01"
    backtest_start: str = "2019-01-01"
    estimation_window: int = 252
    weekly_interval_days: int = 5
    initial_weights: tuple[float, ...] | None = None
    initial_risky_fraction: float = 0.80
    initial_wealth: float = 100_000.0
    prior_excess_mean_annual: float = 0.0
    prior_sd_annual: float = 0.10
    hidden_layer_sizes: tuple[int, ...] = (96, 96)
    collocation_batch_size: int = 192
    validation_collocation_points: int = 384
    max_iterations: int = 240
    validation_interval: int = 10
    patience: int = 8
    learning_rate: float = 8e-4
    market_input_scale_floor: float = 1e-3
    state_boundary_fraction: float = 0.20
    random_seed: int = 817

    @property
    def effective_cash_return(self) -> float:
        return self.boxx_annual_return if self.include_boxx else self.cash_annual_return

    @property
    def cash_name(self) -> str:
        return self.boxx_ticker if self.include_boxx else "CASH"


CFG = Main9Config()


def _validate_config(cfg: Main9Config) -> None:
    if not cfg.tickers or len(set(cfg.tickers)) != len(cfg.tickers):
        raise ValueError("Provide one or more distinct risky tickers.")
    if cfg.boxx_ticker in cfg.tickers:
        raise ValueError(
            f"{cfg.boxx_ticker} is the optional constant-yield residual asset; "
            "do not also list it among risky tickers."
        )
    if not 0.0 <= cfg.initial_risky_fraction <= 1.0:
        raise ValueError("initial_risky_fraction must be between zero and one.")
    if cfg.initial_weights is not None:
        w = np.asarray(cfg.initial_weights, dtype=float)
        if w.shape != (len(cfg.tickers),) or not np.all(np.isfinite(w)):
            raise ValueError("initial_weights must have one finite value per ticker.")
        if np.any(w < 0.0) or w.sum() > 1.0 + 1e-12:
            raise ValueError(
                "Initial risky weights must be nonnegative and sum to at most one."
            )


def _initial_weights(cfg: Main9Config) -> np.ndarray:
    if cfg.initial_weights is not None:
        return np.asarray(cfg.initial_weights, dtype=float)
    return np.full(len(cfg.tickers), cfg.initial_risky_fraction / len(cfg.tickers))


def _simplex_projection(x: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    if x.sum() <= 1.0:
        return x
    ordered = np.sort(x)[::-1]
    cumulative = np.cumsum(ordered)
    indices = np.arange(1, len(x) + 1)
    active = np.flatnonzero(ordered - (cumulative - 1.0) / indices > 0)
    theta = (cumulative[active[-1]] - 1.0) / (active[-1] + 1)
    result = np.maximum(np.asarray(x) - theta, 0.0)
    if result.sum() > 1.0:
        result /= result.sum()
    return result


def _performance_metrics(returns: pd.Series, initial: float, final: float, cash_rate: float) -> dict:
    values = returns.astype(float).to_numpy()
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Performance metrics require finite, non-empty returns.")
    periods = len(values)
    years = periods / 252.0
    daily_rf = float(np.expm1(cash_rate / 252.0))
    excess = values - daily_rf
    daily_vol = float(np.std(values, ddof=1)) if periods > 1 else 0.0
    annual_vol = daily_vol * np.sqrt(252.0)
    downside_dev = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2) * 252.0))
    wealth_index = np.cumprod(1.0 + values)
    max_dd = float(np.min(wealth_index / np.maximum.accumulate(wealth_index) - 1.0))
    cagr = float((final / initial) ** (1.0 / years) - 1.0) if years > 0 else 0.0
    return {
        "total_return": float(final / initial - 1.0),
        "cagr": cagr,
        "annualized_arithmetic_return": float(values.mean() * 252.0),
        "annualized_volatility": float(annual_vol),
        "sharpe_ratio": float(np.sqrt(252.0) * excess.mean() / daily_vol) if daily_vol > 0 else 0.0,
        "sortino_ratio": float(excess.mean() * 252.0 / downside_dev) if downside_dev > 0 else 0.0,
        "maximum_drawdown": max_dd,
        "calmar_ratio": float(cagr / abs(max_dd)) if max_dd < 0 else 0.0,
        "positive_day_rate": float(np.mean(values > 0.0)),
        "best_day_return": float(values.max()),
        "worst_day_return": float(values.min()),
        "observations": int(periods),
        "risk_free_rate_annual": float(cash_rate),
    }


def _backtest(model, returns, markets, cfg: Main9Config):
    days = returns.loc[returns.index >= pd.Timestamp(cfg.backtest_start)]
    if days.empty:
        raise ValueError("No realized returns found in the configured backtest period.")
    market_by_month = {
        (r.date.year, r.date.month): r for r in markets.itertuples(index=False)
    }
    n = len(cfg.tickers)
    weights = _initial_weights(cfg)
    benchmark_weights = weights.copy()
    wealth = benchmark_wealth = float(cfg.initial_wealth)
    cash_daily = float(np.expm1(cfg.effective_cash_return / 252.0))
    monthly_rows, weekly_rows, daily_rows = [], [], []
    active_month = None
    last_update = -(10**9)
    week_counter = 0

    for position, (date, observed_returns) in enumerate(days.iterrows()):
        realized = observed_returns.to_numpy(dtype=float)
        old_wealth, old_benchmark = wealth, benchmark_wealth
        gross = float(
            weights @ (1.0 + realized) + (1.0 - weights.sum()) * (1.0 + cash_daily)
        )
        benchmark_gross = float(
            benchmark_weights @ (1.0 + realized)
            + (1.0 - benchmark_weights.sum()) * (1.0 + cash_daily)
        )
        if gross <= 0.0 or benchmark_gross <= 0.0:
            raise FloatingPointError(
                f"Non-positive portfolio wealth factor on {date.date()}."
            )
        wealth *= gross
        benchmark_wealth *= benchmark_gross
        weights = weights * (1.0 + realized) / gross
        benchmark_weights = benchmark_weights * (1.0 + realized) / benchmark_gross

        month = (date.year, date.month)
        if month != active_month:
            market = market_by_month.get(month)
            if market is None:
                raise ValueError(f"No monthly market estimate for {month}.")
            means = np.asarray(
                [getattr(market, f"mu_{ticker}") for ticker in cfg.tickers]
            )
            covariance = np.asarray(
                [
                    [getattr(market, f"cov_{a}_{b}") for b in cfg.tickers]
                    for a in cfg.tickers
                ]
            )
            active_month = month
            last_update = -(10**9)
            week_counter = 0
            monthly_rows.append(
                {
                    "date": date,
                    **{
                        f"mu_{ticker}": means[i] for i, ticker in enumerate(cfg.tickers)
                    },
                    **{
                        f"garch_vol_{ticker}": getattr(market, f"garch_vol_{ticker}")
                        for ticker in cfg.tickers
                    },
                    "cash_asset": cfg.cash_name,
                    "cash_annual_return": cfg.effective_cash_return,
                }
            )

        update_due = position - last_update >= cfg.weekly_interval_days
        turnover = 0.0
        policy_time = min(week_counter * cfg.weekly_interval_days / 252.0, cfg.horizon)
        if update_due:
            dt = cfg.weekly_interval_days / 252.0
            with torch.enable_grad():
                control = (
                    model.policy(
                        torch.tensor([policy_time], dtype=torch.float32),
                        torch.as_tensor(weights[None, :], dtype=torch.float32),
                        torch.as_tensor(means[None, :], dtype=torch.float32),
                        torch.as_tensor(covariance[None, :, :], dtype=torch.float32),
                        cfg,
                    )[0]
                    .cpu()
                    .numpy()
                    .astype(float)
                )
            next_weights = _simplex_projection(weights + control * dt)
            control = (next_weights - weights) / dt
            turnover = float(np.abs(next_weights - weights).sum())
            weights = next_weights
            last_update = position
            week_counter += 1
            weekly_rows.append(
                {
                    "date": date,
                    **{
                        f"weight_{ticker}": weights[i]
                        for i, ticker in enumerate(cfg.tickers)
                    },
                    f"weight_{cfg.cash_name}": max(0.0, 1.0 - weights.sum()),
                    **{
                        f"control_{ticker}": control[i]
                        for i, ticker in enumerate(cfg.tickers)
                    },
                    f"control_{cfg.cash_name}": -float(control.sum()),
                    "turnover": turnover,
                    "wealth": wealth,
                    "policy_time": policy_time,
                }
            )
        daily_rows.append(
            {
                "date": date,
                "wealth": wealth,
                "benchmark_wealth": benchmark_wealth,
                **{
                    f"weight_{ticker}": weights[i]
                    for i, ticker in enumerate(cfg.tickers)
                },
                f"weight_{cfg.cash_name}": max(0.0, 1.0 - weights.sum()),
                **{
                    f"return_{ticker}": realized[i]
                    for i, ticker in enumerate(cfg.tickers)
                },
                f"return_{cfg.cash_name}": cash_daily,
                "portfolio_return": wealth / old_wealth - 1.0,
                "benchmark_return": benchmark_wealth / old_benchmark - 1.0,
                "weekly_policy_applied": update_due,
                "turnover": turnover,
            }
        )

    daily = pd.DataFrame(daily_rows)
    weekly = pd.DataFrame(weekly_rows)
    monthly = pd.DataFrame(monthly_rows)
    drawdown = daily.wealth / daily.wealth.cummax() - 1.0
    alloc_cols = [f"weight_{ticker}" for ticker in cfg.tickers] + [
        f"weight_{cfg.cash_name}"
    ]
    summary = {
        "initial_wealth": cfg.initial_wealth,
        "final_wealth": float(daily.wealth.iloc[-1]),
        "final_benchmark_wealth": float(daily.benchmark_wealth.iloc[-1]),
        "total_return": float(daily.wealth.iloc[-1] / cfg.initial_wealth - 1.0),
        "benchmark_total_return": float(
            daily.benchmark_wealth.iloc[-1] / cfg.initial_wealth - 1.0
        ),
        "maximum_drawdown": float(drawdown.min()),
        "monthly_parameter_updates": int(len(monthly)),
        "weekly_policy_updates": int(len(weekly)),
        "monthly_hjb_solves": 0,
        "policy_model": "main8 CRRA conditional value network",
        "risky_tickers": list(cfg.tickers),
        "cash_asset": cfg.cash_name,
        "cash_asset_enabled_as_boxx": cfg.include_boxx,
        "cash_annual_return": cfg.effective_cash_return,
        "cash_return_applied_before_boxx_listing": bool(cfg.include_boxx),
        "backtest_start": str(daily.date.iloc[0].date()),
        "backtest_end": str(daily.date.iloc[-1].date()),
        "daily_observations": int(len(daily)),
        "minimum_weight": float(daily[alloc_cols].min().min()),
        "maximum_weight_sum_error": float(
            (daily[alloc_cols].sum(axis=1) - 1.0).abs().max()
        ),
    }
    summary["strategy_metrics"] = _performance_metrics(
        daily.portfolio_return,
        cfg.initial_wealth,
        float(daily.wealth.iloc[-1]),
        cfg.effective_cash_return,
    )
    summary["benchmark_metrics"] = _performance_metrics(
        daily.benchmark_return,
        cfg.initial_wealth,
        float(daily.benchmark_wealth.iloc[-1]),
        cfg.effective_cash_return,
    )
    return {"daily": daily, "weekly": weekly, "monthly": monthly, "summary": summary}


def _save_outputs(result, markets, diagnostics, history, model, training_info, cfg):
    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    result["daily"].to_csv(out / "daily_portfolio.csv", index=False)
    result["weekly"].to_csv(out / "weekly_allocations.csv", index=False)
    result["monthly"].to_csv(out / "monthly_parameters.csv", index=False)
    markets.to_csv(out / "market_scenarios.csv", index=False)
    diagnostics.to_csv(out / "monthly_bayesian_garch.csv", index=False)
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    config_json = {
        k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()
    }
    config_json["effective_cash_return"] = cfg.effective_cash_return
    config_json["cash_asset_name"] = cfg.cash_name
    (out / "config.json").write_text(
        json.dumps(config_json, indent=2), encoding="utf-8"
    )
    (out / "backtest_summary.json").write_text(
        json.dumps(result["summary"] | {"training": training_info}, indent=2),
        encoding="utf-8",
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "center": model.center,
            "scale": model.scale,
            "config": config_json,
        },
        out / "value_network.pt",
    )

    daily = result["daily"]
    dates = pd.to_datetime(daily.date)
    allocation_names = [*cfg.tickers, cfg.cash_name]
    allocation_cols = [f"weight_{name}" for name in allocation_names]
    allocation_values = [daily[column].to_numpy(float) for column in allocation_cols]
    drawdown = daily.wealth / daily.wealth.cummax() - 1.0
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(dates, daily.wealth, label="Strategy")
    ax.plot(dates, daily.benchmark_wealth, label="Buy and hold")
    ax.axhline(cfg.initial_wealth, color="black", ls="--", label="Initial wealth")
    ax.set_title("Portfolio Performance")
    ax.set_ylabel("Wealth")
    ax.grid(alpha=0.25)
    ax.legend()
    strategy_metrics = result["summary"].get("strategy_metrics")
    benchmark_metrics = result["summary"].get("benchmark_metrics")
    if strategy_metrics and benchmark_metrics:
        text = (
            "Strategy  "
            f"CAGR {strategy_metrics['cagr']:.1%} | Vol {strategy_metrics['annualized_volatility']:.1%} | "
            f"Sharpe {strategy_metrics['sharpe_ratio']:.2f} | MDD {strategy_metrics['maximum_drawdown']:.1%}\n"
            "Buy & Hold  "
            f"CAGR {benchmark_metrics['cagr']:.1%} | Vol {benchmark_metrics['annualized_volatility']:.1%} | "
            f"Sharpe {benchmark_metrics['sharpe_ratio']:.2f} | MDD {benchmark_metrics['maximum_drawdown']:.1%}"
        )
        ax.text(
            0.01, 0.98, text, transform=ax.transAxes, va="top", fontsize=8,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
        )
    fig.tight_layout()
    fig.savefig(fig_dir / "portfolio_performance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(dates, drawdown, 0, color="tab:red", alpha=0.3)
    ax.plot(dates, drawdown, color="tab:red")
    ax.axhline(
        drawdown.min(), ls="--", color="black", label=f"MDD {drawdown.min():.1%}"
    )
    ax.set_title("Drawdown")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "drawdown.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.stackplot(dates, *allocation_values, labels=allocation_names)
    ax.set_ylim(0, 1)
    ax.set_title("Asset Allocation")
    ax.legend(ncol=3)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "asset_allocation.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dates, daily.portfolio_return, lw=0.7, label="Daily return")
    ax2 = ax.twinx()
    ax2.plot(dates, daily.wealth / cfg.initial_wealth - 1, color="black", alpha=0.7)
    ax.set_title("Portfolio Returns")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "portfolio_returns.png", dpi=150)
    plt.close(fig)

    diagnostics = diagnostics.copy()
    diagnostics["date"] = pd.to_datetime(diagnostics.date)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ticker in cfg.tickers:
        series = diagnostics[diagnostics.ticker == ticker]
        axes[0].plot(series.date, series.posterior_mean_total_annual, label=ticker)
        axes[1].plot(series.date, series.posterior_sd_annual, label=ticker)
        axes[2].plot(series.date, series.garch_next_vol_annual, label=ticker)
    for ax, title in zip(
        axes,
        [
            "Bayesian posterior mean",
            "Posterior standard deviation",
            "GARCH conditional volatility",
        ],
    ):
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(fig_dir / "bayesian_garch_diagnostics.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(15, 11))
    axes = axes.ravel()
    axes[0].plot(dates, daily.wealth, label="Strategy")
    axes[0].plot(dates, daily.benchmark_wealth, label="Buy and hold")
    axes[0].legend()
    axes[0].set_title("Wealth")
    axes[1].plot(dates, drawdown)
    axes[1].set_title("Drawdown")
    axes[2].stackplot(dates, *allocation_values, labels=allocation_names)
    axes[2].legend(ncol=3)
    axes[2].set_title("Allocation")
    axes[3].plot(dates, daily.portfolio_return)
    axes[3].set_title("Daily returns")
    for ticker in cfg.tickers:
        series = diagnostics[diagnostics.ticker == ticker]
        axes[4].plot(series.date, series.posterior_mean_total_annual, label=ticker)
        axes[5].plot(series.date, series.garch_next_vol_annual, label=ticker)
    axes[4].set_title("Posterior means")
    axes[5].set_title("GARCH volatility")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "dashboard.png", dpi=150)
    plt.close(fig)


def run(cfg: Main9Config = CFG):
    _validate_config(cfg)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    returns = engine._download_returns(cfg)
    markets, diagnostics = engine._estimate_markets(returns, cfg)
    train = markets[
        (markets.date >= pd.Timestamp(cfg.train_start))
        & (markets.date < pd.Timestamp(cfg.train_end))
    ]
    validation = markets[
        (markets.date >= pd.Timestamp(cfg.train_end))
        & (markets.date < pd.Timestamp(cfg.validation_end))
    ]
    if len(train) < 12 or len(validation) < 3:
        raise ValueError(
            f"Insufficient train/validation months: {len(train)}/{len(validation)}."
        )
    model, history, training_info = engine._train(train, validation, cfg)
    result = _backtest(model, returns, markets, cfg)
    _save_outputs(result, markets, diagnostics, history, model, training_info, cfg)
    print(json.dumps(result["summary"], indent=2))
    for label in ("strategy_metrics", "benchmark_metrics"):
        metrics = result["summary"][label]
        print(
            f"{label}: CAGR={metrics['cagr']:.2%}, "
            f"volatility={metrics['annualized_volatility']:.2%}, "
            f"Sharpe={metrics['sharpe_ratio']:.3f}, "
            f"Sortino={metrics['sortino_ratio']:.3f}, "
            f"MDD={metrics['maximum_drawdown']:.2%}, "
            f"Calmar={metrics['calmar_ratio']:.3f}"
        )
    print("Saved:", cfg.output_dir.resolve())
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Customizable main9 multi-asset CRRA portfolio"
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=list(CFG.tickers),
        help="Risky assets, e.g. V KO LIN VOO",
    )
    cash = parser.add_mutually_exclusive_group()
    cash.add_argument(
        "--include-boxx",
        action="store_true",
        help="Use residual cash as BOXX at the configured constant yield",
    )
    cash.add_argument(
        "--exclude-boxx",
        action="store_true",
        help="Use ordinary cash at --cash-annual-return (default)",
    )
    parser.add_argument(
        "--boxx-annual-return", type=float, default=CFG.boxx_annual_return
    )
    parser.add_argument(
        "--cash-annual-return", type=float, default=CFG.cash_annual_return
    )
    parser.add_argument(
        "--initial-weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional starting weights for each risky ticker",
    )
    parser.add_argument(
        "--initial-risky-fraction", type=float, default=CFG.initial_risky_fraction
    )
    parser.add_argument("--iterations", type=int, default=CFG.max_iterations)
    parser.add_argument("--output-dir", type=Path, default=CFG.output_dir)
    parser.add_argument("--start-date", default=CFG.start_date)
    parser.add_argument("--end-date", default=CFG.end_date)
    parser.add_argument("--backtest-start", default=CFG.backtest_start)
    args = parser.parse_args()
    cfg = replace(
        CFG,
        tickers=tuple(args.tickers),
        include_boxx=args.include_boxx,
        boxx_annual_return=args.boxx_annual_return,
        cash_annual_return=args.cash_annual_return,
        initial_weights=(
            None if args.initial_weights is None else tuple(args.initial_weights)
        ),
        initial_risky_fraction=args.initial_risky_fraction,
        max_iterations=args.iterations,
        output_dir=args.output_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        backtest_start=args.backtest_start,
    )
    run(cfg)


if __name__ == "__main__":
    main()
