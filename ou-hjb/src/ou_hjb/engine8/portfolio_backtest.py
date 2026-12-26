from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .. import main4
from .portfolio_config import PortfolioConfig
from .portfolio_data import PortfolioData
from .portfolio_network import PortfolioValueNetwork, covariance_features
from .portfolio_optimizer import covariance_features_np


def _market_from_row(row: pd.Series, cfg: PortfolioConfig):
    means = np.asarray([row[f"mu_{ticker}"] for ticker in cfg.tickers], dtype=float)
    covariance = np.asarray(
        [
            [row[f"cov_{first}_{second}"] for second in cfg.tickers]
            for first in cfg.tickers
        ],
        dtype=float,
    )
    return means, covariance


def _control(
    model: PortfolioValueNetwork,
    time: float,
    weights: np.ndarray,
    means: np.ndarray,
    covariance: np.ndarray,
    cfg: PortfolioConfig,
) -> np.ndarray:
    t = torch.tensor([time], dtype=torch.float32)
    w = torch.as_tensor(weights[None, :], dtype=torch.float32)
    mu = torch.as_tensor(means[None, :], dtype=torch.float32)
    sigma = torch.as_tensor(covariance[None, :, :], dtype=torch.float32)
    with torch.enable_grad():
        prediction = model.policy(t, w, mu, sigma, cfg)
    return prediction[0].cpu().numpy().astype(float)


def _annual_metrics(returns: pd.Series, initial: float, final: float) -> dict:
    periods = max(len(returns), 1)
    years = periods / 252.0
    daily = returns.astype(float)
    sd = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    sharpe = float(np.sqrt(252.0) * daily.mean() / sd) if sd > 0.0 else 0.0
    return {
        "cagr": float((final / initial) ** (1.0 / years) - 1.0) if years > 0 else 0.0,
        "annualized_volatility": float(sd * np.sqrt(252.0)),
        "sharpe_zero_rate": sharpe,
    }


def run_portfolio_backtest(
    model: PortfolioValueNetwork,
    data: PortfolioData,
    training_info: dict,
    cfg: PortfolioConfig,
):
    test_days = data.backtest_daily.reset_index(drop=True)
    markets = data.markets.copy()
    markets["date"] = pd.to_datetime(markets["date"])
    market_by_month = {
        (pd.Timestamp(row["date"]).year, pd.Timestamp(row["date"]).month): row
        for _, row in markets.iterrows()
    }
    train_features = np.concatenate(
        (
            data.train_markets[[f"mu_{t}" for t in cfg.tickers]].to_numpy(float),
            np.stack(
                [
                    covariance_features_np(
                        np.asarray(
                            [
                                [row[f"cov_{first}_{second}"] for second in cfg.tickers]
                                for first in cfg.tickers
                            ],
                            dtype=float,
                        )
                    )
                    for _, row in data.train_markets.iterrows()
                ]
            ),
        ),
        axis=1,
    )
    feature_min = train_features.min(axis=0)
    feature_max = train_features.max(axis=0)

    weights = np.asarray(cfg.initial_weights, dtype=float)
    if weights.shape != (3,) or np.any(weights < 0) or weights.sum() > 1.0 + 1e-12:
        raise ValueError("Initial risky weights must be nonnegative and sum to at most one.")
    wealth = float(cfg.initial_wealth)
    benchmark_wealth = float(cfg.initial_wealth)
    benchmark_weights = weights.copy()
    active_month = None
    last_update_position = None
    weekly_counter = 0
    current_means = None
    current_covariance = None
    weekly_rows: list[dict] = []
    daily_rows: list[dict] = []
    monthly_rows: list[dict] = []
    backtest_started = perf_counter()

    return_cols = [f"return_{ticker}" for ticker in cfg.tickers]
    for position, row in test_days.iterrows():
        date = pd.Timestamp(row["date"])
        month = (date.year, date.month)
        old_wealth = wealth
        old_benchmark_wealth = benchmark_wealth
        asset_returns = np.asarray([row[column] for column in return_cols], dtype=float)

        portfolio_gross = float(weights @ (1.0 + asset_returns) + (1.0 - weights.sum()))
        benchmark_gross = float(
            benchmark_weights @ (1.0 + asset_returns)
            + (1.0 - benchmark_weights.sum())
        )
        if portfolio_gross <= 0.0 or benchmark_gross <= 0.0:
            raise FloatingPointError(f"Non-positive wealth factor on {date.date()}.")
        wealth *= portfolio_gross
        benchmark_wealth *= benchmark_gross
        weights = weights * (1.0 + asset_returns) / portfolio_gross
        benchmark_weights = benchmark_weights * (1.0 + asset_returns) / benchmark_gross

        if month != active_month:
            market_row = market_by_month.get(month)
            if market_row is None:
                raise ValueError(f"No saved monthly market estimate for {month}.")
            current_means, current_covariance = _market_from_row(market_row, cfg)
            active_month = month
            last_update_position = None
            weekly_counter = 0
            market_feature = np.concatenate(
                (current_means, covariance_features(torch.tensor(current_covariance)).numpy())
            )
            outside = bool(
                np.any(market_feature < feature_min - 1e-8)
                or np.any(market_feature > feature_max + 1e-8)
            )
            monthly_rows.append(
                {
                    "date": date,
                    **{f"historical_mean_{ticker}": current_means[i] for i, ticker in enumerate(cfg.tickers)},
                    **{f"garch_vol_{ticker}": float(market_row[f"garch_vol_{ticker}"]) for ticker in cfg.tickers},
                    **{f"corr_{cfg.tickers[i]}_{cfg.tickers[j]}": float(market_row[f"corr_{cfg.tickers[i]}_{cfg.tickers[j]}"]) for i in range(3) for j in range(i + 1, 3)},
                    "market_input_outside_training_range": outside,
                }
            )

        due_weekly = last_update_position is None or position - last_update_position >= cfg.weekly_interval_days
        applied_control = np.zeros(3, dtype=float)
        transaction_cost = 0.0
        turnover = 0.0
        if due_weekly:
            dt_week = cfg.weekly_interval_days / 252.0
            policy_time = float(min(weekly_counter * dt_week, cfg.horizon))
            raw_control = _control(
                model,
                policy_time,
                weights,
                current_means,
                current_covariance,
                cfg,
            )
            new_weights = main4.project_long_only_simplex(
                weights + raw_control * dt_week
            )
            applied_control = (new_weights - weights) / dt_week
            turnover = float(np.abs(new_weights - weights).sum())
            transaction_cost = wealth * turnover * cfg.transaction_cost_bps / 10_000.0
            wealth = max(wealth - transaction_cost, 1e-12)
            weights = new_weights
            weekly_rows.append(
                {
                    "date": date,
                    **{f"weight_{ticker}": weights[i] for i, ticker in enumerate(cfg.tickers)},
                    **{f"control_{ticker}": applied_control[i] for i, ticker in enumerate(cfg.tickers)},
                    "cash_weight": 1.0 - float(weights.sum()),
                    "turnover": turnover,
                    "transaction_cost": transaction_cost,
                    "wealth": wealth,
                    "parameter_month": f"{month[0]}-{month[1]:02d}",
                    "policy_time": policy_time,
                }
            )
            last_update_position = position
            weekly_counter += 1

        daily_rows.append(
            {
                "date": date,
                "wealth": wealth,
                "benchmark_wealth": benchmark_wealth,
                **{f"weight_{ticker}": weights[i] for i, ticker in enumerate(cfg.tickers)},
                "cash_weight": 1.0 - float(weights.sum()),
                **{f"return_{ticker}": asset_returns[i] for i, ticker in enumerate(cfg.tickers)},
                "portfolio_return": float(wealth / old_wealth - 1.0),
                "benchmark_return": float(benchmark_wealth / old_benchmark_wealth - 1.0),
                "market_mean_norm": float(np.linalg.norm(current_means)),
                "market_covariance_trace": float(np.trace(current_covariance)),
                "weekly_policy_applied": due_weekly,
                "transaction_cost": transaction_cost,
            }
        )

    daily_frame = pd.DataFrame(daily_rows)
    weekly_frame = pd.DataFrame(weekly_rows)
    monthly_frame = pd.DataFrame(monthly_rows)
    peak = daily_frame["wealth"].cummax()
    drawdown = daily_frame["wealth"] / peak - 1.0
    initial = cfg.initial_wealth
    summary = {
        "initial_wealth": initial,
        "final_wealth": float(daily_frame.wealth.iloc[-1]),
        "final_benchmark_wealth": float(daily_frame.benchmark_wealth.iloc[-1]),
        "total_return": float(daily_frame.wealth.iloc[-1] / initial - 1.0),
        "benchmark_total_return": float(daily_frame.benchmark_wealth.iloc[-1] / initial - 1.0),
        "maximum_drawdown": float(drawdown.min()),
        "monthly_parameter_updates": int(len(monthly_frame)),
        "weekly_policy_updates": int(len(weekly_frame)),
        "monthly_hjb_solves": 0,
        "value_network_policy_used": True,
        "policy_model": "main8 portfolio-conditioned CRRA value network",
        "market_mean_model": "trailing historical arithmetic mean, annualized",
        "volatility_model": "saved main6 per-asset GARCH(1,1) one-step forecast",
        "correlation_model": f"trailing {cfg.estimation_window}-session sample correlation",
        "cash_return_assumption": 0.0,
        "backtest_start": str(daily_frame.date.iloc[0].date()),
        "backtest_end": str(daily_frame.date.iloc[-1].date()),
        "daily_observations": int(len(daily_frame)),
        "average_cash_weight": float(daily_frame.cash_weight.mean()),
        "market_inputs_outside_training_range": int(
            monthly_frame.market_input_outside_training_range.sum()
        ),
        "training": training_info,
    }
    summary.update({f"portfolio_{k}": v for k, v in _annual_metrics(daily_frame.portfolio_return, initial, float(daily_frame.wealth.iloc[-1])).items()})
    summary.update({f"benchmark_{k}": v for k, v in _annual_metrics(daily_frame.benchmark_return, initial, float(daily_frame.benchmark_wealth.iloc[-1])).items()})
    return {
        "daily_portfolio": daily_frame,
        "weekly_allocations": weekly_frame,
        "monthly_parameters": monthly_frame,
        "summary": summary,
        "backtest_seconds": perf_counter() - backtest_started,
    }
