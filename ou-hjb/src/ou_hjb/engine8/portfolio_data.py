from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .portfolio_config import PortfolioConfig


@dataclass
class PortfolioData:
    daily: pd.DataFrame
    markets: pd.DataFrame
    train_markets: pd.DataFrame
    validation_markets: pd.DataFrame
    backtest_daily: pd.DataFrame


def _covariance_from_history(
    returns: pd.DataFrame,
    position: int,
    window: int,
    annual_volatility: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    sample = returns.iloc[max(0, position - window) : position]
    if len(sample) < min(window, 50):
        raise ValueError("Insufficient past returns to form the rolling correlation.")
    correlation = sample.corr().to_numpy(dtype=float)
    correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    correlation = np.clip(correlation, -0.999, 0.999)
    np.fill_diagonal(correlation, 1.0)
    covariance = np.diag(annual_volatility) @ correlation @ np.diag(annual_volatility)
    covariance = 0.5 * (covariance + covariance.T)
    eig_min = float(np.min(np.linalg.eigvalsh(covariance)))
    if eig_min <= 1e-10:
        covariance += np.eye(3) * (1e-10 - eig_min + 1e-10)
        annual_volatility = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(annual_volatility, annual_volatility)
        np.fill_diagonal(correlation, 1.0)
    return covariance, correlation


def load_portfolio_data(cfg: PortfolioConfig) -> PortfolioData:
    daily_path = cfg.source_dir / "daily_portfolio.csv"
    monthly_path = cfg.source_dir / "monthly_bayesian_garch.csv"
    for path in (daily_path, monthly_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required saved main6 data not found: {path}. "
                "Run the existing main6 data pipeline first."
            )
    daily = pd.read_csv(daily_path, parse_dates=["date"])
    daily = daily.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return_columns = [f"return_{ticker}" for ticker in cfg.tickers]
    missing_returns = [column for column in return_columns if column not in daily]
    if missing_returns:
        raise ValueError(f"Missing realized return columns: {missing_returns}")
    returns = daily.set_index("date")[return_columns].astype(float)
    returns.columns = list(cfg.tickers)

    monthly = pd.read_csv(monthly_path, parse_dates=["date"])
    monthly = monthly[monthly["ticker"].isin(cfg.tickers)].copy()
    market_rows: list[dict] = []
    for date, group in monthly.groupby("date", sort=True):
        by_ticker = group.set_index("ticker").reindex(cfg.tickers)
        if by_ticker[["historical_mean_annual", "garch_next_vol_annual"]].isna().any().any():
            continue
        means = by_ticker["historical_mean_annual"].to_numpy(dtype=float)
        vols = by_ticker["garch_next_vol_annual"].to_numpy(dtype=float)
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(vols)) or np.any(vols <= 0):
            continue
        end_pos = int(returns.index.searchsorted(date, side="left"))
        covariance, correlation = _covariance_from_history(
            returns, end_pos, cfg.estimation_window, vols
        )
        row = {"date": date}
        row.update({f"mu_{ticker}": means[i] for i, ticker in enumerate(cfg.tickers)})
        row.update({f"garch_vol_{ticker}": vols[i] for i, ticker in enumerate(cfg.tickers)})
        for i, ticker_i in enumerate(cfg.tickers):
            for j, ticker_j in enumerate(cfg.tickers):
                row[f"corr_{ticker_i}_{ticker_j}"] = float(correlation[i, j])
                row[f"cov_{ticker_i}_{ticker_j}"] = float(covariance[i, j])
        market_rows.append(row)
    markets = pd.DataFrame(market_rows).sort_values("date").reset_index(drop=True)
    train_start = pd.Timestamp(cfg.train_start)
    train_end = pd.Timestamp(cfg.train_end)
    validation_end = pd.Timestamp(cfg.validation_end)
    train_markets = markets[
        (markets.date >= train_start) & (markets.date < train_end)
    ].copy()
    validation_markets = markets[
        (markets.date >= train_end) & (markets.date < validation_end)
    ].copy()
    if len(train_markets) < 12 or len(validation_markets) < 3:
        raise ValueError(
            "Need at least 12 training months and 3 held-out validation months; "
            f"found {len(train_markets)} and {len(validation_markets)}."
        )
    backtest_start = pd.Timestamp(cfg.backtest_start)
    backtest_daily = daily[daily.date >= backtest_start].copy().reset_index(drop=True)
    if backtest_daily.empty:
        raise ValueError(f"No realized daily returns on or after {backtest_start.date()}.")
    if not np.all(np.isfinite(backtest_daily[return_columns].to_numpy(dtype=float))):
        raise ValueError("Saved realized daily returns contain non-finite values.")
    return PortfolioData(
        daily=daily,
        markets=markets,
        train_markets=train_markets,
        validation_markets=validation_markets,
        backtest_daily=backtest_daily,
    )

