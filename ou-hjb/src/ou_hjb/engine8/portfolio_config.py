from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import Engine8Config


@dataclass(frozen=True)
class PortfolioConfig(Engine8Config):
    """Three-risky-asset value-network and monthly/weekly backtest settings."""

    output_dir: Path = (
        Path(__file__).resolve().parents[3] / "results" / "main8_portfolio"
    )
    source_dir: Path = Path(__file__).resolve().parents[3] / "results" / "main6"
    tickers: tuple[str, str, str] = ("V", "KO", "LIN")
    train_start: str = "2016-01-01"
    train_end: str = "2019-01-01"
    validation_end: str = "2020-01-01"
    backtest_start: str = "2020-01-01"
    estimation_window: int = 252
    weekly_interval_days: int = 5
    initial_weights: tuple[float, float, float] = (0.20, 0.20, 0.20)
    initial_wealth: float = 100_000.0
    transaction_cost_bps: float = 0.0
    hidden_layer_sizes: tuple[int, ...] = (64, 64)
    collocation_batch_size: int = 256
    validation_collocation_points: int = 768
    max_iterations: int = 600
    validation_interval: int = 10
    patience: int = 12
    learning_rate: float = 8e-4
    market_input_scale_floor: float = 1e-3
    state_boundary_fraction: float = 0.20
    simplex_boundary_epsilon: float = 1e-6


CFG_PORTFOLIO = PortfolioConfig()

