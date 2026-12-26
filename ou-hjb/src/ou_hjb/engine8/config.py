from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..engine7.config import Engine7Config


@dataclass(frozen=True)
class Engine8Config(Engine7Config):
    """main7 economics and grid with value-PDE training settings."""

    output_dir: Path = Path(__file__).resolve().parents[3] / "results" / "main8"
    lambda_hjb: float = 1.0
    lambda_terminal: float = 10.0
    collocation_batch_size: int = 256
    validation_time_points: int = 25
    validation_state_points: int = 51
    max_iterations: int = 600
    learning_rate: float = 1e-3
    validation_interval: int = 10
    patience: int = 10
    min_delta: float = 1e-7


CFG = Engine8Config()

