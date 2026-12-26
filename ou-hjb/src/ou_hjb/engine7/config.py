from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Engine7Config:
    # Same scalar CRRA economics as main4/main6, reduced to one risky asset.
    gamma: float = 2.0
    rho: float = 0.05
    eta: float = 2.0
    risk_free_rate: float = 0.03
    risky_mean: float = 0.10
    risky_volatility: float = 0.20
    horizon: float = 2.0
    u_max: float = 0.50

    # A small first pass keeps the unrolled autograd trajectory manageable.
    n_time: int = 128
    n_state: int = 201
    train_initial_states: int = 32
    validation_initial_states: int = 65
    hidden_layer_sizes: tuple[int, ...] = (32, 32)
    learning_rate: float = 2e-3
    max_iterations: int = 300
    # Patience is counted in validation checks, not training iterations.
    validation_interval: int = 5
    patience: int = 7
    min_delta: float = 1e-7
    random_seed: int = 20261226
    torch_threads: int = 1

    # Discrete action refinement for the independently implemented 1D HJB.
    hjb_action_points: int = 101
    output_dir: Path = Path(__file__).resolve().parents[3] / "results" / "main7"

    @property
    def dt(self) -> float:
        return self.horizon / self.n_time

    @property
    def control_cost(self) -> float:
        return 0.5 * (self.gamma - 1.0) * self.eta


CFG = Engine7Config()

