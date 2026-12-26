from __future__ import annotations

import torch

from .config import Engine7Config


def growth_exponent(weight: torch.Tensor, cfg: Engine7Config) -> torch.Tensor:
    p = 1.0 - cfg.gamma
    drift_return = cfg.risk_free_rate + weight * (
        cfg.risky_mean - cfg.risk_free_rate
    )
    variance = cfg.risky_volatility**2 * weight**2
    return p * drift_return - 0.5 * cfg.gamma * p * variance - cfg.rho


def advance_state(weight: torch.Tensor, control: torch.Tensor, dt: float) -> torch.Tensor:
    return weight + control * dt


def advance_auxiliary(
    auxiliary: torch.Tensor, weight: torch.Tensor, dt: float, cfg: Engine7Config
) -> torch.Tensor:
    return auxiliary * torch.exp(growth_exponent(weight, cfg) * dt)

