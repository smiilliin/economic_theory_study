from __future__ import annotations

import numpy as np
import torch


def feasible_control_bounds_torch(
    weight: torch.Tensor, dt: float, u_max: float
) -> tuple[torch.Tensor, torch.Tensor]:
    lower = torch.maximum(torch.full_like(weight, -u_max), -weight / dt)
    upper = torch.minimum(torch.full_like(weight, u_max), (1.0 - weight) / dt)
    return lower, upper


def feasible_control_bounds_numpy(
    weight: np.ndarray, dt: float, u_max: float
) -> tuple[np.ndarray, np.ndarray]:
    weight = np.asarray(weight, dtype=float)
    lower = np.maximum(-u_max, -weight / dt)
    upper = np.minimum(u_max, (1.0 - weight) / dt)
    return lower, upper


def project_control_numpy(
    control: np.ndarray, weight: np.ndarray, dt: float, u_max: float
) -> np.ndarray:
    lower, upper = feasible_control_bounds_numpy(weight, dt, u_max)
    return np.clip(control, lower, upper)

