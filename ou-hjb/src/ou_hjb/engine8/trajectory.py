from __future__ import annotations

import numpy as np
import torch

from ..engine7.dynamics import advance_auxiliary, growth_exponent
from ..engine7.objective import trajectory_objectives
from .config import Engine8Config
from .value_network import ValueNetwork


def network_trajectory_objective(
    model: ValueNetwork, initial_weights: torch.Tensor, cfg: Engine8Config
):
    """Reuse main7's trajectory discretization with a value-gradient policy."""
    return trajectory_objectives(
        lambda time, weight: model.policy(time, weight, cfg),
        initial_weights,
        cfg,
        keep_path=True,
    )


def consistency_diagnostics(
    model: ValueNetwork,
    initial_weights: np.ndarray,
    states: torch.Tensor,
    controls: torch.Tensor,
    cfg: Engine8Config,
) -> dict:
    batch_size = len(initial_weights)
    auxiliary = torch.ones(batch_size, dtype=torch.float32)
    minimum_auxiliary = float(auxiliary.min().item())
    maximum_auxiliary = float(auxiliary.max().item())
    residual_integral = torch.zeros_like(auxiliary)
    for step in range(cfg.n_time):
        time = torch.full_like(auxiliary, step * cfg.dt).requires_grad_(True)
        weight = states[step].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            value, value_t, value_w = model.value_derivatives(
                time, weight, create_graph=False
            )
        control = controls[step].detach()
        coefficient = growth_exponent(weight, cfg)
        residual = (
            value_t
            + 1.0
            + coefficient * value
            + control * value_w
            + cfg.control_cost * control.square()
        )
        residual_integral += auxiliary * residual.detach() * cfg.dt
        auxiliary = advance_auxiliary(auxiliary, weight.detach(), cfg.dt, cfg)
        minimum_auxiliary = min(minimum_auxiliary, float(auxiliary.min().item()))
        maximum_auxiliary = max(maximum_auxiliary, float(auxiliary.max().item()))

    with torch.no_grad():
        time_zero = torch.zeros(batch_size, dtype=torch.float32)
        initial_value = model(time_zero, torch.as_tensor(initial_weights, dtype=torch.float32))
    return {
        "initial_value": initial_value.cpu().numpy(),
        "residual_integral": residual_integral.cpu().numpy(),
        "minimum_auxiliary": minimum_auxiliary,
        "maximum_auxiliary": maximum_auxiliary,
    }

