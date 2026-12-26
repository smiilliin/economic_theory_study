from __future__ import annotations

import torch

from ..engine7.dynamics import growth_exponent
from .config import Engine8Config
from .value_network import ValueNetwork


def evaluate_hjb_residual(
    model: ValueNetwork,
    time: torch.Tensor,
    weight: torch.Tensor,
    cfg: Engine8Config,
    *,
    create_graph: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """R=F_t+1+a(w)F+uF_w+c*u^2 for the original main4 CRRA model."""
    time = time.detach().clone().requires_grad_(True)
    weight = weight.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        value, value_t, value_w = model.value_derivatives(
            time, weight, create_graph=create_graph
        )
        control = model.control_from_gradient(
            value_w, weight, cfg, discrete_step=False
        )
        coefficient = growth_exponent(weight, cfg)
        residual = (
            value_t
            + 1.0
            + coefficient * value
            + control * value_w
            + cfg.control_cost * control.square()
        )
    return value, control, residual

