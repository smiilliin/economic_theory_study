from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .config import Engine8Config
from ..engine7.constraints import feasible_control_bounds_torch


class ValueNetwork(nn.Module):
    """Positive normalized CRRA value F_theta(t,w) with F(T,w)=0."""

    def __init__(self, cfg: Engine8Config):
        super().__init__()
        layers: list[nn.Module] = []
        width = 2
        for hidden in cfg.hidden_layer_sizes:
            layers.extend((nn.Linear(width, hidden), nn.Tanh()))
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)
        self.horizon = float(cfg.horizon)

    def raw_output(self, time: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        time, weight = torch.broadcast_tensors(time, weight)
        features = torch.stack(
            (2.0 * time / self.horizon - 1.0, 2.0 * weight - 1.0), dim=-1
        )
        return self.network(features).squeeze(-1)

    def forward(self, time: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # This parameterization keeps F positive before T and enforces the
        # terminal condition exactly. Autograd still differentiates physical t,w.
        return (self.horizon - time) * F.softplus(self.raw_output(time, weight))

    def value_derivatives(
        self,
        time: torch.Tensor,
        weight: torch.Tensor,
        *,
        create_graph: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        value = self(time, weight)
        value_t, value_w = torch.autograd.grad(
            value.sum(),
            (time, weight),
            create_graph=create_graph,
            retain_graph=True,
        )
        return value, value_t, value_w

    @staticmethod
    def control_from_gradient(
        value_w: torch.Tensor,
        weight: torch.Tensor,
        cfg: Engine8Config,
        *,
        discrete_step: bool,
    ) -> torch.Tensor:
        # The original CRRA model has c*u^2, hence u*=-F_w/(2c), with no F
        # in the denominator. State constraints are inward at w=0 and w=1.
        unconstrained = -value_w / (2.0 * cfg.control_cost)
        if discrete_step:
            lower, upper = feasible_control_bounds_torch(
                weight, cfg.dt, cfg.u_max
            )
        else:
            lower = torch.where(
                weight <= 0.0,
                torch.zeros_like(weight),
                torch.full_like(weight, -cfg.u_max),
            )
            upper = torch.where(
                weight >= 1.0,
                torch.zeros_like(weight),
                torch.full_like(weight, cfg.u_max),
            )
        return torch.maximum(torch.minimum(unconstrained, upper), lower)

    def policy(
        self,
        time: torch.Tensor,
        weight: torch.Tensor,
        cfg: Engine8Config,
    ) -> torch.Tensor:
        """Discrete-time feasible policy used by the main7 trajectory integrator."""
        leaf_time = time.detach().clone().requires_grad_(True)
        leaf_weight = weight.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            _, _, value_w = self.value_derivatives(
                leaf_time, leaf_weight, create_graph=False
            )
        return self.control_from_gradient(
            value_w, leaf_weight, cfg, discrete_step=True
        ).detach()

