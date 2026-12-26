from __future__ import annotations

import torch
from torch import nn

from .config import Engine7Config
from .constraints import feasible_control_bounds_torch


class DirectPolicy(nn.Module):
    """Small time/state feedback MLP with a feasible control parameterization."""

    def __init__(self, cfg: Engine7Config):
        super().__init__()
        layers: list[nn.Module] = []
        width = 2
        for hidden in cfg.hidden_layer_sizes:
            layers.extend((nn.Linear(width, hidden), nn.Tanh()))
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)
        self.horizon = cfg.horizon
        self.dt = cfg.dt
        self.u_max = cfg.u_max

    def forward(self, time: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        time_feature = 2.0 * time / self.horizon - 1.0
        weight_feature = 2.0 * weight - 1.0
        features = torch.stack((time_feature.expand_as(weight), weight_feature), dim=-1)
        raw = self.network(features).squeeze(-1)
        lower, upper = feasible_control_bounds_torch(weight, self.dt, self.u_max)
        midpoint = 0.5 * (lower + upper)
        radius = 0.5 * (upper - lower)
        return midpoint + radius * torch.tanh(raw)

