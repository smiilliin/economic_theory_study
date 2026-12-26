from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .portfolio_config import PortfolioConfig


def covariance_features(covariance: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            covariance[..., 0, 0],
            covariance[..., 1, 1],
            covariance[..., 2, 2],
            covariance[..., 0, 1],
            covariance[..., 0, 2],
            covariance[..., 1, 2],
        ),
        dim=-1,
    )


def project_feasible_controls(
    raw_control: torch.Tensor,
    weights: torch.Tensor,
    cfg: PortfolioConfig,
) -> torch.Tensor:
    """Project controls to box bounds and the full-investment tangent cone.

    Coordinate lower bounds are zero when that risky weight is zero. At the
    full-investment face, sum(u)<=0 is enforced by a differentiable 1D
    multiplier bisection for projection onto the box/equality intersection.
    """
    epsilon = cfg.simplex_boundary_epsilon
    lower = torch.where(
        weights <= epsilon,
        torch.zeros_like(weights),
        torch.full_like(weights, -cfg.u_max),
    )
    upper = torch.full_like(weights, cfg.u_max)
    box_projection = torch.maximum(torch.minimum(raw_control, upper), lower)
    on_full_face = weights.sum(dim=-1) >= 1.0 - epsilon
    needs_equality = on_full_face & (box_projection.sum(dim=-1) > 0.0)

    lo = torch.zeros_like(weights[:, 0])
    hi = torch.clamp((raw_control - lower).amax(dim=-1), min=0.0)
    for _ in range(32):
        midpoint = 0.5 * (lo + hi)
        candidate = torch.maximum(
            torch.minimum(raw_control - midpoint.unsqueeze(-1), upper), lower
        )
        positive_sum = candidate.sum(dim=-1) > 0.0
        lo = torch.where(positive_sum, midpoint, lo)
        hi = torch.where(positive_sum, hi, midpoint)
    equality_projection = torch.maximum(
        torch.minimum(raw_control - (0.5 * (lo + hi)).unsqueeze(-1), upper),
        lower,
    )
    return torch.where(needs_equality.unsqueeze(-1), equality_projection, box_projection)


class PortfolioValueNetwork(nn.Module):
    """F_theta(t,w,mu,Sigma) for three risky assets and residual cash."""

    def __init__(
        self,
        cfg: PortfolioConfig,
        market_center: torch.Tensor,
        market_scale: torch.Tensor,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        width = 13  # t + 3 weights + 3 means + 6 covariance entries
        for hidden in cfg.hidden_layer_sizes:
            layers.extend((nn.Linear(width, hidden), nn.Tanh()))
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)
        self.horizon = float(cfg.horizon)
        self.register_buffer("market_center", market_center.detach().clone().float())
        self.register_buffer("market_scale", market_scale.detach().clone().float())

    def raw_output(
        self,
        time: torch.Tensor,
        weights: torch.Tensor,
        means: torch.Tensor,
        covariance: torch.Tensor,
    ) -> torch.Tensor:
        market = torch.cat((means, covariance_features(covariance)), dim=-1)
        market = (market - self.market_center) / self.market_scale
        features = torch.cat(
            (
                (2.0 * time / self.horizon - 1.0).unsqueeze(-1),
                2.0 * weights - 1.0,
                market,
            ),
            dim=-1,
        )
        return self.network(features).squeeze(-1)

    def forward(
        self,
        time: torch.Tensor,
        weights: torch.Tensor,
        means: torch.Tensor,
        covariance: torch.Tensor,
    ) -> torch.Tensor:
        return (self.horizon - time) * F.softplus(
            self.raw_output(time, weights, means, covariance)
        )

    def value_derivatives(
        self,
        time: torch.Tensor,
        weights: torch.Tensor,
        means: torch.Tensor,
        covariance: torch.Tensor,
        *,
        create_graph: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        value = self(time, weights, means, covariance)
        value_t, gradient_w = torch.autograd.grad(
            value.sum(),
            (time, weights),
            create_graph=create_graph,
            retain_graph=True,
        )
        return value, value_t, gradient_w

    def policy(
        self,
        time: torch.Tensor,
        weights: torch.Tensor,
        means: torch.Tensor,
        covariance: torch.Tensor,
        cfg: PortfolioConfig,
    ) -> torch.Tensor:
        leaf_time = time.detach().clone().requires_grad_(True)
        leaf_weights = weights.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            _, _, gradient_w = self.value_derivatives(
                leaf_time,
                leaf_weights,
                means,
                covariance,
                create_graph=False,
            )
        raw_control = -gradient_w / (2.0 * cfg.control_cost)
        return project_feasible_controls(raw_control, leaf_weights, cfg).detach()

