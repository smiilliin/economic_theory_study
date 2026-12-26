from __future__ import annotations

import torch

from .config import Engine7Config
from .dynamics import advance_auxiliary, advance_state


def trajectory_objectives(
    policy,
    initial_weights: torch.Tensor,
    cfg: Engine7Config,
    *,
    keep_path: bool = False,
):
    """Evaluate the discrete trajectory objective for a batch of initial weights."""
    weight = initial_weights
    auxiliary = torch.ones_like(weight)
    objective = torch.zeros_like(weight)
    state_path = [weight] if keep_path else None
    control_path = [] if keep_path else None

    for step in range(cfg.n_time):
        time = torch.full_like(weight, step * cfg.dt)
        control = policy(time, weight)
        objective = objective + auxiliary * (
            1.0 + cfg.control_cost * control.square()
        ) * cfg.dt
        auxiliary = advance_auxiliary(auxiliary, weight, cfg.dt, cfg)
        weight = advance_state(weight, control, cfg.dt)
        if keep_path:
            state_path.append(weight)
            control_path.append(control)

    if keep_path:
        return objective, torch.stack(state_path), torch.stack(control_path)
    return objective

