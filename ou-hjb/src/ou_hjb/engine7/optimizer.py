from __future__ import annotations

from copy import deepcopy
import math
import time

import numpy as np
import torch

from .config import Engine7Config
from .objective import trajectory_objectives
from .policy import DirectPolicy


def _seed_runtime(cfg: Engine7Config) -> None:
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    torch.set_num_threads(max(1, cfg.torch_threads))


def gradient_smoke_check(policy: DirectPolicy, cfg: Engine7Config) -> dict:
    """Confirm a one-state trajectory produces finite autograd gradients."""
    policy.zero_grad(set_to_none=True)
    initial = torch.tensor([0.37], dtype=torch.float32)
    objective = trajectory_objectives(policy, initial, cfg).mean()
    objective.backward()
    gradients = [p.grad for p in policy.parameters() if p.grad is not None]
    passed = bool(
        torch.isfinite(objective).item()
        and gradients
        and all(torch.isfinite(g).all().item() for g in gradients)
        and any(torch.count_nonzero(g).item() > 0 for g in gradients)
    )
    policy.zero_grad(set_to_none=True)
    if not passed:
        raise RuntimeError("Single-state trajectory/autograd smoke check failed.")
    return {"passed": True, "objective": float(objective.detach())}


def train_policy(cfg: Engine7Config):
    _seed_runtime(cfg)
    policy = DirectPolicy(cfg)
    smoke = gradient_smoke_check(policy, cfg)

    # Fixed seeded states make each full-batch objective comparable across epochs.
    generator = torch.Generator().manual_seed(cfg.random_seed)
    initial_train = 0.02 + 0.96 * torch.rand(
        cfg.train_initial_states, generator=generator, dtype=torch.float32
    )
    initial_valid = torch.linspace(
        0.0, 1.0, cfg.validation_initial_states, dtype=torch.float32
    )

    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate)
    history: list[dict] = []
    best_loss = math.inf
    best_state = None
    best_iteration = 0
    stale_checks = 0
    last_validation_loss = math.nan
    start = time.perf_counter()

    for iteration in range(1, cfg.max_iterations + 1):
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        train_values = trajectory_objectives(policy, initial_train, cfg)
        loss = train_values.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training objective at {iteration}.")
        loss.backward()
        grad_norm = float(
            torch.linalg.vector_norm(
                torch.stack(
                    [p.grad.detach().norm() for p in policy.parameters() if p.grad is not None]
                )
            ).item()
        )
        optimizer.step()

        should_validate = (
            iteration == 1
            or iteration % cfg.validation_interval == 0
            or iteration == cfg.max_iterations
        )
        if should_validate:
            policy.eval()
            with torch.no_grad():
                last_validation_loss = float(
                    trajectory_objectives(policy, initial_valid, cfg).mean().item()
                )
            if last_validation_loss < best_loss - cfg.min_delta:
                best_loss = last_validation_loss
                best_iteration = iteration
                best_state = deepcopy(policy.state_dict())
                stale_checks = 0
            else:
                stale_checks += 1

        row = {
            "iteration": iteration,
            "training_objective": float(loss.detach().item()),
            "validation_objective": last_validation_loss,
            "validation_checked": should_validate,
            "gradient_norm": grad_norm,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)

        if iteration == 1 or iteration % 25 == 0:
            print(
                f"iteration={iteration:4d} train={row['training_objective']:.8f} "
                f"validation={last_validation_loss:.8f} grad={grad_norm:.3e}"
            )
        if should_validate and stale_checks >= cfg.patience:
            print(f"Early stopping at iteration {iteration}; best={best_iteration}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid policy checkpoint.")
    policy.load_state_dict(best_state)
    policy.eval()
    info = {
        "best_iteration": best_iteration,
        "iterations_completed": len(history),
        "best_validation_objective": best_loss,
        "training_seconds": time.perf_counter() - start,
        "gradient_smoke_check": smoke,
        "train_initial_states": cfg.train_initial_states,
        "validation_initial_states": cfg.validation_initial_states,
        "trajectory_time_steps": cfg.n_time,
    }
    return policy, history, info

