from __future__ import annotations

from copy import deepcopy
import math
import time

import numpy as np
import torch

from .config import Engine8Config
from .residual import evaluate_hjb_residual
from .value_network import ValueNetwork


def _validation_losses(model: ValueNetwork, cfg: Engine8Config) -> tuple[float, float]:
    time_axis = torch.linspace(
        0.0, cfg.horizon * (1.0 - 1e-5), cfg.validation_time_points
    )
    weight_axis = torch.linspace(0.0, 1.0, cfg.validation_state_points)
    time_grid, weight_grid = torch.meshgrid(time_axis, weight_axis, indexing="ij")
    _, _, residual = evaluate_hjb_residual(
        model,
        time_grid.reshape(-1),
        weight_grid.reshape(-1),
        cfg,
        create_graph=False,
    )
    terminal_time = torch.full_like(weight_axis, cfg.horizon)
    with torch.no_grad():
        terminal_values = model(terminal_time, weight_axis)
    return float(residual.square().mean().item()), float(
        terminal_values.square().mean().item()
    )


def training_gradient_check(model: ValueNetwork, cfg: Engine8Config) -> dict:
    time = torch.tensor([0.4, 1.1, 1.7], dtype=torch.float32)
    weight = torch.tensor([0.15, 0.50, 0.85], dtype=torch.float32)
    _, _, residual = evaluate_hjb_residual(
        model, time, weight, cfg, create_graph=True
    )
    loss = residual.square().mean()
    model.zero_grad(set_to_none=True)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    passed = bool(
        torch.isfinite(loss).item()
        and gradients
        and all(torch.isfinite(g).all().item() for g in gradients)
        and any(torch.count_nonzero(g).item() > 0 for g in gradients)
    )
    model.zero_grad(set_to_none=True)
    if not passed:
        raise RuntimeError("HJB residual did not backpropagate to value-network parameters.")
    return {"passed": True, "residual_loss": float(loss.detach())}


def train_value_network(cfg: Engine8Config):
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    torch.set_num_threads(max(1, cfg.torch_threads))
    model = ValueNetwork(cfg)
    smoke = training_gradient_check(model, cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    generator = torch.Generator().manual_seed(cfg.random_seed)
    history: list[dict] = []
    best_state = None
    best_validation = math.inf
    last_validation = math.nan
    best_iteration = 0
    stale_checks = 0
    started = time.perf_counter()

    for iteration in range(1, cfg.max_iterations + 1):
        model.train()
        time_points = torch.rand(
            cfg.collocation_batch_size, generator=generator, dtype=torch.float32
        ) * cfg.horizon
        time_points = time_points.clamp_max(cfg.horizon * (1.0 - 1e-6))
        weights = torch.rand(
            cfg.collocation_batch_size, generator=generator, dtype=torch.float32
        )
        _, _, residual = evaluate_hjb_residual(
            model, time_points, weights, cfg, create_graph=True
        )
        hjb_loss = residual.square().mean()

        terminal_weights = torch.rand(
            cfg.collocation_batch_size, generator=generator, dtype=torch.float32
        )
        terminal_time = torch.full_like(terminal_weights, cfg.horizon)
        terminal_loss = model(terminal_time, terminal_weights).square().mean()
        loss = cfg.lambda_hjb * hjb_loss + cfg.lambda_terminal * terminal_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite total loss at iteration {iteration}.")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_values = [
            parameter.grad.detach().norm()
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        if not gradient_values or not all(
            torch.isfinite(value).all().item() for value in gradient_values
        ):
            raise FloatingPointError(f"Invalid parameter gradient at iteration {iteration}.")
        gradient_norm = float(torch.linalg.vector_norm(torch.stack(gradient_values)).item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        validation_checked = (
            iteration == 1
            or iteration % cfg.validation_interval == 0
            or iteration == cfg.max_iterations
        )
        if validation_checked:
            model.eval()
            val_hjb_loss, val_terminal_loss = _validation_losses(model, cfg)
            last_validation = (
                cfg.lambda_hjb * val_hjb_loss
                + cfg.lambda_terminal * val_terminal_loss
            )
            if last_validation < best_validation - cfg.min_delta:
                best_validation = last_validation
                best_iteration = iteration
                best_state = deepcopy(model.state_dict())
                stale_checks = 0
            else:
                stale_checks += 1

        row = {
            "iteration": iteration,
            "total_loss": float(loss.detach().item()),
            "hjb_residual_loss": float(hjb_loss.detach().item()),
            "terminal_loss": float(terminal_loss.detach().item()),
            "validation_loss": last_validation,
            "validation_checked": validation_checked,
            "gradient_norm": gradient_norm,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        if iteration == 1 or iteration % 50 == 0:
            print(
                f"iteration={iteration:4d} total={row['total_loss']:.6e} "
                f"hjb={row['hjb_residual_loss']:.6e} "
                f"terminal={row['terminal_loss']:.3e} grad={gradient_norm:.3e}"
            )
        if validation_checked and stale_checks >= cfg.patience:
            print(f"Early stopping at iteration {iteration}; best={best_iteration}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a finite value-network checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    info = {
        "iterations_completed": len(history),
        "best_iteration": best_iteration,
        "best_validation_loss": best_validation,
        "training_seconds": time.perf_counter() - started,
        "gradient_check": smoke,
        "collocation_batch_size": cfg.collocation_batch_size,
        "market_mean": cfg.risky_mean,
        "market_volatility": cfg.risky_volatility,
    }
    return model, history, info

