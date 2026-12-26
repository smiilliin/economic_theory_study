from __future__ import annotations

from copy import deepcopy
import math
import time

import numpy as np
import torch

from ..engine7.dynamics import growth_exponent
from .portfolio_config import PortfolioConfig
from .portfolio_network import PortfolioValueNetwork, project_feasible_controls


def _market_arrays(frame, cfg: PortfolioConfig):
    means = frame[[f"mu_{ticker}" for ticker in cfg.tickers]].to_numpy(dtype=float)
    covariances = np.asarray(
        [
            [
                [row[f"cov_{ti}_{tj}"] for tj in cfg.tickers]
                for ti in cfg.tickers
            ]
            for _, row in frame.iterrows()
        ],
        dtype=float,
    )
    return means, covariances


def _state_samples(
    batch_size: int, generator: torch.Generator, cfg: PortfolioConfig
) -> torch.Tensor:
    uniform = torch.rand(batch_size, 4, generator=generator).clamp_min(1e-7)
    simplex_draw = -torch.log(uniform)
    simplex_draw = simplex_draw / simplex_draw.sum(dim=-1, keepdim=True)
    weights = simplex_draw[:, :3]

    full_draw = -torch.log(
        torch.rand(batch_size, 3, generator=generator).clamp_min(1e-7)
    )
    full_draw = full_draw / full_draw.sum(dim=-1, keepdim=True)
    face_mask = (
        torch.rand(batch_size, generator=generator)
        < cfg.state_boundary_fraction
    )
    return torch.where(face_mask.unsqueeze(-1), full_draw, weights)


def evaluate_portfolio_residual(
    model: PortfolioValueNetwork,
    time: torch.Tensor,
    weights: torch.Tensor,
    means: torch.Tensor,
    covariances: torch.Tensor,
    cfg: PortfolioConfig,
    *,
    create_graph: bool,
):
    time = time.detach().clone().requires_grad_(True)
    weights = weights.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        value, value_t, gradient_w = model.value_derivatives(
            time,
            weights,
            means,
            covariances,
            create_graph=create_graph,
        )
        raw_control = -gradient_w / (2.0 * cfg.control_cost)
        control = project_feasible_controls(raw_control, weights, cfg)
        p = 1.0 - cfg.gamma
        growth = cfg.risk_free_rate + torch.sum(
            weights * (means - cfg.risk_free_rate), dim=-1
        )
        portfolio_variance = torch.einsum(
            "bi,bij,bj->b", weights, covariances, weights
        )
        coefficient = (
            p * growth
            - 0.5 * cfg.gamma * p * portfolio_variance
            - cfg.rho
        )
        residual = (
            value_t
            + 1.0
            + coefficient * value
            + torch.sum(control * gradient_w, dim=-1)
            + cfg.control_cost * torch.sum(control.square(), dim=-1)
        )
    return value, control, residual


def _validation_loss(
    model: PortfolioValueNetwork,
    means_array: np.ndarray,
    covariances_array: np.ndarray,
    cfg: PortfolioConfig,
    generator: torch.Generator,
) -> float:
    count = cfg.validation_collocation_points
    scenario_index = torch.randint(
        len(means_array), (count,), generator=generator
    )
    means = torch.as_tensor(means_array[scenario_index.numpy()], dtype=torch.float32)
    covariances = torch.as_tensor(
        covariances_array[scenario_index.numpy()], dtype=torch.float32
    )
    time_points = torch.rand(count, generator=generator) * cfg.horizon
    weights = _state_samples(count, generator, cfg)
    _, _, residual = evaluate_portfolio_residual(
        model,
        time_points,
        weights,
        means,
        covariances,
        cfg,
        create_graph=False,
    )
    return float(residual.square().mean().item())


def train_portfolio_value_network(train_markets, validation_markets, cfg):
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    torch.set_num_threads(max(1, cfg.torch_threads))
    train_means, train_covariances = _market_arrays(train_markets, cfg)
    validation_means, validation_covariances = _market_arrays(
        validation_markets, cfg
    )
    market_features = np.concatenate(
        (train_means, np.stack([covariance_features_np(c) for c in train_covariances])),
        axis=1,
    )
    market_center = market_features.mean(axis=0)
    market_scale = np.maximum(
        market_features.std(axis=0), cfg.market_input_scale_floor
    )
    model = PortfolioValueNetwork(
        cfg,
        torch.as_tensor(market_center, dtype=torch.float32),
        torch.as_tensor(market_scale, dtype=torch.float32),
    )
    smoke = training_gradient_check(
        model, train_means, train_covariances, cfg
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    generator = torch.Generator().manual_seed(cfg.random_seed + 1)
    validation_generator = torch.Generator().manual_seed(cfg.random_seed + 2)
    history: list[dict] = []
    best_state = None
    best_validation = math.inf
    last_validation = math.nan
    best_iteration = 0
    stale_checks = 0
    started = time.perf_counter()

    train_means_t = torch.tensor(train_means.copy(), dtype=torch.float32)
    train_covariances_t = torch.tensor(train_covariances.copy(), dtype=torch.float32)
    for iteration in range(1, cfg.max_iterations + 1):
        model.train()
        count = cfg.collocation_batch_size
        scenario_index = torch.randint(
            len(train_means), (count,), generator=generator
        )
        means = train_means_t[scenario_index]
        covariances = train_covariances_t[scenario_index]
        time_points = torch.rand(count, generator=generator) * cfg.horizon
        weights = _state_samples(count, generator, cfg)
        _, _, residual = evaluate_portfolio_residual(
            model,
            time_points,
            weights,
            means,
            covariances,
            cfg,
            create_graph=True,
        )
        hjb_loss = residual.square().mean()
        terminal_weights = _state_samples(count, generator, cfg)
        terminal_time = torch.full((count,), cfg.horizon)
        terminal_means = train_means_t[scenario_index]
        terminal_covariances = train_covariances_t[scenario_index]
        terminal_loss = model(
            terminal_time,
            terminal_weights,
            terminal_means,
            terminal_covariances,
        ).square().mean()
        loss = cfg.lambda_hjb * hjb_loss + cfg.lambda_terminal * terminal_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite portfolio residual at iteration {iteration}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all().item() for g in grads):
            raise FloatingPointError(f"Invalid value-network gradient at iteration {iteration}.")
        gradient_norm = float(torch.linalg.vector_norm(torch.stack(grads)).item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        checked = (
            iteration == 1
            or iteration % cfg.validation_interval == 0
            or iteration == cfg.max_iterations
        )
        if checked:
            model.eval()
            last_validation = _validation_loss(
                model,
                validation_means,
                validation_covariances,
                cfg,
                validation_generator,
            )
            if last_validation < best_validation - cfg.min_delta:
                best_validation = last_validation
                best_iteration = iteration
                best_state = deepcopy(model.state_dict())
                stale_checks = 0
            else:
                stale_checks += 1

        history.append(
            {
                "iteration": iteration,
                "training_total_loss": float(loss.detach().item()),
                "training_hjb_residual_loss": float(hjb_loss.detach().item()),
                "terminal_loss": float(terminal_loss.detach().item()),
                "validation_hjb_residual_loss": last_validation,
                "validation_checked": checked,
                "gradient_norm": gradient_norm,
            }
        )
        if iteration == 1 or iteration % 50 == 0:
            print(
                f"portfolio value iteration={iteration:4d} "
                f"train_RMS={float(hjb_loss.detach().sqrt()):.5e} "
                f"validation_RMS={math.sqrt(last_validation):.5e}"
            )
        if checked and stale_checks >= cfg.patience:
            print(f"Portfolio value early stop at {iteration}; best={best_iteration}.")
            break

    if best_state is None:
        raise RuntimeError("Portfolio value network failed to produce a checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    info = {
        "iterations_completed": len(history),
        "best_iteration": best_iteration,
        "best_validation_hjb_residual_mse": best_validation,
        "best_validation_hjb_residual_rms": math.sqrt(best_validation),
        "training_seconds": time.perf_counter() - started,
        "training_market_scenarios": len(train_markets),
        "validation_market_scenarios": len(validation_markets),
        "gradient_check": smoke,
        "normalizer_center": market_center.tolist(),
        "normalizer_scale": market_scale.tolist(),
    }
    return model, history, info


def covariance_features_np(covariance: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            covariance[0, 0],
            covariance[1, 1],
            covariance[2, 2],
            covariance[0, 1],
            covariance[0, 2],
            covariance[1, 2],
        ],
        dtype=float,
    )


def training_gradient_check(model, means, covariances, cfg) -> dict:
    count = min(8, len(means))
    time_points = torch.linspace(0.1, cfg.horizon - 0.1, count)
    weights = torch.tensor(
        [[0.10, 0.15, 0.20], [0.25, 0.20, 0.15]] * (count // 2)
        + ([[0.10, 0.25, 0.20]] if count % 2 else []),
        dtype=torch.float32,
    )
    selected = np.arange(count) % len(means)
    _, _, residual = evaluate_portfolio_residual(
        model,
        time_points,
        weights,
        torch.as_tensor(means[selected], dtype=torch.float32),
        torch.as_tensor(covariances[selected], dtype=torch.float32),
        cfg,
        create_graph=True,
    )
    loss = residual.square().mean()
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    passed = bool(
        torch.isfinite(loss).item()
        and grads
        and all(torch.isfinite(g).all().item() for g in grads)
        and any(torch.count_nonzero(g).item() for g in grads)
    )
    model.zero_grad(set_to_none=True)
    if not passed:
        raise RuntimeError("Portfolio HJB residual gradient check failed.")
    return {"passed": True, "residual_loss": float(loss.detach())}


def validate_market_scenarios(model, validation_markets, cfg, points_per_market=64):
    means_array, covariances_array = _market_arrays(validation_markets, cfg)
    generator = torch.Generator().manual_seed(cfg.random_seed + 91)
    rows = []
    for index, (_, market_row) in enumerate(validation_markets.iterrows()):
        time_points = torch.rand(points_per_market, generator=generator) * cfg.horizon
        weights = _state_samples(points_per_market, generator, cfg)
        means = torch.as_tensor(
            np.repeat(means_array[index][None, :], points_per_market, axis=0),
            dtype=torch.float32,
        )
        covariances = torch.as_tensor(
            np.repeat(covariances_array[index][None, :, :], points_per_market, axis=0),
            dtype=torch.float32,
        )
        _, control, residual = evaluate_portfolio_residual(
            model,
            time_points,
            weights,
            means,
            covariances,
            cfg,
            create_graph=False,
        )
        lower = torch.where(
            weights <= cfg.simplex_boundary_epsilon,
            torch.zeros_like(weights),
            torch.full_like(weights, -cfg.u_max),
        )
        box_violation = torch.maximum(
            torch.maximum(lower - control, control - cfg.u_max),
            torch.zeros_like(control),
        )
        full = weights.sum(dim=-1) >= 1.0 - cfg.simplex_boundary_epsilon
        sum_violation = torch.where(
            full, torch.clamp(control.sum(dim=-1), min=0.0), torch.zeros_like(time_points)
        )
        rows.append(
            {
                "date": pd_timestamp(market_row["date"]),
                "hjb_residual_rms": float(residual.square().mean().sqrt().item()),
                "hjb_residual_mean_abs": float(residual.abs().mean().item()),
                "max_control_box_violation": float(box_violation.max().item()),
                "max_full_face_sum_violation": float(sum_violation.max().item()),
            }
        )
    return rows


def pd_timestamp(value):
    # Keep pandas out of the optimizer's training imports.
    return value.isoformat() if hasattr(value, "isoformat") else str(value)
