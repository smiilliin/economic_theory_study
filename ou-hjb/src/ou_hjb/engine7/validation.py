from __future__ import annotations

import numpy as np
import torch

from .config import Engine7Config
from .constraints import feasible_control_bounds_numpy, project_control_numpy
from .objective import trajectory_objectives


def solve_hjb_bellman(cfg: Engine7Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the scalar HJB by backward discrete-time Bellman recursion.

    This independent benchmark uses the same state transition and exponential
    auxiliary-state update as the direct trajectory objective. Linear state
    interpolation and a finite control grid make its approximation explicit.
    """
    states = np.linspace(0.0, 1.0, cfg.n_state)
    controls_grid = np.linspace(-cfg.u_max, cfg.u_max, cfg.hjb_action_points)
    values = np.zeros((cfg.n_time + 1, cfg.n_state), dtype=float)
    policies = np.zeros_like(values)
    p = 1.0 - cfg.gamma
    a = (
        p
        * (cfg.risk_free_rate + states * (cfg.risky_mean - cfg.risk_free_rate))
        - 0.5 * cfg.gamma * p * (cfg.risky_volatility * states) ** 2
        - cfg.rho
    )

    for step in range(cfg.n_time - 1, -1, -1):
        continuation = values[step + 1]
        lower, upper = feasible_control_bounds_numpy(states, cfg.dt, cfg.u_max)
        clipped_grid = np.clip(
            np.broadcast_to(controls_grid, (cfg.n_state, len(controls_grid))),
            lower[:, None],
            upper[:, None],
        )
        candidates = np.concatenate(
            (clipped_grid, lower[:, None], upper[:, None]), axis=1
        )
        next_states = np.clip(states[:, None] + candidates * cfg.dt, 0.0, 1.0)
        continuation_values = np.empty_like(next_states)
        for action_index in range(next_states.shape[1]):
            continuation_values[:, action_index] = np.interp(
                next_states[:, action_index], states, continuation
            )
        stage = cfg.dt * (1.0 + cfg.control_cost * candidates**2)
        discount_like = np.exp(a * cfg.dt)[:, None]
        candidate_values = stage + discount_like * continuation_values
        best_indices = np.argmin(candidate_values, axis=1)
        values[step] = candidate_values[np.arange(cfg.n_state), best_indices]
        policies[step] = candidates[np.arange(cfg.n_state), best_indices]

    # Terminal policy is zero, matching the terminal value condition.
    return states, values, policies


def _simulate_hjb(
    initial_weights: np.ndarray,
    states: np.ndarray,
    values: np.ndarray,
    policies: np.ndarray,
    cfg: Engine7Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weights = np.asarray(initial_weights, dtype=float).copy()
    auxiliary = np.ones_like(weights)
    objective = np.zeros_like(weights)
    state_path = [weights.copy()]
    control_path = []
    for step in range(cfg.n_time):
        controls = np.interp(weights, states, policies[step])
        controls = project_control_numpy(controls, weights, cfg.dt, cfg.u_max)
        objective += auxiliary * (1.0 + cfg.control_cost * controls**2) * cfg.dt
        exponent = (
            (1.0 - cfg.gamma)
            * (cfg.risk_free_rate + weights * (cfg.risky_mean - cfg.risk_free_rate))
            - 0.5
            * cfg.gamma
            * (1.0 - cfg.gamma)
            * (cfg.risky_volatility * weights) ** 2
            - cfg.rho
        )
        auxiliary *= np.exp(exponent * cfg.dt)
        weights += controls * cfg.dt
        state_path.append(weights.copy())
        control_path.append(controls.copy())
    return objective, np.asarray(state_path), np.asarray(control_path)


def _policy_values(policy, times: np.ndarray, states: np.ndarray) -> np.ndarray:
    device = next(policy.parameters()).device
    with torch.no_grad():
        t = torch.as_tensor(times, dtype=torch.float32, device=device)
        w = torch.as_tensor(states, dtype=torch.float32, device=device)
        flat_t = t.reshape(-1)
        flat_w = w.reshape(-1)
        result = policy(flat_t, flat_w).cpu().numpy()
    return result.reshape(np.broadcast_shapes(np.shape(times), np.shape(states)))


def run_validation(policy, cfg: Engine7Config) -> dict:
    states, values, hjb_policy = solve_hjb_bellman(cfg)
    initial_validation = np.linspace(0.0, 1.0, cfg.validation_initial_states)
    initial_tensor = torch.as_tensor(initial_validation, dtype=torch.float32)
    with torch.no_grad():
        direct_objectives = trajectory_objectives(policy, initial_tensor, cfg).cpu().numpy()
    hjb_objectives, _, _ = _simulate_hjb(
        initial_validation, states, values, hjb_policy, cfg
    )

    sample_initial = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
    direct_traces = []
    hjb_traces = []
    direct_controls = []
    hjb_controls = []
    for initial in sample_initial:
        _, direct_state, direct_control = trajectory_objectives(
            policy,
            torch.tensor([initial], dtype=torch.float32),
            cfg,
            keep_path=True,
        )
        _, hjb_state, hjb_control = _simulate_hjb(
            np.array([initial]), states, values, hjb_policy, cfg
        )
        direct_traces.append(direct_state[:, 0].detach().cpu().numpy())
        direct_controls.append(direct_control[:, 0].detach().cpu().numpy())
        hjb_traces.append(hjb_state[:, 0])
        hjb_controls.append(hjb_control[:, 0])

    compare_times = np.array([0.0, 0.5, 1.0, 1.5])
    compare_weights = np.linspace(0.0, 1.0, cfg.n_state)
    direct_policy_comparison = np.vstack(
        [
            _policy_values(
                policy,
                np.full_like(compare_weights, time),
                compare_weights,
            )
            for time in compare_times
        ]
    )
    time_indices = np.rint(compare_times / cfg.dt).astype(int)
    hjb_policy_comparison = np.vstack(
        [hjb_policy[min(index, cfg.n_time)] for index in time_indices]
    )

    # Check both the network output and every state transition on representative paths.
    all_state_paths = np.asarray(direct_traces)
    all_control_paths = np.asarray(direct_controls)
    path_weights = all_state_paths[:, :-1]
    lower, upper = feasible_control_bounds_numpy(path_weights, cfg.dt, cfg.u_max)
    max_state_violation = float(
        max(np.max(np.maximum(-all_state_paths, 0.0)), np.max(np.maximum(all_state_paths - 1.0, 0.0)))
    )
    max_control_violation = float(
        max(
            np.max(np.maximum(lower - all_control_paths, 0.0)),
            np.max(np.maximum(all_control_paths - upper, 0.0)),
        )
    )
    objective_errors = direct_objectives - hjb_objectives
    policy_rmse = float(
        np.sqrt(np.mean((direct_policy_comparison - hjb_policy_comparison) ** 2))
    )
    metrics = {
        "direct_objective_mean": float(np.mean(direct_objectives)),
        "hjb_objective_mean": float(np.mean(hjb_objectives)),
        "objective_error_mean": float(np.mean(objective_errors)),
        "objective_error_mean_abs": float(np.mean(np.abs(objective_errors))),
        "objective_error_max_abs": float(np.max(np.abs(objective_errors))),
        "policy_rmse": policy_rmse,
        "max_state_violation": max_state_violation,
        "max_control_violation": max_control_violation,
        "hjb_state_points": cfg.n_state,
        "hjb_action_points": cfg.hjb_action_points,
        "validation_initial_states": cfg.validation_initial_states,
    }
    return {
        "metrics": metrics,
        "hjb_states": states,
        "hjb_values": values,
        "hjb_policy": hjb_policy,
        "validation_initial_weights": initial_validation,
        "direct_objectives": direct_objectives,
        "hjb_objectives": hjb_objectives,
        "objective_errors": objective_errors,
        "sample_initial_weights": sample_initial,
        "direct_state_paths": all_state_paths,
        "hjb_state_paths": np.asarray(hjb_traces),
        "direct_control_paths": all_control_paths,
        "hjb_control_paths": np.asarray(hjb_controls),
        "comparison_times": compare_times,
        "comparison_weights": compare_weights,
        "direct_policy_comparison": direct_policy_comparison,
        "hjb_policy_comparison": hjb_policy_comparison,
    }

