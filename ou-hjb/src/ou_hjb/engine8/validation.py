from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from ..engine7.constraints import feasible_control_bounds_numpy
from ..engine7.validation import _simulate_hjb, solve_hjb_bellman
from .config import Engine8Config
from .residual import evaluate_hjb_residual
from .trajectory import consistency_diagnostics, network_trajectory_objective
from .value_network import ValueNetwork


def _network_grid(model: ValueNetwork, cfg: Engine8Config):
    times = np.linspace(0.0, cfg.horizon, cfg.n_time + 1)
    states = np.linspace(0.0, 1.0, cfg.n_state)
    values = np.zeros((cfg.n_time + 1, cfg.n_state), dtype=float)
    policies = np.zeros_like(values)
    residuals = np.zeros((cfg.n_time, cfg.n_state), dtype=float)
    for step, time_value in enumerate(times):
        time = torch.full((cfg.n_state,), float(time_value), dtype=torch.float32)
        weight = torch.as_tensor(states, dtype=torch.float32)
        with torch.no_grad():
            values[step] = model(time, weight).cpu().numpy()
        if step == cfg.n_time:
            continue
        time_leaf = time.detach().clone().requires_grad_(True)
        weight_leaf = weight.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            value, value_t, value_w = model.value_derivatives(
                time_leaf, weight_leaf, create_graph=False
            )
            continuous_control = model.control_from_gradient(
                value_w, weight_leaf, cfg, discrete_step=False
            )
            discrete_control = model.control_from_gradient(
                value_w, weight_leaf, cfg, discrete_step=True
            )
            from ..engine7.dynamics import growth_exponent

            residual = (
                value_t
                + 1.0
                + growth_exponent(weight_leaf, cfg) * value
                + continuous_control * value_w
                + cfg.control_cost * continuous_control.square()
            )
        policies[step] = discrete_control.detach().cpu().numpy()
        residuals[step] = residual.detach().cpu().numpy()
    return times, states, values, policies, residuals


def run_validation(model: ValueNetwork, cfg: Engine8Config) -> dict:
    benchmark_start = perf_counter()
    benchmark_states, benchmark_values, benchmark_controls = solve_hjb_bellman(cfg)
    benchmark_seconds = perf_counter() - benchmark_start
    times, states, network_values, network_controls, residual_grid = _network_grid(
        model, cfg
    )
    value_error = network_values - benchmark_values
    policy_error = network_controls[:-1] - benchmark_controls[:-1]

    initial_weights = np.linspace(0.0, 1.0, cfg.validation_initial_states)
    initial_tensor = torch.as_tensor(initial_weights, dtype=torch.float32)
    with torch.no_grad():
        objective, path_states, path_controls = network_trajectory_objective(
            model, initial_tensor, cfg
        )
    consistency = consistency_diagnostics(
        model, initial_weights, path_states, path_controls, cfg
    )
    benchmark_objective, benchmark_state_path, benchmark_control_path = _simulate_hjb(
        initial_weights,
        benchmark_states,
        benchmark_values,
        benchmark_controls,
        cfg,
    )
    network_objective = objective.detach().cpu().numpy()
    initial_values = consistency["initial_value"]
    consistency_gap = network_objective - initial_values
    identity_defect = consistency_gap - consistency["residual_integral"]

    path_weights = path_states[:-1].detach().cpu().numpy()
    path_controls_np = path_controls.detach().cpu().numpy()
    lower, upper = feasible_control_bounds_numpy(path_weights, cfg.dt, cfg.u_max)
    state_path_np = path_states.detach().cpu().numpy()
    max_state_violation = float(
        max(
            np.max(np.maximum(-state_path_np, 0.0)),
            np.max(np.maximum(state_path_np - 1.0, 0.0)),
        )
    )
    max_control_violation = float(
        max(
            np.max(np.maximum(lower - path_controls_np, 0.0)),
            np.max(np.maximum(path_controls_np - upper, 0.0)),
        )
    )
    terminal_error = float(np.max(np.abs(network_values[-1])))
    metrics = {
        "value_rmse": float(np.sqrt(np.mean(value_error**2))),
        "value_max_abs_error": float(np.max(np.abs(value_error))),
        "policy_rmse": float(np.sqrt(np.mean(policy_error**2))),
        "hjb_residual_rms": float(np.sqrt(np.mean(residual_grid**2))),
        "hjb_residual_mean_abs": float(np.mean(np.abs(residual_grid))),
        "hjb_residual_max_abs": float(np.max(np.abs(residual_grid))),
        "terminal_condition_max_abs": terminal_error,
        "trajectory_objective_mean": float(np.mean(network_objective)),
        "benchmark_trajectory_objective_mean": float(
            np.mean(benchmark_objective)
        ),
        "consistency_gap_mean_abs": float(np.mean(np.abs(consistency_gap))),
        "consistency_gap_max_abs": float(np.max(np.abs(consistency_gap))),
        "consistency_signed_gap_mean": float(np.mean(consistency_gap)),
        "residual_identity_defect_mean_abs": float(np.mean(np.abs(identity_defect))),
        "residual_identity_defect_max_abs": float(np.max(np.abs(identity_defect))),
        "integrating_factor_min": consistency["minimum_auxiliary"],
        "integrating_factor_max": consistency["maximum_auxiliary"],
        "max_state_violation": max_state_violation,
        "max_control_violation": max_control_violation,
        "benchmark_seconds": benchmark_seconds,
        "benchmark_time_steps": cfg.n_time,
        "benchmark_state_points": cfg.n_state,
        "benchmark_action_points": cfg.hjb_action_points,
        "trajectory_initial_states": cfg.validation_initial_states,
        "hjb_equation": "F_t + 1 + a(w)F + min_u(u F_w + c u^2) = 0",
        "policy_equation": "u* = -F_w/(2c), projected onto the state-feasible set",
        "model_consistency": "main8 uses the same c*u^2 equation as main4/main6/main7",
    }
    return {
        "metrics": metrics,
        "times": times,
        "states": states,
        "network_values": network_values,
        "benchmark_values": benchmark_values,
        "value_error": value_error,
        "network_controls": network_controls,
        "benchmark_controls": benchmark_controls,
        "policy_error": policy_error,
        "residual_grid": residual_grid,
        "initial_weights": initial_weights,
        "network_objective": network_objective,
        "benchmark_objective": benchmark_objective,
        "initial_values": initial_values,
        "consistency_gap": consistency_gap,
        "residual_integral": consistency["residual_integral"],
        "identity_defect": identity_defect,
        "network_state_path": state_path_np,
        "network_control_path": path_controls_np,
        "benchmark_state_path": benchmark_state_path,
        "benchmark_control_path": benchmark_control_path,
    }

