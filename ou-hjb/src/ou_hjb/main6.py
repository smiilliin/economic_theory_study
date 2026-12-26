"""
main6.py
---------
Three-risky-asset CRRA-HJB backtest with Bayesian mean / GARCH estimation.

Monthly estimation:
  1) Fit a univariate Gaussian GARCH(1,1) to each asset's daily excess returns.
  2) Treat the fitted conditional variance path as known observation variances.
  3) Update a Normal prior for each asset's long-run excess mean.
  4) Feed the posterior mean (annualized total return) and GARCH forecast
     volatility into the existing HJB. Record posterior uncertainty separately.

This is an empirical-Bayes plug-in model, not a fully Bayesian GARCH model.
The HJB objective, constraints, grid, and monthly/weekly backtest structure
remain inherited from main4.


Model:
    dw = u dt
    dW/W = [r + w'(mu-r1)]dt + w' L dB,  L L' = Sigma

Flow payoff:
    pi(W,u) = W^(1-gamma)/(1-gamma)
              - eta/2 * W^(1-gamma) * ||u||^2

Reduced value:
    V(t,W,w) = W^(1-gamma)/(1-gamma) * F(t,w)

Reduced HJB for gamma > 1:
    F_t + 1 + min_u {
        a(w) F + u' grad F + c ||u||^2
    } = 0
    a(w) = (1-gamma)[r + w'(mu-r1)]
           - gamma(1-gamma)/2 * w' Sigma w - rho
    c = (gamma-1) eta / 2

Numerical note:
This is an exploratory first-order finite-difference implementation.
The simplex boundary treatment uses a feasible-control projection and
one-sided directional differences. It should be validated by grid/time
refinement and comparison with lower-dimensional special cases before
being treated as a research-grade solver.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from itertools import product
from time import perf_counter
import os
import pickle
import json

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize
from . import main5 as student

# ============================================================
# 1. Parameters
# ============================================================


@dataclass
class Config:
    mu: tuple = (0.10, 0.08, 0.06)
    vol: tuple = (0.20, 0.15, 0.10)
    corr: tuple = (
        (1.0, 0.3, 0.1),
        (0.3, 1.0, 0.2),
        (0.1, 0.2, 1.0),
    )
    r: float = 0.03
    gamma: float = 2.0
    rho: float = 0.05
    eta: float = 2.0
    horizon: float = 2.0

    # Number of intervals along each simplex coordinate.
    # Number of grid points is (M+1)(M+2)(M+3)/6.
    grid_intervals: int = 12

    n_time: int = 200
    u_max: float = 0.50
    max_policy_iter: int = 80
    policy_tol: float = 2e-7
    policy_relaxation: float = 0.5


CFG = Config()


# Lightweight cumulative profiler for the single HJB solve.
TIMING_STATS = {
    "policy_improvement_seconds": 0.0,
    "gradient_seconds": 0.0,
    "projection_seconds": 0.0,
    "full_invested_projection_calls": 0,
    "matrix_assembly_seconds": 0.0,
    "linear_solve_seconds": 0.0,
    "parameter_estimation_seconds": 0.0,
    "hjb_solve_seconds": 0.0,
    "policy_improvement_calls": 0,
    "matrix_assembly_calls": 0,
    "linear_solve_calls": 0,
    "hjb_solve_calls": 0,
}


def reset_timing_stats() -> None:
    for key in TIMING_STATS:
        TIMING_STATS[key] = 0


def print_timing_report() -> None:
    print("\\n===== Runtime profile =====")
    for label, key in [
        ("Policy improvement (total)", "policy_improvement_seconds"),
        ("  Gradient calculation", "gradient_seconds"),
        ("  Control projection", "projection_seconds"),
        ("Sparse matrix assembly", "matrix_assembly_seconds"),
        ("Sparse linear solve", "linear_solve_seconds"),
        ("Parameter estimation", "parameter_estimation_seconds"),
        ("Total HJB solve time", "hjb_solve_seconds"),
    ]:
        print(f"{label:26s}: {TIMING_STATS[key]:.4f} s")

    print(
        f"{'Full-invested projections':26s}: {TIMING_STATS['full_invested_projection_calls']}"
    )
    print("\\n===== Call counts =====")
    for label, key in [
        ("Policy improvement", "policy_improvement_calls"),
        ("Matrix assembly", "matrix_assembly_calls"),
        ("Linear solve", "linear_solve_calls"),
        ("HJB solve", "hjb_solve_calls"),
    ]:
        print(f"{label:26s}: {TIMING_STATS[key]}")


MU = np.asarray(CFG.mu, dtype=float)
VOL = np.asarray(CFG.vol, dtype=float)
CORR = np.asarray(CFG.corr, dtype=float)
D = np.diag(VOL)
SIGMA = D @ CORR @ D
N_ASSETS = len(MU)
P = 1.0 - CFG.gamma
COST_COEFF = 0.5 * (CFG.gamma - 1.0) * CFG.eta

if CFG.gamma <= 1.0:
    raise ValueError("This implementation assumes gamma > 1.")
if N_ASSETS != 3:
    raise ValueError("This prototype is configured for exactly 3 risky assets.")
if not np.allclose(SIGMA, SIGMA.T):
    raise ValueError("Covariance matrix must be symmetric.")
if np.min(np.linalg.eigvalsh(SIGMA)) <= 0:
    raise ValueError("Covariance matrix must be positive definite.")

DT = CFG.horizon / CFG.n_time
M = CFG.grid_intervals
DW = 1.0 / M
T_GRID = np.linspace(0.0, CFG.horizon, CFG.n_time + 1)


# ============================================================
# 2. Simplex grid and indexing
# ============================================================

# Integer tuples (i,j,k) with i+j+k <= M.
GRID_TUPLES = [
    (i, j, k)
    for i in range(M + 1)
    for j in range(M + 1 - i)
    for k in range(M + 1 - i - j)
]
INDEX = {ijk: n for n, ijk in enumerate(GRID_TUPLES)}
W_GRID = np.asarray(GRID_TUPLES, dtype=float) * DW
N_STATE = len(GRID_TUPLES)

CASH_WEIGHT = 1.0 - W_GRID.sum(axis=1)
EXCESS = MU - CFG.r


def tuple_neighbor(state_tuple, axis, step):
    """Return neighboring simplex-grid index, or None outside the simplex."""
    q = list(state_tuple)
    q[axis] += step
    if min(q) < 0 or sum(q) > M:
        return None
    return INDEX.get(tuple(q))


# Precompute coordinate neighbors.
NEIGHBORS = {}
for n, state in enumerate(GRID_TUPLES):
    for axis in range(N_ASSETS):
        NEIGHBORS[(n, axis, -1)] = tuple_neighbor(state, axis, -1)
        NEIGHBORS[(n, axis, +1)] = tuple_neighbor(state, axis, +1)


def configure_model(mu, vol, corr, r=None):
    """
    Update monthly market parameters in this standalone HJB engine.
    The state grid and precomputed sparse structure remain unchanged.
    """
    global CFG, MU, VOL, CORR, D, SIGMA, P, COST_COEFF
    global EXCESS, A_COEFF

    CFG = replace(
        CFG,
        mu=tuple(float(x) for x in mu),
        vol=tuple(float(x) for x in vol),
        corr=tuple(tuple(float(x) for x in row) for row in corr),
        r=CFG.r if r is None else float(r),
    )
    MU = np.asarray(CFG.mu, dtype=float)
    VOL = np.asarray(CFG.vol, dtype=float)
    CORR = np.asarray(CFG.corr, dtype=float)
    D = np.diag(VOL)
    SIGMA = D @ CORR @ D
    if not np.allclose(SIGMA, SIGMA.T):
        raise ValueError("Covariance matrix must be symmetric.")
    if np.min(np.linalg.eigvalsh(SIGMA)) <= 0:
        raise ValueError("Covariance matrix must be positive definite.")
    P = 1.0 - CFG.gamma
    COST_COEFF = 0.5 * (CFG.gamma - 1.0) * CFG.eta
    EXCESS = MU - CFG.r
    A_COEFF = a_coefficient(W_GRID)


# ============================================================
# 3. Model coefficients and benchmarks
# ============================================================


def a_coefficient(w: np.ndarray) -> np.ndarray:
    growth = CFG.r + w @ EXCESS
    portfolio_variance = np.einsum("ni,ij,nj->n", w, SIGMA, w)
    return P * growth - 0.5 * CFG.gamma * P * portfolio_variance - CFG.rho


A_COEFF = a_coefficient(W_GRID)


def merton_unconstrained_weight() -> np.ndarray:
    return np.linalg.solve(SIGMA, EXCESS) / CFG.gamma


def solve_static_constrained_merton() -> np.ndarray:
    """Maximize the standard Merton quadratic objective on the long-only simplex."""

    def objective(w):
        return -(EXCESS @ w - 0.5 * CFG.gamma * (w @ SIGMA @ w))

    result = minimize(
        objective,
        x0=np.full(N_ASSETS, 1.0 / (N_ASSETS + 1)),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * N_ASSETS,
        constraints=[{"type": "ineq", "fun": lambda w: 1.0 - np.sum(w)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        print("Warning: constrained Merton optimizer:", result.message)
    return result.x


# ============================================================
# 4. State-constrained policy improvement
# ============================================================


def _build_active_set_patterns():
    """
    Build all lower/free/upper patterns once.
    0 = lower bound, 1 = free, 2 = upper bound.
    """
    patterns = np.array(list(product((0, 1, 2), repeat=N_ASSETS)), dtype=np.int8)
    free_mask = patterns == 1
    lower_mask = patterns == 0
    upper_mask = patterns == 2
    free_count = free_mask.sum(axis=1)
    return patterns, free_mask, lower_mask, upper_mask, free_count


(
    ACTIVE_PATTERNS,
    ACTIVE_FREE_MASK,
    ACTIVE_LOWER_MASK,
    ACTIVE_UPPER_MASK,
    ACTIVE_FREE_COUNT,
) = _build_active_set_patterns()


def project_controls_batch(
    gradients: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """
    Batched Euclidean projection for all simplex states.

    Interior-cash states use coordinate-wise clipping. On the zero-cash face,
    states whose clipped control has positive sum are projected onto sum(u)=0.

    The equality-constrained projection is solved by evaluating all 3^N active
    sets in batches. No Python loop over individual states is used.
    """
    eps = 1e-10
    tol = 1e-9

    gradients = np.asarray(gradients, dtype=float)
    weights = np.asarray(weights, dtype=float)

    # Unconstrained controls and coordinate-wise bounds, shape (n_states, n_assets).
    values = -gradients / (2.0 * COST_COEFF)
    lower = np.where(weights <= eps, 0.0, -CFG.u_max)
    upper = np.full_like(values, CFG.u_max)
    clipped = np.clip(values, lower, upper)

    # Only zero-cash states have the additional sum(u) <= 0 constraint.
    boundary = np.sum(weights, axis=1) >= 1.0 - eps
    needs_projection = boundary & (np.sum(clipped, axis=1) > 0.0)

    result = clipped.copy()
    state_indices = np.flatnonzero(needs_projection)
    if state_indices.size == 0:
        return result

    v = values[state_indices]  # (B, N)
    lo = lower[state_indices]  # (B, N)
    hi = upper[state_indices]  # (B, N)
    batch_size = state_indices.size
    n_patterns = ACTIVE_PATTERNS.shape[0]

    # Candidate storage: one candidate per active-set pattern and state.
    candidates = np.empty((n_patterns, batch_size, N_ASSETS), dtype=float)
    valid = np.ones((n_patterns, batch_size), dtype=bool)

    for p in range(n_patterns):
        free = ACTIVE_FREE_MASK[p]
        at_lower = ACTIVE_LOWER_MASK[p]
        at_upper = ACTIVE_UPPER_MASK[p]
        n_free = int(ACTIVE_FREE_COUNT[p])

        candidate = np.empty((batch_size, N_ASSETS), dtype=float)
        bound_values = np.where(
            at_lower[None, :], lo, np.where(at_upper[None, :], hi, 0.0)
        )
        candidate[:, at_lower] = lo[:, at_lower]
        candidate[:, at_upper] = hi[:, at_upper]

        bound_sum = np.sum(bound_values, axis=1)

        if n_free:
            lam = (np.sum(v[:, free], axis=1) + bound_sum) / n_free
            candidate[:, free] = v[:, free] - lam[:, None]

            free_ok = np.all(
                (candidate[:, free] >= lo[:, free] - tol)
                & (candidate[:, free] <= hi[:, free] + tol),
                axis=1,
            )

            # KKT multiplier interval:
            # lower-active: lambda >= v_i - lower_i
            # upper-active: lambda <= v_i - upper_i
            lambda_min = np.full(batch_size, -np.inf)
            lambda_max = np.full(batch_size, np.inf)
            if np.any(at_lower):
                lambda_min = np.max(
                    np.where(at_lower[None, :], v - lo, -np.inf), axis=1
                )
            if np.any(at_upper):
                lambda_max = np.min(np.where(at_upper[None, :], v - hi, np.inf), axis=1)
            kkt_ok = (lam >= lambda_min - tol) & (lam <= lambda_max + tol)
            valid[p] &= free_ok & kkt_ok
        else:
            # All coordinates are at bounds; require sum == 0 and a common
            # multiplier satisfying all bound KKT inequalities.
            lambda_min = np.max(np.where(at_lower[None, :], v - lo, -np.inf), axis=1)
            lambda_max = np.min(np.where(at_upper[None, :], v - hi, np.inf), axis=1)
            valid[p] &= (np.abs(bound_sum) <= tol) & (lambda_min <= lambda_max + tol)

        valid[p] &= np.abs(np.sum(candidate, axis=1)) <= 1e-7
        candidates[p] = candidate

    # Select the valid candidate with minimum squared Euclidean distance.
    objective = 0.5 * np.sum((candidates - v[None, :, :]) ** 2, axis=2)
    objective[~valid] = np.inf
    best_pattern = np.argmin(objective, axis=0)
    best_objective = objective[best_pattern, np.arange(batch_size)]

    if np.any(~np.isfinite(best_objective)):
        raise RuntimeError("Batched active-set projection found no valid candidate.")

    result[state_indices] = candidates[best_pattern, np.arange(batch_size)]
    return result


A_COEFF = a_coefficient(W_GRID)


def project_control_qp(gradient: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Scalar compatibility wrapper around the batched projection."""
    return project_controls_batch(
        np.asarray(gradient, dtype=float).reshape(1, -1),
        np.asarray(w, dtype=float).reshape(1, -1),
    )[0]


def directional_gradient(F: np.ndarray, n: int) -> np.ndarray:
    """
    Coordinate-wise upwind gradient.

    For u_i > 0, the transport characteristic moves toward +e_i and
    the upwind derivative uses the -e_i neighbor.
    For u_i < 0, it uses the +e_i neighbor.

    If a coordinate neighbor is outside the simplex, use the available
    one-sided neighbor. At a simplex face, the feasible control constraints
    are intended to prevent outward motion.
    """
    grad = np.zeros(N_ASSETS)
    state = GRID_TUPLES[n]

    for axis in range(N_ASSETS):
        left = NEIGHBORS[(n, axis, -1)]
        right = NEIGHBORS[(n, axis, +1)]

        # A provisional centered/one-sided gradient is used for policy
        # improvement; policy evaluation uses the upwind operator below.
        if left is not None and right is not None:
            grad[axis] = (F[right] - F[left]) / (2.0 * DW)
        elif right is not None:
            grad[axis] = (F[right] - F[n]) / DW
        elif left is not None:
            grad[axis] = (F[n] - F[left]) / DW
        else:
            grad[axis] = 0.0

    return grad


def improve_policy(F: np.ndarray) -> np.ndarray:
    """
    Improve policy with batched projection and separate timing.
    """
    started = perf_counter()

    gradient_started = perf_counter()
    gradients = np.empty((N_STATE, N_ASSETS), dtype=float)
    for n in range(N_STATE):
        gradients[n] = directional_gradient(F, n)
    TIMING_STATS["gradient_seconds"] += perf_counter() - gradient_started

    projection_started = perf_counter()
    boundary = np.sum(W_GRID, axis=1) >= 1.0 - 1e-10
    TIMING_STATS["full_invested_projection_calls"] += int(np.count_nonzero(boundary))
    U = project_controls_batch(gradients, W_GRID)
    TIMING_STATS["projection_seconds"] += perf_counter() - projection_started

    TIMING_STATS["policy_improvement_seconds"] += perf_counter() - started
    TIMING_STATS["policy_improvement_calls"] += 1
    return U


# ============================================================
# 5. Sparse implicit policy evaluation
# ============================================================


def _build_policy_matrix_structure():
    """
    Precompute a CSC sparsity pattern containing the diagonal and every
    geometrically possible +/- neighbor for each state. Policy iteration
    then updates only the numeric data array.
    """
    rows = []
    cols = []
    for n in range(N_STATE):
        rows.append(n)
        cols.append(n)
        for axis in range(N_ASSETS):
            for step in (-1, +1):
                neighbor = NEIGHBORS[(n, axis, step)]
                if neighbor is not None:
                    rows.append(n)
                    cols.append(neighbor)

    pattern = csc_matrix(
        (np.ones(len(rows), dtype=float), (rows, cols)),
        shape=(N_STATE, N_STATE),
    )
    pattern.sum_duplicates()
    pattern.sort_indices()

    # Map each (row, column) pair to its location in CSC .data.
    slot = {}
    for col in range(N_STATE):
        start, end = pattern.indptr[col], pattern.indptr[col + 1]
        for pos in range(start, end):
            slot[(int(pattern.indices[pos]), col)] = pos

    diagonal_slots = np.array([slot[(n, n)] for n in range(N_STATE)], dtype=np.intp)
    neighbor_slots = np.full((N_STATE, N_ASSETS, 2), -1, dtype=np.intp)
    # Last axis: 0 = negative-direction neighbor, 1 = positive-direction neighbor.
    for n in range(N_STATE):
        for axis in range(N_ASSETS):
            for side, step in enumerate((-1, +1)):
                neighbor = NEIGHBORS[(n, axis, step)]
                if neighbor is not None:
                    neighbor_slots[n, axis, side] = slot[(n, neighbor)]

    return pattern, diagonal_slots, neighbor_slots


_POLICY_MATRIX_TEMPLATE, _DIAGONAL_SLOTS, _NEIGHBOR_SLOTS = (
    _build_policy_matrix_structure()
)


def build_policy_matrix(U: np.ndarray) -> csc_matrix:
    """
    Assemble A = I - dt*L by updating a precomputed CSC structure.

    The sparsity pattern is built once. Each policy iteration resets and
    fills only the matrix's numeric data, preserving the original upwind
    direction and boundary closures.
    """
    started = perf_counter()
    data = _POLICY_MATRIX_TEMPLATE.data
    data.fill(0.0)

    # Base diagonal: I - dt*a(w).
    data[_DIAGONAL_SLOTS] = 1.0 - DT * A_COEFF

    # Add the same upwind finite-difference contributions as the reference
    # LIL implementation. np.add.at handles any repeated sparse slots safely.
    for axis in range(N_ASSETS):
        ui = U[:, axis]
        positive = ui > 1e-14
        negative = ui < -1e-14

        neg_neighbor = _NEIGHBOR_SLOTS[:, axis, 0]
        pos_neighbor = _NEIGHBOR_SLOTS[:, axis, 1]

        # ui > 0: backward difference; if unavailable, forward boundary closure.
        use_neg = positive & (neg_neighbor >= 0)
        use_pos_fallback = positive & (neg_neighbor < 0) & (pos_neighbor >= 0)

        rows = np.flatnonzero(use_neg)
        if rows.size:
            coeff = DT * ui[rows] / DW
            np.add.at(data, _DIAGONAL_SLOTS[rows], coeff)
            np.add.at(data, neg_neighbor[rows], -coeff)

        rows = np.flatnonzero(use_pos_fallback)
        if rows.size:
            coeff = DT * ui[rows] / DW
            np.add.at(data, _DIAGONAL_SLOTS[rows], -coeff)
            np.add.at(data, pos_neighbor[rows], coeff)

        # ui < 0: forward difference; if unavailable, backward boundary closure.
        use_pos = negative & (pos_neighbor >= 0)
        use_neg_fallback = negative & (pos_neighbor < 0) & (neg_neighbor >= 0)

        rows = np.flatnonzero(use_pos)
        if rows.size:
            coeff = DT * ui[rows] / DW
            np.add.at(data, _DIAGONAL_SLOTS[rows], -coeff)
            np.add.at(data, pos_neighbor[rows], coeff)

        rows = np.flatnonzero(use_neg_fallback)
        if rows.size:
            coeff = DT * ui[rows] / DW
            np.add.at(data, _DIAGONAL_SLOTS[rows], coeff)
            np.add.at(data, neg_neighbor[rows], -coeff)

    TIMING_STATS["matrix_assembly_seconds"] += perf_counter() - started
    TIMING_STATS["matrix_assembly_calls"] += 1
    return _POLICY_MATRIX_TEMPLATE


def evaluate_policy(F_next: np.ndarray, U: np.ndarray) -> np.ndarray:
    A = build_policy_matrix(U)
    rhs = F_next + DT * (1.0 + COST_COEFF * np.sum(U * U, axis=1))
    started = perf_counter()
    result = spsolve(A, rhs)
    TIMING_STATS["linear_solve_seconds"] += perf_counter() - started
    TIMING_STATS["linear_solve_calls"] += 1
    return result


# ============================================================
# 6. HJB policy iteration
# ============================================================


def solve_hjb(
    initial_value: np.ndarray | None = None, initial_policy: np.ndarray | None = None
):
    hjb_started = perf_counter()
    TIMING_STATS["hjb_solve_calls"] += 1
    expected_f_shape = (CFG.n_time + 1, N_STATE)
    expected_u_shape = (CFG.n_time + 1, N_STATE, N_ASSETS)
    if (
        initial_value is not None
        and np.asarray(initial_value).shape != expected_f_shape
    ):
        raise ValueError(f"initial_value must have shape {expected_f_shape}.")
    if (
        initial_policy is not None
        and np.asarray(initial_policy).shape != expected_u_shape
    ):
        raise ValueError(f"initial_policy must have shape {expected_u_shape}.")

    F = np.zeros(expected_f_shape)
    U_all = np.zeros(expected_u_shape)
    if initial_value is not None:
        F[:] = np.asarray(initial_value, dtype=float)
    if initial_policy is not None:
        U_all[:] = np.asarray(initial_policy, dtype=float)
    F[-1] = 0.0
    U_all[-1] = 0.0

    for n in range(CFG.n_time - 1, -1, -1):
        F_next = F[n + 1].copy()
        # Reuse the previous month's solution as the initial iterate. The
        # terminal condition remains fixed at F(T, w)=0.
        if initial_value is None:
            F_current = F_next + DT
        else:
            F_current = np.maximum(F[n].copy(), 1e-12)
        U_current = (
            U_all[n].copy()
            if initial_policy is not None
            else np.zeros((N_STATE, N_ASSETS))
        )

        converged = False
        for iteration in range(CFG.max_policy_iter):
            U_candidate = improve_policy(F_current)
            U_new = (
                CFG.policy_relaxation * U_candidate
                + (1.0 - CFG.policy_relaxation) * U_current
            )

            F_new = evaluate_policy(F_next, U_new)

            value_error = float(np.max(np.abs(F_new - F_current)))
            policy_error = float(np.max(np.abs(U_new - U_current)))

            F_current = F_new
            U_current = U_new

            if value_error < CFG.policy_tol and policy_error < CFG.policy_tol:
                converged = True
                break

        if not converged:
            raise RuntimeError(
                f"Policy iteration failed at time index {n}; "
                f"value_error={value_error:.3e}, "
                f"policy_error={policy_error:.3e}. "
                "Try a smaller dt, coarser grid, or stronger damping."
            )

        if not np.all(np.isfinite(F_current)):
            raise FloatingPointError(f"Non-finite F at time index {n}.")
        if np.any(F_current <= 0):
            raise FloatingPointError(
                f"Non-positive reduced value at time index {n}; "
                f"min={F_current.min():.6e}"
            )

        F[n] = F_current
        U_all[n] = U_current

        if n % max(1, CFG.n_time // 5) == 0:
            print(
                f"step {n:4d}/{CFG.n_time}, "
                f"iterations={iteration + 1:2d}, "
                f"value_err={value_error:.2e}, "
                f"policy_err={policy_error:.2e}"
            )

    U_all[-1] = 0.0
    TIMING_STATS["hjb_solve_seconds"] += perf_counter() - hjb_started
    return F, U_all


def nearest_state_index(weights: np.ndarray) -> int:
    """Index of the closest simplex-grid state to the supplied risky weights."""
    w = np.asarray(weights, dtype=float)
    if w.shape != (N_ASSETS,):
        raise ValueError(f"weights must have shape ({N_ASSETS},), got {w.shape}")
    distances = np.sum((W_GRID - w[None, :]) ** 2, axis=1)
    return int(np.argmin(distances))


def lookup_policy_nearest(
    policy: np.ndarray,
    time_index: int,
    weights: np.ndarray,
) -> np.ndarray:
    """Read the HJB control at the nearest grid state and requested time."""
    t = int(np.clip(time_index, 0, CFG.n_time))
    state_index = nearest_state_index(weights)
    return np.asarray(policy[t, state_index], dtype=float).copy()


def project_long_only_simplex(weights: np.ndarray) -> np.ndarray:
    """
    Euclidean projection onto risky-weight simplex:
        w_i >= 0, sum(w_i) <= 1.
    Cash is the residual 1 - sum(w_i).
    """
    w = np.asarray(weights, dtype=float)
    if w.shape != (N_ASSETS,):
        raise ValueError(f"weights must have shape ({N_ASSETS},), got {w.shape}")

    clipped = np.maximum(w, 0.0)
    if clipped.sum() <= 1.0:
        return clipped

    # Standard Euclidean projection onto {x >= 0, sum(x) = 1}.
    sorted_w = np.sort(w)[::-1]
    cumulative = np.cumsum(sorted_w)
    candidates = sorted_w - (cumulative - 1.0) / np.arange(1, len(w) + 1)
    positive = np.flatnonzero(candidates > 0.0)
    theta = (cumulative[positive[-1]] - 1.0) / (positive[-1] + 1)
    return np.maximum(w - theta, 0.0)


# ============================================================
# 8. Monthly estimation / weekly allocation backtest
# ============================================================


@dataclass(frozen=True)
class BacktestConfig:
    tickers: tuple[str, str, str] = ("V", "KO", "LIN")
    start_date: str = "2015-01-01"
    end_date: str | None = None
    estimation_window: int = 252
    weekly_interval_days: int = 5
    initial_weights: tuple[float, float, float] = (0.20, 0.20, 0.20)
    initial_wealth: float = 100_000.0
    transaction_cost_bps: float = 0.0
    output_dir: Path = Path(__file__).resolve().parents[2] / "results" / "main6"
    # Checkpointing is opt-in. On Windows, replacing a checkpoint held open by
    # another process can fail with WinError 5; ordinary runs need no checkpoint.
    checkpoint_every_days: int = 0
    # Prior for annualized long-run EXCESS return theta = mu - r.
    prior_excess_mean_annual: float = 0.00
    prior_sd_annual: float = 0.10


BACKTEST = BacktestConfig()


def _student_model(cfg: BacktestConfig = BACKTEST):
    """Load main5's trained student and validate its feature/output contract."""
    model = student._load_policy_model(cfg.output_dir / "conditional_policy.pkl")
    probe = student._feature_matrix(
        [0.5], np.asarray([[0.2, 0.2, 0.2]]), np.asarray([0.08, 0.07, 0.06]), np.eye(3) * 0.04
    )
    if probe.shape != (1, 13):
        raise RuntimeError(f"Unexpected Student input shape: {probe.shape}")
    prediction = np.asarray(model.predict(probe), dtype=float)
    if prediction.shape != (1, 3):
        raise RuntimeError(f"Unexpected Student output shape: {prediction.shape}")
    return model


def download_prices(cfg: BacktestConfig) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install yfinance: uv add yfinance") from exc

    raw = yf.download(
        list(cfg.tickers),
        start=cfg.start_date,
        end=cfg.end_date,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("No price data returned by yfinance.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(-1):
            prices = raw.xs("Close", axis=1, level=-1).copy()
        else:
            raise RuntimeError("Could not locate adjusted Close prices.")
    else:
        if len(cfg.tickers) != 1:
            raise RuntimeError(
                "Unexpected single-level price columns for multiple assets."
            )
        prices = raw[["Close"]].rename(columns={"Close": cfg.tickers[0]})

    prices = prices.reindex(columns=list(cfg.tickers)).dropna(how="any")
    if len(prices) <= cfg.estimation_window:
        raise RuntimeError(
            f"Need more than {cfg.estimation_window} complete price observations."
        )
    return prices


TRADING_DAYS = 252


def fit_garch_conditional_variance(
    excess_returns: pd.Series,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Fit Gaussian GARCH(1,1); return daily variance path and next variance."""
    try:
        from arch import arch_model
    except ImportError as exc:
        raise RuntimeError("Install arch: uv add arch (or pip install arch)") from exc

    series = excess_returns.astype(float)
    if series.ndim != 1 or len(series) < 50:
        raise ValueError("GARCH estimation requires at least 50 daily observations.")
    if not np.all(np.isfinite(series.to_numpy())):
        raise ValueError("GARCH input contains non-finite returns.")

    # arch is numerically better behaved when returns are expressed in percent.
    y_pct = series * 100.0
    model = arch_model(
        y_pct,
        mean="Constant",
        vol="GARCH",
        p=1,
        q=1,
        dist="normal",
        rescale=False,
    )
    result = model.fit(disp="off", show_warning=False)

    conditional_vol_daily = (
        np.asarray(result.conditional_volatility, dtype=float) / 100.0
    )
    conditional_variance_daily = np.maximum(conditional_vol_daily**2, 1e-12)
    forecast = result.forecast(horizon=1, reindex=False)
    next_variance_daily = float(forecast.variance.iloc[-1, 0]) / 10_000.0
    next_variance_daily = max(next_variance_daily, 1e-12)

    params = result.params
    diagnostics = {
        "garch_omega_daily2": float(params.get("omega", np.nan)) / 10_000.0,
        "garch_alpha1": float(params.get("alpha[1]", np.nan)),
        "garch_beta1": float(params.get("beta[1]", np.nan)),
        "garch_mean_daily": float(params.get("mu", np.nan)) / 100.0,
        "garch_converged": float(result.convergence_flag == 0),
    }
    return conditional_variance_daily, next_variance_daily, diagnostics


def bayesian_normal_mean(
    excess_returns: np.ndarray,
    conditional_variance_daily: np.ndarray,
    prior_excess_mean_annual: float = 0.0,
    prior_sd_annual: float = 0.10,
) -> tuple[float, float]:
    """Normal-Normal posterior with GARCH heteroskedastic observation variance.

    theta_daily ~ N(m0_daily, s0_daily^2)
    x_t | theta_daily, h_t ~ N(theta_daily, h_t)

    Returns posterior mean and posterior SD in annualized excess-return units.
    GARCH parameters and h_t are treated as estimated/fixed (empirical Bayes).
    """
    x = np.asarray(excess_returns, dtype=float)
    h = np.asarray(conditional_variance_daily, dtype=float)
    if x.ndim != 1 or h.ndim != 1 or x.shape != h.shape or len(x) == 0:
        raise ValueError(
            "Returns and variances must be nonempty equal-length 1D arrays."
        )
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(h)) or np.any(h <= 0):
        raise ValueError("Returns must be finite and conditional variances positive.")
    if prior_sd_annual <= 0:
        raise ValueError("prior_sd_annual must be positive.")

    m0_daily = float(prior_excess_mean_annual) / TRADING_DAYS
    s0_daily2 = (float(prior_sd_annual) / TRADING_DAYS) ** 2
    prior_precision = 1.0 / s0_daily2
    obs_precision = 1.0 / h
    post_var_daily = 1.0 / (prior_precision + float(obs_precision.sum()))
    post_mean_daily = post_var_daily * (
        prior_precision * m0_daily + float(np.sum(x * obs_precision))
    )
    return (
        float(post_mean_daily * TRADING_DAYS),
        float(np.sqrt(post_var_daily) * TRADING_DAYS),
    )


def estimate_monthly_parameters(
    returns: pd.DataFrame,
    end_pos: int,
    window: int,
    *,
    risk_free_annual: float,
    prior_excess_mean_annual: float,
    prior_sd_annual: float,
):
    """Estimate posterior mean distribution and GARCH covariance per month.

    The HJB receives posterior-mean total returns and annualized covariance.
    Posterior SDs and GARCH diagnostics are returned for audit/analysis.
    """
    sample = returns.iloc[end_pos - window : end_pos]
    if len(sample) != window:
        raise ValueError("Insufficient trailing observations.")
    if sample.shape[1] != 3:
        raise ValueError("This HJB implementation requires exactly three assets.")

    rf_daily = float(risk_free_annual) / TRADING_DAYS
    posterior_means_total = []
    posterior_sds = []
    next_vols_annual = []
    diagnostics_by_asset = []

    for ticker in sample.columns:
        asset_returns = sample[ticker].astype(float)
        excess = asset_returns - rf_daily
        conditional_var, next_var, garch_diag = fit_garch_conditional_variance(excess)
        post_mean_excess, post_sd_excess = bayesian_normal_mean(
            excess.to_numpy(dtype=float),
            conditional_var,
            prior_excess_mean_annual=prior_excess_mean_annual,
            prior_sd_annual=prior_sd_annual,
        )
        posterior_means_total.append(float(risk_free_annual + post_mean_excess))
        posterior_sds.append(post_sd_excess)
        next_vols_annual.append(float(np.sqrt(next_var * TRADING_DAYS)))
        diagnostics_by_asset.append({"ticker": ticker, **garch_diag})

    # First-stage dependence model: rolling sample correlation, with marginal
    # conditional variances supplied by the one-step-ahead GARCH forecasts.
    correlation = sample.corr().to_numpy(dtype=float)
    correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    correlation = np.clip(correlation, -0.999, 0.999)
    np.fill_diagonal(correlation, 1.0)

    vol = np.asarray(next_vols_annual, dtype=float)
    covariance = np.diag(vol) @ correlation @ np.diag(vol)
    covariance = 0.5 * (covariance + covariance.T)
    eig_min = float(np.min(np.linalg.eigvalsh(covariance)))
    if eig_min <= 1e-10:
        covariance += np.eye(3) * (1e-10 - eig_min + 1e-10)
        vol = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(vol, vol)
        np.fill_diagonal(correlation, 1.0)

    posterior_table = pd.DataFrame(
        {
            "ticker": list(sample.columns),
            "historical_mean_annual": sample.mean().to_numpy(dtype=float)
            * TRADING_DAYS,
            "posterior_mean_excess_annual": np.asarray(posterior_means_total)
            - risk_free_annual,
            "posterior_mean_total_annual": posterior_means_total,
            "posterior_sd_annual": posterior_sds,
            "garch_next_vol_annual": next_vols_annual,
        }
    )
    for diag in diagnostics_by_asset:
        ticker = diag["ticker"]
        for key, value in diag.items():
            if key != "ticker":
                posterior_table.loc[posterior_table["ticker"] == ticker, key] = value

    return (
        np.asarray(posterior_means_total, dtype=float),
        vol,
        correlation,
        posterior_table,
    )


def _checkpoint_path(cfg: BacktestConfig) -> Path:
    return cfg.output_dir / "checkpoint.pkl"


def _config_fingerprint(cfg: BacktestConfig) -> dict:
    return {
        "tickers": list(cfg.tickers),
        "start_date": cfg.start_date,
        "end_date": cfg.end_date,
        "estimation_window": cfg.estimation_window,
        "weekly_interval_days": cfg.weekly_interval_days,
        "initial_weights": list(cfg.initial_weights),
        "initial_wealth": cfg.initial_wealth,
        "transaction_cost_bps": cfg.transaction_cost_bps,
        "prior_excess_mean_annual": cfg.prior_excess_mean_annual,
        "prior_sd_annual": cfg.prior_sd_annual,
        "horizon": CFG.horizon,
        "n_time": CFG.n_time,
        "grid_intervals": CFG.grid_intervals,
        "policy": "main5-conditional-policy-v1",
    }


def _save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def run_backtest(cfg: BacktestConfig = BACKTEST, *, resume: bool = False):
    """Run monthly Bayesian-GARCH estimation and weekly learned-policy control."""
    if cfg.checkpoint_every_days < 0:
        raise ValueError("checkpoint_every_days must be zero (disabled) or positive.")
    if len(cfg.tickers) != 3:
        raise ValueError("This HJB implementation requires exactly three risky assets.")

    model = _student_model(cfg)
    prices = download_prices(cfg)
    returns = prices.pct_change().dropna()
    fingerprint = _config_fingerprint(cfg)
    checkpoint_file = _checkpoint_path(cfg)

    state = None
    if resume and checkpoint_file.exists():
        with checkpoint_file.open("rb") as handle:
            candidate = pickle.load(handle)
        if candidate.get("config") != fingerprint:
            raise RuntimeError(
                "Checkpoint configuration does not match this run. "
                "Use a separate output_dir or remove the old checkpoint."
            )
        if candidate.get("last_price_date") != str(
            prices.index[candidate["next_price_pos"] - 1]
        ):
            raise RuntimeError(
                "Checkpoint price history does not match downloaded data."
            )
        state = candidate
        print(
            f"Resuming after {state['last_price_date']} "
            f"({state['next_price_pos']}/{len(prices)} rows)."
        )

    if state is None:
        weights = np.asarray(cfg.initial_weights, dtype=float)
        if weights.shape != (3,) or np.any(weights < 0) or weights.sum() > 1.0 + 1e-12:
            raise ValueError("Initial weights must satisfy w_i >= 0 and sum(w_i) <= 1.")
        state = {
            "config": fingerprint,
            "next_price_pos": 0,
            "weights": weights,
            "wealth": float(cfg.initial_wealth),
            "benchmark_weights": np.asarray(cfg.initial_weights, dtype=float).copy(),
            "allocations": [],
            "daily": [],
            "parameters": [],
            "diagnostics": [],
            "posterior_rows": [],
            "active_month": None,
            "mu": None,
            "vol": None,
            "corr": None,
            "policy": None,
            "value_function": None,
            "last_update_pos": None,
            "weekly_counter": 0,
            "last_price_date": None,
        }

    weights = np.asarray(state["weights"], dtype=float)
    wealth = float(state["wealth"])
    benchmark_wealth = float(state.get("benchmark_wealth", cfg.initial_wealth))
    benchmark_weights = np.asarray(state.get("benchmark_weights", cfg.initial_weights), dtype=float)
    allocations = state["allocations"]
    daily = state["daily"]
    parameters = state["parameters"]
    diagnostics = state["diagnostics"]
    posterior_rows = state.get("posterior_rows", [])
    active_month = state["active_month"]
    mu = state.get("mu")
    vol = state.get("vol")
    corr = state.get("corr")
    policy = state["policy"]
    value_function = state["value_function"]
    last_update_pos = state["last_update_pos"]
    weekly_counter = int(state["weekly_counter"])
    start_pos = int(state["next_price_pos"])

    for price_pos in range(start_pos, len(prices)):
        date = prices.index[price_pos]
        month = (date.year, date.month)
        new_month = month != active_month

        # Preserve main3's timing: apply the close-to-close return first.
        if price_pos > 0:
            asset_ret = returns.loc[date].to_numpy(dtype=float)
            gross = 1.0 + asset_ret
            benchmark_gross = float(benchmark_weights @ gross + (1.0 - benchmark_weights.sum()))
            benchmark_wealth *= benchmark_gross
            benchmark_weights = benchmark_weights * gross / benchmark_gross
            portfolio_gross = float(weights @ gross + (1.0 - weights.sum()))
            if portfolio_gross <= 0:
                raise FloatingPointError("Non-positive portfolio gross return.")
            weights = weights * gross / portfolio_gross
            wealth *= portfolio_gross

        if new_month and price_pos >= cfg.estimation_window + 1:
            end_pos = int(returns.index.searchsorted(date, side="left"))
            mu, vol, corr, posterior_table = estimate_monthly_parameters(
                returns,
                end_pos,
                cfg.estimation_window,
                risk_free_annual=CFG.r,
                prior_excess_mean_annual=cfg.prior_excess_mean_annual,
                prior_sd_annual=cfg.prior_sd_annual,
            )
            policy = None
            value_function = None
            active_month = month
            last_update_pos = None
            weekly_counter = 0

            parameter_row = {
                "date": date,
                **{f"mu_{t}": mu[i] for i, t in enumerate(cfg.tickers)},
                **{f"vol_{t}": vol[i] for i, t in enumerate(cfg.tickers)},
                **{
                    f"posterior_sd_{row.ticker}": float(row.posterior_sd_annual)
                    for row in posterior_table.itertuples(index=False)
                },
                "hjb_seconds": 0.0,
            }
            parameters.append(parameter_row)
            posterior_table.insert(0, "date", date)
            # Keep a month-by-month audit trail of the full marginal posterior
            # and GARCH fit diagnostics, not only the plug-in HJB inputs.
            posterior_rows.extend(posterior_table.to_dict(orient="records"))
            diagnostics.append(
                {
                    "date": date,
                    "hjb_seconds": 0.0,
                    "student_policy": True,
                }
            )
            print(
                f"\nMonthly Bayesian-GARCH update {date.date()} | Student policy"
            )
            print("mu:", np.round(mu, 4), "| vol:", np.round(vol, 4))

        due_weekly = mu is not None and (
            last_update_pos is None
            or price_pos - last_update_pos >= cfg.weekly_interval_days
        )
        if due_weekly:
            dt_week = cfg.weekly_interval_days / 252.0
            time_fraction = float(np.clip(weekly_counter * dt_week / 2.0, 0.0, 1.0))
            control = student.predict_control(model, time_fraction, weights, mu, np.diag(vol) @ corr @ np.diag(vol))
            old_weights = weights.copy()
            weights = project_long_only_simplex(weights + control * dt_week)
            turnover = float(np.sum(np.abs(weights - old_weights)))
            cost = wealth * turnover * cfg.transaction_cost_bps / 10_000.0
            wealth = max(wealth - cost, 1e-12)
            allocations.append(
                {
                    "date": date,
                    **{f"weight_{t}": weights[i] for i, t in enumerate(cfg.tickers)},
                    **{f"control_{t}": control[i] for i, t in enumerate(cfg.tickers)},
                    "cash_weight": 1.0 - float(weights.sum()),
                    "one_way_turnover_proxy": turnover,
                    "transaction_cost": cost,
                    "wealth": wealth,
                    "parameter_month": f"{month[0]}-{month[1]:02d}",
                }
            )
            last_update_pos = price_pos
            weekly_counter += 1

        daily.append(
            {
                "date": date,
                "wealth": wealth,
                "benchmark_wealth": benchmark_wealth,
                "benchmark_weights": benchmark_weights.copy(),
                **{f"weight_{t}": weights[i] for i, t in enumerate(cfg.tickers)},
                "cash_weight": 1.0 - float(weights.sum()),
                **{f"return_{t}": float(returns.loc[date, t]) if date in returns.index else 0.0 for t in cfg.tickers},
            }
        )

        # Save after each processed trading day so an interrupted run can
        # continue at the next row without replaying the completed day.
        state.update(
            {
                "next_price_pos": price_pos + 1,
                "weights": weights.copy(),
                "wealth": wealth,
                "benchmark_wealth": benchmark_wealth,
                "allocations": allocations,
                "daily": daily,
                "parameters": parameters,
                "diagnostics": diagnostics,
                "posterior_rows": posterior_rows,
                "active_month": active_month,
                "mu": None if mu is None else np.asarray(mu).copy(),
                "vol": None if vol is None else np.asarray(vol).copy(),
                "corr": None if corr is None else np.asarray(corr).copy(),
                "policy": policy,
                "value_function": value_function,
                "last_update_pos": last_update_pos,
                "weekly_counter": weekly_counter,
                "last_price_date": str(date),
            }
        )
        if cfg.checkpoint_every_days > 0 and (
            (price_pos + 1) % cfg.checkpoint_every_days == 0
            or price_pos == len(prices) - 1
        ):
            _save_checkpoint(checkpoint_file, state)

        if (price_pos + 1) % 252 == 0:
            print(
                f"Backtest progress: {price_pos + 1}/{len(prices)} days | {date.date()}"
            )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "weekly_allocations": pd.DataFrame(allocations),
        "daily_portfolio": pd.DataFrame(daily),
        "monthly_parameters": pd.DataFrame(parameters),
        "monthly_hjb_diagnostics": pd.DataFrame(diagnostics),
        "monthly_bayesian_garch": pd.DataFrame(posterior_rows),
    }
    for name, frame in frames.items():
        frame.to_csv(cfg.output_dir / f"{name}.csv", index=False)

    _plot_main6(frames, cfg)
    daily_frame = frames["daily_portfolio"]
    summary = {
        "initial_wealth": float(cfg.initial_wealth),
        "final_wealth": float(wealth),
        "total_return": float(wealth / cfg.initial_wealth - 1.0),
        "maximum_drawdown": float((daily_frame.wealth / daily_frame.wealth.cummax() - 1.0).min()),
        "monthly_parameter_updates": int(len(frames["monthly_parameters"])),
        "weekly_policy_updates": int(len(frames["weekly_allocations"])),
        "monthly_hjb_solves": 0,
        "policy_model": "main5 conditional MLP Student",
    }
    (cfg.output_dir / "backtest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n===== main6 Bayesian mean / GARCH backtest summary =====")
    print("Monthly Bayesian-GARCH updates:", len(frames["monthly_parameters"]))
    print("Monthly HJB solves: 0 (trained Student used)")
    print("Weekly weight updates:", len(frames["weekly_allocations"]))
    print(f"Initial wealth: {cfg.initial_wealth:,.2f}")
    print(f"Final wealth:   {wealth:,.2f}")
    print("Saved to:", cfg.output_dir.resolve())
    print("Checkpoint:", checkpoint_file.resolve())
    return frames


def _plot_main6(frames: dict[str, pd.DataFrame], cfg: BacktestConfig) -> None:
    """Write individual Matplotlib figures and a combined results dashboard."""
    daily = frames["daily_portfolio"].copy()
    weekly = frames["weekly_allocations"].copy()
    params = frames["monthly_bayesian_garch"].copy()
    if daily.empty:
        raise ValueError("Cannot plot an empty backtest.")
    daily["date"] = pd.to_datetime(daily.date)
    if not weekly.empty:
        weekly["date"] = pd.to_datetime(weekly.date)
    if not params.empty:
        params["date"] = pd.to_datetime(params.date)
    wealth = daily.wealth.astype(float)
    dd = wealth / wealth.cummax() - 1.0
    mdd = float(dd.min())
    benchmark = daily.get("benchmark_wealth", pd.Series(cfg.initial_wealth, index=daily.index))

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(cfg.output_dir / name, dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily.date, wealth, label="Portfolio")
    ax.plot(daily.date, benchmark, label="Buy and hold (initial allocation)")
    ax.axhline(cfg.initial_wealth, color="black", linestyle="--", label="Initial wealth")
    ax.set_title("Portfolio Performance"); ax.set_ylabel("Wealth"); ax.grid(alpha=.3); ax.legend()
    save(fig, "portfolio_performance.png")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(daily.date, dd, 0, alpha=.3); ax.plot(daily.date, dd)
    ax.axhline(mdd, color="red", linestyle="--", label=f"Maximum drawdown {mdd:.1%}")
    ax.set_title("Drawdown"); ax.set_ylabel("Drawdown"); ax.legend(); ax.grid(alpha=.3)
    save(fig, "drawdown.png")

    cols = [f"weight_{t}" for t in cfg.tickers]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.stackplot(daily.date, *[daily[c].to_numpy() for c in cols], daily.cash_weight.to_numpy(), labels=[*cfg.tickers, "Cash"])
    ax.set_ylim(0, 1); ax.set_title("Asset Allocation"); ax.legend(loc="upper left", ncol=4); ax.grid(alpha=.2)
    save(fig, "asset_allocation.png")

    rets = wealth.pct_change().fillna(0.0)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(daily.date, rets, width=1.0, alpha=.6, label="Daily return")
    ax2 = ax.twinx(); ax2.plot(daily.date, wealth / cfg.initial_wealth - 1, color="black", label="Cumulative return")
    ax.set_title("Portfolio Returns"); ax.set_ylabel("Daily return"); ax2.set_ylabel("Cumulative return"); ax.grid(alpha=.2)
    save(fig, "portfolio_returns.png")

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    if not params.empty:
        for t in cfg.tickers:
            asset = params[params.ticker == t]
            axes[0].plot(asset.date, asset.posterior_mean_total_annual, label=t)
            axes[1].plot(asset.date, asset.posterior_sd_annual, label=t)
            axes[2].plot(asset.date, asset.garch_next_vol_annual, label=t)
    for ax, title in zip(axes, ["Bayesian posterior mean", "Posterior standard deviation", "GARCH conditional volatility"]):
        ax.set_title(title); ax.grid(alpha=.3); ax.legend(ncol=3)
    save(fig, "bayesian_garch_diagnostics.png")

    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    axes = axes.ravel()
    axes[0].plot(daily.date, wealth); axes[0].axhline(cfg.initial_wealth, ls="--", color="black"); axes[0].set_title("Portfolio wealth")
    axes[1].fill_between(daily.date, dd, 0, alpha=.3); axes[1].axhline(mdd, ls="--", color="red"); axes[1].set_title("Drawdown")
    axes[2].stackplot(daily.date, *[daily[c].to_numpy() for c in cols], daily.cash_weight.to_numpy(), labels=[*cfg.tickers,"Cash"]); axes[2].legend(ncol=2); axes[2].set_title("Allocation")
    axes[3].plot(daily.date, rets); axes[3].set_title("Daily portfolio returns")
    if not params.empty:
        for t in cfg.tickers:
            asset = params[params.ticker == t]
            axes[4].plot(asset.date, asset.posterior_mean_total_annual, label=t)
            axes[5].plot(asset.date, asset.garch_next_vol_annual, label=t)
    axes[4].set_title("Posterior means"); axes[5].set_title("GARCH volatility")
    for ax in axes: ax.grid(alpha=.2)
    save(fig, "dashboard.png")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Bayesian-GARCH estimation with the main5 HJB-trained Student"
    )
    parser.add_argument(
        "--mode",
        choices=["generate", "train", "backtest"],
        default="backtest",
        help="Teacher data generation, Student training, or Bayesian-GARCH backtest",
    )
    parser.add_argument("--scenarios", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "generate":
        student_cfg = replace(student.CFG, output_dir=BACKTEST.output_dir)
        student.generate_teacher_dataset(student_cfg, scenarios=args.scenarios)
    elif args.mode == "train":
        student_cfg = replace(student.CFG, output_dir=BACKTEST.output_dir)
        student.train_conditional_policy(student_cfg)
    else:
        run_backtest()


if __name__ == "__main__":
    main()
