"""
main4.py
---------
Three-risky-asset CRRA-HJB prototype on a simplex state space.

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
import hashlib
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import spsolve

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
    print("\n===== Runtime profile =====")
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
    print("\n===== Call counts =====")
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
    initial_value: np.ndarray | None = None,
    initial_policy: np.ndarray | None = None,
):
    """
    Solve the current month's HJB.

    Warm-start semantics:
      - initial_value[n] and initial_policy[n] initialize the policy iteration
        at time slice n only.
      - F_next is ALWAYS F[n + 1] from the current solve.
      - The terminal condition remains F(T, w) = 0.
    """
    hjb_started = perf_counter()
    TIMING_STATS["hjb_solve_calls"] += 1

    f_shape = (CFG.n_time + 1, N_STATE)
    u_shape = (CFG.n_time + 1, N_STATE, N_ASSETS)

    if initial_value is not None:
        initial_value = np.asarray(initial_value, dtype=float)
        if initial_value.shape != f_shape:
            raise ValueError(f"initial_value must have shape {f_shape}.")
        if not np.all(np.isfinite(initial_value)):
            raise ValueError("initial_value contains non-finite values.")

    if initial_policy is not None:
        initial_policy = np.asarray(initial_policy, dtype=float)
        if initial_policy.shape != u_shape:
            raise ValueError(f"initial_policy must have shape {u_shape}.")
        if not np.all(np.isfinite(initial_policy)):
            raise ValueError("initial_policy contains non-finite values.")

    F = np.zeros(f_shape, dtype=float)
    U_all = np.zeros(u_shape, dtype=float)

    # Fixed terminal condition for every monthly problem.
    F[-1] = 0.0
    U_all[-1] = 0.0

    warm_started = initial_value is not None or initial_policy is not None
    total_iterations = 0

    for n in range(CFG.n_time - 1, -1, -1):
        # This is the NEW month's next-time boundary value.
        F_next = F[n + 1].copy()

        # Previous month's same-time solution is only an initial iterate.
        if initial_value is not None:
            F_current = np.maximum(initial_value[n].copy(), 1e-12)
        else:
            F_current = F_next + DT

        if initial_policy is not None:
            U_current = initial_policy[n].copy()
        else:
            U_current = np.zeros((N_STATE, N_ASSETS), dtype=float)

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

        total_iterations += iteration + 1

        if not converged:
            raise RuntimeError(
                f"Policy iteration failed at time index {n}; "
                f"value_error={value_error:.3e}, "
                f"policy_error={policy_error:.3e}."
            )
        if not np.all(np.isfinite(F_current)) or np.any(F_current <= 0):
            raise FloatingPointError(
                f"Invalid value function at time index {n}; "
                f"min={np.nanmin(F_current):.6e}"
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
    output_dir: Path = Path("results/main4")
    checkpoint_every_days: int = 1


BACKTEST = BacktestConfig()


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


def estimate_monthly_parameters(returns: pd.DataFrame, end_pos: int, window: int):
    sample = returns.iloc[end_pos - window : end_pos]
    if len(sample) != window:
        raise ValueError("Insufficient trailing observations.")
    mu = sample.mean().to_numpy(dtype=float) * 252.0
    covariance = sample.cov().to_numpy(dtype=float) * 252.0
    covariance = 0.5 * (covariance + covariance.T)

    # Convert covariance to volatilities and correlations for Config.
    vol = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
    corr = covariance / np.outer(vol, vol)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    # Ensure numerical positive definiteness while retaining the sample scale.
    eig_min = float(np.min(np.linalg.eigvalsh(covariance)))
    if eig_min <= 1e-10:
        covariance += np.eye(3) * (1e-10 - eig_min + 1e-10)
        vol = np.sqrt(np.diag(covariance))
        corr = covariance / np.outer(vol, vol)
        np.fill_diagonal(corr, 1.0)
    return mu, vol, corr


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
        "initial_wealth": float(cfg.initial_wealth),
        "transaction_cost_bps": float(cfg.transaction_cost_bps),
        "checkpoint_every_days": int(cfg.checkpoint_every_days),
        "model": {
            "r": CFG.r,
            "gamma": CFG.gamma,
            "rho": CFG.rho,
            "eta": CFG.eta,
            "horizon": CFG.horizon,
            "n_time": CFG.n_time,
            "grid_intervals": CFG.grid_intervals,
            "u_max": CFG.u_max,
            "max_policy_iter": CFG.max_policy_iter,
            "policy_tol": CFG.policy_tol,
            "policy_relaxation": CFG.policy_relaxation,
        },
    }


def _save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _price_fingerprint(prices: pd.DataFrame) -> str:
    payload = pd.util.hash_pandas_object(prices, index=True).values.tobytes()
    return hashlib.sha256(payload).hexdigest()


def _write_backtest_outputs(cfg, allocations, daily, parameters, diagnostics):
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "weekly_allocations": pd.DataFrame(allocations),
        "daily_portfolio": pd.DataFrame(daily),
        "monthly_parameters": pd.DataFrame(parameters),
        "monthly_hjb_diagnostics": pd.DataFrame(diagnostics),
    }
    for name, frame in frames.items():
        frame.to_csv(cfg.output_dir / f"{name}.csv", index=False)
    return frames


def run_backtest(cfg: BacktestConfig = BACKTEST, *, resume: bool = True):
    """
    main4: main3's economic model and backtest schedule, with:
      1) previous month's F/U as warm-start guesses,
      2) atomic daily checkpoints,
      3) resume from the next unprocessed price row.

    No broker API or order execution is performed.
    """
    global CFG, DT, T_GRID

    if cfg.checkpoint_every_days < 1:
        raise ValueError("checkpoint_every_days must be >= 1.")
    if len(cfg.tickers) != 3:
        raise ValueError("This HJB implementation requires exactly three assets.")

    prices = download_prices(cfg)
    returns = prices.pct_change().dropna()
    config_fp = _config_fingerprint(cfg)
    price_fp = _price_fingerprint(prices)
    checkpoint_file = _checkpoint_path(cfg)

    state = None
    if resume and checkpoint_file.exists():
        with checkpoint_file.open("rb") as f:
            candidate = pickle.load(f)
        if candidate.get("config_fingerprint") != config_fp:
            raise RuntimeError(
                "Checkpoint configuration differs from this run. "
                "Use a new output_dir or remove the old checkpoint."
            )
        if candidate.get("price_fingerprint") != price_fp:
            raise RuntimeError(
                "Downloaded price history differs from the checkpoint. "
                "Do not resume against changed market data."
            )
        state = candidate
        print(
            f"Resuming after {state['last_price_date']} "
            f"({state['next_price_pos']}/{len(prices)} rows)."
        )

    if state is None:
        weights = np.asarray(cfg.initial_weights, dtype=float)
        if (
            weights.shape != (3,)
            or np.any(weights < 0.0)
            or weights.sum() > 1.0 + 1e-12
        ):
            raise ValueError("Initial weights must satisfy w_i >= 0 and sum(w_i) <= 1.")
        state = {
            "config_fingerprint": config_fp,
            "price_fingerprint": price_fp,
            "next_price_pos": 0,
            "weights": weights,
            "wealth": float(cfg.initial_wealth),
            "allocations": [],
            "daily": [],
            "parameters": [],
            "diagnostics": [],
            "active_month": None,
            "policy": None,
            "value_function": None,
            "last_update_pos": None,
            "weekly_counter": 0,
            "last_price_date": None,
        }

    weights = np.asarray(state["weights"], dtype=float)
    wealth = float(state["wealth"])
    allocations = state["allocations"]
    daily = state["daily"]
    parameters = state["parameters"]
    diagnostics = state["diagnostics"]
    active_month = state["active_month"]
    policy = state["policy"]
    value_function = state["value_function"]
    last_update_pos = state["last_update_pos"]
    weekly_counter = int(state["weekly_counter"])
    start_pos = int(state["next_price_pos"])

    if start_pos < 0 or start_pos > len(prices):
        raise RuntimeError("Checkpoint next_price_pos is outside the price history.")

    for price_pos in range(start_pos, len(prices)):
        date = prices.index[price_pos]
        month = (date.year, date.month)
        new_month = month != active_month

        # Keep main3's return-before-control timing exactly.
        if price_pos > 0:
            asset_ret = returns.loc[date].to_numpy(dtype=float)
            gross = 1.0 + asset_ret
            portfolio_gross = float(weights @ gross + (1.0 - weights.sum()))
            if portfolio_gross <= 0.0:
                raise FloatingPointError("Non-positive portfolio gross return.")
            weights = weights * gross / portfolio_gross
            wealth *= portfolio_gross

        if new_month and price_pos >= cfg.estimation_window + 1:
            end_pos = int(returns.index.searchsorted(date, side="left"))
            mu, vol, corr = estimate_monthly_parameters(
                returns, end_pos, cfg.estimation_window
            )
            configure_model(mu, vol, corr)

            # Measure each monthly solve independently.
            reset_timing_stats()
            solve_started = perf_counter()
            warm_start_used = value_function is not None and policy is not None
            F, policy = solve_hjb(
                initial_value=value_function if warm_start_used else None,
                initial_policy=policy if warm_start_used else None,
            )
            hjb_seconds = perf_counter() - solve_started
            value_function = F
            active_month = month
            last_update_pos = None
            weekly_counter = 0

            parameters.append(
                {
                    "date": date,
                    **{f"mu_{t}": mu[i] for i, t in enumerate(cfg.tickers)},
                    **{f"vol_{t}": vol[i] for i, t in enumerate(cfg.tickers)},
                    "hjb_seconds": hjb_seconds,
                }
            )
            diagnostics.append(
                {
                    "date": date,
                    "hjb_seconds": hjb_seconds,
                    "grid_states": N_STATE,
                    "time_steps": CFG.n_time,
                    "policy_improvement_calls": TIMING_STATS[
                        "policy_improvement_calls"
                    ],
                    "matrix_assembly_calls": TIMING_STATS["matrix_assembly_calls"],
                    "linear_solve_calls": TIMING_STATS["linear_solve_calls"],
                    "warm_start_used": warm_start_used,
                }
            )
            print(
                f"\nMonthly solve {date.date()} | HJB {hjb_seconds:.2f}s "
                f"| warm_start={warm_start_used}"
            )

        due_weekly = policy is not None and (
            last_update_pos is None
            or price_pos - last_update_pos >= cfg.weekly_interval_days
        )
        if due_weekly:
            dt_week = cfg.weekly_interval_days / 252.0
            policy_time_index = int(
                np.clip(round(weekly_counter * dt_week / DT), 0, CFG.n_time)
            )
            control = lookup_policy_nearest(policy, policy_time_index, weights)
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
                **{f"weight_{t}": weights[i] for i, t in enumerate(cfg.tickers)},
                "cash_weight": 1.0 - float(weights.sum()),
            }
        )

        state.update(
            {
                "next_price_pos": price_pos + 1,
                "weights": weights.copy(),
                "wealth": wealth,
                "allocations": allocations,
                "daily": daily,
                "parameters": parameters,
                "diagnostics": diagnostics,
                "active_month": active_month,
                "policy": policy,
                "value_function": value_function,
                "last_update_pos": last_update_pos,
                "weekly_counter": weekly_counter,
                "last_price_date": str(date),
            }
        )
        if (price_pos + 1) % cfg.checkpoint_every_days == 0 or price_pos == len(
            prices
        ) - 1:
            _save_checkpoint(checkpoint_file, state)

        if (price_pos + 1) % 252 == 0:
            print(f"Backtest progress: {price_pos + 1}/{len(prices)} | {date.date()}")

    frames = _write_backtest_outputs(cfg, allocations, daily, parameters, diagnostics)
    print("\n===== main4 backtest summary =====")
    print("Monthly HJB updates:", len(frames["monthly_parameters"]))
    print("Weekly weight updates:", len(frames["weekly_allocations"]))
    print(f"Initial wealth: {cfg.initial_wealth:,.2f}")
    print(f"Final wealth:   {wealth:,.2f}")
    print("Saved to:", cfg.output_dir.resolve())
    print("Checkpoint:", checkpoint_file.resolve())
    return frames


def main():
    run_backtest()


if __name__ == "__main__":
    main()
