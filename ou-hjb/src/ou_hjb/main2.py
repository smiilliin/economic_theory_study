"""
main2.py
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

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import splu
from scipy.optimize import minimize  # Used only for the one-off Merton benchmark.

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


# Precompute coordinate neighbors in both dictionary and dense-array form.
# Dense arrays allow policy gradients to be evaluated without a Python loop
# over all states. A value of -1 means that the neighbor is outside the simplex.
NEIGHBORS = {}
LEFT_NEIGHBORS = np.full((N_STATE, N_ASSETS), -1, dtype=np.intp)
RIGHT_NEIGHBORS = np.full((N_STATE, N_ASSETS), -1, dtype=np.intp)
for n, state in enumerate(GRID_TUPLES):
    for axis in range(N_ASSETS):
        left = tuple_neighbor(state, axis, -1)
        right = tuple_neighbor(state, axis, +1)
        NEIGHBORS[(n, axis, -1)] = left
        NEIGHBORS[(n, axis, +1)] = right
        if left is not None:
            LEFT_NEIGHBORS[n, axis] = left
        if right is not None:
            RIGHT_NEIGHBORS[n, axis] = right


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
    Fast batched Euclidean projection onto the state-dependent control set.

    Interior-cash states only require coordinate-wise clipping. For fully
    invested states whose clipped control has positive sum, project onto
    the box intersected with sum(u)=0. The equality projection has the form
        u_i = clip(v_i - lambda, lower_i, upper_i),
    where lambda is found by vectorized bisection.

    This avoids allocating and checking all 3**N active-set candidates.
    """
    eps = 1e-10
    gradients = np.asarray(gradients, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if gradients.shape != weights.shape or gradients.ndim != 2:
        raise ValueError("gradients and weights must have the same 2D shape")

    values = -gradients / (2.0 * COST_COEFF)
    lower = np.where(weights <= eps, 0.0, -CFG.u_max)
    upper = np.full_like(values, CFG.u_max)
    result = np.clip(values, lower, upper)

    boundary = np.sum(weights, axis=1) >= 1.0 - eps
    needs_projection = boundary & (np.sum(result, axis=1) > 0.0)
    if not np.any(needs_projection):
        return result

    v = values[needs_projection]
    lo = lower[needs_projection]
    hi = upper[needs_projection]

    # At lambda_low every coordinate is at its upper bound; at lambda_high
    # every coordinate is at its lower bound. Thus the root is bracketed.
    lambda_low = np.min(v - hi, axis=1)
    lambda_high = np.max(v - lo, axis=1)

    # 48 bisection steps give substantially tighter accuracy than the
    # projection's existing 1e-9 feasibility tolerance for normal scales.
    for _ in range(48):
        lam = 0.5 * (lambda_low + lambda_high)
        candidate = np.clip(v - lam[:, None], lo, hi)
        positive_sum = np.sum(candidate, axis=1) > 0.0
        lambda_low = np.where(positive_sum, lam, lambda_low)
        lambda_high = np.where(positive_sum, lambda_high, lam)

    lam = 0.5 * (lambda_low + lambda_high)
    result[needs_projection] = np.clip(v - lam[:, None], lo, hi)
    return result


def project_controls_batch_active_set_reference(
    gradients: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Original 3**N active-set implementation, retained as a test oracle."""
    eps, tol = 1e-10, 1e-9
    gradients = np.asarray(gradients, dtype=float)
    weights = np.asarray(weights, dtype=float)
    values = -gradients / (2.0 * COST_COEFF)
    lower = np.where(weights <= eps, 0.0, -CFG.u_max)
    upper = np.full_like(values, CFG.u_max)
    clipped = np.clip(values, lower, upper)
    boundary = np.sum(weights, axis=1) >= 1.0 - eps
    state_indices = np.flatnonzero(boundary & (np.sum(clipped, axis=1) > 0.0))
    result = clipped.copy()
    if state_indices.size == 0:
        return result
    v, lo, hi = values[state_indices], lower[state_indices], upper[state_indices]
    batch_size = len(state_indices)
    candidates = np.empty((ACTIVE_PATTERNS.shape[0], batch_size, N_ASSETS))
    valid = np.ones((ACTIVE_PATTERNS.shape[0], batch_size), dtype=bool)
    for p in range(ACTIVE_PATTERNS.shape[0]):
        free = ACTIVE_FREE_MASK[p]
        at_lower = ACTIVE_LOWER_MASK[p]
        at_upper = ACTIVE_UPPER_MASK[p]
        n_free = int(ACTIVE_FREE_COUNT[p])
        candidate = np.empty((batch_size, N_ASSETS))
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
            lambda_min = (
                np.max(np.where(at_lower[None, :], v - lo, -np.inf), axis=1)
                if np.any(at_lower)
                else np.full(batch_size, -np.inf)
            )
            lambda_max = (
                np.min(np.where(at_upper[None, :], v - hi, np.inf), axis=1)
                if np.any(at_upper)
                else np.full(batch_size, np.inf)
            )
            valid[p] &= free_ok & (lam >= lambda_min - tol) & (lam <= lambda_max + tol)
        else:
            lambda_min = np.max(np.where(at_lower[None, :], v - lo, -np.inf), axis=1)
            lambda_max = np.min(np.where(at_upper[None, :], v - hi, np.inf), axis=1)
            valid[p] &= (np.abs(bound_sum) <= tol) & (lambda_min <= lambda_max + tol)
        valid[p] &= np.abs(np.sum(candidate, axis=1)) <= 1e-7
        candidates[p] = candidate
    objective = 0.5 * np.sum((candidates - v[None, :, :]) ** 2, axis=2)
    objective[~valid] = np.inf
    best_pattern = np.argmin(objective, axis=0)
    best_objective = objective[best_pattern, np.arange(batch_size)]
    if np.any(~np.isfinite(best_objective)):
        raise RuntimeError("Reference active-set projection found no valid candidate")
    result[state_indices] = candidates[best_pattern, np.arange(batch_size)]
    return result


def test_projection_equivalence(seed: int = 123, n_samples: int = 20000) -> None:
    """Compare the bisection projection with the original active-set solver."""
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(N_ASSETS + 1), size=n_samples)[:, :N_ASSETS]
    # Include exact fully-invested boundary states as well as interior states.
    boundary_count = n_samples // 2
    boundary_weights = rng.dirichlet(np.ones(N_ASSETS), size=boundary_count)
    weights[:boundary_count] = boundary_weights
    gradients = rng.normal(0.0, 2.0, size=(n_samples, N_ASSETS))
    fast = project_controls_batch(gradients, weights)
    reference = project_controls_batch_active_set_reference(gradients, weights)
    max_error = float(np.max(np.abs(fast - reference)))
    max_sum_violation = float(
        np.max(np.maximum(np.sum(fast[:boundary_count], axis=1), 0.0))
    )
    lower_bounds = np.where(weights <= 1e-10, 0.0, -CFG.u_max)
    max_lower_violation = float(np.max(np.maximum(lower_bounds - fast, 0.0)))
    max_upper_violation = float(np.max(np.maximum(fast - CFG.u_max, 0.0)))
    print("===== Projection equivalence test =====")
    print(f"Samples: {n_samples}")
    print(f"Max abs difference vs active-set reference: {max_error:.3e}")
    print(f"Max fully-invested sum(u) violation: {max_sum_violation:.3e}")
    print(f"Max lower-bound violation: {max_lower_violation:.3e}")
    print(f"Max upper-bound violation: {max_upper_violation:.3e}")
    if (
        max_error > 2e-8
        or max_sum_violation > 2e-8
        or max_lower_violation > 2e-8
        or max_upper_violation > 2e-8
    ):
        raise AssertionError("Projection equivalence/feasibility test failed")
    print("Projection equivalence test passed.")


def project_control_qp(gradient: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Scalar compatibility wrapper around the batched projection."""
    return project_controls_batch(
        np.asarray(gradient, dtype=float).reshape(1, -1),
        np.asarray(w, dtype=float).reshape(1, -1),
    )[0]


def directional_gradient(F: np.ndarray, n: int) -> np.ndarray:
    """Reference scalar gradient, retained for diagnostics and tests."""
    grad = np.zeros(N_ASSETS, dtype=float)
    for axis in range(N_ASSETS):
        left = NEIGHBORS[(n, axis, -1)]
        right = NEIGHBORS[(n, axis, +1)]
        if left is not None and right is not None:
            grad[axis] = (F[right] - F[left]) / (2.0 * DW)
        elif right is not None:
            grad[axis] = (F[right] - F[n]) / DW
        elif left is not None:
            grad[axis] = (F[n] - F[left]) / DW
    return grad


def gradients_batch(F: np.ndarray) -> np.ndarray:
    """Vectorized equivalent of directional_gradient for every simplex state."""
    values = np.asarray(F, dtype=float)
    if values.shape != (N_STATE,):
        raise ValueError(f"F must have shape ({N_STATE},), got {values.shape}.")

    gradients = np.zeros((N_STATE, N_ASSETS), dtype=float)
    for axis in range(N_ASSETS):
        left = LEFT_NEIGHBORS[:, axis]
        right = RIGHT_NEIGHBORS[:, axis]
        has_left = left >= 0
        has_right = right >= 0
        both = has_left & has_right
        right_only = ~has_left & has_right
        left_only = has_left & ~has_right

        gradients[both, axis] = (values[right[both]] - values[left[both]]) / (2.0 * DW)
        gradients[right_only, axis] = (
            values[right[right_only]] - values[right_only]
        ) / DW
        gradients[left_only, axis] = (values[left_only] - values[left[left_only]]) / DW

    return gradients


def improve_policy(F: np.ndarray) -> np.ndarray:
    """Policy improvement using vectorized finite-difference gradients."""
    started = perf_counter()

    gradient_started = perf_counter()
    gradients = gradients_batch(F)
    TIMING_STATS["gradient_seconds"] += perf_counter() - gradient_started

    projection_started = perf_counter()
    boundary = np.sum(W_GRID, axis=1) >= 1.0 - 1e-10
    TIMING_STATS["full_invested_projection_calls"] += int(np.count_nonzero(boundary))
    U = project_controls_batch(gradients, W_GRID)
    TIMING_STATS["projection_seconds"] += perf_counter() - projection_started

    TIMING_STATS["policy_improvement_seconds"] += perf_counter() - started
    TIMING_STATS["policy_improvement_calls"] += 1
    return U


def test_vectorized_gradient(seed: int = 123) -> None:
    """Check vectorized gradients against the original state-by-state routine."""
    rng = np.random.default_rng(seed)
    test_values = rng.normal(size=N_STATE)
    reference = np.vstack(
        [directional_gradient(test_values, n) for n in range(N_STATE)]
    )
    candidate = gradients_batch(test_values)
    max_error = float(np.max(np.abs(reference - candidate)))
    print(f"Gradient equivalence max abs error: {max_error:.3e}")
    if not np.allclose(reference, candidate, rtol=0.0, atol=1e-12):
        raise AssertionError(
            "Vectorized gradient does not match reference implementation."
        )
    print("Vectorized gradient test passed.")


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
    # Explicit SuperLU factorization. The matrix is CSC already; each policy
    # iteration has new numeric values, so factorization is recomputed here.
    lu = splu(A, permc_spec="COLAMD")
    result = lu.solve(rhs)
    TIMING_STATS["linear_solve_seconds"] += perf_counter() - started
    TIMING_STATS["linear_solve_calls"] += 1
    return result


# ============================================================
# 6. HJB policy iteration
# ============================================================


def solve_hjb():
    hjb_started = perf_counter()
    TIMING_STATS["hjb_solve_calls"] += 1
    F = np.zeros((CFG.n_time + 1, N_STATE))
    U_all = np.zeros((CFG.n_time + 1, N_STATE, N_ASSETS))

    for n in range(CFG.n_time - 1, -1, -1):
        F_next = F[n + 1].copy()
        F_current = F_next + DT
        U_current = np.zeros((N_STATE, N_ASSETS))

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


# ============================================================
# 7. Diagnostics and visualization
# ============================================================


def nearest_state_index(w):
    distances = np.sum((W_GRID - np.asarray(w)) ** 2, axis=1)
    return int(np.argmin(distances))


def print_summary(F, U):
    merton = merton_unconstrained_weight()
    constrained = solve_static_constrained_merton()

    print("\n===== Model summary =====")
    print("Number of risky assets:", N_ASSETS)
    print("Simplex grid points:", N_STATE)
    print("Covariance matrix:\n", SIGMA)
    print("Unconstrained Merton weights:", merton)
    print("Unconstrained cash weight:", 1.0 - np.sum(merton))
    print("Constrained Merton weights:", constrained)
    print("Constrained cash weight:", 1.0 - np.sum(constrained))

    test_w = np.array([0.20, 0.20, 0.20])
    idx = nearest_state_index(test_w)
    print("\nNearest grid state to", test_w, ":", W_GRID[idx])
    print("Reduced value F(0,w):", F[0, idx])
    print("Initial adjustment speed u*(0,w):", U[0, idx])


def plot_simplex_slice(values, title, colorbar_label):
    """
    Plot a 2D slice on the plane w3 approximately fixed.
    Horizontal axis: w1; vertical axis: w2.
    """
    target_w3 = 0.20
    mask = np.isclose(W_GRID[:, 2], target_w3, atol=DW / 2 + 1e-12)

    x = W_GRID[mask, 0]
    y = W_GRID[mask, 1]
    z = np.asarray(values)[mask]

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(x, y, c=z, s=55)
    plt.colorbar(scatter, label=colorbar_label)
    plt.xlabel("Asset 1 weight")
    plt.ylabel("Asset 2 weight")
    plt.title(f"{title} (Asset 3 weight ≈ {target_w3:.2f})")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def plot_policy_slices(U):
    time_points = [0.0, 0.5, 1.0, 1.5]
    for asset in range(N_ASSETS):
        plt.figure(figsize=(8, 5))
        for t in time_points:
            idx_t = int(round(t / DT))
            mask = np.isclose(W_GRID[:, 2], 0.20, atol=DW / 2 + 1e-12)
            plt.plot(
                W_GRID[mask, 0],
                U[idx_t, mask, asset],
                marker="o",
                markersize=3,
                label=f"t={t:.1f}",
            )
        plt.axhline(0.0, color="black", linewidth=0.8)
        plt.xlabel("Asset 1 weight (Asset 3 weight ≈ 0.20)")
        plt.ylabel(f"Adjustment speed u[{asset}]")
        plt.title(f"Policy slice for Asset {asset + 1}")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.show()


# ============================================================
# 8. Portfolio simulation under the solved HJB policy
# ============================================================


def project_long_only_simplex(w: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum(w) <= 1}."""
    w = np.asarray(w, dtype=float)
    sorted_w = np.sort(w)[::-1]
    cumulative = np.cumsum(sorted_w)
    candidates = sorted_w - (cumulative - 1.0) / (np.arange(len(w)) + 1)
    positive = np.where(candidates > 0.0)[0]

    if len(positive) == 0:
        return np.zeros_like(w)

    rho = positive[-1]
    theta = (cumulative[rho] - 1.0) / (rho + 1.0)
    projected = np.maximum(w - theta, 0.0)

    # The set is a simplex with an inequality sum(w) <= 1.
    # If the original vector is already nonnegative and under-invested,
    # projection onto the inequality simplex leaves it unchanged.
    if np.all(w >= 0.0) and np.sum(w) <= 1.0:
        return w.copy()
    return projected


def lookup_policy_nearest(
    U: np.ndarray,
    time_index: int,
    weights: np.ndarray,
) -> np.ndarray:
    """Read the policy at the nearest precomputed simplex-grid state."""
    idx = nearest_state_index(weights)
    return np.asarray(U[time_index, idx], dtype=float)


def simulate_portfolio(
    U: np.ndarray,
    initial_weights: np.ndarray = np.array([0.20, 0.20, 0.20]),
    initial_wealth: float = 100_000.0,
    n_paths: int = 100,
    seed: int | None = 42,
    dt: float | None = None,
) -> dict:
    """
    Simulate wealth and controlled risky-asset weights under a solved HJB policy.

    Dynamics:
        dw = u*(t,w) dt
        dW/W = [r + w'(mu-r1)]dt + w' L dB

    The policy is sampled from the nearest simplex-grid point. Wealth uses
    Euler-Maruyama with correlated Gaussian shocks. Weights are projected
    back to the long-only simplex after each step to prevent numerical
    constraint violations.

    Returns a dictionary containing:
        time:       (n_steps + 1,)
        wealth:     (n_paths, n_steps + 1)
        weights:    (n_paths, n_steps + 1, n_assets)
        controls:   (n_paths, n_steps, n_assets)
        cash:       (n_paths, n_steps + 1)
    """
    if U.shape != (CFG.n_time + 1, N_STATE, N_ASSETS):
        raise ValueError(
            "U has an unexpected shape. Pass the policy array returned by solve_hjb()."
        )
    if n_paths < 1:
        raise ValueError("n_paths must be at least 1.")
    if initial_wealth <= 0.0:
        raise ValueError("initial_wealth must be positive.")

    w0 = np.asarray(initial_weights, dtype=float)
    if w0.shape != (N_ASSETS,):
        raise ValueError(f"initial_weights must have shape ({N_ASSETS},).")
    if np.any(w0 < 0.0) or np.sum(w0) > 1.0 + 1e-10:
        raise ValueError("initial_weights must lie in the long-only simplex.")

    sim_dt = DT if dt is None else float(dt)
    if sim_dt <= 0.0:
        raise ValueError("dt must be positive.")

    n_steps = int(np.ceil(CFG.horizon / sim_dt))
    sim_dt = CFG.horizon / n_steps
    time = np.linspace(0.0, CFG.horizon, n_steps + 1)

    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(SIGMA)

    wealth = np.empty((n_paths, n_steps + 1), dtype=float)
    weights = np.empty((n_paths, n_steps + 1, N_ASSETS), dtype=float)
    controls = np.empty((n_paths, n_steps, N_ASSETS), dtype=float)

    wealth[:, 0] = initial_wealth
    weights[:, 0, :] = w0

    for step in range(n_steps):
        t = time[step]
        policy_time_index = int(np.clip(round(t / DT), 0, CFG.n_time))

        for path_idx in range(n_paths):
            w = weights[path_idx, step]

            u = lookup_policy_nearest(U, policy_time_index, w)
            controls[path_idx, step] = u

            # Controlled state evolution (the model intentionally omits
            # price-induced portfolio-weight drift).
            w_next = project_long_only_simplex(w + u * sim_dt)
            weights[path_idx, step + 1] = w_next

            # Correlated asset shocks: L dB, with L L' = Sigma.
            z = rng.standard_normal(N_ASSETS)
            correlated_shock = chol @ z * np.sqrt(sim_dt)

            portfolio_drift = CFG.r + w @ EXCESS
            portfolio_diffusion = w @ correlated_shock

            # Euler-Maruyama wealth update.
            gross_return = 1.0 + portfolio_drift * sim_dt + portfolio_diffusion
            wealth[path_idx, step + 1] = max(
                wealth[path_idx, step] * gross_return,
                1e-12,
            )

    cash = 1.0 - np.sum(weights, axis=2)
    return {
        "time": time,
        "wealth": wealth,
        "weights": weights,
        "controls": controls,
        "cash": cash,
    }


def plot_simulation(simulation: dict, max_paths: int = 20) -> None:
    """Plot simulated wealth paths and mean risky-asset weights."""
    time = simulation["time"]
    wealth = simulation["wealth"]
    weights = simulation["weights"]

    plt.figure(figsize=(9, 5))
    for i in range(min(max_paths, wealth.shape[0])):
        plt.plot(time, wealth[i], alpha=0.55, linewidth=1.0)
    plt.plot(
        time, wealth.mean(axis=0), color="black", linewidth=2.2, label="Mean wealth"
    )
    plt.xlabel("Time (years)")
    plt.ylabel("Wealth")
    plt.title("Portfolio wealth paths under HJB policy")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()

    mean_weights = weights.mean(axis=0)
    plt.figure(figsize=(9, 5))
    for asset in range(N_ASSETS):
        plt.plot(time, mean_weights[:, asset], label=f"Asset {asset + 1}")
    plt.plot(time, simulation["cash"].mean(axis=0), linestyle="--", label="Cash")
    plt.xlabel("Time (years)")
    plt.ylabel("Portfolio weight")
    plt.title("Mean portfolio weights under HJB policy")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


# ============================================================
# 9. Main
# ============================================================


def main():
    reset_timing_stats()

    print("===== CRRA-HJB Experiment =====")
    print("Number of risky assets:", N_ASSETS)
    print("Simplex grid points:", N_STATE)
    print("Time steps:", CFG.n_time)
    print("Horizon:", CFG.horizon)

    print("\\nSolving HJB...")
    F, U = solve_hjb()

    print_summary(F, U)
    plot_policy_slices(U)

    print("\\nSimulating portfolio paths...")
    simulation = simulate_portfolio(
        U,
        initial_weights=np.array([0.20, 0.20, 0.20]),
        initial_wealth=100_000.0,
        n_paths=100,
        seed=42,
    )
    print("Mean terminal wealth:", simulation["wealth"][:, -1].mean())
    print("Median terminal wealth:", np.median(simulation["wealth"][:, -1]))
    plot_simulation(simulation)

    print_timing_report()
    print("\\nExperiment completed.")


if __name__ == "__main__":
    import sys

    if "--test-gradient" in sys.argv:
        test_vectorized_gradient()
    elif "--test-projection" in sys.argv:
        test_projection_equivalence()
    else:
        main()
