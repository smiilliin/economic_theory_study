import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

MU = 0.10
R = 0.03
SIGMA = 0.20

GAMMA = 2.0
RHO = 0.05
ETA = 2.0

T = 2.0

W_MIN = 0.0
W_MAX = 1.0

U_MAX = 0.5

N_TIME = 500
N_STATE = 201

MAX_POLICY_ITER = 100
POLICY_TOL = 1e-8

POLICY_RELAXATION = 0.5

# ============================================================
# 2. Grids
# ============================================================

dt = T / N_TIME

t_grid = np.linspace(0.0, T, N_TIME + 1)

w_grid = np.linspace(W_MIN, W_MAX, N_STATE)
dw = w_grid[1] - w_grid[0]

EXCESS_RETURN = MU - R


# ============================================================
# 3. Static Merton benchmark
# ============================================================


def merton_weight():

    return EXCESS_RETURN / (GAMMA * SIGMA**2)


# ============================================================
# 4. Derivatives
# ============================================================


def spatial_derivatives(F):

    F_w = np.zeros_like(F)

    F_w[1:-1] = (F[2:] - F[:-2]) / (2.0 * dw)

    # One-sided boundary derivatives
    F_w[0] = (F[1] - F[0]) / dw
    F_w[-1] = (F[-1] - F[-2]) / dw

    return F_w


# ============================================================
# 5. Optimal policy
# ============================================================


def calculate_policy(F):
    """
    Optimal feedback control for gamma > 1.

    u* = -F_w / ((gamma - 1) * ETA)
    """

    if GAMMA <= 1.0:
        raise ValueError("This implementation assumes GAMMA > 1.")

    F_w = spatial_derivatives(F)

    u = -F_w / ((GAMMA - 1.0) * ETA)

    # Control bounds
    u = np.clip(u, -U_MAX, U_MAX)

    # State constraints
    # At w = 0, cannot move left.
    # At w = 1, cannot move right.

    u[0] = max(u[0], 0.0)
    u[-1] = min(u[-1], 0.0)

    return u


# ============================================================
# 6. Construct implicit linear system
# ============================================================


def solve_policy_step(F_next, u):

    p = 1.0 - GAMMA

    # --------------------------------------------------------
    # 1. Coefficients
    # --------------------------------------------------------

    growth = R + w_grid * EXCESS_RETURN

    a = p * growth - 0.5 * GAMMA * p * SIGMA**2 * w_grid**2 - RHO

    c = -0.5 * p * ETA

    # --------------------------------------------------------
    # 2. Implicit matrix
    #
    # (I - dt * L) F_new
    #     = F_next + dt * (1 + c*u^2)
    #
    # L F = a*F + u*F_w
    # --------------------------------------------------------

    lower = np.zeros(N_STATE)
    diagonal = 1.0 - dt * a
    upper = np.zeros(N_STATE)

    positive = u > 0
    negative = u < 0

    # u > 0:
    # Forward difference
    #
    # F_w = (F[i+1] - F[i]) / dw

    upper[positive] = -dt * u[positive] / dw
    diagonal[positive] += dt * u[positive] / dw

    # u < 0:
    # Backward difference
    #
    # F_w = (F[i] - F[i-1]) / dw

    lower[negative] = dt * u[negative] / dw
    diagonal[negative] -= dt * u[negative] / dw

    # --------------------------------------------------------
    # 3. Assemble sparse matrix
    # --------------------------------------------------------

    A = diags([lower[1:], diagonal, upper[:-1]], offsets=[-1, 0, 1], format="csc")

    # --------------------------------------------------------
    # 4. Right-hand side
    # --------------------------------------------------------

    rhs = F_next + dt * (1.0 + c * u**2)

    F_new = spsolve(A, rhs)

    return F_new


# ============================================================
# 7. HJB solver: Policy Iteration
# ============================================================


def solve_hjb():

    if GAMMA <= 1.0:
        raise ValueError("GAMMA must be greater than 1.")

    # Terminal condition
    F = np.zeros((N_TIME + 1, N_STATE))

    # --------------------------------------------------------
    # Backward time integration
    # --------------------------------------------------------

    for n in range(N_TIME - 1, -1, -1):

        F_next = F[n + 1]

        # Initial value guess
        F_current = F_next + dt

        # Initial policy
        u_current = np.zeros(N_STATE)

        converged = False

        for iteration in range(MAX_POLICY_ITER):

            # Policy improvement
            u_candidate = calculate_policy(F_current)

            # Policy damping
            u_new = (
                POLICY_RELAXATION * u_candidate + (1.0 - POLICY_RELAXATION) * u_current
            )

            # Policy evaluation
            F_new = solve_policy_step(F_next, u_new)

            # Convergence diagnostics
            value_error = np.max(np.abs(F_new - F_current))

            policy_error = np.max(np.abs(u_new - u_current))

            F_current = F_new
            u_current = u_new

            if value_error < POLICY_TOL and policy_error < POLICY_TOL:
                converged = True
                break

        if not converged:
            raise RuntimeError(
                f"Policy iteration failed at time index {n}. "
                f"Value error={value_error:.3e}, "
                f"Policy error={policy_error:.3e}"
            )

        if not np.all(np.isfinite(F_current)):
            raise FloatingPointError(f"Non-finite value function at time index {n}")

        if np.any(F_current <= 0):
            raise FloatingPointError(f"Non-positive value function at time index {n}")

        F[n] = F_current

        if n % 100 == 0:
            print(
                f"Time step: {n}/{N_TIME}, "
                f"Iterations: {iteration + 1}, "
                f"Value error: {value_error:.3e}, "
                f"Policy error: {policy_error:.3e}"
            )

    # --------------------------------------------------------
    # Recover optimal policy
    # --------------------------------------------------------

    U = np.zeros_like(F)

    for n in range(N_TIME):
        U[n] = calculate_policy(F[n])

    # Terminal policy is not economically relevant
    U[-1] = 0.0

    return F, U


# ============================================================
# 8. Visualization
# ============================================================


def plot_value_function(F):

    plt.figure(figsize=(10, 5))

    for t in [0.0, 0.5, 1.0, 1.5, 2.0]:

        idx = int(t / dt)

        plt.plot(w_grid, F[idx], label=f"t={t:.1f}")

    plt.xlabel("Risky Asset Weight")
    plt.ylabel("Reduced Value Function F(t,w)")
    plt.title("CRRA HJB Value Function")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.show()


def plot_policy(U):

    plt.figure(figsize=(10, 5))

    for t in [0.0, 0.5, 1.0, 1.5]:

        idx = int(t / dt)

        plt.plot(w_grid, U[idx], label=f"t={t:.1f}")

    plt.axhline(0.0, color="black", linewidth=0.8)

    plt.xlabel("Current Risky Weight")
    plt.ylabel("Optimal Adjustment Speed")
    plt.title("CRRA HJB Optimal Policy")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.show()


def plot_target_weight(U):

    plt.figure(figsize=(10, 5))

    for t in [0.0, 0.5, 1.0, 1.5]:

        idx = int(t / dt)

        plt.plot(w_grid, w_grid + U[idx], label=f"t={t:.1f}")

    plt.axhline(merton_weight(), linestyle="--", label="Merton benchmark")

    plt.xlabel("Current Risky Weight")
    plt.ylabel("Weight + Adjustment Speed")
    plt.title("Local Direction of Portfolio Adjustment")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.show()


# ============================================================
# 10. Portfolio Simulation
# ============================================================


def simulate_portfolio(U, initial_wealth=100.0, initial_weight=0.2, n_paths=20):

    rng = np.random.default_rng(42)

    wealth_paths = np.zeros((n_paths, N_TIME + 1))
    weight_paths = np.zeros((n_paths, N_TIME + 1))
    stock_paths = np.zeros((n_paths, N_TIME + 1))

    for path in range(n_paths):

        wealth_paths[path, 0] = initial_wealth
        weight_paths[path, 0] = initial_weight
        stock_paths[path, 0] = 100.0

        for n in range(N_TIME):

            w = weight_paths[path, n]
            W = wealth_paths[path, n]
            S = stock_paths[path, n]

            # --------------------------------------------
            # 1. Optimal control lookup
            # --------------------------------------------

            u = np.interp(w_grid, w_grid, U[n])

            u = np.interp(w, w_grid, u)

            # --------------------------------------------
            # 2. Portfolio weight dynamics
            # --------------------------------------------

            w_next = w + u * dt

            w_next = np.clip(w_next, W_MIN, W_MAX)

            # --------------------------------------------
            # 3. Brownian shock
            # --------------------------------------------

            z = rng.standard_normal()
            dW = np.sqrt(dt) * z

            # --------------------------------------------
            # 4. Wealth dynamics
            # --------------------------------------------

            wealth_drift = R + w * EXCESS_RETURN

            wealth_paths[path, n + 1] = W * np.exp(
                (wealth_drift - 0.5 * w**2 * SIGMA**2) * dt + w * SIGMA * dW
            )

            # --------------------------------------------
            # 5. Risky asset price dynamics
            # --------------------------------------------

            stock_paths[path, n + 1] = S * np.exp(
                (MU - 0.5 * SIGMA**2) * dt + SIGMA * dW
            )

            weight_paths[path, n + 1] = w_next

    return wealth_paths, weight_paths, stock_paths


# ============================================================
# 9. Plot Portfolio Simulation
# ============================================================


def plot_portfolio_simulation(wealth_paths, weight_paths, stock_paths):

    # Wealth
    plt.figure(figsize=(11, 5))

    for i in range(len(wealth_paths)):
        plt.plot(t_grid, wealth_paths[i], alpha=0.5)

    plt.xlabel("Time")
    plt.ylabel("Portfolio Wealth")
    plt.title("Portfolio Wealth Simulation")
    plt.grid(alpha=0.3)

    plt.show()

    # Allocation
    plt.figure(figsize=(11, 5))

    for i in range(len(weight_paths)):
        plt.plot(t_grid, weight_paths[i], alpha=0.5)

    plt.xlabel("Time")
    plt.ylabel("Risky Asset Weight")
    plt.title("Optimal Portfolio Allocation")
    plt.grid(alpha=0.3)

    plt.show()

    # Risky asset price
    plt.figure(figsize=(11, 5))

    for i in range(len(stock_paths)):
        plt.plot(t_grid, stock_paths[i], alpha=0.5)

    plt.xlabel("Time")
    plt.ylabel("Stock Price")
    plt.title("Risky Asset Price Simulation")
    plt.grid(alpha=0.3)

    plt.show()


# ============================================================
# 10. Main
# ============================================================


def main():

    print("===== CRRA HJB Experiment =====")

    print("Merton benchmark:", merton_weight())

    print("\nSolving HJB...")

    F, U = solve_hjb()

    print("\n===== Results =====")

    print("Initial value function:")
    print("F(0, w=0.5):", np.interp(0.5, w_grid, F[0]))

    print("\nInitial optimal policy:")
    print("u*(0, w=0.2):", np.interp(0.2, w_grid, U[0]))
    print("u*(0, w=0.5):", np.interp(0.5, w_grid, U[0]))
    print("u*(0, w=0.8):", np.interp(0.8, w_grid, U[0]))

    wealth_paths, weight_paths, stock_paths = simulate_portfolio(
        U, initial_wealth=100.0, initial_weight=0.2, n_paths=20
    )

    plot_portfolio_simulation(wealth_paths, weight_paths, stock_paths)

    plot_value_function(F)
    plot_policy(U)
    plot_target_weight(U)

    print("\nExperiment completed.")
