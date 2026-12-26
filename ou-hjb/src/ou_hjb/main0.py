import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. Parameters
# ============================================================

KAPPA = 1.0  # Mean-reversion speed
MU = 0.0  # Long-run mean
SIGMA = 0.3  # Diffusion volatility

Q = 2.0  # State deviation penalty
C = 1.0  # Control cost
RHO = 0.05  # Discount rate

T = 2.0  # Investment horizon
N_TIME = 1000
N_STATE = 201

X_MIN = -2.0
X_MAX = 2.0


# ============================================================
# 2. State and time grids
# ============================================================

dt = T / N_TIME

x_grid = np.linspace(X_MIN, X_MAX, N_STATE)
dx = x_grid[1] - x_grid[0]

t_grid = np.linspace(0.0, T, N_TIME + 1)


# ============================================================
# 3. OU process simulation
# ============================================================


def simulate_ou(x0, n_steps, dt):
    """
    Simulate an uncontrolled OU process using Euler-Maruyama.
    """

    x = np.zeros(n_steps + 1)
    x[0] = x0

    for i in range(n_steps):
        dW = np.sqrt(dt) * np.random.randn()

        drift = KAPPA * (MU - x[i])

        x[i + 1] = x[i] + drift * dt + SIGMA * dW

    return x


# ============================================================
# 4. HJB solver: Finite Difference Method
# ============================================================


def solve_hjb():

    # Terminal condition: V(T, x) = 0
    V = np.zeros((N_TIME + 1, N_STATE))

    for n in range(N_TIME - 1, -1, -1):

        V_next = V[n + 1]

        # Spatial derivatives
        V_x = np.gradient(V_next, dx)

        V_xx = np.gradient(V_x, dx)

        # Optimal control
        u_star = V_x / C

        # State drift under optimal control
        drift = KAPPA * (MU - x_grid) + u_star

        # Running reward
        reward = -0.5 * Q * (x_grid - MU) ** 2 - 0.5 * C * u_star**2

        # HJB equation:
        #
        # V_t + reward + drift * V_x
        #       + 0.5 * sigma^2 * V_xx
        #       - rho * V = 0
        #
        # Backward Euler in time (explicit spatial update)

        generator = reward + drift * V_x + 0.5 * SIGMA**2 * V_xx - RHO * V_next

        V[n] = V_next + dt * generator

        # Approximate Neumann boundary conditions
        V[n, 0] = V[n, 1]
        V[n, -1] = V[n, -2]

    # Recover optimal policy from the value function
    U = np.gradient(V, dx, axis=1) / C

    return V, U


# ============================================================
# 5. Controlled OU simulation
# ============================================================


def simulate_controlled_ou(x0, U, n_steps, dt):

    x = np.zeros(n_steps + 1)
    x[0] = x0

    for n in range(n_steps):

        # Current state -> nearest grid index
        idx = np.argmin(np.abs(x_grid - x[n]))

        # Optimal control at current time and state
        u = U[n, idx]

        dW = np.sqrt(dt) * np.random.randn()

        drift = KAPPA * (MU - x[n]) + u

        x[n + 1] = x[n] + drift * dt + SIGMA * dW

    return x


# ============================================================
# 6. Run experiment
# ============================================================


def main():

    np.random.seed(42)

    print("Solving HJB...")
    V, U = solve_hjb()

    print("Simulating OU processes...")

    x0 = 1.5

    uncontrolled = simulate_ou(x0, N_TIME, dt)

    controlled = simulate_controlled_ou(x0, U, N_TIME, dt)

    # --------------------------------------------------------
    # Plot 1: OU trajectories
    # --------------------------------------------------------

    plt.figure(figsize=(11, 5))

    plt.plot(t_grid, uncontrolled, label="Uncontrolled OU")

    plt.plot(t_grid, controlled, label="HJB Controlled OU")

    plt.axhline(MU, linestyle="--", label="Long-run mean")

    plt.xlabel("Time")
    plt.ylabel("State X")
    plt.title("OU Process: Controlled vs Uncontrolled")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.show()

    # --------------------------------------------------------
    # Plot 2: Value function
    # --------------------------------------------------------

    plt.figure(figsize=(11, 5))

    for t in [0.0, 0.5, 1.0, 1.5, 2.0]:

        idx = int(t / dt)

        plt.plot(x_grid, V[idx], label=f"t={t:.1f}")

    plt.xlabel("State X")
    plt.ylabel("Value V(t, x)")
    plt.title("HJB Value Function")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.show()

    # --------------------------------------------------------
    # Plot 3: Optimal control policy
    # --------------------------------------------------------

    plt.figure(figsize=(11, 5))

    for t in [0.0, 0.5, 1.0, 1.5]:

        idx = int(t / dt)

        plt.plot(x_grid, U[idx], label=f"t={t:.1f}")

    plt.axhline(0, color="black", linewidth=0.8)

    plt.xlabel("State X")
    plt.ylabel("Optimal control u*(t, x)")
    plt.title("Optimal Control Policy")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.show()

    print("Experiment completed.")
