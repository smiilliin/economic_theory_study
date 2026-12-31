import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from arch import arch_model
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.ndimage import gaussian_filter1d

# ==========================================
# Configuration
# ==========================================

TICKER = "SPY"
HISTORY = "5y"

TARGET_DTE = 30
RISK_FREE_RATE = 0.04
DIVIDEND_YIELD = 0.012

N_SIMULATIONS = 200_000
N_STATES = 2001

STRIKE_RANGE = 0.15
MAX_RELATIVE_SPREAD = 0.30

RHO = 1e-5
SEED = 42

rng = np.random.default_rng(SEED)


# ==========================================
# 1. Market data
# ==========================================

ticker = yf.Ticker(TICKER)

history = ticker.history(
    period=HISTORY,
    auto_adjust=True,
)

if history.empty:
    raise RuntimeError("No historical data.")

close = history["Close"].dropna()

spot_history = ticker.history(
    period="5d",
    auto_adjust=False,
)

S0 = float(spot_history["Close"].dropna().iloc[-1])

returns = np.log(close / close.shift(1)).dropna() * 100

today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)

expirations = [pd.Timestamp(date) for date in ticker.options]

expirations = [date for date in expirations if (date - today).days > 0]

if not expirations:
    raise RuntimeError("No option expirations.")

expiry = min(
    expirations,
    key=lambda date: abs((date - today).days - TARGET_DTE),
)

DTE = (expiry - today).days
T = DTE / 365

n_steps = max(
    1,
    len(
        pd.bdate_range(
            today + pd.Timedelta(days=1),
            expiry,
        )
    ),
)

discount = np.exp(-RISK_FREE_RATE * T)

F = S0 * np.exp((RISK_FREE_RATE - DIVIDEND_YIELD) * T)

chain = ticker.option_chain(expiry.strftime("%Y-%m-%d"))

print(f"Ticker: {TICKER}")
print(f"Spot: {S0:.4f}")
print(f"Forward: {F:.4f}")
print(f"Expiry: {expiry.date()}")
print(f"Calendar days: {DTE}")
print(f"Trading steps: {n_steps}")


# ==========================================
# 2. Filter option chain
# ==========================================

puts = chain.puts.copy()
calls = chain.calls.copy()

puts["type"] = "put"
calls["type"] = "call"

# OTM options only
puts = puts[puts["strike"] < F]
calls = calls[calls["strike"] >= F]

options = pd.concat(
    [puts, calls],
    ignore_index=True,
)

options["mid"] = (options["bid"] + options["ask"]) / 2

options["spread"] = options["ask"] - options["bid"]

options["relative_spread"] = options["spread"] / options["mid"].clip(lower=1e-8)

options = (
    options[
        (options["bid"] > 0)
        & (options["ask"] >= options["bid"])
        & (options["openInterest"] > 0)
        & (options["relative_spread"] <= MAX_RELATIVE_SPREAD)
        & (np.abs(options["strike"] / F - 1) <= STRIKE_RANGE)
    ]
    .sort_values("strike")
    .reset_index(drop=True)
)

if len(options) < 5:
    raise RuntimeError("Insufficient liquid option quotes.")

strikes = options["strike"].to_numpy()
market_prices = options["mid"].to_numpy()
option_types = options["type"].to_numpy()

print(f"Usable options: {len(options)}")


# ==========================================
# 3. Fit Student-t GARCH(1,1)
# ==========================================

model = arch_model(
    returns,
    mean="Constant",
    vol="GARCH",
    p=1,
    q=1,
    dist="StudentsT",
    rescale=False,
)

fit = model.fit(disp="off")

if fit.convergence_flag != 0:
    raise RuntimeError("GARCH optimization failed.")

params = fit.params

mu = float(params["mu"])
omega = float(params["omega"])
alpha = float(params["alpha[1]"])
beta = float(params["beta[1]"])
nu = float(params["nu"])

if nu <= 2:
    raise RuntimeError("Student-t variance is undefined.")

print("\nGARCH parameters:")
print(params)
print(f"Persistence: {alpha + beta:.6f}")


# ==========================================
# 4. Monte Carlo physical distribution
# ==========================================

last_residual = float(fit.resid.iloc[-1])

last_variance = float(fit.conditional_volatility.iloc[-1] ** 2)

variance = np.full(
    N_SIMULATIONS,
    omega + alpha * last_residual**2 + beta * last_variance,
)

log_returns = np.zeros(N_SIMULATIONS)

# Standardize Student-t innovations
t_scale = np.sqrt((nu - 2) / nu)

for step in range(n_steps):

    z = (
        rng.standard_t(
            df=nu,
            size=N_SIMULATIONS,
        )
        * t_scale
    )

    residual = np.sqrt(variance) * z

    daily_return = mu + residual

    # Returns were fitted in percentage units
    log_returns += daily_return / 100

    variance = omega + alpha * residual**2 + beta * variance


# ==========================================
# 5. Discretize the prior distribution
# ==========================================

# Finite support regularization
# Explicitly truncate extreme tails

lower_log, upper_log = np.quantile(
    log_returns,
    [0.0005, 0.9995],
)

lower = min(
    S0 * np.exp(lower_log),
    strikes.min() * 0.95,
    F * 0.95,
)

upper = max(
    S0 * np.exp(upper_log),
    strikes.max() * 1.05,
    F * 1.05,
)

edges = np.linspace(
    lower,
    upper,
    N_STATES + 1,
)

states = (edges[:-1] + edges[1:]) / 2
ds = edges[1] - edges[0]

# Histogram directly in log-return space
# avoids exponentiating extreme simulations

log_edges = np.log(edges / S0)

counts, _ = np.histogram(
    log_returns,
    bins=log_edges,
)

retained_mass = counts.sum() / N_SIMULATIONS

# Smooth Monte Carlo sampling noise
p = gaussian_filter1d(
    counts.astype(float),
    sigma=2.0,
)

# Ensure strictly positive prior support
p += 1e-8
p /= p.sum()

log_p = np.log(p)

print(f"\nRetained mass: {retained_mass:.6f}")
print(f"State range: {lower:.2f} - {upper:.2f}")
print(f"Physical mean: {states @ p:.4f}")


# ==========================================
# 6. Construct payoff matrix
# ==========================================

payoffs = np.column_stack(
    [
        np.maximum(K - states, 0) if kind == "put" else np.maximum(states - K, 0)
        for K, kind in zip(strikes, option_types)
    ]
)

features = np.column_stack(
    [
        states,
        payoffs,
    ]
)

targets = np.concatenate(
    [
        [F],
        market_prices / discount,
    ]
)

# Scale and center features for conditioning
scales = np.maximum(
    np.std(features, axis=0),
    1e-3,
)

G = (features - targets) / scales


# ==========================================
# 7. Minimum relative entropy
# ==========================================

# No regularization on forward constraint.
# Allow deviations from noisy option quotes.

penalty = np.concatenate(
    [
        [0.0],
        np.full(len(options), RHO),
    ]
)


def objective(lam):

    logits = log_p - G @ lam

    log_z = logsumexp(logits)

    q = np.exp(logits - log_z)

    loss = log_z + 0.5 * np.sum(penalty * lam**2)

    grad = -G.T @ q + penalty * lam

    return loss, grad


result = minimize(
    objective,
    x0=np.zeros(G.shape[1]),
    jac=True,
    method="L-BFGS-B",
    options={
        "maxiter": 5000,
        "maxcor": 30,
        "ftol": 1e-14,
        "gtol": 1e-9,
    },
)

lam = result.x

logits = log_p - G @ lam
log_q = logits - logsumexp(logits)

q = np.exp(log_q)


# ==========================================
# 8. Pricing kernel
# ==========================================

log_kernel = -RISK_FREE_RATE * T + log_q - log_p

pricing_kernel = np.exp(log_kernel)

kl_divergence = np.sum(q * (log_q - log_p))

estimated_prices = discount * (payoffs.T @ q)

options["estimated_price"] = estimated_prices

options["pricing_error"] = estimated_prices - market_prices

options["inside_spread"] = (estimated_prices >= options["bid"]) & (
    estimated_prices <= options["ask"]
)

rmse = np.sqrt(np.mean(options["pricing_error"] ** 2))


# ==========================================
# 9. Diagnostics
# ==========================================

print("\nOptimization diagnostics")
print("-" * 40)

print("Converged:", result.success)
print("Message:", result.message)
print("Iterations:", result.nit)

print(f"KL divergence: {kl_divergence:.8f}")
print(f"Physical mean: {states @ p:.6f}")
print(f"Risk-neutral mean: {states @ q:.6f}")
print(f"Target forward: {F:.6f}")
print(f"Forward error: {states @ q - F:.8f}")
print(f"Pricing RMSE: {rmse:.6f}")

print("Inside bid-ask:", f"{options['inside_spread'].mean():.2%}")

print(f"E_P[M]: {p @ pricing_kernel:.8f}")
print(f"Discount factor: {discount:.8f}")

print("Gradient norm:", np.linalg.norm(result.jac, ord=np.inf))

print(
    options[
        [
            "type",
            "strike",
            "bid",
            "ask",
            "mid",
            "estimated_price",
            "pricing_error",
            "inside_spread",
        ]
    ].to_string(index=False)
)


# ==========================================
# 10. Save results
# ==========================================

density = pd.DataFrame(
    {
        "state": states,
        "physical_mass": p,
        "risk_neutral_mass": q,
        "physical_density": p / ds,
        "risk_neutral_density": q / ds,
        "pricing_kernel": pricing_kernel,
        "log_pricing_kernel": log_kernel,
    }
)

density.to_csv(
    "density_and_kernel.csv",
    index=False,
)

options.to_csv(
    "option_fit.csv",
    index=False,
)


# ==========================================
# 11. Visualizations
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    states,
    p / ds,
    label="Physical: Student-t GARCH",
)

plt.plot(
    states,
    q / ds,
    label="Risk-neutral: Minimum KL",
)

plt.axvline(
    S0,
    linestyle="--",
    alpha=0.5,
    label="Spot",
)

plt.axvline(
    F,
    linestyle=":",
    alpha=0.5,
    label="Forward",
)

plt.xlabel("Terminal stock price")
plt.ylabel("Probability density")
plt.title(f"{TICKER} - Physical vs Risk-neutral")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("density_comparison.png", dpi=150)


# Pricing kernel
# Mask regions with extremely low prior density

mask = p > p.max() * 1e-4

plt.figure(figsize=(10, 5))

plt.plot(
    states[mask],
    pricing_kernel[mask],
)

plt.axhline(
    discount,
    linestyle="--",
    alpha=0.5,
    label="Discount factor",
)

plt.yscale("log")
plt.xlabel("Terminal stock price")
plt.ylabel("Pricing kernel (log scale)")
plt.title(f"{TICKER} - Implied Pricing Kernel")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("pricing_kernel.png", dpi=150)


# Option price fitting

plt.figure(figsize=(10, 5))

plt.errorbar(
    strikes,
    market_prices,
    yerr=[
        market_prices - options["bid"].to_numpy(),
        options["ask"].to_numpy() - market_prices,
    ],
    fmt="o",
    markersize=3,
    alpha=0.5,
    label="Market bid-ask",
)

plt.plot(
    strikes,
    estimated_prices,
    label="Minimum KL prices",
)

plt.xlabel("Strike")
plt.ylabel("Option price")
plt.title(f"{TICKER} - Option Price Calibration")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("option_fit.png", dpi=150)

plt.show()


def main():
    pass
