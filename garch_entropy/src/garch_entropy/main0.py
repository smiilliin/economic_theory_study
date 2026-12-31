import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def max_entropy(features, targets):
    """
    Maximum entropy estimation.
    features: (N, M) 제약조건의 지급함수
    targets:  (M,) 제약조건의 목표 기댓값
    """

    def objective(lam):
        logits = -features @ lam
        log_z = logsumexp(logits)

        p = np.exp(logits - log_z)

        loss = log_z + lam @ targets
        grad = targets - features.T @ p

        return loss, grad

    result = minimize(
        objective,
        x0=np.zeros(features.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": 5000,
            "ftol": 1e-14,
            "gtol": 1e-9,
        },
    )

    logits = -features @ result.x
    p = np.exp(logits - logsumexp(logits))

    return p, result


from scipy.stats import lognorm

S0 = 100.0
r = 0.04
T = 30 / 365
sigma = 0.25

F = S0 * np.exp(r * T)
discount = np.exp(-r * T)

states = np.linspace(50, 160, 3001)
ds = states[1] - states[0]

# Ground truth: 로그정규분포
true_p = lognorm.pdf(
    states,
    s=sigma * np.sqrt(T),
    scale=S0 * np.exp((r - 0.5 * sigma**2) * T),
)

true_p /= true_p.sum()

strikes = np.arange(80, 121, 5)

# OTM 풋과 콜 혼합
payoffs = np.column_stack(
    [np.maximum(K - states, 0) if K < F else np.maximum(states - K, 0) for K in strikes]
)

option_prices = discount * (payoffs.T @ true_p)

# 선도가격 및 옵션 가격 제약
features = np.column_stack(
    [
        states,
        payoffs,
    ]
)

targets = np.concatenate(
    [
        [F],
        option_prices / discount,
    ]
)

estimated_p, result = max_entropy(
    features,
    targets,
)


import matplotlib.pyplot as plt

plt.plot(
    states,
    true_p / ds,
    label="Ground truth",
    linestyle="--",
)

plt.plot(
    states,
    estimated_p / ds,
    label="Maximum entropy",
)

plt.xlabel("Terminal stock price")
plt.ylabel("Probability density")
plt.title("Risk-neutral density recovery")
plt.legend()
plt.grid(alpha=0.2)
plt.show()

estimated_prices = discount * (payoffs.T @ estimated_p)

print("Converged:", result.success)
print("Probability sum:", estimated_p.sum())
print("Estimated mean:", states @ estimated_p)
print("Forward price:", F)

print(
    "Pricing RMSE:",
    np.sqrt(np.mean((estimated_prices - option_prices) ** 2)),
)

print(
    "Max constraint error:",
    np.max(np.abs(features.T @ estimated_p - targets)),
)


def main():
    pass
