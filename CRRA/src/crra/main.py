import numpy as np
import matplotlib.pyplot as plt


def U(c: float, gamma: float) -> float:
    if gamma == 1:
        return np.log(c)
    else:
        return (c ** (1 - gamma)) / (1 - gamma)


# differrential of utility function
def dU(c: float, gamma: float) -> float:
    if gamma == 1:
        return 1 / c
    else:
        return c ** (-gamma)


def main0():
    plt.figure(figsize=(10, 6))
    plt.title("CRRA Utility Function")
    plt.xlabel("Consumption (c)")
    plt.ylabel("Utility (U(c))")

    plt.xlim(0, 10)
    plt.ylim(-10, 10)

    plt.plot([U(c, 0.5) for c in np.linspace(0.1, 10, 100)], label="gamma=0.5")
    plt.plot([U(c, 1.0) for c in np.linspace(0.1, 10, 100)], label="gamma=1.0")
    plt.plot([U(c, 2.0) for c in np.linspace(0.1, 10, 100)], label="gamma=2.0")

    plt.legend()
    plt.show()


## ----------------------- ##

from scipy.optimize import minimize_scalar


def U(c: float, gamma: float) -> float:
    if gamma == 1:
        return np.log(c)
    else:
        # Better way to express U function
        return np.expm1((1 - gamma) * np.log(c)) / (1 - gamma)


def main1():
    gamma_target = np.random.uniform(0.5, 2.0)
    C = np.linspace(0.1, 10.0, 100)

    # u data with noise
    u = np.array([U(c, gamma_target) + np.random.uniform(0, 1e-2) for c in C])

    def mse_loss(gamma):
        u_pred = np.array([U(c, gamma) for c in C])
        return np.mean((u - u_pred) ** 2)

    estimated = minimize_scalar(mse_loss)
    gamma_estimated = estimated.x

    print(f"{" Target Gamma ":#^30}")
    print(f"{gamma_target:^30}")

    print(f"{" Estimated Gamma ":#^30}")
    print(f"{gamma_estimated:^30}")

    print(f"{" MSE ":#^30}")
    print(f"{estimated.fun:^30}")

    u_pred = np.array([U(c, gamma_estimated) for c in C])

    # print(u)

    plt.figure(figsize=(10, 6))
    plt.xlim(0, 10)
    plt.ylim(-10, 10)
    plt.xlabel("C")
    plt.ylabel("U")

    plt.plot(u, label="Target U function", linewidth=5)
    plt.plot(u_pred, label="Estimated U function")

    plt.legend()
    plt.show()


## ----------------------- ##

import yfinance as yf
import pandas as pd


from . import PROJECT_ROOT


class StockCache:
    ticker: str
    interval: str
    period: str
    data: pd.DataFrame

    def __init__(self, ticker: str, period: str, interval: str):
        self.ticker = ticker
        self.period = period
        self.interval = interval

        output_dir = PROJECT_ROOT / "cache"
        output_dir.mkdir(parents=True, exist_ok=True)

        path = output_dir / f"{ticker}_{period}_{interval}.pkl"

        if path.exists():
            data = pd.read_pickle(path)
            self.data = data

            return

        print(f"No data was found in {str(path):>5} Downloading...")

        data = yf.download(ticker, interval=interval, period=period)

        self.data = data
        data.to_pickle(path)


def main2():
    stock_data1 = StockCache("ko", "5y", "1d").data
    stock_data2 = StockCache("v", "5y", "1d").data

    stocks = {"KO": stock_data1, "V": stock_data2}
    # print(stock_data1, stock_data2)

    returns = pd.DataFrame(
        {
            ticker: stock["Close"].squeeze().pct_change()
            for ticker, stock in stocks.items()
        }
    ).dropna()

    def objective_function(weights: np.ndarray, gamma: float) -> float:
        portfolio_returns = returns.to_numpy() @ weights
        gross_returns = 1 + portfolio_returns
        if np.any(gross_returns <= 0):
            return -np.inf

        return float(np.mean(U(gross_returns, gamma)))

    def get_best_weights(gamma: float):
        n_simulations = 20000
        rng = np.random.default_rng(42)
        n_assets = len(returns.columns)

        candidate_weights = np.vstack(
            (
                np.eye(
                    n_assets
                ),  # a case where allocation of an asset is allocated to 100%
                rng.dirichlet(np.ones(n_assets), n_simulations),
            )
        )
        expected_utilities = np.array(
            [objective_function(weights, gamma) for weights in candidate_weights]
        )

        best_index = np.argmax(expected_utilities)
        best_weights = pd.Series(
            candidate_weights[best_index],
            index=returns.columns,
        )

        return best_weights

    weights_result = []
    gamma_array = np.arange(0.5, 10.0, 0.5)

    for gamma in gamma_array:
        best_weights = get_best_weights(gamma)

        print(f"{f" Gamma : {gamma} ":#^30}")
        print(f"{" Best portfolio weights ":#^30}")
        print(best_weights)

        weights_result.append(best_weights)

    weights_result = pd.DataFrame(weights_result, index=gamma_array)

    print(weights_result)
