"""main5: HJB-teacher / parameter-conditioned policy architecture.

Place this file beside main4.py (the main4 HJB engine).

Commands:
  python main5.py --mode generate --scenarios 24  # teacher period: 2010-2014
  python main5.py --mode train
  python main5.py --mode backtest

The offline teacher is the unchanged main4 HJB solver. The monthly backtest
keeps main4's return timing, monthly rolling estimates, weekly policy updates,
portfolio drift, and transaction-cost accounting, but replaces monthly HJB
solves with one trained conditional policy model.
"""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from . import main4 as hjb

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "results" / "main5"
DATASET_PATH = ARTIFACT_DIR / "teacher_dataset.npz"
MODEL_PATH = ARTIFACT_DIR / "conditional_policy.pkl"


@dataclass(frozen=True)
class Main5Config:
    # Keep these aligned with the existing main4 backtest unless intentionally changed.
    tickers: tuple[str, str, str] = ("V", "KO", "LIN")
    # Teacher calibration period must end before the out-of-sample backtest.
    teacher_start_date: str = "2010-01-01"
    teacher_end_date: str | None = "2014-12-31"
    start_date: str = "2015-01-01"
    end_date: str | None = None
    estimation_window: int = 252
    weekly_interval_days: int = 5
    initial_weights: tuple[float, float, float] = (0.20, 0.20, 0.20)
    initial_wealth: float = 100_000.0
    transaction_cost_bps: float = 0.0
    output_dir: Path = ARTIFACT_DIR
    random_seed: int = 20261226
    teacher_scenarios: int = 24
    training_max_iter: int = 500
    hidden_layer_sizes: tuple[int, ...] = (128, 128)


CFG = Main5Config()


def _covariance(vol: np.ndarray, corr: np.ndarray) -> np.ndarray:
    d = np.diag(np.asarray(vol, dtype=float))
    return d @ np.asarray(corr, dtype=float) @ d


def _cov_features(cov: np.ndarray) -> np.ndarray:
    # Symmetric 3x3 covariance has six unique entries.
    return np.asarray(
        [cov[0, 0], cov[1, 1], cov[2, 2], cov[0, 1], cov[0, 2], cov[1, 2]], dtype=float
    )


def _feature_matrix(times, weights, mu, cov) -> np.ndarray:
    times = np.asarray(times, dtype=float).reshape(-1, 1)
    weights = np.asarray(weights, dtype=float).reshape(-1, 3)
    mu = np.asarray(mu, dtype=float).reshape(1, 3)
    covf = _cov_features(cov).reshape(1, 6)
    if len(times) != len(weights):
        raise ValueError(
            f"times and weights must have the same row count; "
            f"got {len(times)} and {len(weights)}."
        )
    n_rows = len(weights)
    return np.concatenate(
        [
            times,
            weights,
            np.repeat(mu, n_rows, axis=0),
            np.repeat(covf, n_rows, axis=0),
        ],
        axis=1,
    )


def _monthly_parameter_scenarios(prices: pd.DataFrame, count: int, seed: int):
    returns = prices.pct_change().dropna()
    window = CFG.estimation_window
    month_ends = [
        i
        for i in range(window, len(returns))
        if returns.index[i].month != returns.index[i - 1].month
    ]
    if not month_ends:
        raise RuntimeError(
            "Not enough monthly observations to build teacher scenarios."
        )
    rng = np.random.default_rng(seed)
    chosen = np.sort(
        rng.choice(month_ends, size=min(count, len(month_ends)), replace=False)
    )
    scenarios = []
    for end_pos in chosen:
        mu, vol, corr = hjb.estimate_monthly_parameters(returns, int(end_pos), window)
        scenarios.append((returns.index[end_pos], mu, vol, corr))
    return scenarios


def generate_teacher_dataset(cfg: Main5Config = CFG, scenarios: int | None = None):
    """Generate supervised policy targets using the original HJB as teacher."""
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Install scikit-learn: pip install scikit-learn") from exc

    prices = hjb.download_prices(
        hjb.BacktestConfig(
            tickers=cfg.tickers,
            start_date=cfg.teacher_start_date,
            end_date=cfg.teacher_end_date,
            estimation_window=cfg.estimation_window,
        )
    )
    selected = _monthly_parameter_scenarios(
        prices, scenarios or cfg.teacher_scenarios, cfg.random_seed
    )

    x_parts, y_parts, group_parts = [], [], []
    scenario_meta = []
    for number, (date, mu, vol, corr) in enumerate(selected, start=1):
        hjb.configure_model(mu, vol, corr)
        started = perf_counter()
        value, policy = hjb.solve_hjb()
        elapsed = perf_counter() - started
        cov = _covariance(vol, corr)

        # Include all state/time nodes; time is normalized to [0, 1].
        times = np.repeat(hjb.T_GRID / hjb.CFG.horizon, hjb.N_STATE)
        weights = np.tile(hjb.W_GRID, (hjb.CFG.n_time + 1, 1))
        controls = policy.reshape(-1, 3)
        # Keep the supervised set tractable while covering the full time/state
        # domain. Each scenario contributes a reproducible uniform sample.
        max_points = 8_000
        if len(times) > max_points:
            rng = np.random.default_rng(cfg.random_seed + number)
            chosen_rows = np.sort(rng.choice(len(times), max_points, replace=False))
            times = times[chosen_rows]
            weights = weights[chosen_rows]
            controls = controls[chosen_rows]
        x_parts.append(_feature_matrix(times, weights, mu, cov))
        y_parts.append(controls)
        group_parts.append(np.full(len(times), number - 1, dtype=int))
        scenario_meta.append(
            {
                "date": str(date),
                "hjb_seconds": elapsed,
                "mu": mu.tolist(),
                "vol": vol.tolist(),
                "corr": corr.tolist(),
                "value_min": float(value.min()),
                "value_max": float(value.max()),
            }
        )
        print(
            f"Teacher scenario {number}/{len(selected)}: {date.date()} | {elapsed:.1f}s"
        )

    X, y, groups = np.vstack(x_parts), np.vstack(y_parts), np.concatenate(group_parts)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = cfg.output_dir / "teacher_dataset.npz"
    np.savez_compressed(dataset_path, X=X, y=y, groups=groups)
    (cfg.output_dir / "teacher_scenarios.json").write_text(
        json.dumps(scenario_meta, indent=2), encoding="utf-8"
    )
    print(f"Saved teacher dataset: X={X.shape}, y={y.shape} -> {dataset_path}")
    return X, y


def train_conditional_policy(cfg: Main5Config = CFG):
    try:
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.metrics import mean_squared_error, r2_score
    except ImportError as exc:
        raise RuntimeError("Install scikit-learn: pip install scikit-learn") from exc

    dataset_path = cfg.output_dir / "teacher_dataset.npz"
    model_path = cfg.output_dir / "conditional_policy.pkl"
    if not dataset_path.exists():
        raise FileNotFoundError("Teacher dataset missing. Run --mode generate first.")
    data = np.load(dataset_path)
    X, y, groups = data["X"], data["y"], data["groups"]
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=cfg.hidden_layer_sizes,
            activation="tanh",
            solver="adam",
            alpha=1e-5,
            learning_rate_init=1e-3,
            max_iter=cfg.training_max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=cfg.random_seed,
            verbose=True,
        ),
    )
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=cfg.random_seed
    )
    train_idx, valid_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_valid = X[train_idx], X[valid_idx]
    y_train, y_valid = y[train_idx], y[valid_idx]
    model.fit(X_train, y_train)
    valid_pred = model.predict(X_valid)
    valid_mse = float(mean_squared_error(y_valid, valid_pred))
    valid_r2 = float(r2_score(y_valid, valid_pred, multioutput="uniform_average"))
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as f:
        pickle.dump(
            {"model": model, "feature_version": 1, "hjb_config": hjb.CFG.__dict__},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"Saved conditional policy: {model_path}")
    print(f"Validation MSE: {valid_mse:.8g}")
    print(f"Validation R^2: {valid_r2:.6f}")
    (cfg.output_dir / "training_metrics.json").write_text(
        json.dumps(
            {
                "validation_mse": valid_mse,
                "validation_r2": valid_r2,
                "train_rows": int(len(X_train)),
                "validation_rows": int(len(X_valid)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return model


def _load_policy_model(model_path: Path = MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError("Trained policy missing. Run --mode train first.")
    with model_path.open("rb") as f:
        bundle = pickle.load(f)
    if bundle.get("feature_version") != 1:
        raise RuntimeError("Unsupported conditional-policy feature version.")
    return bundle["model"]


def _project_feasible_control(raw: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Project predicted control onto the same state-dependent feasible set."""
    raw = np.asarray(raw, dtype=float)
    weights = np.asarray(weights, dtype=float)
    lower = np.where(weights <= 1e-10, 0.0, -hjb.CFG.u_max)
    upper = np.full(3, hjb.CFG.u_max)
    clipped = np.clip(raw, lower, upper)
    if weights.sum() < 1.0 - 1e-10 or clipped.sum() <= 0.0:
        return clipped

    # Euclidean projection with box constraints and sum(u) <= 0.
    result = minimize(
        lambda u: 0.5 * float(np.sum((u - raw) ** 2)),
        x0=clipped,
        jac=lambda u: u - raw,
        method="SLSQP",
        bounds=list(zip(lower, upper)),
        constraints=[
            {
                "type": "ineq",
                "fun": lambda u: -float(np.sum(u)),
                "jac": lambda u: -np.ones(3),
            }
        ],
        options={"ftol": 1e-12, "maxiter": 50},
    )
    if not result.success:
        raise RuntimeError(f"Feasible-control projection failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def predict_control(
    model, time_fraction: float, weights: np.ndarray, mu: np.ndarray, cov: np.ndarray
) -> np.ndarray:
    x = _feature_matrix([time_fraction], np.asarray(weights).reshape(1, 3), mu, cov)
    raw = np.asarray(model.predict(x)[0], dtype=float)
    return _project_feasible_control(raw, weights)


def plot_backtest_results(frames: dict[str, pd.DataFrame], cfg: Main5Config = CFG):
    """Save standard portfolio diagnostics: wealth, drawdown, and allocations."""
    daily = frames["daily_portfolio"].copy()
    weekly = frames["weekly_allocations"].copy()
    if daily.empty:
        raise ValueError("Cannot plot an empty daily_portfolio frame.")

    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date")
    wealth = daily["wealth"].astype(float)
    running_peak = wealth.cummax()
    drawdown = wealth / running_peak - 1.0

    fig, axes = plt.subplots(
        3, 1, figsize=(13, 12), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1.5]}
    )
    axes[0].plot(daily["date"], wealth, label="Portfolio wealth", linewidth=1.8)
    axes[0].set_title("main5 Portfolio Backtest")
    axes[0].set_ylabel("Portfolio value")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].fill_between(daily["date"], drawdown, 0.0, alpha=0.3)
    axes[1].plot(daily["date"], drawdown, linewidth=1.0)
    axes[1].set_ylabel("Drawdown")
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    axes[1].grid(True, alpha=0.3)

    weight_cols = [f"weight_{ticker}" for ticker in cfg.tickers]
    for col in weight_cols:
        if col in daily.columns:
            axes[2].plot(daily["date"], daily[col], label=col.replace("weight_", ""))
    if "cash_weight" in daily.columns:
        axes[2].plot(daily["date"], daily["cash_weight"], label="Cash", linestyle="--")
    axes[2].set_ylabel("Portfolio weight")
    axes[2].set_xlabel("Date")
    axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    axes[2].set_ylim(-0.03, 1.03)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best", ncol=2)

    fig.tight_layout()
    output_path = cfg.output_dir / "main5_backtest.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved backtest chart:", output_path.resolve())

    if not weekly.empty:
        weekly["date"] = pd.to_datetime(weekly["date"])
        weekly = weekly.sort_values("date")
        fig, ax = plt.subplots(figsize=(13, 5))
        for ticker in cfg.tickers:
            col = f"weight_{ticker}"
            if col in weekly.columns:
                ax.plot(weekly["date"], weekly[col], label=ticker, linewidth=1.3)
        if "cash_weight" in weekly.columns:
            ax.plot(weekly["date"], weekly["cash_weight"], label="Cash", linestyle="--")
        ax.set_title("Weekly Target Portfolio Weights")
        ax.set_xlabel("Date")
        ax.set_ylabel("Weight")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        weekly_path = cfg.output_dir / "main5_weekly_weights.png"
        fig.savefig(weekly_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print("Saved weekly weights chart:", weekly_path.resolve())


def run_backtest(cfg: Main5Config = CFG):
    """Run the unchanged monthly/weekly portfolio protocol using learned policy."""
    model = _load_policy_model()
    prices = hjb.download_prices(
        hjb.BacktestConfig(
            tickers=cfg.tickers,
            start_date=cfg.start_date,
            end_date=cfg.end_date,
            estimation_window=cfg.estimation_window,
        )
    )
    returns = prices.pct_change().dropna()
    weights = np.asarray(cfg.initial_weights, dtype=float)
    if weights.shape != (3,) or np.any(weights < 0) or weights.sum() > 1 + 1e-12:
        raise ValueError("Initial weights must satisfy w_i >= 0 and sum(w_i) <= 1.")
    wealth = float(cfg.initial_wealth)
    allocations, daily, parameters, diagnostics = [], [], [], []
    active_month = None
    mu = vol = corr = cov = None
    last_update_pos = None
    weekly_counter = 0
    model_started = perf_counter()

    for price_pos, date in enumerate(prices.index):
        month = (date.year, date.month)
        new_month = month != active_month
        if price_pos > 0:
            asset_ret = returns.loc[date].to_numpy(dtype=float)
            gross = 1.0 + asset_ret
            portfolio_gross = float(weights @ gross + (1.0 - weights.sum()))
            if portfolio_gross <= 0:
                raise FloatingPointError("Non-positive portfolio gross return.")
            weights = weights * gross / portfolio_gross
            wealth *= portfolio_gross

        if new_month and price_pos >= cfg.estimation_window + 1:
            end_pos = int(returns.index.searchsorted(date, side="left"))
            mu, vol, corr = hjb.estimate_monthly_parameters(
                returns, end_pos, cfg.estimation_window
            )
            cov = _covariance(vol, corr)
            active_month = month
            last_update_pos = None
            weekly_counter = 0
            parameters.append(
                {
                    "date": date,
                    **{f"mu_{t}": mu[i] for i, t in enumerate(cfg.tickers)},
                    **{f"vol_{t}": vol[i] for i, t in enumerate(cfg.tickers)},
                }
            )

        due_weekly = mu is not None and (
            last_update_pos is None
            or price_pos - last_update_pos >= cfg.weekly_interval_days
        )
        if due_weekly:
            time_fraction = float(
                np.clip(
                    weekly_counter * cfg.weekly_interval_days / 252.0 / hjb.CFG.horizon,
                    0.0,
                    1.0,
                )
            )
            control = predict_control(model, time_fraction, weights, mu, cov)
            old_weights = weights.copy()
            dt_week = cfg.weekly_interval_days / 252.0
            weights = hjb.project_long_only_simplex(weights + control * dt_week)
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

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "weekly_allocations": pd.DataFrame(allocations),
        "daily_portfolio": pd.DataFrame(daily),
        "monthly_parameters": pd.DataFrame(parameters),
    }
    for name, frame in frames.items():
        frame.to_csv(cfg.output_dir / f"{name}.csv", index=False)
    plot_backtest_results(frames, cfg)
    elapsed = perf_counter() - model_started
    pd.DataFrame(
        [
            {
                "policy_inference_backtest_seconds": elapsed,
                "monthly_hjb_solves": 0,
                "weekly_updates": len(allocations),
            }
        ]
    ).to_csv(cfg.output_dir / "main5_diagnostics.csv", index=False)
    print("\n===== main5 backtest summary =====")
    print("Monthly HJB solves: 0 (conditional policy inference)")
    print("Weekly updates:", len(allocations))
    print(f"Initial wealth: {cfg.initial_wealth:,.2f}")
    print(f"Final wealth:   {wealth:,.2f}")
    print("Saved to:", cfg.output_dir.resolve())
    return frames


def main():
    parser = argparse.ArgumentParser(description="HJB-conditioned policy model")
    parser.add_argument(
        "--mode", choices=["generate", "train", "backtest"], default="backtest"
    )
    parser.add_argument("--scenarios", type=int, default=None)
    args = parser.parse_args()
    if args.mode == "generate":
        generate_teacher_dataset(scenarios=args.scenarios)
    elif args.mode == "train":
        train_conditional_policy()
    else:
        run_backtest()


if __name__ == "__main__":
    main()
