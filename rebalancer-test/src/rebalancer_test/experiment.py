from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExperimentConfig:
    gamma: float = 6.0
    cvar_alpha: float = 0.95
    log_cvar_penalty: float = 1.0
    crra_cvar_penalty: float = 0.1
    mean_variance_aversion: float = 8.0
    half_life_days: float = 126.0
    max_weight: float = 0.5
    # Kept at zero so different objective scales are compared without an
    # arbitrary utility-unit penalty; explicit execution costs remain in the backtest.
    turnover_penalty: float = 0.0
    transaction_cost_bps: float = 10.0
    n_simulations: int = 1000
    random_seed: int = 42
    min_history_days: int = 126

def _simplex_candidates(
    n_assets: int, config: ExperimentConfig, rng: np.random.Generator
) -> np.ndarray:
    if n_assets < 1:
        raise ValueError("returns must have at least one asset")
    if config.max_weight * n_assets < 1 - 1e-12:
        raise ValueError("max_weight is too small for the number of assets")
    weights = rng.dirichlet(np.ones(n_assets), config.n_simulations)
    weights = np.minimum(weights, config.max_weight)
    for _ in range(n_assets):
        residual = 1 - weights.sum(axis=1)
        if np.all(residual <= 1e-12):
            break
        room = np.maximum(config.max_weight - weights, 0)
        room_sum = room.sum(axis=1, keepdims=True)
        weights += room * np.divide(
            residual[:, None], room_sum, out=np.zeros_like(room), where=room_sum > 0
        )
    return np.vstack((weights, np.full((1, n_assets), 1 / n_assets)))

def _exp_weights(n: int, half_life_days: float) -> np.ndarray:
    age = np.arange(n - 1, -1, -1)
    result = np.exp2(-age / half_life_days)
    return result / result.sum()

def regularize_return_scenarios(
    history: pd.DataFrame,
    half_life_days: float,
    mean_shrinkage: float,
    covariance_shrinkage: float,
    covariance_target: str = "diagonal",
) -> pd.DataFrame:
    """Shrink weighted mean toward zero and covariance toward its diagonal."""
    if not 0 <= mean_shrinkage <= 1 or not 0 <= covariance_shrinkage <= 1:
        raise ValueError("shrinkage strengths must be between zero and one")
    values = history.to_numpy(dtype=float)
    probabilities = _exp_weights(len(values), half_life_days)
    mean = probabilities @ values
    centered = values - mean
    covariance = (centered * probabilities[:, None]).T @ centered
    if covariance_target == "diagonal":
        target = np.diag(np.diag(covariance))
    elif covariance_target == "single_factor":
        market = values @ np.full(values.shape[1], 1 / values.shape[1])
        market_mean = probabilities @ market
        market_centered = market - market_mean
        market_variance = float(probabilities @ (market_centered**2))
        market_variance = max(market_variance, 1e-12)
        beta = (centered * probabilities[:, None]).T @ market_centered / market_variance
        residual = centered - np.outer(market_centered, beta)
        residual_variance = probabilities @ (residual**2)
        target = np.outer(beta, beta) * market_variance + np.diag(residual_variance)
    else:
        raise ValueError("covariance_target must be 'diagonal' or 'single_factor'")
    target_covariance = (1 - covariance_shrinkage) * covariance + covariance_shrinkage * target
    eigenvalues, eigenvectors = np.linalg.eigh(covariance + np.eye(len(mean)) * 1e-12)
    inverse_root = eigenvectors @ np.diag(1 / np.sqrt(np.maximum(eigenvalues, 1e-12))) @ eigenvectors.T
    target_values, target_vectors = np.linalg.eigh(target_covariance + np.eye(len(mean)) * 1e-12)
    target_root = target_vectors @ np.diag(np.sqrt(np.maximum(target_values, 1e-12))) @ target_vectors.T
    transform = inverse_root @ target_root
    regularized = centered @ transform + mean * (1 - mean_shrinkage)
    return pd.DataFrame(regularized, index=history.index, columns=history.columns)

def summarize(portfolio_returns: pd.Series) -> dict[str, float]:
    r = portfolio_returns.to_numpy(dtype=float)
    if len(r) == 0:
        raise ValueError("no backtest returns")
    wealth = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    return {
        "cumulative_return": float(wealth[-1] - 1),
        "cagr": float(wealth[-1] ** (252 / len(r)) - 1) if wealth[-1] > 0 else np.nan,
        "annualized_volatility": (
            float(np.std(r, ddof=1) * np.sqrt(252)) if len(r) > 1 else np.nan
        ),
        "sharpe_0rf": (
            float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(252))
            if len(r) > 1 and np.std(r, ddof=1)
            else np.nan
        ),
        "max_drawdown": float(np.min(wealth / peak - 1)),
        "annualized_downside_deviation": float(
            np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * np.sqrt(252)
        ),
    }

def block_utility_backtest(
    returns: pd.DataFrame,
    objective: str,
    horizon_days: int,
    config: ExperimentConfig,
    mean_shrinkage: float,
    covariance_shrinkage: float = 0.4,
    covariance_target: str = "single_factor",
) -> tuple[pd.Series, pd.DataFrame]:
    """Optimize utility of contiguous terminal-wealth blocks, then rebalance weekly."""
    if objective not in {"crra", "log"}:
        raise ValueError("objective must be crra or log")
    returns = returns.sort_index().dropna()
    periods = returns.index.to_period("W-SUN")
    path = pd.Series(np.nan, index=returns.index, dtype=float, name="portfolio_return")
    weight_rows, weight_periods = [], []
    prior_holdings = np.zeros(returns.shape[1])
    cost_rate = config.transaction_cost_bps / 10000

    for period_index, period in enumerate(periods.unique()):
        history = returns.loc[returns.index < period.start_time]
        if len(history) < max(config.min_history_days, horizon_days):
            continue
        if mean_shrinkage or covariance_shrinkage:
            history = regularize_return_scenarios(
                history, config.half_life_days, mean_shrinkage,
                covariance_shrinkage, covariance_target
            )
        values = history.to_numpy(dtype=float)
        if np.any(1 + values <= 0):
            continue
        block_asset_growth = np.vstack(
            [np.prod(1 + values[start : start + horizon_days], axis=0)
             for start in range(len(values) - horizon_days + 1)]
        )
        block_ends = np.arange(horizon_days - 1, len(values))
        age = len(values) - 1 - block_ends
        sample_weights = np.exp2(-age / config.half_life_days)
        sample_weights /= sample_weights.sum()
        rng = np.random.default_rng(config.random_seed + period_index)
        candidates = _simplex_candidates(returns.shape[1], config, rng)
        terminal_gross = block_asset_growth @ candidates.T
        valid = np.all(terminal_gross > 0, axis=0)
        gross = terminal_gross[:, valid]
        if objective == "log":
            scores = sample_weights @ np.log(gross)
        else:
            scores = sample_weights @ (gross ** (1 - config.gamma) / (1 - config.gamma))
        target = candidates[valid][np.argmax(scores)]

        block = returns.loc[periods == period]
        turnover = 1.0 if not np.any(prior_holdings) else 0.5 * np.abs(target - prior_holdings).sum()
        asset_growth = (1 + block).cumprod().to_numpy()
        portfolio_growth = asset_growth @ target
        daily = np.empty(len(block))
        daily[0] = portfolio_growth[0] * (1 - turnover * cost_rate) - 1
        daily[1:] = portfolio_growth[1:] / portfolio_growth[:-1] - 1
        path.loc[block.index] = daily
        end_values = target * asset_growth[-1]
        prior_holdings = end_values / end_values.sum()
        weight_rows.append(pd.Series(target, index=returns.columns))
        weight_periods.append(period)
    weights = pd.DataFrame(weight_rows, index=pd.PeriodIndex(weight_periods, freq="W-SUN"), columns=returns.columns)
    return path.dropna(), weights

def monte_carlo_block_utility_mix(
    returns: pd.DataFrame,
    config: ExperimentConfig,
    horizon_days: int = 20,
    n_mixtures: int = 100,
    seed: int = 9090,
) -> tuple[pd.DataFrame, dict[float, pd.Series]]:
    """Monte Carlo mix of 4-week CRRA and log candidate scores."""
    returns = returns.sort_index().dropna()
    periods = returns.index.to_period("W-SUN")
    rng = np.random.default_rng(seed)
    alphas = np.r_[0.0, 1.0, rng.uniform(0, 1, n_mixtures)]
    prepared = []
    for period_index, period in enumerate(periods.unique()):
        history = returns.loc[returns.index < period.start_time]
        if len(history) < max(config.min_history_days, horizon_days):
            continue
        crra_scenarios = regularize_return_scenarios(
            history, config.half_life_days, 1.0, 0.4, "single_factor"
        ).to_numpy(dtype=float)
        log_scenarios = regularize_return_scenarios(
            history, config.half_life_days, 0.5, 0.4, "single_factor"
        ).to_numpy(dtype=float)
        def block_growth(values):
            return np.vstack(
                [np.prod(1 + values[start : start + horizon_days], axis=0)
                 for start in range(len(values) - horizon_days + 1)]
            )
        crra_growth, log_growth = block_growth(crra_scenarios), block_growth(log_scenarios)
        ends = np.arange(horizon_days - 1, len(history))
        block_weights = np.exp2(-(len(history) - 1 - ends) / config.half_life_days)
        block_weights /= block_weights.sum()
        candidate_rng = np.random.default_rng(config.random_seed + period_index)
        candidates = _simplex_candidates(returns.shape[1], config, candidate_rng)
        crra_terminal = crra_growth @ candidates.T
        log_terminal = log_growth @ candidates.T
        valid = np.all(crra_terminal > 0, axis=0) & np.all(log_terminal > 0, axis=0)
        crra_score = block_weights @ (crra_terminal[:, valid] ** (1 - config.gamma) / (1 - config.gamma))
        log_score = block_weights @ np.log(log_terminal[:, valid])
        crra_std, log_std = crra_score.std(), log_score.std()
        crra_z = (crra_score - crra_score.mean()) / (crra_std if crra_std > 1e-12 else 1.0)
        log_z = (log_score - log_score.mean()) / (log_std if log_std > 1e-12 else 1.0)
        block = returns.loc[periods == period]
        prepared.append((candidates[valid], crra_z, log_z, block))

    paths = {}
    cost_rate = config.transaction_cost_bps / 10000
    for alpha in alphas:
        label = float(alpha)
        path = pd.Series(np.nan, index=returns.index, dtype=float, name=f"alpha_{alpha:.3f}")
        holdings = np.zeros(returns.shape[1])
        for candidates, crra_z, log_z, block in prepared:
            target = candidates[np.argmax(alpha * crra_z + (1 - alpha) * log_z)]
            turnover = 1.0 if not np.any(holdings) else 0.5 * np.abs(target - holdings).sum()
            asset_growth = (1 + block).cumprod().to_numpy()
            portfolio_growth = asset_growth @ target
            daily = np.empty(len(block))
            daily[0] = portfolio_growth[0] * (1 - turnover * cost_rate) - 1
            daily[1:] = portfolio_growth[1:] / portfolio_growth[:-1] - 1
            path.loc[block.index] = daily
            end_values = target * asset_growth[-1]
            holdings = end_values / end_values.sum()
        paths[label] = path.dropna()

    log_baseline_cagr = summarize(paths[0.0])["cagr"]
    rows = []
    for alpha, path in paths.items():
        metrics = summarize(path)
        rows.append({"alpha_crra": alpha, "alpha_log": 1 - alpha, **metrics,
                     "cagr_retention_vs_log": metrics["cagr"] / log_baseline_cagr if log_baseline_cagr > 0 else np.nan})
    results = pd.DataFrame(rows).set_index("alpha_crra").sort_index()
    results["eligible_90pct_log_cagr"] = results["cagr_retention_vs_log"] >= 0.90
    results["pareto"] = True
    values = results[["cagr", "sharpe_0rf", "max_drawdown"]].to_numpy()
    for i, candidate in enumerate(values):
        for j, other in enumerate(values):
            if i != j and other[0] >= candidate[0] and other[1] >= candidate[1] and other[2] >= candidate[2] and np.any(other > candidate):
                results.iloc[i, results.columns.get_loc("pareto")] = False
                break
    return results, paths