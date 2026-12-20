import numpy as np
import pandas as pd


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


def objective_function(
    returns: pd.DataFrame, weights: np.ndarray, gamma: float
) -> float:
    portfolio_returns = returns.to_numpy() @ weights
    gross_returns = 1 + portfolio_returns
    if np.any(gross_returns <= 0):
        return -np.inf

    return float(np.mean(U(gross_returns, gamma)))


def get_best_weights(
    returns: pd.DataFrame,
    gamma: float,
    n_simulations: int = 20000,
    random_seed: int | None = None,
    half_life_days: float | None = 126,
    max_weight: float = 0.5,
    previous_weights: np.ndarray | None = None,
    turnover_penalty: float = 0.01,
) -> pd.Series:
    rng = np.random.default_rng(random_seed)
    n_assets = len(returns.columns)

    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be in (0, 1]")
    if max_weight * n_assets < 1 - 1e-12:
        raise ValueError("max_weight is too small for the number of assets")
    if half_life_days is not None and half_life_days <= 0:
        raise ValueError("half_life_days must be positive or None")
    if turnover_penalty < 0:
        raise ValueError("turnover_penalty must be non-negative")

    previous = None
    if previous_weights is not None:
        previous = np.asarray(previous_weights, dtype=float)
        if previous.shape != (n_assets,) or not np.isfinite(previous).all():
            raise ValueError("previous_weights must be a finite asset weight vector")

    candidates = rng.dirichlet(np.ones(n_assets), n_simulations)
    candidates = np.minimum(candidates, max_weight)
    # Redistribute cap overflow across assets with available capacity.
    for _ in range(n_assets):
        residual = 1 - candidates.sum(axis=1)
        if np.all(residual <= 1e-12):
            break
        room = np.maximum(max_weight - candidates, 0)
        room_sum = room.sum(axis=1, keepdims=True)
        candidates += room * np.divide(
            residual[:, None], room_sum, out=np.zeros_like(room), where=room_sum > 0
        )
    candidate_weights = np.vstack((candidates, np.full((1, n_assets), 1 / n_assets)))
    if (
        previous is not None
        and np.isclose(previous.sum(), 1)
        and (previous >= 0).all()
        and (previous <= max_weight + 1e-12).all()
    ):
        candidate_weights = np.vstack((candidate_weights, previous))
    returns_array = returns.to_numpy()
    if half_life_days is None:
        observation_weights = np.full(len(returns_array), 1 / len(returns_array))
    else:
        age = np.arange(len(returns_array) - 1, -1, -1)
        observation_weights = np.exp2(-age / half_life_days)
        observation_weights /= observation_weights.sum()
    expected_utilities = []
    batch_size = 2048

    for start in range(0, len(candidate_weights), batch_size):
        candidates = candidate_weights[start : start + batch_size]
        gross_returns = 1 + returns_array @ candidates.T
        valid = np.all(gross_returns > 0, axis=0)
        candidate_utilities = np.full(len(candidates), -np.inf)

        if np.any(valid):
            valid_gross_returns = gross_returns[:, valid]
            if gamma == 1:
                utilities = np.log(valid_gross_returns)
            else:
                utilities = valid_gross_returns ** (1 - gamma) / (1 - gamma)
            candidate_utilities[valid] = observation_weights @ utilities
            if previous is not None:
                candidate_utilities[valid] -= (
                    turnover_penalty
                    * 0.5
                    * np.abs(
                        candidate_weights[start : start + len(candidates)][valid]
                        - previous
                    ).sum(axis=1)
                )

        expected_utilities.append(candidate_utilities)

    best_index = np.argmax(np.concatenate(expected_utilities))
    best_weights = pd.Series(
        candidate_weights[best_index],
        index=returns.columns,
    )

    return best_weights


def _get_period_weights(
    returns: pd.DataFrame,
    gamma: float,
    frequency: str,
    n_simulations: int,
    random_seed: int | None,
    half_life_days: float | None = 126,
    max_weight: float = 0.5,
    turnover_penalty: float = 0.01,
) -> pd.DataFrame:
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("returns must have a DatetimeIndex")

    returns = returns.sort_index().dropna()
    periods = returns.index.to_period(frequency).unique()
    weights_by_month = []
    weight_periods = []
    previous_weights = None

    for period in periods:
        period_start = period.start_time
        if returns.index.tz is not None:
            period_start = period_start.tz_localize(returns.index.tz)

        historical_returns = returns.loc[returns.index < period_start]
        if historical_returns.empty:
            continue

        weights_by_month.append(
            get_best_weights(
                historical_returns,
                gamma,
                n_simulations,
                random_seed,
                half_life_days,
                max_weight,
                previous_weights,
                turnover_penalty,
            )
        )
        previous_weights = weights_by_month[-1].to_numpy()
        weight_periods.append(period)

    monthly_weights = pd.DataFrame(
        weights_by_month,
        index=pd.PeriodIndex(weight_periods, freq=frequency),
        columns=returns.columns,
    )
    monthly_weights.index.name = "period"
    return monthly_weights


def get_monthly_weights(
    returns: pd.DataFrame,
    gamma: float,
    n_simulations: int = 20000,
    random_seed: int | None = None,
) -> pd.DataFrame:
    """Optimize each month using only returns observed before that month."""
    return _get_period_weights(returns, gamma, "M", n_simulations, random_seed)


def get_weekly_weights(
    returns: pd.DataFrame,
    gamma: float,
    n_simulations: int = 20000,
    random_seed: int | None = None,
    half_life_days: float | None = 126,
    max_weight: float = 0.5,
    turnover_penalty: float = 0.001,
) -> pd.DataFrame:
    """Optimize each week using only returns observed before that week."""
    return _get_period_weights(
        returns,
        gamma,
        "W-SUN",
        n_simulations,
        random_seed,
        half_life_days,
        max_weight,
        turnover_penalty,
    )


def kalman_filter_weights(
    observations: pd.DataFrame,
    process_noise: float = 0.0004,
    observation_noise: float = 0.01,
) -> pd.DataFrame:
    """Filter weekly weight observations with an isotropic random-walk model."""
    if process_noise < 0 or observation_noise <= 0:
        raise ValueError(
            "process_noise must be non-negative and observation_noise positive"
        )
    if observations.empty:
        return observations.copy()

    observed_weights = observations.to_numpy(dtype=float)
    if not np.isfinite(observed_weights).all():
        raise ValueError("observations must contain only finite weights")

    filtered_weights = np.empty_like(observed_weights)
    state = observed_weights[0].copy()
    state_variance = observation_noise
    filtered_weights[0] = state

    for index, observed in enumerate(observed_weights[1:], start=1):
        predicted_variance = state_variance + process_noise
        kalman_gain = predicted_variance / (predicted_variance + observation_noise)
        state = state + kalman_gain * (observed - state)
        state_variance = (1 - kalman_gain) * predicted_variance
        filtered_weights[index] = state

    return pd.DataFrame(
        filtered_weights,
        index=observations.index,
        columns=observations.columns,
    )
