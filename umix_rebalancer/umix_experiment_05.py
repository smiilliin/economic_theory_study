from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


# ============================================================
# UMIX Experiment 05
# Adaptive Portfolio Inertia
#
# Models:
#   M0 Rolling UMIX                 (gross utility selection)
#   M1 Smoothed-Alpha UMIX          (gross utility selection)
#   M2 Weight-Smoothing UMIX        (eta = 0.25, 0.50, 0.75)
#   M3 Transaction-Cost-Aware UMIX  (net utility selection)
#   M4 Combined UMIX                (smoothed alpha + net utility)
#
# Important conventions:
# - Utility scores are standardized across the same candidate set
#   at each rebalance date.
# - "Gross" means before the current rebalance transaction cost.
# - "Net" means the candidate's scenario wealth is multiplied by
#   (1 - cost_rate * one_way_turnover).
# - Actual portfolio returns also deduct the same rebalance cost once.
# - Every live model has independent holdings and pays its own costs.
# - Alpha selection uses only previously realized shadow-portfolio data.
# - All models share the same evaluation dates.
#
# Data:
# - V, KO, MMM, TMO, KMI, LIN
# - BOXX proxy: BIL before BOXX inception; actual BOXX afterwards.
# - BIL is a cash-like historical proxy, not reconstructed BOXX history.
# ============================================================

ASSETS = ["V", "KO", "MMM", "TMO", "KMI", "LIN"]
CASH_PROXY = "BIL"
BOXX = "BOXX"
TICKERS = ASSETS + [CASH_PROXY, BOXX]

PRICE_CACHE = Path("umix_exp02_adjusted_prices.csv")
EXP04_RETURNS = Path("umix_exp04_results") / "experiment04_input_returns.csv"
EXP03_RETURNS = Path("umix_exp03_results") / "experiment03_input_returns.csv"
OUTPUT_DIR = Path("umix_exp05_results")

START_DATE = "2007-05-01"
BOXX_INCEPTION = pd.Timestamp("2022-12-27")
FORCE_DOWNLOAD = False

ALPHA_GRID = np.round(np.linspace(0.0, 1.0, 21), 2)
FIXED_ALPHA = 0.30

# Keep the scenario construction aligned with Experiment 02/03.
MEAN_SHRINKAGE = 0.50
COVARIANCE_SHRINKAGE = 0.40
COVARIANCE_TARGET = "single_factor"


@dataclass(frozen=True)
class Config:
    gamma: float = 6.0
    half_life_days: float = 126.0
    max_weight: float = 0.50
    transaction_cost_bps: float = 10.0
    n_simulations: int = 250
    random_seed: int = 42
    min_history_days: int = 126
    horizon_days: int = 20

    alpha_lookback_days: int = 126
    alpha_update_interval: int = 20
    log_cagr_retention: float = 0.90
    smoothing_lambda: float = 0.80

    # Fixed-inertia benchmarks and adaptive-inertia controls.
    # Fixed eta benchmarks include the Experiment 09 M2 setting.
    weight_etas: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75)
    eta_min: float = 0.10
    eta_max: float = 0.75
    eta_default: float = 0.25
    volatility_lookback: int = 63
    volatility_reference_lookback: int = 756
    hmm_lookback: int = 756
    hmm_refit_interval: int = 20
    hmm_n_states: int = 3
    hmm_random_state: int = 42
    hmm_min_observations: int = 252
    hmm_low_eta: float = 0.25
    hmm_normal_eta: float = 0.50
    hmm_high_eta: float = 0.35
    change_sensitivity: float = 2.0


def normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df.sort_index()


def load_returns() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse Experiment 04 inputs first, then Experiment 03, otherwise rebuild."""
    source = EXP04_RETURNS if EXP04_RETURNS.exists() else EXP03_RETURNS
    if source.exists() and not FORCE_DOWNLOAD:
        print(f"[DATA] Reusing prior experiment returns: {source}")
        returns = pd.read_csv(source, index_col=0, parse_dates=True)
        returns = normalize_index(returns)
        expected = ASSETS + ["BOXX_PROXY"]
        missing = [c for c in expected if c not in returns.columns]
        if missing:
            raise RuntimeError(
                f"Experiment 03 return file is missing columns {missing}. "
                "Set FORCE_DOWNLOAD=True to rebuild from prices."
            )
        returns = returns[expected].apply(pd.to_numeric, errors="coerce")
        returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
        return returns, pd.DataFrame()

    if PRICE_CACHE.exists() and not FORCE_DOWNLOAD:
        print(f"[DATA] Loading adjusted-price cache: {PRICE_CACHE}")
        prices = pd.read_csv(PRICE_CACHE, index_col=0, parse_dates=True)
        prices = normalize_index(prices)
        missing = [c for c in TICKERS if c not in prices.columns]
        if missing:
            print(f"[DATA] Cache missing {missing}; downloading fresh prices.")
            prices = pd.DataFrame()
    else:
        prices = pd.DataFrame()

    if prices.empty:
        print(f"[DATA] Downloading {TICKERS} from {START_DATE}...")
        raw = yf.download(
            TICKERS,
            start=START_DATE,
            auto_adjust=True,
            actions=False,
            progress=False,
            group_by="column",
            threads=True,
        )
        if raw.empty:
            raise RuntimeError("Yahoo Finance returned no price data.")
        if not isinstance(raw.columns, pd.MultiIndex):
            raise RuntimeError("Unexpected Yahoo Finance column format.")
        if "Close" not in raw.columns.get_level_values(0):
            raise RuntimeError("Yahoo Finance response has no Close field.")
        prices = normalize_index(raw["Close"])
        prices.to_csv(PRICE_CACHE)
        print(f"[DATA] Saved adjusted-price cache: {PRICE_CACHE}")

    prices = prices[TICKERS].apply(pd.to_numeric, errors="coerce")
    asset_returns = prices[ASSETS].pct_change()
    bil_returns = prices[CASH_PROXY].pct_change()
    boxx_returns = prices[BOXX].pct_change()

    proxy = bil_returns.copy()
    proxy.loc[
        (prices.index > BOXX_INCEPTION) & boxx_returns.notna()
    ] = boxx_returns.loc[
        (prices.index > BOXX_INCEPTION) & boxx_returns.notna()
    ]
    proxy.name = "BOXX_PROXY"

    returns = asset_returns.copy()
    returns["BOXX_PROXY"] = proxy
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    returns = returns.loc[(returns > -1).all(axis=1)].sort_index()

    overlap = pd.concat(
        [bil_returns.rename("BIL"), boxx_returns.rename("BOXX")], axis=1
    ).dropna()
    overlap = overlap.loc[overlap.index > BOXX_INCEPTION]
    return returns, overlap


def exp_weights(n: int, half_life: float) -> np.ndarray:
    age = np.arange(n - 1, -1, -1)
    weights = np.exp2(-age / half_life)
    return weights / weights.sum()


def regularize_scenarios(history: pd.DataFrame, cfg: Config) -> np.ndarray:
    x = history.to_numpy(dtype=float)
    p = exp_weights(len(x), cfg.half_life_days)
    mean = p @ x
    centered = x - mean
    covariance = (centered * p[:, None]).T @ centered

    if COVARIANCE_TARGET == "diagonal":
        target = np.diag(np.diag(covariance))
    elif COVARIANCE_TARGET == "single_factor":
        market = x @ np.full(x.shape[1], 1.0 / x.shape[1])
        market_mean = p @ market
        market_centered = market - market_mean
        market_var = max(float(p @ market_centered**2), 1e-12)
        beta = (centered * p[:, None]).T @ market_centered / market_var
        residual = centered - np.outer(market_centered, beta)
        residual_var = p @ (residual**2)
        target = np.outer(beta, beta) * market_var + np.diag(residual_var)
    else:
        raise ValueError(f"Unknown covariance target: {COVARIANCE_TARGET}")

    shrunk_cov = (
        (1 - COVARIANCE_SHRINKAGE) * covariance
        + COVARIANCE_SHRINKAGE * target
    )

    eig, vec = np.linalg.eigh(covariance + np.eye(len(mean)) * 1e-12)
    inv_root = vec @ np.diag(1 / np.sqrt(np.maximum(eig, 1e-12))) @ vec.T

    eig2, vec2 = np.linalg.eigh(shrunk_cov + np.eye(len(mean)) * 1e-12)
    target_root = vec2 @ np.diag(np.sqrt(np.maximum(eig2, 1e-12))) @ vec2.T

    transform = inv_root @ target_root
    regularized = centered @ transform + mean * (1 - MEAN_SHRINKAGE)
    return regularized


def capped_simplex_candidates(
    n_assets: int, cfg: Config, rng: np.random.Generator
) -> np.ndarray:
    if cfg.max_weight * n_assets < 1 - 1e-12:
        raise ValueError("max_weight is too small to form a fully invested portfolio.")

    weights = rng.dirichlet(np.ones(n_assets), cfg.n_simulations)
    weights = np.minimum(weights, cfg.max_weight)

    for _ in range(n_assets + 2):
        residual = 1.0 - weights.sum(axis=1)
        if np.all(residual <= 1e-12):
            break
        room = np.maximum(cfg.max_weight - weights, 0.0)
        room_sum = room.sum(axis=1, keepdims=True)
        weights += room * np.divide(
            residual[:, None],
            room_sum,
            out=np.zeros_like(room),
            where=room_sum > 0,
        )

    equal = np.full((1, n_assets), 1.0 / n_assets)
    return np.vstack([weights, equal])


def block_growth(scenarios: np.ndarray, horizon: int) -> np.ndarray:
    if len(scenarios) < horizon:
        return np.empty((0, scenarios.shape[1]))
    return np.vstack([
        np.prod(1.0 + scenarios[i:i + horizon], axis=0)
        for i in range(len(scenarios) - horizon + 1)
    ])


def one_way_turnover(target: np.ndarray, pretrade: np.ndarray) -> float:
    if pretrade.sum() <= 0:
        return 1.0
    return float(0.5 * np.abs(target - pretrade).sum())


def portfolio_utility_scores(
    gross_growth: np.ndarray,
    sample_weights: np.ndarray,
    candidates: np.ndarray,
    pretrade_weights: np.ndarray,
    cost_rate: float,
    gamma: float,
    net_of_cost: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return CRRA and Log utility vectors, one value per candidate.

    gross_growth: scenarios x assets
    candidates: candidates x assets
    """
    terminal_gross = gross_growth @ candidates.T
    if np.any(terminal_gross <= 0) or not np.isfinite(terminal_gross).all():
        raise ValueError("Non-positive or non-finite scenario gross return.")

    if net_of_cost:
        turnovers = np.array([
            one_way_turnover(w, pretrade_weights) for w in candidates
        ])
        net_factor = np.maximum(1.0 - cost_rate * turnovers, 1e-12)
        terminal = terminal_gross * net_factor[None, :]
    else:
        terminal = terminal_gross

    log_scores = sample_weights @ np.log(terminal)
    crra_scores = sample_weights @ (
        terminal ** (1.0 - gamma) / (1.0 - gamma)
    )
    return crra_scores, log_scores


def zscore(values: np.ndarray) -> np.ndarray:
    sd = float(np.std(values))
    if not np.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - float(np.mean(values))) / sd


def choose_target(
    gross_growth: np.ndarray,
    sample_weights: np.ndarray,
    candidates: np.ndarray,
    alpha: float,
    pretrade_weights: np.ndarray,
    cfg: Config,
    net_of_cost: bool,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    crra, log = portfolio_utility_scores(
        gross_growth,
        sample_weights,
        candidates,
        pretrade_weights,
        cfg.transaction_cost_bps / 10000.0,
        cfg.gamma,
        net_of_cost,
    )
    combined = alpha * zscore(crra) + (1.0 - alpha) * zscore(log)
    idx = int(np.argmax(combined))
    return candidates[idx].copy(), idx, crra, log


def make_scenario_pack(
    history: pd.DataFrame, cfg: Config, period_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    scenarios = regularize_scenarios(history, cfg)
    if not np.isfinite(scenarios).all() or np.any(1.0 + scenarios <= 0):
        return None

    growth = block_growth(scenarios, cfg.horizon_days)
    if len(growth) == 0:
        return None

    block_ends = np.arange(cfg.horizon_days - 1, len(scenarios))
    ages = len(scenarios) - 1 - block_ends
    sample_weights = np.exp2(-ages / cfg.half_life_days)
    sample_weights /= sample_weights.sum()

    rng = np.random.default_rng(cfg.random_seed + period_index)
    candidates = capped_simplex_candidates(history.shape[1], cfg, rng)
    return growth, sample_weights, candidates


def metrics(returns: pd.Series) -> dict[str, float]:
    r = returns.dropna().astype(float)
    if len(r) == 0:
        return {k: np.nan for k in [
            "cumulative_return", "cagr", "annualized_volatility",
            "sharpe_0rf", "sortino_0rf", "max_drawdown", "cvar_95"
        ]}

    x = r.to_numpy()
    wealth = np.cumprod(1.0 + x)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else np.nan
    downside = float(np.sqrt(np.mean(np.minimum(x, 0.0) ** 2)))
    q05 = float(np.quantile(x, 0.05))

    return {
        "cumulative_return": float(wealth[-1] - 1.0),
        "cagr": float(wealth[-1] ** (252.0 / len(x)) - 1.0) if wealth[-1] > 0 else np.nan,
        "annualized_volatility": float(sd * np.sqrt(252.0)) if np.isfinite(sd) else np.nan,
        "sharpe_0rf": float(np.mean(x) / sd * np.sqrt(252.0)) if np.isfinite(sd) and sd > 0 else np.nan,
        "sortino_0rf": float(np.mean(x) / downside * np.sqrt(252.0)) if downside > 0 else np.nan,
        "max_drawdown": float(np.min(wealth / peak - 1.0)),
        "cvar_95": float(r[r <= q05].mean()) if (r <= q05).any() else q05,
    }


def execute_week(
    block: pd.DataFrame,
    target: np.ndarray,
    pretrade_weights: np.ndarray,
    cost_rate: float,
) -> tuple[pd.Series, np.ndarray, float]:
    """Apply one rebalance cost at the start, then let weights drift."""
    turnover = one_way_turnover(target, pretrade_weights)
    asset_growth = (1.0 + block.to_numpy(dtype=float)).cumprod(axis=0)
    portfolio_growth = asset_growth @ target

    daily = np.empty(len(block), dtype=float)
    daily[0] = portfolio_growth[0] * (1.0 - cost_rate * turnover) - 1.0
    if len(block) > 1:
        daily[1:] = portfolio_growth[1:] / portfolio_growth[:-1] - 1.0

    ending_values = target * asset_growth[-1]
    ending_weights = ending_values / ending_values.sum()
    return pd.Series(daily, index=block.index), ending_weights, turnover


def shadow_alpha_selection(
    shadow_paths: dict[float, pd.Series],
    prior_dates: pd.DatetimeIndex,
    cfg: Config,
) -> float:
    dates = prior_dates[-cfg.alpha_lookback_days:]
    if len(dates) < cfg.alpha_lookback_days:
        raise ValueError("Insufficient history for alpha selection.")

    rows = []
    for alpha, path in shadow_paths.items():
        trailing = path.reindex(dates).dropna()
        m = metrics(trailing)
        rows.append({"alpha": alpha, **m})

    table = pd.DataFrame(rows).set_index("alpha").sort_index()
    log_cagr = float(table.loc[0.0, "cagr"])

    if not np.isfinite(log_cagr) or log_cagr <= 0:
        pool = table.copy()
    else:
        pool = table[table["cagr"] >= cfg.log_cagr_retention * log_cagr].copy()
        if pool.empty:
            pool = table.copy()

    ranked = pool.sort_values(
        ["max_drawdown", "sharpe_0rf"],
        ascending=[False, False],
        na_position="last",
    )
    return float(ranked.index[0])


def drift_weights(
    target: np.ndarray, block: pd.DataFrame
) -> np.ndarray:
    growth = (1.0 + block.to_numpy(dtype=float)).prod(axis=0)
    values = target * growth
    total = values.sum()
    if total <= 0:
        raise RuntimeError("Portfolio wealth became non-positive.")
    return values / total


def market_feature_series(returns: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Causal market features: equal-weight market return and trailing volatility."""
    market = returns.mean(axis=1)
    vol = market.rolling(lookback, min_periods=lookback).std() * np.sqrt(252.0)
    momentum = market.rolling(lookback, min_periods=lookback).mean() * 252.0
    out = pd.DataFrame({"volatility": vol, "momentum": momentum}, index=returns.index)
    return out.replace([np.inf, -np.inf], np.nan)


def volatility_adaptive_eta(
    current_vol: float, reference_vols: pd.Series, cfg: Config
) -> float:
    """Higher volatility implies more inertia; scaling uses past observations only."""
    ref = reference_vols.dropna()
    if len(ref) < 30 or not np.isfinite(current_vol):
        return cfg.eta_default
    q25, q75 = np.quantile(ref, [0.25, 0.75])
    if q75 <= q25 + 1e-12:
        percentile = 0.5
    else:
        percentile = float(np.clip((current_vol - q25) / (q75 - q25), 0.0, 1.0))
    # Low volatility -> faster adjustment; high volatility -> slower adjustment.
    return float(cfg.eta_max - percentile * (cfg.eta_max - cfg.eta_min))


def fit_hmm_eta(
    history_features: pd.DataFrame,
    current_feature: pd.Series,
    cfg: Config,
    rng_seed: int,
) -> tuple[float, float, str]:
    """Fit a Gaussian HMM on past features and filter through the current observation.

    The HMM is refit using history only. The current feature is appended only for
    filtering; no observations after the current rebalance date are supplied.
    """
    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError as exc:
        raise ImportError(
            "M5 requires hmmlearn. Install it with: pip install hmmlearn"
        ) from exc

    hist = history_features.dropna().tail(cfg.hmm_lookback)
    if len(hist) < cfg.hmm_min_observations:
        return cfg.eta_default, np.nan, "insufficient_hmm_history"
    cur = current_feature.reindex(hist.columns)
    if cur.isna().any() or not np.isfinite(cur.to_numpy(dtype=float)).all():
        return cfg.eta_default, np.nan, "invalid_current_feature"

    # Standardize with training-window statistics only.
    mu = hist.mean()
    sd = hist.std(ddof=0).replace(0.0, 1.0)
    x_train = ((hist - mu) / sd).to_numpy(dtype=float)
    x_all = np.vstack([x_train, ((cur - mu) / sd).to_numpy(dtype=float)])

    model = GaussianHMM(
        n_components=cfg.hmm_n_states,
        covariance_type="diag",
        n_iter=200,
        tol=1e-3,
        random_state=rng_seed,
        min_covar=1e-4,
    )
    model.fit(x_train)
    posterior = model.predict_proba(x_all)[-1]

    # Identify states by their fitted mean on standardized volatility feature.
    vol_feature_idx = list(hist.columns).index("volatility")
    state_order = np.argsort(model.means_[:, vol_feature_idx])
    rank_by_state = np.empty(cfg.hmm_n_states, dtype=int)
    rank_by_state[state_order] = np.arange(cfg.hmm_n_states)
    state_eta = np.empty(cfg.hmm_n_states, dtype=float)
    if cfg.hmm_n_states == 3:
        state_eta[state_order[0]] = cfg.hmm_low_eta
        state_eta[state_order[1]] = cfg.hmm_normal_eta
        state_eta[state_order[2]] = cfg.hmm_high_eta
    else:
        # For non-three-state sensitivity runs, interpolate from low to high.
        eta_by_rank = np.linspace(cfg.hmm_low_eta, cfg.hmm_high_eta, cfg.hmm_n_states)
        state_eta = eta_by_rank[rank_by_state]
    eta = float(np.dot(posterior, state_eta))
    dominant_state = int(np.argmax(posterior))
    return float(np.clip(eta, cfg.eta_min, cfg.eta_max)), float(posterior[dominant_state]), f"state_{rank_by_state[dominant_state]}"


def change_detection_eta(
    previous_posterior: np.ndarray | None,
    current_posterior: np.ndarray | None,
    cfg: Config,
) -> tuple[float, float]:
    """Use the total-variation change in filtered regime probabilities."""
    if previous_posterior is None or current_posterior is None:
        return cfg.eta_default, np.nan
    change = float(0.5 * np.abs(current_posterior - previous_posterior).sum())
    scaled = float(np.clip(cfg.change_sensitivity * change, 0.0, 1.0))
    eta = cfg.eta_min + scaled * (cfg.eta_max - cfg.eta_min)
    return float(eta), change


def filtered_hmm_posterior(
    history_features: pd.DataFrame,
    current_feature: pd.Series,
    cfg: Config,
    rng_seed: int,
) -> np.ndarray | None:
    """Return endpoint posterior from an HMM fitted exclusively on prior data."""
    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError as exc:
        raise ImportError(
            "M5/M6 require hmmlearn. Install it with: pip install hmmlearn"
        ) from exc
    hist = history_features.dropna()
    if current_feature.name in hist.index:
        hist = hist.loc[hist.index < current_feature.name]
    hist = hist.tail(cfg.hmm_lookback)
    if len(hist) < cfg.hmm_min_observations:
        return None
    cur = current_feature.reindex(hist.columns)
    if cur.isna().any() or not np.isfinite(cur.to_numpy(dtype=float)).all():
        return None
    mu = hist.mean()
    sd = hist.std(ddof=0).replace(0.0, 1.0)
    x_train = ((hist - mu) / sd).to_numpy(dtype=float)
    x_all = np.vstack([x_train, ((cur - mu) / sd).to_numpy(dtype=float)])
    model = GaussianHMM(
        n_components=cfg.hmm_n_states, covariance_type="diag", n_iter=200,
        tol=1e-3, random_state=rng_seed, min_covar=1e-4,
    )
    model.fit(x_train)
    posterior = model.predict_proba(x_all)[-1]
    vol_idx = list(hist.columns).index("volatility")
    state_order = np.argsort(model.means_[:, vol_idx])
    return posterior[state_order]


def build_model_definitions(cfg: Config) -> dict[str, dict]:
    models = {
        "M0_Rolling_UMIX": {"alpha_mode": "rolling", "net_utility": False, "inertia": "fixed", "eta": 1.0},
        "M1_Fixed_eta_0.25": {"alpha_mode": "rolling", "net_utility": False, "inertia": "fixed", "eta": 0.25},
        "M2_Fixed_eta_0.50": {"alpha_mode": "rolling", "net_utility": False, "inertia": "fixed", "eta": 0.50},
        "M3_Fixed_eta_0.75": {"alpha_mode": "rolling", "net_utility": False, "inertia": "fixed", "eta": 0.75},
        "M4_Volatility_Adaptive": {"alpha_mode": "rolling", "net_utility": False, "inertia": "volatility", "eta": np.nan},
        "M5_HMM_Regime_Adaptive": {"alpha_mode": "rolling", "net_utility": False, "inertia": "hmm", "eta": np.nan},
        "M6_Change_Detection_Adaptive": {"alpha_mode": "rolling", "net_utility": False, "inertia": "change", "eta": np.nan},
        # Direct Experiment 09 M2 execution-policy benchmark.
        "M7_Exp09_M2_Fixed_eta_0.10": {"alpha_mode": "rolling", "net_utility": False, "inertia": "fixed", "eta": 0.10},
    }
    return models


def run_backtest(returns: pd.DataFrame, cfg: Config) -> None:
    returns = normalize_index(returns).dropna()
    asset_names = list(returns.columns)
    periods = returns.index.to_period("W-SUN")
    unique_periods = periods.unique()
    cost_rate = cfg.transaction_cost_bps / 10000.0

    models = build_model_definitions(cfg)
    model_paths = {name: pd.Series(np.nan, index=returns.index, dtype=float) for name in models}
    holdings = {name: np.zeros(len(asset_names), dtype=float) for name in models}
    model_turnover = {name: [] for name in models}
    model_target_weights: list[dict] = []
    eta_rows: list[dict] = []

    shadow_paths = {float(a): pd.Series(np.nan, index=returns.index, dtype=float) for a in ALPHA_GRID}
    shadow_holdings = {float(a): np.zeros(len(asset_names), dtype=float) for a in ALPHA_GRID}
    rolling_alpha = FIXED_ALPHA
    smoothed_alpha = FIXED_ALPHA
    last_alpha_update_count: int | None = None
    evaluation_start: pd.Timestamp | None = None
    alpha_rows = []

    features = market_feature_series(returns, cfg.volatility_lookback)
    hmm_previous_posterior: np.ndarray | None = None
    hmm_last_fit_period: int | None = None
    hmm_cached_eta = cfg.eta_default
    hmm_cached_confidence = np.nan
    hmm_cached_state = "not_fitted"
    hmm_cached_posterior: np.ndarray | None = None

    print("[RUN] Starting chronological Experiment 05 backtest...")
    for period_index, period in enumerate(unique_periods):
        block = returns.loc[periods == period]
        history = returns.loc[returns.index < period.start_time]
        history_features = features.loc[features.index < period.start_time].dropna()
        if len(history) < max(cfg.min_history_days, cfg.horizon_days):
            continue
        pack = make_scenario_pack(history, cfg, period_index)
        if pack is None:
            continue
        growth_scenarios, sample_weights, candidates = pack

        prior_dates = shadow_paths[0.0].dropna().index
        enough_alpha_history = len(prior_dates) >= cfg.alpha_lookback_days
        update_due = False
        if enough_alpha_history:
            update_due = (last_alpha_update_count is None or
                          len(prior_dates) - last_alpha_update_count >= cfg.alpha_update_interval)
        selected_alpha = rolling_alpha
        if update_due:
            selected_alpha = shadow_alpha_selection(shadow_paths, prior_dates, cfg)
            rolling_alpha = selected_alpha
            smoothed_alpha = cfg.smoothing_lambda * smoothed_alpha + (1.0 - cfg.smoothing_lambda) * selected_alpha
            last_alpha_update_count = len(prior_dates)

        # Update alpha shadow paths using only information available at this date.
        for alpha in ALPHA_GRID:
            a = float(alpha)
            shadow_target, _, _, _ = choose_target(
                growth_scenarios, sample_weights, candidates, a,
                shadow_holdings[a], cfg, net_of_cost=False
            )
            shadow_daily, shadow_end, _ = execute_week(
                block, shadow_target, shadow_holdings[a], cost_rate
            )
            shadow_paths[a].loc[shadow_daily.index] = shadow_daily
            shadow_holdings[a] = shadow_end

        if not enough_alpha_history:
            continue
        if evaluation_start is None:
            evaluation_start = block.index[0]

        # Current feature is calculated only from returns observed before this rebalance.
        current_feature = history_features.iloc[-1] if len(history_features) else pd.Series(dtype=float)
        vol_reference = history_features["volatility"].tail(cfg.volatility_reference_lookback) if len(history_features) else pd.Series(dtype=float)
        current_vol = float(current_feature.get("volatility", np.nan))
        eta_vol = volatility_adaptive_eta(current_vol, vol_reference, cfg)

        # Refit HMM on a fixed schedule; filtering includes no future observations.
        if (hmm_last_fit_period is None or
            period_index - hmm_last_fit_period >= cfg.hmm_refit_interval):
            if len(history_features) >= cfg.hmm_min_observations:
                try:
                    hmm_previous_posterior = hmm_cached_posterior
                    hmm_cached_posterior = filtered_hmm_posterior(
                        history_features, current_feature, cfg,
                        cfg.hmm_random_state + period_index
                    )
                    if hmm_cached_posterior is not None:
                        # Posterior columns are ordered low-to-high volatility.
                        eta_by_rank = (
                            np.array([cfg.hmm_low_eta, cfg.hmm_normal_eta, cfg.hmm_high_eta])
                            if cfg.hmm_n_states == 3
                            else np.linspace(cfg.hmm_low_eta, cfg.hmm_high_eta, cfg.hmm_n_states)
                        )
                        dominant = int(np.argmax(hmm_cached_posterior))
                        hmm_cached_eta = float(np.clip(
                            np.dot(hmm_cached_posterior, eta_by_rank), cfg.eta_min, cfg.eta_max
                        ))
                        hmm_cached_confidence = float(hmm_cached_posterior[dominant])
                        hmm_cached_state = f"state_{dominant}"
                    hmm_last_fit_period = period_index
                except Exception as exc:
                    warnings.warn(f"HMM update failed at {period}: {exc}")
                    hmm_cached_eta, hmm_cached_confidence, hmm_cached_state = cfg.eta_default, np.nan, "hmm_fallback"

        eta_change, posterior_change = change_detection_eta(
            hmm_previous_posterior, hmm_cached_posterior, cfg
        )
        if not np.isfinite(posterior_change):
            eta_change = cfg.eta_default

        target_records = {"rebalance_date": block.index[0]}
        for name, definition in models.items():
            alpha = rolling_alpha if definition["alpha_mode"] == "rolling" else smoothed_alpha
            selected_target, _, _, _ = choose_target(
                growth_scenarios, sample_weights, candidates, alpha,
                holdings[name], cfg, net_of_cost=definition["net_utility"]
            )
            mode = definition["inertia"]
            if mode == "fixed":
                eta = float(definition["eta"])
            elif mode == "volatility":
                eta = eta_vol
            elif mode == "hmm":
                eta = hmm_cached_eta
            elif mode == "change":
                eta = eta_change
            else:
                raise ValueError(f"Unknown inertia mode: {mode}")

            target = (1.0 - eta) * holdings[name] + eta * selected_target
            target = np.maximum(target, 0.0)
            target /= target.sum()
            daily, end_weights, turnover = execute_week(block, target, holdings[name], cost_rate)
            model_paths[name].loc[daily.index] = daily
            holdings[name] = end_weights
            model_turnover[name].append((block.index[0], turnover))
            target_records[f"{name}_eta"] = eta
            for i, asset in enumerate(asset_names):
                target_records[f"{name}_{asset}"] = float(target[i])

        model_target_weights.append(target_records)
        eta_rows.append({
            "rebalance_date": block.index[0], "volatility": current_vol,
            "eta_volatility": eta_vol, "eta_hmm": hmm_cached_eta,
            "eta_change_detection": eta_change,
            "hmm_confidence": hmm_cached_confidence,
            "hmm_state": hmm_cached_state,
            "posterior_total_variation": posterior_change,
        })
        alpha_rows.append({
            "rebalance_date": block.index[0], "rolling_alpha": rolling_alpha,
            "smoothed_alpha": smoothed_alpha, "alpha_update": bool(update_due),
            "selected_alpha": selected_alpha,
            "prior_shadow_observations": len(prior_dates),
        })
        if (period_index + 1) % 150 == 0:
            print(f"  processed {period_index + 1}/{len(unique_periods)} weeks")

    if evaluation_start is None:
        raise RuntimeError("Evaluation never started. Check input data and alpha lookback.")

    evaluated = {name: path.loc[evaluation_start:].dropna() for name, path in model_paths.items()}
    metric_rows = []
    for name, path in evaluated.items():
        row = {"model": name, **metrics(path)}
        turnovers = np.array([v for d, v in model_turnover[name] if d >= evaluation_start])
        row["mean_weekly_turnover"] = float(turnovers.mean()) if len(turnovers) else np.nan
        row["median_weekly_turnover"] = float(np.median(turnovers)) if len(turnovers) else np.nan
        row["total_one_way_turnover"] = float(turnovers.sum()) if len(turnovers) else np.nan
        row["estimated_cost_bps_sum"] = float(turnovers.sum() * cfg.transaction_cost_bps) if len(turnovers) else np.nan
        metric_rows.append(row)
    metric_table = pd.DataFrame(metric_rows).set_index("model")
    metric_table.to_csv(OUTPUT_DIR / "model_metrics.csv")

    alpha_table = pd.DataFrame(alpha_rows).set_index("rebalance_date")
    alpha_table.to_csv(OUTPUT_DIR / "alpha_history.csv")
    weights_table = pd.DataFrame(model_target_weights).set_index("rebalance_date")
    weights_table.to_csv(OUTPUT_DIR / "target_weights.csv")
    pd.DataFrame(evaluated).to_csv(OUTPUT_DIR / "daily_returns.csv")
    (1.0 + pd.DataFrame(evaluated)).cumprod().to_csv(OUTPUT_DIR / "wealth_paths.csv")
    pd.DataFrame(eta_rows).set_index("rebalance_date").to_csv(OUTPUT_DIR / "eta_history.csv")

    stability_rows = []
    for name in models:
        cols = [f"{name}_{a}" for a in asset_names]
        w = weights_table[cols].to_numpy(dtype=float)
        changes = 0.5 * np.abs(np.diff(w, axis=0)).sum(axis=1)
        eta_col = f"{name}_eta"
        eta_values = weights_table[eta_col].to_numpy(dtype=float)
        stability_rows.append({
            "model": name,
            "mean_target_weight_change": float(changes.mean()) if len(changes) else np.nan,
            "median_target_weight_change": float(np.median(changes)) if len(changes) else np.nan,
            "target_weight_total_variation": float(changes.sum()) if len(changes) else np.nan,
            "mean_effective_number_assets": float((1.0 / np.sum(w**2, axis=1)).mean()) if len(w) else np.nan,
            "mean_eta": float(np.nanmean(eta_values)),
            "std_eta": float(np.nanstd(eta_values)),
        })
    pd.DataFrame(stability_rows).set_index("model").to_csv(OUTPUT_DIR / "weight_stability_metrics.csv")

    fig, ax = plt.subplots(figsize=(14, 7))
    for name, path in evaluated.items():
        wealth = (1.0 + path).cumprod()
        ax.plot(wealth.index, wealth.values / wealth.iloc[0], label=name)
    ax.set_title("UMIX Experiment 05 — Adaptive Portfolio Inertia")
    ax.set_xlabel("Date"); ax.set_ylabel("Growth of $1 (common evaluation start)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "experiment05_wealth.png", dpi=160); plt.close(fig)

    eta_table = pd.read_csv(OUTPUT_DIR / "eta_history.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.step(eta_table.index, eta_table["eta_volatility"], where="post", label="Volatility Adaptive")
    ax.step(eta_table.index, eta_table["eta_hmm"], where="post", label="HMM Regime Adaptive")
    ax.step(eta_table.index, eta_table["eta_change_detection"], where="post", label="Change Detection")
    ax.axhline(0.10, linestyle=":", alpha=0.8, label="Experiment 09 M2 eta=0.10")
    ax.axhline(0.25, linestyle="--", alpha=0.6, label="Fixed eta=0.25")
    ax.set_ylim(cfg.eta_min - 0.05, cfg.eta_max + 0.05)
    ax.set_title("UMIX Experiment 05 — Adaptive Inertia Inputs")
    ax.set_xlabel("Date"); ax.set_ylabel("Eta")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "experiment05_eta.png", dpi=160); plt.close(fig)

    print("\\n" + "=" * 78)
    print("UMIX EXPERIMENT 05 — RESULTS")
    print("=" * 78)
    print(f"Input period      : {returns.index.min().date()} -> {returns.index.max().date()}")
    print(f"Evaluation period : {evaluation_start.date()} -> {returns.index.max().date()}")
    print(f"Observations      : {len(returns):,}")
    print(f"Assets            : {asset_names}")
    print(f"Transaction cost  : {cfg.transaction_cost_bps} bps")
    print("\\n[MODEL METRICS]")
    print(metric_table.to_string(float_format=lambda x: f"{x: .4f}"))
    print("\\n[WEIGHT STABILITY]")
    stability = pd.read_csv(OUTPUT_DIR / "weight_stability_metrics.csv", index_col=0)
    print(stability.to_string(float_format=lambda x: f"{x: .4f}"))
    print("\\n[OUTPUT FILES]")
    for file in sorted(OUTPUT_DIR.iterdir()):
        print(f" - {file}")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    cfg = Config()
    print("=" * 78)
    print("UMIX EXPERIMENT 05 — ADAPTIVE PORTFOLIO INERTIA")
    print("=" * 78)
    print(f"Gamma / alpha lookback : {cfg.gamma} / {cfg.alpha_lookback_days}")
    print(f"Eta bounds             : [{cfg.eta_min:.2f}, {cfg.eta_max:.2f}]")
    print("Experiment 09 M2       : fixed partial adjustment, eta=0.10 (M7)")
    print(f"Volatility lookback    : {cfg.volatility_lookback} days")
    print(f"HMM states/lookback    : {cfg.hmm_n_states} / {cfg.hmm_lookback}")
    print(f"Transaction cost       : {cfg.transaction_cost_bps} bps")
    try:
        import hmmlearn  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Experiment 05 requires hmmlearn for M5/M6. Install it with: pip install hmmlearn"
        ) from exc

    returns, _ = load_returns()
    if returns.empty:
        raise RuntimeError("No valid common return observations.")
    returns.to_csv(OUTPUT_DIR / "experiment05_input_returns.csv")
    print("\\n[DATA]")
    print(f"Period       : {returns.index.min().date()} -> {returns.index.max().date()}")
    print(f"Observations : {len(returns):,}")
    print(f"Assets       : {list(returns.columns)}")
    run_backtest(returns, cfg)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
