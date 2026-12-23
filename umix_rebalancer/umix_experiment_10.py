from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import umix_experiment_05 as exp05


# UMIX EXP10 — Dynamic Risk Management
# M0: current representative UMIX (rolling alpha + eta=0.10)
# M1/M2/M3: M0 with 15%/12%/10% annualized volatility targets.
# Historical returns are rebuilt directly from the adjusted-price cache.
# No leverage; residual capital is allocated to BOXX_PROXY.

OUTPUT_DIR = Path("umix_exp10_results")
PRICE_FILE = Path("umix_exp02_adjusted_prices.csv")
ASSETS = list(exp05.ASSETS)
CASH_ASSET = "BOXX_PROXY"
RETURN_COLUMNS = ASSETS + [CASH_ASSET]
BOXX_INCEPTION = pd.Timestamp("2022-12-27")


class Exp10Config:
    risk_lookback_days = 126
    risk_half_life_days = 21.0
    risk_min_history_days = 63
    base_eta = 0.10
    targets = {
        "M1_VolTarget_15pct": 0.15,
        "M2_VolTarget_12pct": 0.12,
        "M3_VolTarget_10pct": 0.10,
    }
    bootstrap_repetitions = 1000
    bootstrap_block_length = 20
    random_seed = 20261223


CFG = Exp10Config()


def normalize_index(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index)
    if getattr(frame.index, "tz", None) is not None:
        frame.index = frame.index.tz_localize(None)
    return frame.sort_index()


def load_returns() -> pd.DataFrame:
    """Rebuild returns from the project's adjusted-price cache, not old result files."""
    if not PRICE_FILE.exists():
        raise FileNotFoundError(
            f"Missing {PRICE_FILE.resolve()}. "
            "Keep umix_exp02_adjusted_prices.csv in the project root."
        )

    prices = normalize_index(
        pd.read_csv(PRICE_FILE, index_col=0, parse_dates=True)
    )
    required = ASSETS + ["BIL", "BOXX"]
    missing = [c for c in required if c not in prices.columns]
    if missing:
        raise RuntimeError(
            f"Adjusted-price cache is missing {missing}. "
            f"Available columns: {list(prices.columns)}"
        )

    prices = prices[required].apply(pd.to_numeric, errors="coerce")
    asset_returns = prices[ASSETS].pct_change()
    bil_returns = prices["BIL"].pct_change()
    boxx_returns = prices["BOXX"].pct_change()

    cash_returns = bil_returns.copy()
    use_boxx = (prices.index > BOXX_INCEPTION) & boxx_returns.notna()
    cash_returns.loc[use_boxx] = boxx_returns.loc[use_boxx]
    cash_returns.name = CASH_ASSET

    returns = asset_returns.copy()
    returns[CASH_ASSET] = cash_returns
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    returns = returns.loc[(returns > -1.0).all(axis=1)]
    returns = normalize_index(returns)
    return returns[RETURN_COLUMNS]


def ewma_covariance(history: pd.DataFrame) -> np.ndarray:
    """Point-in-time EWMA covariance; only observations before rebalance are used."""
    x_frame = history.tail(CFG.risk_lookback_days).dropna()
    if len(x_frame) < CFG.risk_min_history_days:
        raise ValueError(
            f"Risk estimation needs {CFG.risk_min_history_days} observations; "
            f"received {len(x_frame)}."
        )
    x = x_frame.to_numpy(dtype=float)
    ages = np.arange(len(x) - 1, -1, -1, dtype=float)
    weights = np.exp2(-ages / CFG.risk_half_life_days)
    weights /= weights.sum()
    mean = weights @ x
    centered = x - mean
    cov = (centered * weights[:, None]).T @ centered
    cov = 0.5 * (cov + cov.T)

    # Numerical positive-semidefinite repair.
    eigval, eigvec = np.linalg.eigh(cov)
    cov = eigvec @ np.diag(np.maximum(eigval, 1e-12)) @ eigvec.T
    return cov


def forecast_vol(weights: np.ndarray, covariance: np.ndarray) -> float:
    variance = float(weights @ covariance @ weights)
    return float(np.sqrt(max(variance, 0.0) * 252.0))


def apply_volatility_overlay(
    base_weights: np.ndarray,
    covariance: np.ndarray,
    target_vol: float,
) -> tuple[np.ndarray, float, float, float]:
    """Scale risky assets by k and allocate the residual to BOXX_PROXY."""
    cash_idx = len(base_weights) - 1
    risky_idx = np.arange(cash_idx)

    def transformed(k: float) -> np.ndarray:
        w = base_weights.copy()
        w[risky_idx] *= k
        w[cash_idx] = 1.0 - float(w[risky_idx].sum())
        w = np.maximum(w, 0.0)
        return w / w.sum()

    before = forecast_vol(base_weights, covariance)
    if before <= target_vol:
        return base_weights.copy(), 1.0, before, before

    # Choose the largest feasible exposure. Grid search also handles small
    # non-monotonicities from covariance with the cash proxy.
    feasible = []
    for k in np.linspace(0.0, 1.0, 2001):
        candidate = transformed(float(k))
        vol = forecast_vol(candidate, covariance)
        if vol <= target_vol + 1e-12:
            feasible.append((float(k), candidate, vol))

    if feasible:
        k, target, after = feasible[-1]
    else:
        k = 0.0
        target = transformed(0.0)
        after = forecast_vol(target, covariance)
    return target, k, before, after


def calc_metrics(returns) -> dict[str, float]:
    if isinstance(returns, pd.Series):
        r = returns.dropna().astype(float)
    else:
        r = pd.Series(np.asarray(returns, dtype=float)).dropna()
    if r.empty:
        return {}

    result = exp05.metrics(r)
    wealth = (1.0 + r).cumprod().to_numpy()
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    dd = wealth / peak - 1.0
    mdd = float(dd.min())
    result["calmar_ratio"] = (
        result["cagr"] / abs(mdd) if abs(mdd) > 1e-12 else np.nan
    )
    result["ulcer_index"] = float(np.sqrt(np.mean((100.0 * dd) ** 2)))
    result["positive_day_ratio"] = float((r > 0).mean())
    return result


def moving_block_indices(n: int, block: int, rng) -> np.ndarray:
    block = max(1, min(block, n))
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return np.concatenate(
        [np.arange(s, s + block) for s in starts]
    )[:n]


def paired_block_bootstrap(daily: pd.DataFrame) -> pd.DataFrame:
    baseline_name = "M0_UMIX_eta_0.10"
    rng = np.random.default_rng(CFG.random_seed)
    compare_metrics = [
        "cagr", "sharpe_0rf", "annualized_volatility",
        "max_drawdown", "cvar_95",
    ]
    rows = []

    for model in daily.columns:
        if model == baseline_name:
            continue
        pair = pd.concat(
            [daily[baseline_name].rename("base"), daily[model].rename("model")],
            axis=1,
        ).dropna()
        n = len(pair)
        if n < 2 * CFG.bootstrap_block_length:
            continue

        observed_base = calc_metrics(pair["base"])
        observed_model = calc_metrics(pair["model"])
        samples = {m: [] for m in compare_metrics}

        for _ in range(CFG.bootstrap_repetitions):
            idx = moving_block_indices(
                n, CFG.bootstrap_block_length, rng
            )
            b = calc_metrics(pair["base"].to_numpy()[idx])
            m = calc_metrics(pair["model"].to_numpy()[idx])
            for metric in compare_metrics:
                samples[metric].append(m[metric] - b[metric])

        for metric, sample in samples.items():
            values = np.asarray(sample, dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            lo, hi = np.quantile(values, [0.025, 0.975])
            observed = observed_model[metric] - observed_base[metric]
            p = 2 * min(np.mean(values <= 0), np.mean(values >= 0))
            rows.append({
                "model": model,
                "baseline": baseline_name,
                "metric": metric,
                "observed_difference": observed,
                "ci_2_5": float(lo),
                "ci_97_5": float(hi),
                "bootstrap_two_sided_p": float(min(p, 1.0)),
                "bootstrap_repetitions": len(values),
                "block_length_days": CFG.bootstrap_block_length,
            })
    return pd.DataFrame(rows)


def run_backtest(returns: pd.DataFrame) -> None:
    returns = normalize_index(returns).dropna()[RETURN_COLUMNS]
    periods = returns.index.to_period("W-SUN")
    unique_periods = periods.unique()
    base_cfg = exp05.Config()
    cost_rate = base_cfg.transaction_cost_bps / 10000.0

    model_names = [
        "M0_UMIX_eta_0.10",
        "M1_VolTarget_15pct",
        "M2_VolTarget_12pct",
        "M3_VolTarget_10pct",
    ]
    paths = {
        name: pd.Series(np.nan, index=returns.index, dtype=float)
        for name in model_names
    }
    holdings = {
        name: np.zeros(len(RETURN_COLUMNS), dtype=float)
        for name in model_names
    }

    # Reproduce the current representative model's rolling-alpha selection.
    alpha_grid = [float(a) for a in exp05.ALPHA_GRID]
    shadow_paths = {
        a: pd.Series(np.nan, index=returns.index, dtype=float) for a in alpha_grid
    }
    shadow_holdings = {
        a: np.zeros(len(RETURN_COLUMNS), dtype=float) for a in alpha_grid
    }
    rolling_alpha = float(exp05.FIXED_ALPHA)
    last_alpha_update_count = None
    evaluation_start = None

    target_rows, risk_rows, turnover_rows, vol_rows = [], [], [], []

    print("[RUN] UMIX Exp10: rolling UMIX baseline + volatility risk overlay")
    for period_idx, period in enumerate(unique_periods):
        block = returns.loc[periods == period]
        history = returns.loc[returns.index < period.start_time]
        if len(history) < max(
            base_cfg.min_history_days, base_cfg.horizon_days,
            CFG.risk_min_history_days,
        ):
            continue

        pack = exp05.make_scenario_pack(history, base_cfg, period_idx)
        if pack is None:
            continue
        growth, sample_weights, candidates = pack

        prior_dates = shadow_paths[0.0].dropna().index
        enough_alpha = len(prior_dates) >= base_cfg.alpha_lookback_days
        update_due = (
            enough_alpha and (
                last_alpha_update_count is None
                or len(prior_dates) - last_alpha_update_count
                >= base_cfg.alpha_update_interval
            )
        )
        if update_due:
            rolling_alpha = exp05.shadow_alpha_selection(
                shadow_paths, prior_dates, base_cfg
            )
            last_alpha_update_count = len(prior_dates)

        # Shadow paths are updated after alpha selection, avoiding look-ahead.
        for alpha in alpha_grid:
            shadow_target, _, _, _ = exp05.choose_target(
                growth, sample_weights, candidates, alpha,
                shadow_holdings[alpha], base_cfg, net_of_cost=False,
            )
            shadow_daily, shadow_end, _ = exp05.execute_week(
                block, shadow_target, shadow_holdings[alpha], cost_rate,
            )
            shadow_paths[alpha].loc[shadow_daily.index] = shadow_daily
            shadow_holdings[alpha] = shadow_end

        if not enough_alpha:
            continue
        if evaluation_start is None:
            evaluation_start = block.index[0]

        # One common baseline target is generated from the M0 holdings.
        base_holdings = holdings["M0_UMIX_eta_0.10"]
        selected, _, _, _ = exp05.choose_target(
            growth, sample_weights, candidates, rolling_alpha,
            base_holdings, base_cfg, net_of_cost=False,
        )
        base_target = (
            (1.0 - CFG.base_eta) * base_holdings
            + CFG.base_eta * selected
        )
        base_target = np.maximum(base_target, 0.0)
        base_target /= base_target.sum()

        covariance = ewma_covariance(history)
        period_targets = {"M0_UMIX_eta_0.10": base_target.copy()}
        period_info = {
            "M0_UMIX_eta_0.10": {
                "target_volatility": np.nan,
                "risk_scale_k": 1.0,
                "forecast_vol_before": forecast_vol(base_target, covariance),
                "forecast_vol_after": forecast_vol(base_target, covariance),
            }
        }

        for model, target_vol in CFG.targets.items():
            target, k, before, after = apply_volatility_overlay(
                base_target, covariance, target_vol
            )
            period_targets[model] = target
            period_info[model] = {
                "target_volatility": target_vol,
                "risk_scale_k": k,
                "forecast_vol_before": before,
                "forecast_vol_after": after,
            }

        target_row = {
            "rebalance_date": block.index[0],
            "selected_alpha": rolling_alpha,
        }
        for j, asset in enumerate(RETURN_COLUMNS):
            target_row[f"BASE_{asset}"] = float(base_target[j])

        for model in model_names:
            target = period_targets[model]
            daily, ending, turnover = exp05.execute_week(
                block, target, holdings[model], cost_rate
            )
            paths[model].loc[daily.index] = daily
            holdings[model] = ending

            for j, asset in enumerate(RETURN_COLUMNS):
                target_row[f"{model}_{asset}"] = float(target[j])

            info = period_info[model]
            risk_rows.append({
                "rebalance_date": block.index[0],
                "model": model,
                **info,
                "risky_asset_weight": float(target[:-1].sum()),
                "cash_proxy_weight": float(target[-1]),
            })
            turnover_rows.append({
                "rebalance_date": block.index[0],
                "model": model,
                "one_way_turnover": turnover,
                "estimated_cost_bps": turnover * base_cfg.transaction_cost_bps,
                "transaction_cost_bps_assumption": base_cfg.transaction_cost_bps,
            })
            vol_rows.append({
                "rebalance_date": block.index[0],
                "model": model,
                "target_volatility": info["target_volatility"],
                "forecast_vol_before": info["forecast_vol_before"],
                "forecast_vol_after": info["forecast_vol_after"],
                "next_block_realized_volatility": (
                    float(daily.std(ddof=1) * np.sqrt(252.0))
                    if len(daily) > 1 else np.nan
                ),
                "next_block_observations": len(daily),
            })

        target_rows.append(target_row)

        if (period_idx + 1) % 150 == 0:
            print(f"  processed {period_idx + 1}/{len(unique_periods)} weeks")

    if evaluation_start is None:
        raise RuntimeError(
            "Evaluation did not start. Check input history and alpha lookback."
        )

    daily = pd.DataFrame({
        name: series.loc[evaluation_start:].dropna()
        for name, series in paths.items()
    }).dropna(how="any")
    if daily.empty:
        raise RuntimeError("No common daily evaluation returns were produced.")

    metric_rows = []
    turnover_df = pd.DataFrame(turnover_rows)
    for model in model_names:
        row = {"model": model, **calc_metrics(daily[model])}
        turns = turnover_df.loc[
            (turnover_df["model"] == model)
            & (turnover_df["rebalance_date"] >= evaluation_start),
            "one_way_turnover",
        ]
        row["mean_weekly_turnover"] = float(turns.mean()) if len(turns) else np.nan
        row["total_one_way_turnover"] = float(turns.sum()) if len(turns) else np.nan
        row["estimated_cost_bps_sum"] = (
            float(turns.sum() * base_cfg.transaction_cost_bps)
            if len(turns) else np.nan
        )
        metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows).set_index("model")
    wealth = (1.0 + daily).cumprod()
    # Include initial wealth=1.0 when calculating drawdowns.
    wealth_values = wealth.to_numpy(dtype=float)
    running_peak = np.maximum.accumulate(
        np.vstack([np.ones((1, wealth_values.shape[1])), wealth_values]),
        axis=0,
    )[1:]
    drawdown = pd.DataFrame(
        wealth_values / running_peak - 1.0,
        index=wealth.index,
        columns=wealth.columns,
    )
    relative = wealth.div(wealth["M0_UMIX_eta_0.10"], axis=0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    returns.to_csv(OUTPUT_DIR / "experiment10_input_returns.csv")
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv")
    daily.to_csv(OUTPUT_DIR / "daily_returns.csv")
    wealth.to_csv(OUTPUT_DIR / "wealth_paths.csv")
    drawdown.to_csv(OUTPUT_DIR / "drawdown_series.csv")
    relative.to_csv(OUTPUT_DIR / "relative_wealth_vs_M0.csv")
    pd.DataFrame(target_rows).set_index("rebalance_date").to_csv(
        OUTPUT_DIR / "target_weights.csv"
    )
    pd.DataFrame(risk_rows).to_csv(
        OUTPUT_DIR / "risk_exposure.csv", index=False
    )
    pd.DataFrame(vol_rows).to_csv(
        OUTPUT_DIR / "volatility_diagnostics.csv", index=False
    )
    turnover_df.to_csv(OUTPUT_DIR / "turnover_costs.csv", index=False)

    bootstrap = paired_block_bootstrap(daily)
    bootstrap.to_csv(
        OUTPUT_DIR / "paired_block_bootstrap.csv", index=False
    )

    # Plots
    fig, ax = plt.subplots(figsize=(14, 7))
    for model in model_names:
        ax.plot(wealth.index, wealth[model], label=model)
    ax.set_title("UMIX Exp10 — Dynamic Risk Management")
    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of $1")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "experiment10_wealth.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 6))
    for model in model_names:
        ax.plot(drawdown.index, drawdown[model], label=model)
    ax.set_title("UMIX Exp10 — Drawdown Comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "experiment10_drawdown.png", dpi=160)
    plt.close(fig)

    vol_df = pd.DataFrame(vol_rows)
    fig, ax = plt.subplots(figsize=(14, 6))
    for model in model_names:
        subset = vol_df[vol_df["model"] == model]
        col = (
            "forecast_vol_before"
            if model == "M0_UMIX_eta_0.10"
            else "forecast_vol_after"
        )
        ax.plot(subset["rebalance_date"], subset[col], label=model)
    ax.set_title("UMIX Exp10 — Forecast Volatility")
    ax.set_xlabel("Rebalance date")
    ax.set_ylabel("Annualized volatility")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "experiment10_forecast_volatility.png", dpi=160)
    plt.close(fig)

    print("\n" + "=" * 88)
    print("UMIX EXPERIMENT 10 — RESULTS")
    print("=" * 88)
    print(f"Input period      : {returns.index.min().date()} -> {returns.index.max().date()}")
    print(f"Evaluation period : {daily.index.min().date()} -> {daily.index.max().date()}")
    print(f"Evaluation days   : {len(daily):,}")
    print(f"Transaction cost  : {base_cfg.transaction_cost_bps:.1f} bps")
    columns = [
        "cagr", "annualized_volatility", "sharpe_0rf", "sortino_0rf",
        "max_drawdown", "cvar_95", "calmar_ratio", "ulcer_index",
        "mean_weekly_turnover",
    ]
    print("\n[MODEL METRICS]")
    print(metrics[columns].to_string(float_format=lambda x: f"{x:,.4f}"))
    print("\n[PAIRED BLOCK BOOTSTRAP]")
    print(bootstrap.to_string(index=False))
    print("\n[OUTPUT FILES]")
    for file in sorted(OUTPUT_DIR.iterdir()):
        print(f" - {file}")


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    print("=" * 88)
    print("UMIX EXPERIMENT 10 — DYNAMIC RISK MANAGEMENT")
    print("=" * 88)
    print(f"Price input: {PRICE_FILE.resolve()}")
    returns = load_returns()
    print(f"Data period : {returns.index.min().date()} -> {returns.index.max().date()}")
    print(f"Observations: {len(returns):,}")
    print(f"Assets      : {list(returns.columns)}")
    run_backtest(returns)


if __name__ == "__main__":
    main()
