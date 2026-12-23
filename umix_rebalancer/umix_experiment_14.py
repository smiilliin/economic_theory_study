from __future__ import annotations

"""UMIX Experiment 14 — Hysteresis Mechanism Re-design

Primary question:
    Under an equivalent realized-risk budget, does hysteresis reduce
    recurring turnover and transaction costs relative to a static risk cap?

Design:
    - Reuses the representative Exp05 UMIX target engine and Exp10 risk model.
    - Calibration/OOS split: chronological 60% / 40% of common evaluation days.
    - M2: Exp10 static 12% volatility cap.
    - M6: calibration-selected static volatility cap from a pre-specified grid.
    - M7: calibration-selected hysteresis policy from 20 pre-specified policies.
    - M6 and M7 must satisfy the same risk-equivalence constraints vs M2:
        RV63 mean and RV63 p95 within +/-5% of M2;
        CVaR95 absolute loss no more than 5% worse than M2.
    - M6 is selected by closest calibration risk profile to M2 (not turnover).
    - M7 is selected by minimum recurring weekly one-way turnover among feasible
      hysteresis policies.
    - All parameters are frozen before OOS. No OOS-based reselection.

Run from project root:
    python umix_experiment_14.py

Required files:
    umix_experiment_05.py
    umix_experiment_10.py
    umix_exp02_adjusted_prices.csv
"""

from dataclasses import dataclass
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import umix_experiment_05 as exp05
import umix_experiment_10 as exp10


OUTPUT_DIR = Path("umix_exp14_results")
RETURN_COLUMNS = exp10.RETURN_COLUMNS
CASH_INDEX = len(RETURN_COLUMNS) - 1
RISKY_INDEX = np.arange(CASH_INDEX)

M0 = "M0_UMIX_eta_0.10"
M2 = "M2_VolTarget_12pct"
M6_PREFIX = "M6_StaticCap_"
M7_PREFIX = "M7_ThresholdHysteresis_"
M8_PREFIX = "M8_RiskTargetDeadband_"

ENTRY_VOL = 0.12
EXIT_LEVELS = (0.115, 0.1175, 0.1190, 0.1195)
RECOVERY_SPEEDS = (0.50, 1.00)
DEADBAND_LEVELS = (0.005, 0.010, 0.020, 0.040)
STATIC_TARGETS = tuple(np.round(np.arange(0.08, 0.16001, 0.0025), 5))
CALIBRATION_FRACTION = 0.60
RISK_TOLERANCE = 0.05
BOOTSTRAP_REPETITIONS = 5000
BOOTSTRAP_BLOCK_LENGTHS = (10, 20, 40)
RANDOM_SEED = 20261226
MIN_SEGMENT_DAYS = 126


@dataclass(frozen=True)
class HysteresisPolicy:
    name: str
    exit_vol: float
    recovery_speed: float
    family: str = "threshold"
    deadband: float = 0.0


def build_hysteresis_policies() -> list[HysteresisPolicy]:
    threshold = [
        HysteresisPolicy(
            f"{M7_PREFIX}exit_{exit_vol * 100:.2f}_rho_{rho:.2f}",
            exit_vol, rho, "threshold", 0.0,
        )
        for exit_vol in EXIT_LEVELS for rho in RECOVERY_SPEEDS
    ]
    deadband = [
        HysteresisPolicy(
            f"{M8_PREFIX}delta_{delta:.3f}_rho_{rho:.2f}",
            float("nan"), rho, "deadband", delta,
        )
        for delta in DEADBAND_LEVELS for rho in RECOVERY_SPEEDS
    ]
    return threshold + deadband


def update_deadband_state(
    state: dict[str, float | str], static_cap_k: float,
    deadband: float, recovery_speed: float,
) -> tuple[float, str]:
    """Track M2 risk scale; de-risk immediately and suppress small recovery trades."""
    k_prev = float(state["k"])
    target_k = float(np.clip(static_cap_k, 0.0, 1.0))
    rho = float(np.clip(recovery_speed, 0.0, 1.0))
    delta = max(0.0, float(deadband))
    if target_k < k_prev:
        k = target_k
        mode = "de_risk"
    elif target_k - k_prev <= delta:
        k = k_prev
        mode = "deadband_hold"
    else:
        k = k_prev + rho * (target_k - k_prev)
        mode = "recovery_track"
    k = float(np.clip(k, 0.0, 1.0))
    state["k"] = k
    state["mode"] = mode
    return k, mode


def static_model_name(target_vol: float) -> str:
    return f"{M6_PREFIX}{target_vol * 100:.2f}pct"


def scale_risky_exposure(base_weights: np.ndarray, k: float) -> np.ndarray:
    w = np.asarray(base_weights, dtype=float).copy()
    w[RISKY_INDEX] *= float(np.clip(k, 0.0, 1.0))
    w[CASH_INDEX] = 1.0 - float(w[RISKY_INDEX].sum())
    w = np.maximum(w, 0.0)
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Invalid weights after risk scaling.")
    return w / total


def update_hysteresis_state(
    state: dict[str, float | str],
    forecast_vol: float,
    static_cap_k: float,
    exit_vol: float,
    recovery_speed: float,
) -> tuple[float, str]:
    """Causal state transition; immediate de-risking, gradual recovery."""
    mode = str(state["mode"])
    k_prev = float(state["k"])
    cap_k = float(np.clip(static_cap_k, 0.0, 1.0))
    rho = float(np.clip(recovery_speed, 0.0, 1.0))

    if mode == "normal":
        if forecast_vol > ENTRY_VOL:
            mode, k = "protected", min(k_prev, cap_k)
        else:
            k = 1.0
    elif mode == "protected":
        if forecast_vol > ENTRY_VOL:
            k = min(k_prev, cap_k)
        elif forecast_vol < exit_vol:
            mode = "recovery"
            k = k_prev + rho * (1.0 - k_prev)
        else:
            k = min(k_prev, cap_k)
    elif mode == "recovery":
        if forecast_vol > ENTRY_VOL:
            mode, k = "protected", min(k_prev, cap_k)
        else:
            k = k_prev + rho * (1.0 - k_prev)
    else:
        raise ValueError(f"Unknown hysteresis state: {mode}")

    k = float(np.clip(k, 0.0, 1.0))
    state["mode"], state["k"] = mode, k
    return k, mode


def realized_volatility(returns: pd.Series, window: int) -> pd.Series:
    return returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(252.0)


def risk_statistics(daily: pd.Series, rv63_values: pd.Series) -> dict[str, float]:
    rv = rv63_values.dropna()
    metrics = exp10.calc_metrics(daily)
    return {
        "rv63_mean": float(rv.mean()) if len(rv) else np.nan,
        "rv63_p95": float(rv.quantile(0.95)) if len(rv) else np.nan,
        "cvar_95": float(metrics.get("cvar_95", np.nan)),
        "cagr": float(metrics.get("cagr", np.nan)),
        "sharpe_0rf": float(metrics.get("sharpe_0rf", np.nan)),
        "annualized_volatility": float(metrics.get("annualized_volatility", np.nan)),
        "max_drawdown": float(metrics.get("max_drawdown", np.nan)),
        "sortino_0rf": float(metrics.get("sortino_0rf", np.nan)),
        "ulcer_index": float(metrics.get("ulcer_index", np.nan)),
    }


def turnover_summary(
    turnover: pd.DataFrame,
    model: str,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> dict[str, float]:
    x = turnover.loc[turnover["model"].eq(model)].copy()
    if start is not None:
        x = x.loc[x["rebalance_date"] >= start]
    if end is not None:
        x = x.loc[x["rebalance_date"] <= end]
    x = x.sort_values("rebalance_date")
    if x.empty:
        return {
            "initial_deployment_turnover": np.nan,
            "mean_recurring_weekly_turnover": np.nan,
            "total_recurring_one_way_turnover": np.nan,
            "recurring_cost_bps": np.nan,
        }
    recurring = x.iloc[1:]["one_way_turnover"].astype(float)
    cost_bps = exp05.Config().transaction_cost_bps
    return {
        "initial_deployment_turnover": float(x.iloc[0]["one_way_turnover"]),
        "mean_recurring_weekly_turnover": float(recurring.mean()) if len(recurring) else 0.0,
        "total_recurring_one_way_turnover": float(recurring.sum()),
        "recurring_cost_bps": float(recurring.sum() * cost_bps),
    }


def risk_match_diagnostics(
    candidate: dict[str, float], reference: dict[str, float]
) -> dict[str, float | bool]:
    """Two-sided matching for RV mean/p95; one-sided protection for CVaR loss."""
    tol = RISK_TOLERANCE
    limits = {
        "rv63_mean_lower": reference["rv63_mean"] * (1.0 - tol),
        "rv63_mean_upper": reference["rv63_mean"] * (1.0 + tol),
        "rv63_p95_lower": reference["rv63_p95"] * (1.0 - tol),
        "rv63_p95_upper": reference["rv63_p95"] * (1.0 + tol),
        "cvar95_abs_upper": abs(reference["cvar_95"]) * (1.0 + tol),
    }
    cvar_abs = abs(candidate["cvar_95"])
    checks = {
        "rv63_mean_pass": limits["rv63_mean_lower"] <= candidate["rv63_mean"] <= limits["rv63_mean_upper"],
        "rv63_p95_pass": limits["rv63_p95_lower"] <= candidate["rv63_p95"] <= limits["rv63_p95_upper"],
        "cvar95_pass": cvar_abs <= limits["cvar95_abs_upper"],
    }
    ratios = [
        candidate["rv63_mean"] / reference["rv63_mean"],
        candidate["rv63_p95"] / reference["rv63_p95"],
        cvar_abs / abs(reference["cvar_95"]),
    ]
    deviations = [abs(ratios[0] - 1.0), abs(ratios[1] - 1.0), max(0.0, ratios[2] - 1.0)]
    violations = [
        max(0.0, limits["rv63_mean_lower"] / candidate["rv63_mean"] - 1.0,
            candidate["rv63_mean"] / limits["rv63_mean_upper"] - 1.0),
        max(0.0, limits["rv63_p95_lower"] / candidate["rv63_p95"] - 1.0,
            candidate["rv63_p95"] / limits["rv63_p95_upper"] - 1.0),
        max(0.0, cvar_abs / limits["cvar95_abs_upper"] - 1.0),
    ]
    return {
        **checks,
        "risk_match_pass": bool(all(checks.values())),
        "risk_match_violation_score": float(sum(violations)),
        "risk_profile_distance": float(np.sqrt(np.mean(np.square(deviations)))),
        **limits,
        "rv63_mean_ratio_to_m2": float(ratios[0]),
        "rv63_p95_ratio_to_m2": float(ratios[1]),
        "cvar95_abs_ratio_to_m2": float(ratios[2]),
    }


def moving_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    block = max(1, min(int(block), int(n)))
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def paired_bootstrap(oos: pd.DataFrame) -> pd.DataFrame:
    """Paired moving-block bootstrap for pre-specified model contrasts."""
    comparisons = (("M7", "M6"), ("M7", "M2"), ("M6", "M2"))
    metrics = ("cagr", "sharpe_0rf", "annualized_volatility", "max_drawdown", "cvar_95")
    rows: list[dict[str, object]] = []
    for left, right in comparisons:
        if left not in oos.columns or right not in oos.columns:
            continue
        pair = oos[[left, right]].dropna()
        n = len(pair)
        for block in BOOTSTRAP_BLOCK_LENGTHS:
            if n < 2 * block:
                continue
            rng = np.random.default_rng(RANDOM_SEED + block + sum(map(ord, left + right)))
            observed_l = exp10.calc_metrics(pair[left])
            observed_r = exp10.calc_metrics(pair[right])
            draws = {metric: [] for metric in metrics}
            for _ in range(BOOTSTRAP_REPETITIONS):
                idx = moving_block_indices(n, block, rng)
                ml = exp10.calc_metrics(pair[left].to_numpy()[idx])
                mr = exp10.calc_metrics(pair[right].to_numpy()[idx])
                for metric in metrics:
                    draws[metric].append(ml[metric] - mr[metric])
            for metric, values in draws.items():
                arr = np.asarray(values, dtype=float)
                arr = arr[np.isfinite(arr)]
                if not len(arr):
                    continue
                lo, hi = np.quantile(arr, [0.025, 0.975])
                rows.append({
                    "comparison": f"{left}_minus_{right}",
                    "metric": metric,
                    "observed_difference": float(observed_l[metric] - observed_r[metric]),
                    "ci_2_5": float(lo),
                    "ci_97_5": float(hi),
                    "bootstrap_probability_difference_le_zero": float(np.mean(arr <= 0.0)),
                    "bootstrap_repetitions": int(len(arr)),
                    "block_length_days": int(block),
                })
    return pd.DataFrame(rows)



def paired_turnover_bootstrap(turnover: pd.DataFrame, oos_start: pd.Timestamp) -> pd.DataFrame:
    """Paired moving-block bootstrap of recurring weekly one-way turnover."""
    if "SELECTED_M6_FOR_BOOTSTRAP" not in globals() or "SELECTED_M7_FOR_BOOTSTRAP" not in globals():
        return pd.DataFrame()
    subset = turnover.loc[
        turnover["model"].isin([SELECTED_M6_FOR_BOOTSTRAP, SELECTED_M7_FOR_BOOTSTRAP])
        & (turnover["rebalance_date"] >= oos_start)
    ].copy()
    pivot = subset.pivot(index="rebalance_date", columns="model", values="one_way_turnover")
    pivot = pivot.sort_index().dropna()
    # The first OOS rebalance is a boundary deployment, not recurring turnover.
    if len(pivot) > 0:
        pivot = pivot.iloc[1:]
    if len(pivot) < 2:
        return pd.DataFrame()
    left = pivot[SELECTED_M7_FOR_BOOTSTRAP].to_numpy(dtype=float)
    right = pivot[SELECTED_M6_FOR_BOOTSTRAP].to_numpy(dtype=float)
    diff = left - right
    rows = []
    for block in BOOTSTRAP_BLOCK_LENGTHS:
        if len(diff) < 2 * block:
            continue
        rng = np.random.default_rng(RANDOM_SEED + block + 1400)
        draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=float)
        for i in range(BOOTSTRAP_REPETITIONS):
            idx = moving_block_indices(len(diff), block, rng)
            draws[i] = float(np.mean(diff[idx]))
        lo, hi = np.quantile(draws, [0.025, 0.975])
        rows.append({
            "comparison": "M7_minus_M6_mean_weekly_turnover",
            "observed_difference": float(np.mean(diff)),
            "ci_2_5": float(lo), "ci_97_5": float(hi),
            "bootstrap_probability_difference_lt_zero": float(np.mean(draws < 0.0)),
            "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
            "block_length_weeks": int(block),
            "paired_weeks": int(len(diff)),
        })
    return pd.DataFrame(rows)



def _make_base_target(
    history: pd.DataFrame,
    block_returns: pd.DataFrame,
    period_idx: int,
    base_cfg,
    shadow_paths: dict[float, pd.Series],
    shadow_holdings: dict[float, np.ndarray],
    rolling_alpha: float,
    last_alpha_update_count: int | None,
    cost_rate: float,
) -> tuple[np.ndarray | None, float, int | None]:
    pack = exp05.make_scenario_pack(history, base_cfg, period_idx)
    if pack is None:
        return None, rolling_alpha, last_alpha_update_count
    growth, sample_weights, candidates = pack
    prior_dates = shadow_paths[0.0].dropna().index
    enough_alpha = len(prior_dates) >= base_cfg.alpha_lookback_days
    update_due = enough_alpha and (
        last_alpha_update_count is None
        or len(prior_dates) - last_alpha_update_count >= base_cfg.alpha_update_interval
    )
    if update_due:
        rolling_alpha = exp05.shadow_alpha_selection(shadow_paths, prior_dates, base_cfg)
        last_alpha_update_count = len(prior_dates)

    # Shadow paths are updated only after alpha selection from prior observations.
    for alpha in [float(a) for a in exp05.ALPHA_GRID]:
        shadow_target, _, _, _ = exp05.choose_target(
            growth, sample_weights, candidates, alpha,
            shadow_holdings[alpha], base_cfg, net_of_cost=False,
        )
        shadow_daily, shadow_end, _ = exp05.execute_week(
            block_returns, shadow_target, shadow_holdings[alpha], cost_rate,
        )
        shadow_paths[alpha].loc[shadow_daily.index] = shadow_daily
        shadow_holdings[alpha] = shadow_end

    if not enough_alpha:
        return None, rolling_alpha, last_alpha_update_count
    return (growth, sample_weights, candidates), rolling_alpha, last_alpha_update_count


def run_backtest(returns: pd.DataFrame) -> None:
    returns = exp10.normalize_index(returns).dropna()[RETURN_COLUMNS]
    periods = returns.index.to_period("W-SUN")
    unique_periods = periods.unique()
    base_cfg = exp05.Config()
    cost_rate = base_cfg.transaction_cost_bps / 10000.0
    policies = build_hysteresis_policies()
    static_names = {target: static_model_name(target) for target in STATIC_TARGETS}
    model_names = [M0, M2] + list(static_names.values()) + [p.name for p in policies]

    paths = {name: pd.Series(np.nan, index=returns.index, dtype=float) for name in model_names}
    holdings = {name: np.zeros(len(RETURN_COLUMNS), dtype=float) for name in model_names}
    policy_states = {p.name: {"mode": "normal", "k": 1.0} for p in policies}

    alpha_grid = [float(a) for a in exp05.ALPHA_GRID]
    shadow_paths = {a: pd.Series(np.nan, index=returns.index, dtype=float) for a in alpha_grid}
    shadow_holdings = {a: np.zeros(len(RETURN_COLUMNS), dtype=float) for a in alpha_grid}
    rolling_alpha = float(exp05.FIXED_ALPHA)
    last_alpha_update_count: int | None = None
    evaluation_start: pd.Timestamp | None = None

    target_rows: list[dict[str, object]] = []
    risk_rows: list[dict[str, object]] = []
    turnover_rows: list[dict[str, object]] = []
    print("[RUN] UMIX Exp14: threshold hysteresis vs risk-target deadband")
    print(f"[CONFIG] {len(static_names)} static candidates | {len(policies)} hysteresis candidates | "
          f"calibration={CALIBRATION_FRACTION:.0%} | risk tolerance=±{RISK_TOLERANCE:.0%}")

    for period_idx, period in enumerate(unique_periods):
        block = returns.loc[periods == period]
        history = returns.loc[returns.index < period.start_time]
        if len(history) < max(base_cfg.min_history_days, base_cfg.horizon_days,
                              exp10.CFG.risk_min_history_days):
            continue

        packed, rolling_alpha, last_alpha_update_count = _make_base_target(
            history, block, period_idx, base_cfg, shadow_paths, shadow_holdings,
            rolling_alpha, last_alpha_update_count, cost_rate,
        )
        if packed is None:
            continue
        growth, sample_weights, candidates = packed
        if evaluation_start is None:
            evaluation_start = block.index[0]

        base_holdings = holdings[M0]
        selected, _, _, _ = exp05.choose_target(
            growth, sample_weights, candidates, rolling_alpha,
            base_holdings, base_cfg, net_of_cost=False,
        )
        base_target = (1.0 - exp10.CFG.base_eta) * base_holdings + exp10.CFG.base_eta * selected
        base_target = np.maximum(base_target, 0.0)
        base_target /= base_target.sum()

        covariance = exp10.ewma_covariance(history)
        forecast_before = exp10.forecast_vol(base_target, covariance)
        m2_target, m2_k, _, m2_after = exp10.apply_volatility_overlay(base_target, covariance, 0.12)

        period_targets: dict[str, np.ndarray] = {M0: base_target.copy(), M2: m2_target}
        period_info: dict[str, dict[str, object]] = {
            M0: {"risk_scale_k": 1.0, "forecast_vol_before": forecast_before,
                 "forecast_vol_after": forecast_before, "policy_mode": "baseline"},
            M2: {"risk_scale_k": m2_k, "forecast_vol_before": forecast_before,
                 "forecast_vol_after": m2_after, "policy_mode": "static_12pct"},
        }

        for target_vol, model in static_names.items():
            target, k, _, after = exp10.apply_volatility_overlay(base_target, covariance, target_vol)
            period_targets[model] = target
            period_info[model] = {"risk_scale_k": k, "forecast_vol_before": forecast_before,
                                  "forecast_vol_after": after, "policy_mode": "static_cap",
                                  "static_target_vol": target_vol}

        for policy in policies:
            if policy.family == "threshold":
                k, mode = update_hysteresis_state(
                    policy_states[policy.name], forecast_before, m2_k,
                    policy.exit_vol, policy.recovery_speed,
                )
            else:
                k, mode = update_deadband_state(
                    policy_states[policy.name], m2_k,
                    policy.deadband, policy.recovery_speed,
                )
            target = scale_risky_exposure(base_target, k)
            period_targets[policy.name] = target
            period_info[policy.name] = {
                "risk_scale_k": k, "forecast_vol_before": forecast_before,
                "forecast_vol_after": exp10.forecast_vol(target, covariance),
                "policy_mode": mode, "policy_family": policy.family,
                "exit_vol": policy.exit_vol, "deadband": policy.deadband,
                "recovery_speed": policy.recovery_speed,
            }

        target_row: dict[str, object] = {
            "rebalance_date": block.index[0], "selected_alpha": rolling_alpha,
            "forecast_vol_before": forecast_before, "m2_static_cap_k": m2_k,
        }
        for j, asset in enumerate(RETURN_COLUMNS):
            target_row[f"BASE_{asset}"] = float(base_target[j])

        for model in model_names:
            target = period_targets[model]
            daily, ending, turnover_value = exp05.execute_week(
                block, target, holdings[model], cost_rate,
            )
            paths[model].loc[daily.index] = daily
            holdings[model] = ending
            for j, asset in enumerate(RETURN_COLUMNS):
                target_row[f"{model}_{asset}"] = float(target[j])
            info = period_info[model]
            risk_rows.append({
                "rebalance_date": block.index[0], "model": model, **info,
                "risky_asset_weight": float(target[RISKY_INDEX].sum()),
                "cash_proxy_weight": float(target[CASH_INDEX]),
                "protected_state": info.get("policy_mode") == "protected",
                "recovery_state": info.get("policy_mode") == "recovery",
            })
            turnover_rows.append({
                "rebalance_date": block.index[0], "model": model,
                "one_way_turnover": float(turnover_value),
                "estimated_cost_bps": float(turnover_value * base_cfg.transaction_cost_bps),
                "transaction_cost_bps_assumption": base_cfg.transaction_cost_bps,
            })
        target_rows.append(target_row)
        if (period_idx + 1) % 150 == 0:
            print(f"  processed {period_idx + 1}/{len(unique_periods)} weekly periods")

    if evaluation_start is None:
        raise RuntimeError("Evaluation did not start; verify warm-up and alpha lookback settings.")

    daily_all = pd.DataFrame({
        name: series.loc[evaluation_start:].dropna() for name, series in paths.items()
    }).dropna(how="any")
    if daily_all.empty or len(daily_all) < 2 * MIN_SEGMENT_DAYS:
        raise RuntimeError(f"Insufficient common evaluation returns: {len(daily_all)} days.")

    split_idx = int(np.floor(len(daily_all) * CALIBRATION_FRACTION))
    calibration, oos = daily_all.iloc[:split_idx], daily_all.iloc[split_idx:]
    if len(calibration) < MIN_SEGMENT_DAYS or len(oos) < MIN_SEGMENT_DAYS:
        raise RuntimeError("Calibration and OOS must each contain at least 126 days.")
    calibration_end, oos_start = calibration.index[-1], oos.index[0]

    turnover = pd.DataFrame(turnover_rows)
    exposure = pd.DataFrame(risk_rows)
    # Rolling RV63 is causal: each date uses only that date and prior observations.
    rv63_paths = {model: realized_volatility(daily_all[model], 63) for model in daily_all.columns}
    m2_cal = risk_statistics(calibration[M2], rv63_paths[M2].reindex(calibration.index))
    m2_turn_cal = turnover_summary(turnover, M2, end=calibration_end)

    # Static comparator is selected independently against M2, regardless of
    # whether any hysteresis candidate is feasible.
    static_rows: list[dict[str, object]] = []
    for target_vol, model in static_names.items():
        stats = risk_statistics(calibration[model], rv63_paths[model].reindex(calibration.index))
        turns = turnover_summary(turnover, model, end=calibration_end)
        match = risk_match_diagnostics(stats, m2_cal)
        static_rows.append({"model": model, "static_target_vol": target_vol,
                            **stats, **turns, **match})
    static_selection = pd.DataFrame(static_rows)
    static_feasible = static_selection.loc[static_selection["risk_match_pass"]].copy()
    if not static_feasible.empty:
        static_feasible = static_feasible.sort_values(
            ["risk_profile_distance", "static_target_vol"], ascending=[True, True]
        )
        m6_row = static_feasible.iloc[0]
        m6_model: str | None = str(m6_row["model"])
        m6_status = "FEASIBLE_STATIC_MATCHED_TO_M2"
    else:
        m6_row, m6_model = None, None
        m6_status = "NO_FEASIBLE_STATIC_COMPARATOR"

    # Evaluate both hysteresis families against the same M2 calibration budget.
    hyst_rows: list[dict[str, object]] = []
    for policy in policies:
        stats = risk_statistics(calibration[policy.name], rv63_paths[policy.name].reindex(calibration.index))
        turns = turnover_summary(turnover, policy.name, end=calibration_end)
        match = risk_match_diagnostics(stats, m2_cal)
        hyst_rows.append({"model": policy.name, "policy_family": policy.family,
                          "exit_vol": policy.exit_vol, "deadband": policy.deadband,
                          "recovery_speed": policy.recovery_speed,
                          **stats, **turns, **match,
                          "m2_mean_recurring_weekly_turnover": m2_turn_cal["mean_recurring_weekly_turnover"]})
    hysteresis_selection = pd.DataFrame(hyst_rows)
    hyst_feasible = hysteresis_selection.loc[hysteresis_selection["risk_match_pass"]].copy()

    # Primary M6/M7 comparator: search all M2-feasible static candidates,
    # then choose the lowest-turnover hysteresis candidate that has at least
    # one pairwise risk-matched static comparator. M6 remains independently
    # selected above if no pair exists.
    selected_pair = None
    selected_pair_static = None
    pair_rows = []
    if not hyst_feasible.empty and not static_feasible.empty:
        metric_keys = ("rv63_mean", "rv63_p95", "cvar_95", "cagr", "sharpe_0rf",
                       "annualized_volatility", "max_drawdown", "sortino_0rf", "ulcer_index")
        for _, candidate in hyst_feasible.iterrows():
            hstats = {key: float(candidate[key]) for key in metric_keys}
            for _, static_candidate in static_feasible.iterrows():
                sstats = {key: float(static_candidate[key]) for key in metric_keys}
                pair_match = risk_match_diagnostics(hstats, sstats)
                if pair_match["risk_match_pass"]:
                    pair_rows.append({
                        **candidate.to_dict(),
                        "risk_profile_distance_to_static": pair_match["risk_profile_distance"],
                        "matched_static_model": str(static_candidate["model"]),
                        "matched_static_target_vol": float(static_candidate["static_target_vol"]),
                    })
        if pair_rows:
            pair_frame = pd.DataFrame(pair_rows).sort_values(
                ["mean_recurring_weekly_turnover", "recurring_cost_bps",
                 "risk_profile_distance_to_static"], ascending=[True, True, True]
            )
            selected_pair = pair_frame.iloc[0]
            selected_pair_static = str(selected_pair["matched_static_model"])
            m6_model = selected_pair_static
            m6_row = static_selection.loc[static_selection["model"].eq(m6_model)].iloc[0]
            m6_status = "FEASIBLE_STATIC_PAIRWISE_RISK_MATCHED_TO_HYSTERESIS"

    if selected_pair is not None:
        m7_row = selected_pair
        m7_model = str(m7_row["model"])
        m7_status = "FEASIBLE_RISK_MATCHED_HYSTERESIS_SELECTED"
    else:
        m7_row, m7_model = None, None
        m7_status = "NO_FEASIBLE_PAIRWISE_RISK_MATCHED_HYSTERESIS"

    static_selection["risk_match_to_m7_pass"] = False
    static_selection["risk_profile_distance_to_m7"] = np.nan
    if m7_model:
        m7_stats = {key: float(m7_row[key]) for key in
                    ("rv63_mean", "rv63_p95", "cvar_95", "cagr", "sharpe_0rf",
                     "annualized_volatility", "max_drawdown", "sortino_0rf", "ulcer_index")}
        for idx, row in static_selection.iterrows():
            sstats = {key: float(row[key]) for key in m7_stats}
            match = risk_match_diagnostics(sstats, m7_stats)
            static_selection.loc[idx, "risk_match_to_m7_pass"] = bool(match["risk_match_pass"])
            static_selection.loc[idx, "risk_profile_distance_to_m7"] = float(match["risk_profile_distance"])

    selected_models = [M2]
    if m6_model:
        selected_models.append(m6_model)
    if m7_model:
        selected_models.append(m7_model)
    oos_rows: list[dict[str, object]] = []
    oos_turn_rows: list[dict[str, object]] = []
    for model in selected_models:
        stats = risk_statistics(oos[model], rv63_paths[model].reindex(oos.index))
        x = turnover.loc[(turnover["model"] == model) & (turnover["rebalance_date"] >= oos_start)].sort_values("rebalance_date")
        initial = float(x.iloc[0]["one_way_turnover"]) if len(x) else np.nan
        recurring = x.iloc[1:]["one_way_turnover"].astype(float) if len(x) > 1 else pd.Series(dtype=float)
        turn_stats = {
            "oos_initial_boundary_turnover": initial,
            "oos_mean_recurring_weekly_turnover": float(recurring.mean()) if len(recurring) else 0.0,
            "oos_total_recurring_one_way_turnover": float(recurring.sum()),
            "oos_recurring_cost_bps": float(recurring.sum() * base_cfg.transaction_cost_bps),
        }
        oos_rows.append({"model": model, **stats, **turn_stats})
        oos_turn_rows.append({"model": model, **turn_stats})
    oos_metrics = pd.DataFrame(oos_rows).set_index("model")

    bootstrap_cols = {"M2": oos[M2]}
    if m6_model:
        bootstrap_cols["M6"] = oos[m6_model]
    if m7_model:
        bootstrap_cols["M7"] = oos[m7_model]
    bootstrap = paired_bootstrap(pd.DataFrame(bootstrap_cols))
    global SELECTED_M6_FOR_BOOTSTRAP, SELECTED_M7_FOR_BOOTSTRAP
    SELECTED_M6_FOR_BOOTSTRAP = m6_model
    SELECTED_M7_FOR_BOOTSTRAP = m7_model
    turnover_bootstrap = paired_turnover_bootstrap(turnover, oos_start) if m6_model and m7_model else pd.DataFrame()

    # OOS risk-match diagnostics are descriptive only; they never change selection.
    oos_m2_risk = risk_statistics(oos[M2], rv63_paths[M2].reindex(oos.index))
    oos_match_rows = []
    for label, model in (("M6", m6_model), ("M7", m7_model)):
        if model:
            stats = risk_statistics(oos[model], rv63_paths[model].reindex(oos.index))
            oos_match_rows.append({"model_label": label, "model": model, **stats,
                                   **risk_match_diagnostics(stats, oos_m2_risk)})
    oos_risk_match = pd.DataFrame(oos_match_rows)

    # Full-period paths and risk/exposure diagnostics are retained for audit.
    final_models = [M0, M2] + ([m6_model] if m6_model else []) + ([m7_model] if m7_model else [])
    full_metrics = pd.DataFrame([
        {"model": model, **risk_statistics(daily_all[model], rv63_paths[model])}
        for model in final_models
    ]).set_index("model")
    selected_daily_cols = [M2] + ([m6_model] if m6_model else []) + ([m7_model] if m7_model else [])
    selected_oos_daily = oos[selected_daily_cols].copy()
    rv_table = pd.DataFrame({f"{m}_RV63": rv63_paths[m] for m in selected_daily_cols})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    returns.to_csv(OUTPUT_DIR / "experiment13_input_returns.csv")
    daily_all.to_csv(OUTPUT_DIR / "daily_returns_all_candidates.csv")
    calibration.to_csv(OUTPUT_DIR / "daily_returns_calibration_all_candidates.csv")
    selected_oos_daily.to_csv(OUTPUT_DIR / "daily_returns_oos_comparison.csv")
    static_selection.to_csv(OUTPUT_DIR / "calibration_static_selection.csv", index=False)
    hysteresis_selection.to_csv(OUTPUT_DIR / "calibration_hysteresis_selection.csv", index=False)
    oos_metrics.to_csv(OUTPUT_DIR / "oos_model_metrics.csv")
    oos_risk_match.to_csv(OUTPUT_DIR / "oos_risk_match_diagnostics.csv", index=False)
    full_metrics.to_csv(OUTPUT_DIR / "full_period_descriptive_metrics.csv")
    bootstrap.to_csv(OUTPUT_DIR / "oos_paired_block_bootstrap.csv", index=False)
    turnover_bootstrap.to_csv(OUTPUT_DIR / "oos_paired_turnover_bootstrap.csv", index=False)
    turnover.to_csv(OUTPUT_DIR / "turnover_costs.csv", index=False)
    exposure.to_csv(OUTPUT_DIR / "risk_exposure.csv", index=False)
    pd.DataFrame(target_rows).set_index("rebalance_date").to_csv(OUTPUT_DIR / "target_weights.csv")
    rv_table.to_csv(OUTPUT_DIR / "realized_volatility_63.csv")
    pd.DataFrame({"segment": ["calibration"] * len(calibration) + ["out_of_sample"] * len(oos)},
                 index=daily_all.index).to_csv(OUTPUT_DIR / "evaluation_split.csv")

    summary = {
        "experiment": "UMIX_EXP14",
        "m6_selection_status": m6_status,
        "m6_selected_model": m6_model or "NONE",
        "m6_selected_static_target_vol": float(m6_row["static_target_vol"]) if m6_model else np.nan,
        "m7_selection_status": m7_status,
        "m7_selected_model": m7_model or "NONE",
        "m7_selected_exit_vol": float(m7_row["exit_vol"]) if m7_model else np.nan,
        "m7_selected_family": str(m7_row["policy_family"]) if m7_model else "NONE",
        "m7_selected_deadband": float(m7_row["deadband"]) if m7_model else np.nan,
        "m7_selected_recovery_speed": float(m7_row["recovery_speed"]) if m7_model else np.nan,
        "calibration_start": calibration.index[0], "calibration_end": calibration_end,
        "oos_start": oos_start, "oos_end": oos.index[-1],
        "calibration_observations": len(calibration), "oos_observations": len(oos),
        "risk_tolerance_relative": RISK_TOLERANCE,
        "rv63_mean_match": "two_sided",
        "rv63_p95_match": "two_sided",
        "cvar95_match": "upper_bound_only",
        "static_target_grid": ",".join(f"{x:.4f}" for x in STATIC_TARGETS),
        "entry_vol": ENTRY_VOL,
        "exit_levels": ",".join(map(str, EXIT_LEVELS)),
        "deadband_levels": ",".join(map(str, DEADBAND_LEVELS)),
        "recovery_speeds": ",".join(map(str, RECOVERY_SPEEDS)),
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "bootstrap_block_lengths": ",".join(map(str, BOOTSTRAP_BLOCK_LENGTHS)),
    }
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "selected_policy_summary.csv", index=False)

    # Calibration frontier: risk distance vs recurring turnover.
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(static_selection["risk_profile_distance"],
               static_selection["mean_recurring_weekly_turnover"], label="Static candidates", alpha=0.75)
    ax.scatter(hysteresis_selection["risk_profile_distance"],
               hysteresis_selection["mean_recurring_weekly_turnover"], label="Hysteresis candidates", alpha=0.75)
    ax.set_xlabel("Calibration risk-profile distance from M2")
    ax.set_ylabel("Mean recurring weekly one-way turnover")
    ax.set_title("Exp14 — Calibration Risk Match / Turnover Frontier")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "calibration_risk_turnover_frontier.png", dpi=160)
    plt.close(fig)

    if len(selected_oos_daily.columns) > 1:
        wealth = (1.0 + selected_oos_daily).cumprod()
        fig, ax = plt.subplots(figsize=(12, 6))
        for col in wealth.columns:
            ax.plot(wealth.index, wealth[col], label=col)
        ax.set_title("Exp14 — OOS Wealth Comparison")
        ax.set_xlabel("Date")
        ax.set_ylabel("Growth of $1")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "oos_wealth_comparison.png", dpi=160)
        plt.close(fig)

    print("\n" + "=" * 96)
    print("UMIX EXPERIMENT 14 — HYSTERESIS MECHANISM RE-DESIGN")
    print("=" * 96)
    print(f"Evaluation : {daily_all.index.min().date()} -> {daily_all.index.max().date()} ({len(daily_all):,} days)")
    print(f"Calibration: {calibration.index.min().date()} -> {calibration_end.date()} ({len(calibration):,} days)")
    print(f"OOS        : {oos_start.date()} -> {oos.index.max().date()} ({len(oos):,} days)")
    print(f"M6         : {m6_status} | {m6_model}")
    print(f"M7         : {m7_status} | {m7_model}")
    print("\n[STATIC CANDIDATES — TOP 10 BY RISK DISTANCE]")
    print(static_selection.sort_values(["risk_match_pass", "risk_profile_distance"],
                                       ascending=[False, True])[["model", "risk_match_pass", "risk_profile_distance",
                                       "rv63_mean", "rv63_p95", "cvar_95", "mean_recurring_weekly_turnover"]].head(10).to_string(index=False))
    print("\n[HYSTERESIS CANDIDATES — TOP 10 BY TURNOVER]")
    print(hysteresis_selection.sort_values(["risk_match_pass", "mean_recurring_weekly_turnover"],
                                           ascending=[False, True])[["model", "risk_match_pass", "risk_profile_distance",
                                           "rv63_mean", "rv63_p95", "cvar_95", "mean_recurring_weekly_turnover"]].head(10).to_string(index=False))
    print("\n[OOS METRICS]")
    print(oos_metrics.to_string(float_format=lambda x: f"{x:,.4f}"))
    print("\n[OOS RISK MATCH — DESCRIPTIVE ONLY]")
    print(oos_risk_match.to_string(index=False))
    print("\n[PAIRED OOS BLOCK BOOTSTRAP]")
    print(bootstrap.to_string(index=False))
    print("\n[PAIRED OOS TURNOVER BOOTSTRAP]")
    print(turnover_bootstrap.to_string(index=False))
    print(f"\n[OUTPUT] {OUTPUT_DIR.resolve()}")


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    print("=" * 96)
    print("UMIX EXPERIMENT 14 — HYSTERESIS MECHANISM RE-DESIGN")
    print("=" * 96)
    print(f"Price input: {exp10.PRICE_FILE.resolve()}")
    returns = exp10.load_returns()
    print(f"Data period : {returns.index.min().date()} -> {returns.index.max().date()}")
    print(f"Observations: {len(returns):,}")
    print(f"Assets      : {list(returns.columns)}")
    run_backtest(returns)


if __name__ == "__main__":
    main()
