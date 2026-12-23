from __future__ import annotations

"""UMIX Experiment 12 — Risk-Budget-Matched Hysteresis

Research question
-----------------
Can hysteresis reduce recurring turnover and transaction costs versus the
static 12% volatility cap (Exp10 M2), while keeping realized risk and tail risk
within a pre-specified tolerance?

Design
------
1. Reuse Exp05's representative UMIX target-generation and execution engine.
2. Reuse Exp10's point-in-time EWMA covariance and static 12% risk cap.
3. Evaluate 20 hysteresis policies:
       entry threshold = 12%
       exit threshold  = 10%, 10.5%, 11%, 11.5%
       recovery speed  = 10%, 20%, 30%, 50%, 100%
4. Split the common evaluation period chronologically: first 60% calibration,
   final 40% untouched out-of-sample (OOS).
5. Select on calibration only: minimize recurring weekly one-way turnover,
   subject to RV63 mean, RV63 95th percentile and CVaR constraints relative
   to M2. Freeze the selected parameters for OOS.
6. Compare the selected policy with M2 on OOS using paired moving-block
   bootstrap with 10/20/40-day blocks.

Important
---------
- The realized-volatility constraints are calibration selection criteria,
  not live trading signals. The live policy uses only forecast volatility.
- Mean risky weight is reported as a diagnostic, not used as the risk budget.
- Daily returns are already net of transaction costs. Do not deduct costs again.
- Initial deployment turnover is reported separately from recurring turnover.
- If no policy satisfies every calibration risk constraint, the script reports
  that fact and selects the least-violating policy (then lowest turnover) only
  as an exploratory fallback. It is NOT labelled a successful constrained pick.

Run from the project root:
    python umix_experiment_12.py

Required project files:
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


OUTPUT_DIR = Path("umix_exp12_results")
RETURN_COLUMNS = exp10.RETURN_COLUMNS
CASH_INDEX = len(RETURN_COLUMNS) - 1
RISKY_INDEX = np.arange(CASH_INDEX)
BASELINE = "M2_VolTarget_12pct"
ENTRY_VOL = 0.12
EXIT_LEVELS = (0.10, 0.105, 0.11, 0.115)
RECOVERY_SPEEDS = (0.10, 0.20, 0.30, 0.50, 1.00)
CALIBRATION_FRACTION = 0.60
RISK_TOLERANCE = 0.05  # relative tolerance, not percentage points
BOOTSTRAP_REPETITIONS = 5000
BOOTSTRAP_BLOCK_LENGTHS = (10, 20, 40)
RANDOM_SEED = 20261225


@dataclass(frozen=True)
class Policy:
    name: str
    exit_vol: float
    recovery_speed: float


def build_policies() -> list[Policy]:
    policies: list[Policy] = []
    for exit_vol in EXIT_LEVELS:
        for rho in RECOVERY_SPEEDS:
            name = f"Hyst_exit_{exit_vol * 100:.1f}_rho_{rho:.2f}"
            policies.append(Policy(name, exit_vol, rho))
    return policies


def scale_risky_exposure(base_weights: np.ndarray, k: float) -> np.ndarray:
    w = np.asarray(base_weights, dtype=float).copy()
    w[RISKY_INDEX] *= float(np.clip(k, 0.0, 1.0))
    w[CASH_INDEX] = 1.0 - float(w[RISKY_INDEX].sum())
    w = np.maximum(w, 0.0)
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Invalid weights after applying risk exposure scale.")
    return w / total


def update_policy_state(
    state: dict[str, float | str],
    forecast_vol: float,
    static_cap_k: float,
    exit_vol: float,
    rho: float,
) -> tuple[float, str]:
    """Causal hysteresis state transition; de-risk immediately, recover slowly."""
    mode = str(state["mode"])
    k_prev = float(state["k"])
    cap_k = float(np.clip(static_cap_k, 0.0, 1.0))

    if mode == "normal":
        if forecast_vol > ENTRY_VOL:
            mode = "protected"
            k = min(k_prev, cap_k)
        else:
            k = 1.0
    elif mode == "protected":
        if forecast_vol > ENTRY_VOL:
            k = min(k_prev, cap_k)
        elif forecast_vol < exit_vol:
            mode = "recovery"
            k = k_prev + rho * (1.0 - k_prev)
        else:
            # Remain protected in the hysteresis band; do not drift upward.
            k = min(k_prev, cap_k)
    elif mode == "recovery":
        if forecast_vol > ENTRY_VOL:
            mode = "protected"
            k = min(k_prev, cap_k)
        else:
            k = k_prev + rho * (1.0 - k_prev)
    else:
        raise ValueError(f"Unknown policy state: {mode}")

    k = float(np.clip(k, 0.0, 1.0))
    state["mode"] = mode
    state["k"] = k
    return k, mode


def realized_volatility(returns: pd.Series, window: int) -> pd.Series:
    return returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(252.0)


def risk_statistics(
    daily: pd.Series,
    rv63_values: pd.Series | None = None,
) -> dict[str, float]:
    rv63_source = realized_volatility(daily, 63) if rv63_values is None else rv63_values
    rv63 = rv63_source.dropna()
    metrics = exp10.calc_metrics(daily)
    return {
        "rv63_mean": float(rv63.mean()) if len(rv63) else np.nan,
        "rv63_p95": float(rv63.quantile(0.95)) if len(rv63) else np.nan,
        "cvar_95": float(metrics.get("cvar_95", np.nan)),
        "cagr": float(metrics.get("cagr", np.nan)),
        "sharpe_0rf": float(metrics.get("sharpe_0rf", np.nan)),
        "annualized_volatility": float(metrics.get("annualized_volatility", np.nan)),
        "max_drawdown": float(metrics.get("max_drawdown", np.nan)),
        "sortino_0rf": float(metrics.get("sortino_0rf", np.nan)),
    }


def recurring_turnover_stats(turns: pd.DataFrame, model: str, cutoff: pd.Timestamp) -> dict[str, float]:
    subset = turns.loc[
        (turns["model"] == model) & (turns["rebalance_date"] <= cutoff)
    ].sort_values("rebalance_date")
    if subset.empty:
        return {"initial_deployment_turnover": np.nan,
                "mean_recurring_weekly_turnover": np.nan,
                "total_recurring_one_way_turnover": np.nan,
                "recurring_cost_bps": np.nan}
    initial = float(subset.iloc[0]["one_way_turnover"])
    recurring = subset.iloc[1:]["one_way_turnover"].astype(float)
    cost_bps = exp05.Config().transaction_cost_bps
    return {
        "initial_deployment_turnover": initial,
        "mean_recurring_weekly_turnover": float(recurring.mean()) if len(recurring) else 0.0,
        "total_recurring_one_way_turnover": float(recurring.sum()),
        "recurring_cost_bps": float(recurring.sum() * cost_bps),
    }


def constraint_diagnostics(candidate: dict[str, float], reference: dict[str, float]) -> dict[str, float | bool]:
    """Relative risk limits. CVaR is compared by absolute loss magnitude."""
    limits = {
        "rv63_mean": reference["rv63_mean"] * (1.0 + RISK_TOLERANCE),
        "rv63_p95": reference["rv63_p95"] * (1.0 + RISK_TOLERANCE),
        "cvar_95_abs": abs(reference["cvar_95"]) * (1.0 + RISK_TOLERANCE),
    }
    candidate_cvar_abs = abs(candidate["cvar_95"])
    checks = {
        "rv63_mean_pass": candidate["rv63_mean"] <= limits["rv63_mean"],
        "rv63_p95_pass": candidate["rv63_p95"] <= limits["rv63_p95"],
        "cvar_95_pass": candidate_cvar_abs <= limits["cvar_95_abs"],
    }
    violations = [
        max(0.0, candidate["rv63_mean"] / limits["rv63_mean"] - 1.0),
        max(0.0, candidate["rv63_p95"] / limits["rv63_p95"] - 1.0),
        max(0.0, candidate_cvar_abs / limits["cvar_95_abs"] - 1.0),
    ]
    return {
        **checks,
        "risk_constraints_pass": bool(all(checks.values())),
        "risk_constraint_violation_score": float(sum(violations)),
        "rv63_mean_limit": limits["rv63_mean"],
        "rv63_p95_limit": limits["rv63_p95"],
        "cvar_95_abs_limit": limits["cvar_95_abs"],
    }


def moving_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    block = max(1, min(int(block), int(n)))
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def paired_oos_bootstrap(
    pair: pd.DataFrame,
    block_lengths: tuple[int, ...] = BOOTSTRAP_BLOCK_LENGTHS,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    compare_metrics = ("cagr", "sharpe_0rf", "annualized_volatility", "max_drawdown", "cvar_95")
    for block in block_lengths:
        rng = np.random.default_rng(RANDOM_SEED + block)
        n = len(pair)
        if n < 2 * block:
            continue
        base_obs = exp10.calc_metrics(pair["M2"].to_numpy(dtype=float))
        model_obs = exp10.calc_metrics(pair["Selected"].to_numpy(dtype=float))
        samples = {metric: [] for metric in compare_metrics}
        for _ in range(BOOTSTRAP_REPETITIONS):
            idx = moving_block_indices(n, block, rng)
            base_m = exp10.calc_metrics(pair["M2"].to_numpy(dtype=float)[idx])
            model_m = exp10.calc_metrics(pair["Selected"].to_numpy(dtype=float)[idx])
            for metric in compare_metrics:
                samples[metric].append(model_m[metric] - base_m[metric])
        for metric, vals in samples.items():
            arr = np.asarray(vals, dtype=float)
            arr = arr[np.isfinite(arr)]
            if not len(arr):
                continue
            p = 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0)))
            rows.append({
                "comparison": "Selected_minus_M2",
                "metric": metric,
                "observed_difference": float(model_obs[metric] - base_obs[metric]),
                "ci_2_5": float(np.quantile(arr, 0.025)),
                "ci_97_5": float(np.quantile(arr, 0.975)),
                "bootstrap_two_sided_p": float(min(p, 1.0)),
                "bootstrap_repetitions": int(len(arr)),
                "block_length_days": int(block),
            })
    return pd.DataFrame(rows)


def run_backtest(returns: pd.DataFrame) -> None:
    returns = exp10.normalize_index(returns).dropna()[RETURN_COLUMNS]
    periods = returns.index.to_period("W-SUN")
    unique_periods = periods.unique()
    base_cfg = exp05.Config()
    cost_rate = base_cfg.transaction_cost_bps / 10000.0
    policies = build_policies()
    model_names = ["M0_UMIX_eta_0.10", "M1_VolTarget_15pct", BASELINE, "M3_VolTarget_10pct"] + [p.name for p in policies]

    paths = {name: pd.Series(np.nan, index=returns.index, dtype=float) for name in model_names}
    holdings = {name: np.zeros(len(RETURN_COLUMNS), dtype=float) for name in model_names}
    states = {p.name: {"mode": "normal", "k": 1.0} for p in policies}

    alpha_grid = [float(a) for a in exp05.ALPHA_GRID]
    shadow_paths = {a: pd.Series(np.nan, index=returns.index, dtype=float) for a in alpha_grid}
    shadow_holdings = {a: np.zeros(len(RETURN_COLUMNS), dtype=float) for a in alpha_grid}
    rolling_alpha = float(exp05.FIXED_ALPHA)
    last_alpha_update_count = None
    evaluation_start: pd.Timestamp | None = None

    target_rows: list[dict[str, object]] = []
    risk_rows: list[dict[str, object]] = []
    turnover_rows: list[dict[str, object]] = []
    print("[RUN] UMIX Exp12: risk-budget-matched hysteresis")
    print(f"[CONFIG] {len(policies)} policies | calibration={CALIBRATION_FRACTION:.0%} | "
          f"risk tolerance=+{RISK_TOLERANCE:.0%} | bootstrap={BOOTSTRAP_REPETITIONS:,}")

    for period_idx, period in enumerate(unique_periods):
        block_returns = returns.loc[periods == period]
        history = returns.loc[returns.index < period.start_time]
        if len(history) < max(base_cfg.min_history_days, base_cfg.horizon_days, exp10.CFG.risk_min_history_days):
            continue
        pack = exp05.make_scenario_pack(history, base_cfg, period_idx)
        if pack is None:
            continue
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

        for alpha in alpha_grid:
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
            continue
        if evaluation_start is None:
            evaluation_start = block_returns.index[0]

        base_holdings = holdings["M0_UMIX_eta_0.10"]
        selected, _, _, _ = exp05.choose_target(
            growth, sample_weights, candidates, rolling_alpha,
            base_holdings, base_cfg, net_of_cost=False,
        )
        base_target = (1.0 - exp10.CFG.base_eta) * base_holdings + exp10.CFG.base_eta * selected
        base_target = np.maximum(base_target, 0.0)
        base_target /= base_target.sum()

        covariance = exp10.ewma_covariance(history)
        forecast_before = exp10.forecast_vol(base_target, covariance)
        static12_target, static12_k, _, static12_after = exp10.apply_volatility_overlay(
            base_target, covariance, 0.12
        )
        period_targets: dict[str, np.ndarray] = {
            "M0_UMIX_eta_0.10": base_target.copy(),
            "M1_VolTarget_15pct": exp10.apply_volatility_overlay(base_target, covariance, 0.15)[0],
            BASELINE: static12_target,
            "M3_VolTarget_10pct": exp10.apply_volatility_overlay(base_target, covariance, 0.10)[0],
        }
        period_info: dict[str, dict[str, object]] = {
            "M0_UMIX_eta_0.10": {"risk_scale_k": 1.0, "forecast_vol_before": forecast_before,
                                 "forecast_vol_after": forecast_before, "policy_mode": "baseline"},
            "M1_VolTarget_15pct": {"risk_scale_k": np.nan, "forecast_vol_before": forecast_before,
                                   "forecast_vol_after": exp10.forecast_vol(period_targets["M1_VolTarget_15pct"], covariance),
                                   "policy_mode": "static_cap"},
            BASELINE: {"risk_scale_k": static12_k, "forecast_vol_before": forecast_before,
                      "forecast_vol_after": static12_after, "policy_mode": "static_cap"},
            "M3_VolTarget_10pct": {"risk_scale_k": np.nan, "forecast_vol_before": forecast_before,
                                   "forecast_vol_after": exp10.forecast_vol(period_targets["M3_VolTarget_10pct"], covariance),
                                   "policy_mode": "static_cap"},
        }

        for policy in policies:
            k, mode = update_policy_state(
                states[policy.name], forecast_before, static12_k,
                policy.exit_vol, policy.recovery_speed,
            )
            target = scale_risky_exposure(base_target, k)
            period_targets[policy.name] = target
            period_info[policy.name] = {
                "risk_scale_k": k,
                "forecast_vol_before": forecast_before,
                "forecast_vol_after": exp10.forecast_vol(target, covariance),
                "policy_mode": mode,
                "exit_vol": policy.exit_vol,
                "recovery_speed": policy.recovery_speed,
            }

        trow: dict[str, object] = {"rebalance_date": block_returns.index[0],
                                  "selected_alpha": rolling_alpha,
                                  "forecast_vol_before": forecast_before,
                                  "static12_cap_k": static12_k}
        for asset_idx, asset in enumerate(RETURN_COLUMNS):
            trow[f"BASE_{asset}"] = float(base_target[asset_idx])

        for model in model_names:
            target = period_targets[model]
            daily, ending, turnover = exp05.execute_week(
                block_returns, target, holdings[model], cost_rate,
            )
            paths[model].loc[daily.index] = daily
            holdings[model] = ending
            for asset_idx, asset in enumerate(RETURN_COLUMNS):
                trow[f"{model}_{asset}"] = float(target[asset_idx])
            info = period_info[model]
            risk_rows.append({
                "rebalance_date": block_returns.index[0], "model": model, **info,
                "risky_asset_weight": float(target[RISKY_INDEX].sum()),
                "cash_proxy_weight": float(target[CASH_INDEX]),
                "protected_state": info.get("policy_mode") == "protected",
                "recovery_state": info.get("policy_mode") == "recovery",
            })
            turnover_rows.append({
                "rebalance_date": block_returns.index[0], "model": model,
                "one_way_turnover": float(turnover),
                "estimated_cost_bps": float(turnover * base_cfg.transaction_cost_bps),
                "transaction_cost_bps_assumption": base_cfg.transaction_cost_bps,
            })
        target_rows.append(trow)
        if (period_idx + 1) % 150 == 0:
            print(f"  processed {period_idx + 1}/{len(unique_periods)} weeks")

    if evaluation_start is None:
        raise RuntimeError("Evaluation did not start; verify history and alpha lookback settings.")

    daily = pd.DataFrame({name: series.loc[evaluation_start:].dropna() for name, series in paths.items()}).dropna(how="any")
    if daily.empty or len(daily) < 200:
        raise RuntimeError(f"Insufficient common evaluation returns: {len(daily)} observations.")
    split_idx = int(np.floor(len(daily) * CALIBRATION_FRACTION))
    if split_idx < 126 or len(daily) - split_idx < 126:
        raise RuntimeError("Calibration and OOS segments must each contain at least 126 days.")
    calibration = daily.iloc[:split_idx]
    oos = daily.iloc[split_idx:]
    calibration_end = calibration.index[-1]
    oos_start = oos.index[0]

    turnover_df = pd.DataFrame(turnover_rows)
    risk_df = pd.DataFrame(risk_rows)
    policy_rows: list[dict[str, object]] = []
    full_rv63 = {model: realized_volatility(daily[model], 63) for model in daily.columns}
    m2_cal_risk = risk_statistics(
        calibration[BASELINE], full_rv63[BASELINE].reindex(calibration.index)
    )
    m2_cal_turn = recurring_turnover_stats(turnover_df, BASELINE, calibration_end)

    for policy in policies:
        candidate_risk = risk_statistics(
            calibration[policy.name], full_rv63[policy.name].reindex(calibration.index)
        )
        candidate_turn = recurring_turnover_stats(turnover_df, policy.name, calibration_end)
        constraints = constraint_diagnostics(candidate_risk, m2_cal_risk)
        policy_rows.append({
            "policy": policy.name,
            "exit_vol": policy.exit_vol,
            "recovery_speed": policy.recovery_speed,
            **candidate_risk,
            **candidate_turn,
            **constraints,
            "m2_rv63_mean": m2_cal_risk["rv63_mean"],
            "m2_rv63_p95": m2_cal_risk["rv63_p95"],
            "m2_cvar_95": m2_cal_risk["cvar_95"],
            "m2_mean_recurring_weekly_turnover": m2_cal_turn["mean_recurring_weekly_turnover"],
        })
    selection = pd.DataFrame(policy_rows)
    feasible = selection.loc[selection["risk_constraints_pass"]].copy()
    if not feasible.empty:
        feasible = feasible.sort_values(
            ["mean_recurring_weekly_turnover", "recurring_cost_bps", "cagr"],
            ascending=[True, True, False],
        )
        selected_row = feasible.iloc[0]
        selection_status = "FEASIBLE_POLICY_SELECTED"
    else:
        fallback = selection.sort_values(
            ["risk_constraint_violation_score", "mean_recurring_weekly_turnover"],
            ascending=[True, True],
        )
        selected_row = fallback.iloc[0]
        selection_status = "NO_FEASIBLE_POLICY_LEAST_VIOLATION_FALLBACK"
    selected_policy = str(selected_row["policy"])

    # OOS comparison: selected policy was chosen using calibration data only.
    oos_rows: list[dict[str, object]] = []
    oos_turn_rows: list[dict[str, object]] = []
    for model in [BASELINE, selected_policy]:
        stats = risk_statistics(oos[model], full_rv63[model].reindex(oos.index))
        turns = recurring_turnover_stats(turnover_df, model, daily.index[-1])
        # Recompute turnover strictly inside OOS; exclude the first OOS rebalance
        # as a segment-boundary deployment adjustment and report it separately.
        sub = turnover_df.loc[(turnover_df.model == model) & (turnover_df.rebalance_date >= oos_start)].sort_values("rebalance_date")
        oos_initial = float(sub.iloc[0].one_way_turnover) if len(sub) else np.nan
        oos_recurring = sub.iloc[1:].one_way_turnover.astype(float) if len(sub) > 1 else pd.Series(dtype=float)
        oos_turn = {
            "oos_initial_boundary_turnover": oos_initial,
            "oos_mean_recurring_weekly_turnover": float(oos_recurring.mean()) if len(oos_recurring) else 0.0,
            "oos_total_recurring_one_way_turnover": float(oos_recurring.sum()),
            "oos_recurring_cost_bps": float(oos_recurring.sum() * base_cfg.transaction_cost_bps),
        }
        oos_rows.append({"model": model, **stats, **oos_turn})
        oos_turn_rows.append({"model": model, **oos_turn})
    oos_metrics = pd.DataFrame(oos_rows).set_index("model")

    selected_pair = pd.DataFrame({"M2": oos[BASELINE], "Selected": oos[selected_policy]}).dropna()
    bootstrap = paired_oos_bootstrap(selected_pair)

    # Full-period descriptive metrics; these are not used for parameter selection.
    full_metrics_rows = []
    for model in [BASELINE, selected_policy, "M0_UMIX_eta_0.10"]:
        full_metrics_rows.append({"model": model, **risk_statistics(daily[model])})
    full_metrics = pd.DataFrame(full_metrics_rows).set_index("model")

    # Rolling realized-volatility diagnostics for all benchmark and policy paths.
    rv_table = pd.DataFrame(index=daily.index)
    for model in [BASELINE, selected_policy]:
        rv_table[f"{model}_RV21"] = realized_volatility(daily[model], 21)
        rv_table[f"{model}_RV63"] = realized_volatility(daily[model], 63)

    # Add calibration/OOS labels and save all candidate daily returns for auditability.
    split_labels = pd.Series("calibration", index=daily.index)
    split_labels.loc[oos.index] = "out_of_sample"
    split_frame = pd.DataFrame({"segment": split_labels})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    returns.to_csv(OUTPUT_DIR / "experiment12_input_returns.csv")
    daily.to_csv(OUTPUT_DIR / "daily_returns_all_candidates.csv")
    calibration.to_csv(OUTPUT_DIR / "daily_returns_calibration.csv")
    oos[[BASELINE, selected_policy]].to_csv(OUTPUT_DIR / "daily_returns_oos_comparison.csv")
    selection.to_csv(OUTPUT_DIR / "calibration_policy_selection.csv", index=False)
    oos_metrics.to_csv(OUTPUT_DIR / "oos_model_metrics.csv")
    full_metrics.to_csv(OUTPUT_DIR / "full_period_descriptive_metrics.csv")
    bootstrap.to_csv(OUTPUT_DIR / "oos_paired_block_bootstrap.csv", index=False)
    turnover_df.to_csv(OUTPUT_DIR / "turnover_costs.csv", index=False)
    risk_df.to_csv(OUTPUT_DIR / "risk_exposure.csv", index=False)
    pd.DataFrame(target_rows).set_index("rebalance_date").to_csv(OUTPUT_DIR / "target_weights.csv")
    rv_table.to_csv(OUTPUT_DIR / "realized_volatility_21_63.csv")
    split_frame.to_csv(OUTPUT_DIR / "evaluation_split.csv")
    pd.DataFrame([{
        "selection_status": selection_status,
        "selected_policy": selected_policy,
        "selected_exit_vol": float(selected_row["exit_vol"]),
        "selected_recovery_speed": float(selected_row["recovery_speed"]),
        "calibration_end": calibration_end,
        "oos_start": oos_start,
        "evaluation_end": daily.index[-1],
        "calibration_observations": len(calibration),
        "oos_observations": len(oos),
        "risk_tolerance_relative": RISK_TOLERANCE,
        "entry_vol": ENTRY_VOL,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "bootstrap_block_lengths": ",".join(map(str, BOOTSTRAP_BLOCK_LENGTHS)),
    }]).to_csv(OUTPUT_DIR / "selected_policy_summary.csv", index=False)

    # Plots: calibration turnover/risk frontier and OOS wealth/drawdown.
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = selection["risk_constraints_pass"].map({True: "tab:blue", False: "tab:orange"})
    ax.scatter(selection["rv63_mean"], selection["mean_recurring_weekly_turnover"], c=colors, alpha=0.8)
    ax.scatter([m2_cal_risk["rv63_mean"]], [m2_cal_turn["mean_recurring_weekly_turnover"]], marker="*", s=180, label="M2 reference")
    ax.set_xlabel("Calibration RV63 mean")
    ax.set_ylabel("Calibration mean recurring weekly turnover")
    ax.set_title("Exp12 — Calibration Risk/Turnover Frontier")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "calibration_risk_turnover_frontier.png", dpi=160)
    plt.close(fig)

    oos_wealth = (1.0 + oos[[BASELINE, selected_policy]]).cumprod()
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in oos_wealth.columns:
        ax.plot(oos_wealth.index, oos_wealth[col], label=col)
    ax.set_title("Exp12 — OOS Wealth: Selected Hysteresis vs M2")
    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of $1")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "oos_wealth_comparison.png", dpi=160)
    plt.close(fig)

    print("\n" + "=" * 92)
    print("UMIX EXPERIMENT 12 — RISK-BUDGET-MATCHED HYSTERESIS")
    print("=" * 92)
    print(f"Evaluation : {daily.index.min().date()} -> {daily.index.max().date()} ({len(daily):,} days)")
    print(f"Calibration: {calibration.index.min().date()} -> {calibration_end.date()} ({len(calibration):,} days)")
    print(f"OOS        : {oos_start.date()} -> {oos.index.max().date()} ({len(oos):,} days)")
    print(f"Selection  : {selection_status}")
    print(f"Selected   : {selected_policy}")
    print("\n[CALIBRATION POLICY RANKING — TOP 10]")
    display_cols = ["policy", "risk_constraints_pass", "rv63_mean", "rv63_p95", "cvar_95",
                    "mean_recurring_weekly_turnover", "recurring_cost_bps", "cagr"]
    print(selection.sort_values(["risk_constraints_pass", "mean_recurring_weekly_turnover"],
                                ascending=[False, True])[display_cols].head(10).to_string(index=False))
    print("\n[OOS METRICS]")
    print(oos_metrics.to_string(float_format=lambda x: f"{x:,.4f}"))
    print("\n[OOS PAIRED BLOCK BOOTSTRAP]")
    print(bootstrap.to_string(index=False))
    print("\n[OUTPUT FILES]")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f" - {path.name}")


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    print("=" * 92)
    print("UMIX EXPERIMENT 12 — RISK-BUDGET-MATCHED HYSTERESIS")
    print("=" * 92)
    print(f"Price input: {exp10.PRICE_FILE.resolve()}")
    returns = exp10.load_returns()
    print(f"Data period : {returns.index.min().date()} -> {returns.index.max().date()}")
    print(f"Observations: {len(returns):,}")
    print(f"Assets      : {list(returns.columns)}")
    run_backtest(returns)


if __name__ == "__main__":
    main()
