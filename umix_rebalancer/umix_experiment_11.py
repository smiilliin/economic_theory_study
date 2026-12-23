from __future__ import annotations

"""UMIX Experiment 11 — Hysteresis-Based Risk Management

Research question
-----------------
Can asymmetric risk-reduction and risk-recovery dynamics preserve the
protection of a 12% volatility cap while reducing unnecessary turnover?

Models
------
M0: Current representative UMIX (rolling alpha, eta=0.10).
M1/M2/M3: Exp10 static volatility caps at 15%/12%/10%.
M4: Hysteresis, 12% entry / 10% exit, immediate recovery on exit.
M5: Same hysteresis with gradual recovery (rho = 0.10/0.20/0.30).

State logic
-----------
NORMAL:
    Enter PROTECTED when forecast volatility > entry threshold.
PROTECTED:
    De-risk immediately when needed to satisfy the 12% cap.
    Do not restore exposure while volatility remains >= exit threshold.
    When volatility < exit threshold, transition to RECOVERY.
RECOVERY:
    If volatility > entry threshold, immediately return to PROTECTED.
    Otherwise recover k by k <- k + rho * (1-k).

The M4 policy uses rho=1.0 (immediate restoration) as the hysteresis-only
comparison. M5 policies use rho in {0.10, 0.20, 0.30}.

No leverage is used. Residual capital is allocated to BOXX_PROXY. Transaction
costs and the representative UMIX target-generation logic are reused from
Experiment 10. Daily returns are net of costs; do not deduct costs again.

Run from the project root:
    python umix_experiment_11.py

Required files in project root:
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


OUTPUT_DIR = Path("umix_exp11_results")
RETURN_COLUMNS = exp10.RETURN_COLUMNS
CASH_INDEX = len(RETURN_COLUMNS) - 1
RISKY_INDEX = np.arange(CASH_INDEX)


@dataclass(frozen=True)
class Exp11Config:
    entry_vol: float = 0.12
    exit_vol: float = 0.10
    recovery_speeds: tuple[float, ...] = (0.10, 0.20, 0.30)
    risk_target: float = 0.12
    bootstrap_repetitions: int = 1000
    bootstrap_block_length: int = 20
    random_seed: int = 20261224


CFG = Exp11Config()


def scale_risky_exposure(base_weights: np.ndarray, k: float) -> np.ndarray:
    """Scale risky holdings by k and allocate residual weight to BOXX_PROXY."""
    w = np.asarray(base_weights, dtype=float).copy()
    w[RISKY_INDEX] *= float(np.clip(k, 0.0, 1.0))
    w[CASH_INDEX] = 1.0 - float(w[RISKY_INDEX].sum())
    w = np.maximum(w, 0.0)
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Invalid portfolio weights after risk scaling.")
    return w / total


def update_hysteresis_state(
    state: dict[str, float | str],
    forecast_volatility: float,
    cap_k: float,
    recovery_speed: float,
) -> tuple[float, str]:
    """Update one policy's state using information available at rebalance.

    De-risking is immediate. Exposure is not restored in PROTECTED mode.
    Recovery begins only below the exit threshold. A fresh entry-threshold
    breach interrupts recovery and triggers immediate de-risking.
    """
    mode = str(state["mode"])
    k_prev = float(state["k"])
    rho = float(np.clip(recovery_speed, 0.0, 1.0))
    cap_k = float(np.clip(cap_k, 0.0, 1.0))

    if mode == "normal":
        if forecast_volatility > CFG.entry_vol:
            mode = "protected"
            k = min(k_prev, cap_k)
        else:
            k = 1.0

    elif mode == "protected":
        if forecast_volatility > CFG.entry_vol:
            k = min(k_prev, cap_k)
        elif forecast_volatility < CFG.exit_vol:
            mode = "recovery"
            k = k_prev + rho * (1.0 - k_prev)
        else:
            # Stay protected throughout the hysteresis band. No upward drift.
            k = min(k_prev, cap_k)

    elif mode == "recovery":
        if forecast_volatility > CFG.entry_vol:
            mode = "protected"
            k = min(k_prev, cap_k)
        else:
            k = k_prev + rho * (1.0 - k_prev)

    else:
        raise ValueError(f"Unknown hysteresis mode: {mode}")

    k = float(np.clip(k, 0.0, 1.0))
    state["mode"] = mode
    state["k"] = k
    return k, mode


def moving_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    block = max(1, min(int(block), int(n)))
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def paired_block_bootstrap(daily: pd.DataFrame) -> pd.DataFrame:
    baseline = "M0_UMIX_eta_0.10"
    rng = np.random.default_rng(CFG.random_seed)
    compare_metrics = [
        "cagr", "sharpe_0rf", "annualized_volatility", "max_drawdown", "cvar_95"
    ]
    rows: list[dict[str, object]] = []

    for model in daily.columns:
        if model == baseline:
            continue
        pair = daily[[baseline, model]].dropna()
        n = len(pair)
        if n < 2 * CFG.bootstrap_block_length:
            continue

        observed_base = exp10.calc_metrics(pair[baseline])
        observed_model = exp10.calc_metrics(pair[model])
        samples = {metric: [] for metric in compare_metrics}

        for _ in range(CFG.bootstrap_repetitions):
            idx = moving_block_indices(n, CFG.bootstrap_block_length, rng)
            b = exp10.calc_metrics(pair[baseline].to_numpy()[idx])
            m = exp10.calc_metrics(pair[model].to_numpy()[idx])
            for metric in compare_metrics:
                samples[metric].append(m[metric] - b[metric])

        for metric, sample in samples.items():
            values = np.asarray(sample, dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            lo, hi = np.quantile(values, [0.025, 0.975])
            observed = observed_model[metric] - observed_base[metric]
            # Empirical two-sided tail probability; report zero as <1/B.
            p = min(1.0, 2.0 * min(np.mean(values <= 0), np.mean(values >= 0)))
            rows.append({
                "model": model,
                "baseline": baseline,
                "metric": metric,
                "observed_difference": observed,
                "ci_2_5": float(lo),
                "ci_97_5": float(hi),
                "bootstrap_two_sided_p": float(p),
                "bootstrap_repetitions": int(len(values)),
                "block_length_days": CFG.bootstrap_block_length,
            })
    return pd.DataFrame(rows)


def build_model_names() -> list[str]:
    names = [
        "M0_UMIX_eta_0.10",
        "M1_VolTarget_15pct",
        "M2_VolTarget_12pct",
        "M3_VolTarget_10pct",
        "M4_Hysteresis_ImmediateRecovery",
    ]
    names.extend(
        f"M5_Hysteresis_Recover_{int(round(rho * 100)):02d}pct"
        for rho in CFG.recovery_speeds
    )
    return names


def run_backtest(returns: pd.DataFrame) -> None:
    returns = exp10.normalize_index(returns).dropna()[RETURN_COLUMNS]
    periods = returns.index.to_period("W-SUN")
    unique_periods = periods.unique()
    base_cfg = exp05.Config()
    cost_rate = base_cfg.transaction_cost_bps / 10000.0
    model_names = build_model_names()

    paths = {
        name: pd.Series(np.nan, index=returns.index, dtype=float)
        for name in model_names
    }
    holdings = {
        name: np.zeros(len(RETURN_COLUMNS), dtype=float)
        for name in model_names
    }

    # Same rolling-alpha shadow selection used in Exp10. No future returns enter
    # alpha selection or the current week's risk estimate.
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

    policy_states: dict[str, dict[str, float | str]] = {}
    for model in model_names:
        if model.startswith("M4_"):
            policy_states[model] = {"mode": "normal", "k": 1.0}
        elif model.startswith("M5_"):
            policy_states[model] = {"mode": "normal", "k": 1.0}

    target_rows: list[dict[str, object]] = []
    risk_rows: list[dict[str, object]] = []
    turnover_rows: list[dict[str, object]] = []
    vol_rows: list[dict[str, object]] = []

    print("[RUN] UMIX Exp11: hysteresis-based risk management")
    print(f"[CONFIG] Entry={CFG.entry_vol:.1%}, exit={CFG.exit_vol:.1%}, "
          f"recovery speeds={CFG.recovery_speeds}")

    for period_idx, period in enumerate(unique_periods):
        block = returns.loc[periods == period]
        history = returns.loc[returns.index < period.start_time]
        if len(history) < max(
            base_cfg.min_history_days,
            base_cfg.horizon_days,
            exp10.CFG.risk_min_history_days,
        ):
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
            rolling_alpha = exp05.shadow_alpha_selection(
                shadow_paths, prior_dates, base_cfg
            )
            last_alpha_update_count = len(prior_dates)

        # Update shadow portfolios only after selecting alpha from prior data.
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

        # Generate the common representative UMIX target exactly as Exp10 does.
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
        _, static12_k, _, _ = exp10.apply_volatility_overlay(
            base_target, covariance, CFG.risk_target
        )

        period_targets: dict[str, np.ndarray] = {
            "M0_UMIX_eta_0.10": base_target.copy()
        }
        period_info: dict[str, dict[str, object]] = {
            "M0_UMIX_eta_0.10": {
                "target_volatility": np.nan,
                "risk_scale_k": 1.0,
                "forecast_vol_before": forecast_before,
                "forecast_vol_after": forecast_before,
                "policy_mode": "baseline",
            }
        }

        # Exp10 static comparators.
        for model, target_vol in exp10.CFG.targets.items():
            target, k, before, after = exp10.apply_volatility_overlay(
                base_target, covariance, target_vol
            )
            period_targets[model] = target
            period_info[model] = {
                "target_volatility": target_vol,
                "risk_scale_k": k,
                "forecast_vol_before": before,
                "forecast_vol_after": after,
                "policy_mode": "static_cap",
            }

        # Hysteresis-only comparator (rho=1) and gradual recovery policies.
        hysteresis_models = [m for m in model_names if m.startswith(("M4_", "M5_"))]
        for model in hysteresis_models:
            if model.startswith("M4_"):
                rho = 1.0
            else:
                suffix = model.rsplit("_", 1)[-1]
                rho = float(suffix.replace("pct", "")) / 100.0

            k, mode = update_hysteresis_state(
                policy_states[model], forecast_before, static12_k, rho
            )
            target = scale_risky_exposure(base_target, k)
            forecast_after = exp10.forecast_vol(target, covariance)
            period_targets[model] = target
            period_info[model] = {
                "target_volatility": CFG.risk_target,
                "risk_scale_k": k,
                "forecast_vol_before": forecast_before,
                "forecast_vol_after": forecast_after,
                "policy_mode": mode,
                "recovery_speed": rho,
            }

        target_row: dict[str, object] = {
            "rebalance_date": block.index[0],
            "selected_alpha": rolling_alpha,
            "forecast_vol_before": forecast_before,
            "static12_cap_k": static12_k,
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
                "risky_asset_weight": float(target[RISKY_INDEX].sum()),
                "cash_proxy_weight": float(target[CASH_INDEX]),
            })
            turnover_rows.append({
                "rebalance_date": block.index[0],
                "model": model,
                "one_way_turnover": float(turnover),
                "estimated_cost_bps": float(turnover * base_cfg.transaction_cost_bps),
                "transaction_cost_bps_assumption": base_cfg.transaction_cost_bps,
            })
            vol_rows.append({
                "rebalance_date": block.index[0],
                "model": model,
                "target_volatility": info["target_volatility"],
                "forecast_vol_before": info["forecast_vol_before"],
                "forecast_vol_after": info["forecast_vol_after"],
                "risk_scale_k": info["risk_scale_k"],
                "policy_mode": info["policy_mode"],
                "next_block_observations": int(len(daily)),
            })

        target_rows.append(target_row)
        if (period_idx + 1) % 150 == 0:
            print(f"  processed {period_idx + 1}/{len(unique_periods)} weeks")

    if evaluation_start is None:
        raise RuntimeError("Evaluation did not start; check history and alpha lookback.")

    daily = pd.DataFrame({
        name: series.loc[evaluation_start:].dropna() for name, series in paths.items()
    }).dropna(how="any")
    if daily.empty:
        raise RuntimeError("No common daily evaluation returns were produced.")

    turnover_df = pd.DataFrame(turnover_rows)
    metric_rows = []
    for model in model_names:
        row: dict[str, object] = {"model": model, **exp10.calc_metrics(daily[model])}
        turns = turnover_df.loc[
            (turnover_df["model"] == model)
            & (turnover_df["rebalance_date"] >= evaluation_start),
            "one_way_turnover",
        ]
        row["mean_weekly_turnover"] = float(turns.mean()) if len(turns) else np.nan
        row["total_one_way_turnover"] = float(turns.sum()) if len(turns) else np.nan
        row["estimated_cost_bps_sum"] = (
            float(turns.sum() * base_cfg.transaction_cost_bps) if len(turns) else np.nan
        )
        metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows).set_index("model")
    wealth = (1.0 + daily).cumprod()
    wealth_values = wealth.to_numpy(dtype=float)
    running_peak = np.maximum.accumulate(
        np.vstack([np.ones((1, wealth_values.shape[1])), wealth_values]), axis=0
    )[1:]
    drawdown = pd.DataFrame(
        wealth_values / running_peak - 1.0, index=wealth.index, columns=wealth.columns
    )
    relative = wealth.div(wealth["M0_UMIX_eta_0.10"], axis=0)

    # Independent, longer-horizon realized-volatility diagnostics.
    realized_vol = pd.DataFrame(index=daily.index)
    for model in model_names:
        realized_vol[f"{model}_RV21"] = (
            daily[model].rolling(21, min_periods=21).std(ddof=1) * np.sqrt(252.0)
        )
        realized_vol[f"{model}_RV63"] = (
            daily[model].rolling(63, min_periods=63).std(ddof=1) * np.sqrt(252.0)
        )

    # Summarize rolling realized-volatility distribution in model_metrics.
    for model in model_names:
        rv21 = realized_vol[f"{model}_RV21"].dropna()
        rv63 = realized_vol[f"{model}_RV63"].dropna()
        metrics.loc[model, "rv21_mean"] = float(rv21.mean()) if len(rv21) else np.nan
        metrics.loc[model, "rv63_mean"] = float(rv63.mean()) if len(rv63) else np.nan
        metrics.loc[model, "rv63_p95"] = float(rv63.quantile(0.95)) if len(rv63) else np.nan

    risk_df = pd.DataFrame(risk_rows)
    for model in model_names:
        subset = risk_df[risk_df["model"] == model]
        metrics.loc[model, "mean_risk_scale_k"] = float(subset["risk_scale_k"].mean())
        metrics.loc[model, "mean_risky_weight"] = float(subset["risky_asset_weight"].mean())
        metrics.loc[model, "mean_cash_weight"] = float(subset["cash_proxy_weight"].mean())
        metrics.loc[model, "protected_rebalance_share"] = float(
            (subset["policy_mode"] == "protected").mean()
        )
        metrics.loc[model, "recovery_rebalance_share"] = float(
            (subset["policy_mode"] == "recovery").mean()
        )

    bootstrap = paired_block_bootstrap(daily)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    returns.to_csv(OUTPUT_DIR / "experiment11_input_returns.csv")
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv")
    daily.to_csv(OUTPUT_DIR / "daily_returns.csv")
    wealth.to_csv(OUTPUT_DIR / "wealth_paths.csv")
    drawdown.to_csv(OUTPUT_DIR / "drawdown_series.csv")
    relative.to_csv(OUTPUT_DIR / "relative_wealth_vs_M0.csv")
    realized_vol.to_csv(OUTPUT_DIR / "realized_volatility_21_63.csv")
    pd.DataFrame(target_rows).set_index("rebalance_date").to_csv(
        OUTPUT_DIR / "target_weights.csv"
    )
    risk_df.to_csv(OUTPUT_DIR / "risk_exposure.csv", index=False)
    pd.DataFrame(vol_rows).to_csv(OUTPUT_DIR / "volatility_diagnostics.csv", index=False)
    turnover_df.to_csv(OUTPUT_DIR / "turnover_costs.csv", index=False)
    bootstrap.to_csv(OUTPUT_DIR / "paired_block_bootstrap.csv", index=False)

    # Charts
    fig, ax = plt.subplots(figsize=(14, 7))
    for model in model_names:
        ax.plot(wealth.index, wealth[model], label=model)
    ax.set_title("UMIX Exp11 — Wealth Paths")
    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of $1")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "experiment11_wealth.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 6))
    for model in model_names:
        ax.plot(drawdown.index, drawdown[model], label=model)
    ax.set_title("UMIX Exp11 — Drawdown Comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "experiment11_drawdown.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 6))
    for model in model_names:
        ax.plot(realized_vol.index, realized_vol[f"{model}_RV63"], label=model)
    ax.axhline(CFG.risk_target, linestyle="--", linewidth=1, label="12% target")
    ax.set_title("UMIX Exp11 — 63-Day Realized Volatility")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized volatility")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "experiment11_realized_volatility.png", dpi=160)
    plt.close(fig)

    print("\n" + "=" * 96)
    print("UMIX EXPERIMENT 11 — HYSTERESIS-BASED RISK MANAGEMENT")
    print("=" * 96)
    print(f"Evaluation period : {daily.index.min().date()} -> {daily.index.max().date()}")
    print(f"Evaluation days   : {len(daily):,}")
    print(f"Transaction cost  : {base_cfg.transaction_cost_bps:.1f} bps")
    print(f"Entry / exit      : {CFG.entry_vol:.1%} / {CFG.exit_vol:.1%}")
    columns = [
        "cagr", "annualized_volatility", "sharpe_0rf", "sortino_0rf",
        "max_drawdown", "cvar_95", "calmar_ratio", "ulcer_index",
        "mean_weekly_turnover", "estimated_cost_bps_sum", "mean_risk_scale_k",
        "mean_cash_weight", "rv63_mean", "rv63_p95",
    ]
    print("\n[MODEL METRICS]")
    print(metrics[columns].to_string(float_format=lambda x: f"{x:,.4f}"))
    print("\n[PAIRED BLOCK BOOTSTRAP VS M0]")
    print(bootstrap.to_string(index=False))
    print("\n[OUTPUT FILES]")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f" - {path}")


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    print("=" * 96)
    print("UMIX EXPERIMENT 11 — HYSTERESIS-BASED RISK MANAGEMENT")
    print("=" * 96)
    print(f"Price input: {exp10.PRICE_FILE.resolve()}")
    returns = exp10.load_returns()
    print(f"Data period : {returns.index.min().date()} -> {returns.index.max().date()}")
    print(f"Observations: {len(returns):,}")
    print(f"Assets      : {list(returns.columns)}")
    run_backtest(returns)


if __name__ == "__main__":
    main()
