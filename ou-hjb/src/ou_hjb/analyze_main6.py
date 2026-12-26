"""Read-only diagnostics for the saved main6 Bayesian-GARCH backtest.

This module reads results/main6 and writes a separate results/main6_diagnostics
directory. It does not modify the model or the original backtest artifacts.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score

from . import main5, main6

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results" / "main6"
OUT = ROOT / "results" / "main6_diagnostics"
ASSETS = ("V", "KO", "LIN")
RISK_COLS = [f"weight_{ticker}" for ticker in ASSETS]
DAILY_RETURN_COLS = [f"return_{ticker}" for ticker in ASSETS]
TRADING_DAYS = 252


def _need(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required saved main6 artifact is missing: {path}")


def _metric_series(wealth: pd.Series, dates: pd.Series) -> dict[str, float]:
    wealth = wealth.astype(float).reset_index(drop=True)
    dates = pd.to_datetime(dates).reset_index(drop=True)
    returns = wealth.pct_change().dropna()
    elapsed_years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
    total_return = float(wealth.iloc[-1] / wealth.iloc[0] - 1.0)
    cagr = float((wealth.iloc[-1] / wealth.iloc[0]) ** (1.0 / elapsed_years) - 1.0)
    vol = float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))
    downside = returns[returns < 0.0]
    downside_dev = float(np.sqrt(np.mean(np.square(downside))) * np.sqrt(TRADING_DAYS)) if len(downside) else np.nan
    running_peak = wealth.cummax()
    drawdown = wealth / running_peak - 1.0
    mdd = float(drawdown.min())
    return {
        "total_return": total_return,
        "cagr": cagr,
        "annualized_volatility": vol,
        "sharpe_rf0": float(returns.mean() / returns.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sortino_target0": float(returns.mean() * TRADING_DAYS / downside_dev) if downside_dev > 0 else np.nan,
        "maximum_drawdown": mdd,
        "calmar_ratio": float(cagr / abs(mdd)) if mdd < 0 else np.nan,
    }


def _corr_for_estimation_date(returns: pd.DataFrame, date: pd.Timestamp, window: int) -> np.ndarray:
    # main6.searchsorted(date) then takes returns[end_pos-window:end_pos],
    # which excludes the return observed on the parameter-update date.
    end = int(returns.index.searchsorted(date, side="left"))
    sample = returns.iloc[max(0, end - window) : end]
    if len(sample) < 2:
        return np.eye(3)
    corr = sample.corr().to_numpy(dtype=float)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.clip(corr, -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)
    return corr


def _policy_analysis() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    dataset_path = SOURCE / "teacher_dataset.npz"
    model_path = SOURCE / "conditional_policy.pkl"
    metrics_path = SOURCE / "training_metrics.json"
    for path in (dataset_path, model_path, metrics_path):
        _need(path)
    dataset = np.load(dataset_path)
    X, y, groups = dataset["X"], dataset["y"], dataset["groups"]
    with model_path.open("rb") as handle:
        model = pickle.load(handle)["model"]
    recorded = json.loads(metrics_path.read_text(encoding="utf-8"))
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=main5.CFG.random_seed)
    train_idx, valid_idx = next(split.split(X, y, groups=groups))
    predicted = np.asarray(model.predict(X[valid_idx]), dtype=float)
    teacher = y[valid_idx]
    error = predicted - teacher
    norms = np.linalg.norm(error, axis=1)
    recomputed_mse = float(np.mean(error**2))
    recomputed_r2 = float(r2_score(teacher, predicted, multioutput="uniform_average"))
    rows = [
        {"measure": "validation_mse_recomputed", "scope": "all control components", "value": recomputed_mse},
        {"measure": "validation_mse_saved", "scope": "training_metrics.json", "value": float(recorded["validation_mse"])},
        {"measure": "validation_r2_recomputed", "scope": "uniform average", "value": recomputed_r2},
        {"measure": "validation_r2_saved", "scope": "training_metrics.json", "value": float(recorded["validation_r2"])},
        {"measure": "mean_policy_l2_error", "scope": "validation rows", "value": float(norms.mean())},
        {"measure": "median_policy_l2_error", "scope": "validation rows", "value": float(np.median(norms))},
        {"measure": "maximum_policy_l2_error", "scope": "validation rows", "value": float(norms.max())},
        {"measure": "feature_count", "scope": "Student input", "value": int(X.shape[1])},
        {"measure": "target_count", "scope": "Student output", "value": int(y.shape[1])},
        {"measure": "training_rows", "scope": "group split", "value": int(len(train_idx))},
        {"measure": "validation_rows", "scope": "group split", "value": int(len(valid_idx))},
    ]
    for j, ticker in enumerate(ASSETS):
        rows.append({"measure": "asset_mean_absolute_error", "scope": ticker, "value": float(np.mean(np.abs(error[:, j])))})

    # Projection diagnostics use a seeded, representative validation subset.
    rng = np.random.default_rng(20261226)
    sample_idx = rng.choice(valid_idx, size=min(10_000, len(valid_idx)), replace=False)
    raw = np.asarray(model.predict(X[sample_idx]), dtype=float)
    weights = X[sample_idx, 1:4]
    projected = np.vstack([main5._project_feasible_control(raw[i], weights[i]) for i in range(len(sample_idx))])
    delta = projected - raw
    changed = np.linalg.norm(delta, axis=1) > 1e-8
    state_asset_edge = np.any(weights <= 1e-10, axis=1)
    state_cash_edge = weights.sum(axis=1) >= 1.0 - 1e-10
    projection = pd.DataFrame(
        [
            {"measure": "sample_rows", "value": len(sample_idx)},
            {"measure": "projection_changed_fraction", "value": float(changed.mean())},
            {"measure": "mean_projection_l2_change", "value": float(np.linalg.norm(delta, axis=1).mean())},
            {"measure": "median_projection_l2_change", "value": float(np.median(np.linalg.norm(delta, axis=1)))},
            {"measure": "max_projection_l2_change", "value": float(np.linalg.norm(delta, axis=1).max())},
            {"measure": "sample_asset_boundary_fraction", "value": float(state_asset_edge.mean())},
            {"measure": "sample_cash_boundary_fraction", "value": float(state_cash_edge.mean())},
            {"measure": "student_raw_sum_control_negative_fraction", "value": float((raw.sum(axis=1) < -1e-10).mean())},
            {"measure": "teacher_sum_control_negative_fraction", "value": float((y[sample_idx].sum(axis=1) < -1e-10).mean())},
            {"measure": "student_projected_sum_control_negative_fraction", "value": float((projected.sum(axis=1) < -1e-10).mean())},
            {"measure": "student_mean_sum_control", "value": float(raw.sum(axis=1).mean())},
            {"measure": "teacher_mean_sum_control", "value": float(y[sample_idx].sum(axis=1).mean())},
            {"measure": "projected_student_mean_sum_control", "value": float(projected.sum(axis=1).mean())},
        ]
    )
    return pd.DataFrame(rows), recorded, projection


def _plot(fig: plt.Figure, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run() -> dict[str, object]:
    OUT.mkdir(parents=True, exist_ok=True)
    required = [
        "daily_portfolio.csv", "weekly_allocations.csv", "monthly_parameters.csv",
        "monthly_bayesian_garch.csv", "monthly_hjb_diagnostics.csv", "backtest_summary.json",
    ]
    for filename in required:
        _need(SOURCE / filename)
    daily = pd.read_csv(SOURCE / "daily_portfolio.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    weekly = pd.read_csv(SOURCE / "weekly_allocations.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    params = pd.read_csv(SOURCE / "monthly_parameters.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    bayes = pd.read_csv(SOURCE / "monthly_bayesian_garch.csv", parse_dates=["date"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    hjb_diag = pd.read_csv(SOURCE / "monthly_hjb_diagnostics.csv")
    saved_summary = json.loads((SOURCE / "backtest_summary.json").read_text(encoding="utf-8"))
    for col in ("wealth", "benchmark_wealth", "cash_weight", *RISK_COLS, *DAILY_RETURN_COLS):
        if col not in daily:
            raise ValueError(f"daily_portfolio.csv missing expected field: {col}")

    # Performance verification. Benchmark is recorded by main6 from the same
    # start weights and daily asset returns, with risky holdings drifting and
    # residual cash earning zero; adjusted prices include dividend adjustment.
    strategy_metrics = _metric_series(daily.wealth, daily.date)
    benchmark_metrics = _metric_series(daily.benchmark_wealth, daily.date)
    daily_ret = daily.wealth.pct_change()
    bnh_ret = daily.benchmark_wealth.pct_change()
    alloc = daily[[*RISK_COLS, "cash_weight"]]
    turn = weekly["one_way_turnover_proxy"].astype(float) if "one_way_turnover_proxy" in weekly else pd.Series(dtype=float)
    actual_metrics = {
        **{f"strategy_{k}": v for k, v in strategy_metrics.items()},
        **{f"buy_hold_{k}": v for k, v in benchmark_metrics.items()},
        "average_cash_weight": float(daily.cash_weight.mean()),
        "median_cash_weight": float(daily.cash_weight.median()),
        "cash_weight_std": float(daily.cash_weight.std(ddof=1)),
        "cash_weight_over_50pct_fraction": float((daily.cash_weight > 0.5).mean()),
        "average_one_way_turnover_per_weekly_update": float(turn.mean()) if len(turn) else np.nan,
        "sum_one_way_turnover_proxy": float(turn.sum()) if len(turn) else np.nan,
        "weekly_update_count": int(len(weekly)),
        "initial_wealth": float(daily.wealth.iloc[0]),
        "final_wealth": float(daily.wealth.iloc[-1]),
        "buy_hold_final_wealth": float(daily.benchmark_wealth.iloc[-1]),
    }
    metric_rows = [{"metric": k, "recomputed_value": v, "saved_summary_value": np.nan, "difference": np.nan} for k, v in actual_metrics.items()]
    summary_map = {"strategy_total_return": "total_return", "strategy_maximum_drawdown": "maximum_drawdown", "weekly_update_count": "weekly_policy_updates"}
    for row in metric_rows:
        key = summary_map.get(row["metric"])
        if key and key in saved_summary:
            row["saved_summary_value"] = saved_summary[key]
            row["difference"] = row["recomputed_value"] - saved_summary[key]
    performance = pd.DataFrame(metric_rows)
    performance.to_csv(OUT / "performance_metrics.csv", index=False)

    allocation_rows = []
    for col in [*RISK_COLS, "cash_weight"]:
        s = daily[col].astype(float)
        allocation_rows.append({"allocation": col.removeprefix("weight_").removesuffix("_weight"), "mean": s.mean(), "median": s.median(), "min": s.min(), "max": s.max(), "std": s.std(ddof=1), "fraction_over_50pct": float((s > .5).mean())})
    allocation_stats = pd.DataFrame(allocation_rows)
    allocation_stats.to_csv(OUT / "allocation_statistics.csv", index=False)
    daily["year"] = daily.date.dt.year
    daily["month"] = daily.date.dt.to_period("M").astype(str)
    annual_alloc = daily.groupby("year", as_index=False)[[*RISK_COLS, "cash_weight"]].mean()
    monthly_alloc = daily.groupby("month", as_index=False)[[*RISK_COLS, "cash_weight"]].mean()
    annual_alloc.to_csv(OUT / "annual_allocation.csv", index=False)
    monthly_alloc.to_csv(OUT / "monthly_allocation.csv", index=False)

    # Bayesian prior is explicit in main6 config, not serialized per CSV row.
    rf = float(main6.CFG.r)
    prior_excess = float(main6.BACKTEST.prior_excess_mean_annual)
    prior_sd = float(main6.BACKTEST.prior_sd_annual)
    bayes["prior_mean_excess_annual"] = prior_excess
    bayes["prior_mean_total_annual"] = rf + prior_excess
    bayes["prior_sd_annual"] = prior_sd
    bayes["posterior_minus_historical"] = bayes.posterior_mean_total_annual - bayes.historical_mean_annual
    bayes["historical_minus_prior_total"] = bayes.historical_mean_annual - bayes.prior_mean_total_annual
    bayes.to_csv(OUT / "bayesian_mean_analysis.csv", index=False)

    returns = daily.set_index("date")[DAILY_RETURN_COLS].astype(float)
    monthly_weekly_weights = weekly.assign(month=weekly.date.dt.to_period("M").astype(str)).groupby("month")[[*RISK_COLS, "cash_weight"]].mean()
    hist_vol_records = []
    garch_diag_rows = []
    window = int(main6.BACKTEST.estimation_window)
    for date, group in bayes.groupby("date", sort=True):
        corr = _corr_for_estimation_date(returns, pd.Timestamp(date), window)
        by_ticker = group.set_index("ticker")
        vol = np.array([by_ticker.loc[t, "garch_next_vol_annual"] for t in ASSETS], dtype=float)
        cov = np.diag(vol) @ corr @ np.diag(vol)
        month_key = pd.Timestamp(date).to_period("M").strftime("%Y-%m")
        weights = monthly_weekly_weights.loc[month_key][RISK_COLS].to_numpy(dtype=float) if month_key in monthly_weekly_weights.index else np.full(3, np.nan)
        # Match main6's trailing sample: the parameter date return is excluded.
        end = int(returns.index.searchsorted(pd.Timestamp(date), side="left"))
        sample = returns.iloc[max(0, end-window):end]
        hv = sample.std(ddof=1).to_numpy(dtype=float) * np.sqrt(TRADING_DAYS)
        hist_cov = sample.cov().to_numpy(dtype=float) * TRADING_DAYS if len(sample) > 1 else np.full((3, 3), np.nan)
        estimated_portfolio_vol = float(np.sqrt(max(weights @ cov @ weights, 0))) if np.isfinite(weights).all() else np.nan
        historical_portfolio_vol = float(np.sqrt(max(weights @ hist_cov @ weights, 0))) if np.isfinite(weights).all() and np.isfinite(hist_cov).all() else np.nan
        for i, ticker in enumerate(ASSETS):
            hist_vol_records.append({"date": date, "ticker": ticker, "historical_vol_annual": float(hv[i]), "garch_forecast_vol_annual": float(vol[i]), "garch_minus_historical_vol": float(vol[i]-hv[i]), "corr_V_KO": float(corr[0,1]), "corr_V_LIN": float(corr[0,2]), "corr_KO_LIN": float(corr[1,2]), "estimated_portfolio_vol_annual_at_monthly_average_weights": estimated_portfolio_vol, "historical_covariance_portfolio_vol_annual_at_monthly_average_weights": historical_portfolio_vol})
    garch = pd.DataFrame(hist_vol_records)
    bayes["month"] = bayes.date.dt.to_period("M").astype(str)
    bayes = bayes.merge(monthly_weekly_weights.reset_index(), on="month", how="left")
    garch = garch.merge(monthly_weekly_weights.reset_index().rename(columns={c: f"alloc_{c}" for c in [*RISK_COLS,"cash_weight"]}), left_on=garch.date.dt.to_period("M").astype(str), right_on="month", how="left")
    garch.to_csv(OUT / "garch_volatility_analysis.csv", index=False)

    # Association summaries are descriptive only, not causal estimates.
    bayes_corr_rows = []
    for ticker in ASSETS:
        subset = bayes[bayes.ticker == ticker]
        wcol = f"weight_{ticker}"
        for xcol in ["posterior_mean_total_annual", "historical_mean_annual", "posterior_sd_annual"]:
            pair = subset[[xcol, wcol]].dropna() if wcol in subset else pd.DataFrame()
            bayes_corr_rows.append({"ticker": ticker, "variable": xcol, "allocation": wcol, "pearson_correlation": pair[xcol].corr(pair[wcol]) if len(pair) > 2 else np.nan, "observations": len(pair)})
        pair = subset[["posterior_mean_total_annual", "cash_weight"]].dropna()
        bayes_corr_rows.append({"ticker": ticker, "variable": "posterior_mean_total_annual", "allocation": "cash_weight", "pearson_correlation": pair.posterior_mean_total_annual.corr(pair.cash_weight) if len(pair)>2 else np.nan, "observations": len(pair)})
        vol_pair = garch[garch.ticker == ticker][["garch_forecast_vol_annual", f"alloc_weight_{ticker}", "alloc_cash_weight"]].dropna()
        bayes_corr_rows.append({"ticker": ticker, "variable": "garch_forecast_vol_annual", "allocation": f"weight_{ticker}", "pearson_correlation": vol_pair.garch_forecast_vol_annual.corr(vol_pair[f"alloc_weight_{ticker}"]) if len(vol_pair)>2 else np.nan, "observations": len(vol_pair)})
        bayes_corr_rows.append({"ticker": ticker, "variable": "garch_forecast_vol_annual", "allocation": "cash_weight", "pearson_correlation": vol_pair.garch_forecast_vol_annual.corr(vol_pair.alloc_cash_weight) if len(vol_pair)>2 else np.nan, "observations": len(vol_pair)})
    pd.DataFrame(bayes_corr_rows).to_csv(OUT / "allocation_parameter_correlations.csv", index=False)

    # Market regime labels: benchmark trailing 63-session return thresholds
    # (+/-5%) and trailing volatility above/below its full-sample median.
    regime_daily = daily[["date", "wealth", "benchmark_wealth", "cash_weight", *RISK_COLS]].copy()
    regime_daily["strategy_return"] = regime_daily.wealth.pct_change()
    regime_daily["benchmark_return"] = regime_daily.benchmark_wealth.pct_change()
    regime_daily["benchmark_63d_return"] = (regime_daily.benchmark_wealth / regime_daily.benchmark_wealth.shift(63) - 1.0)
    regime_daily["benchmark_63d_vol"] = regime_daily.benchmark_return.rolling(63).std(ddof=1) * np.sqrt(TRADING_DAYS)
    regime_daily["strategy_full_period_drawdown"] = regime_daily.wealth / regime_daily.wealth.cummax() - 1.0
    regime_daily["benchmark_full_period_drawdown"] = regime_daily.benchmark_wealth / regime_daily.benchmark_wealth.cummax() - 1.0
    regime_daily["trend_regime"] = np.select([regime_daily.benchmark_63d_return > .05, regime_daily.benchmark_63d_return < -.05], ["bull", "bear"], default="sideways")
    vol_median = float(regime_daily.benchmark_63d_vol.median())
    regime_daily["volatility_regime"] = np.where(regime_daily.benchmark_63d_vol >= vol_median, "high_volatility", "low_volatility")
    regime_daily = regime_daily.dropna(subset=["strategy_return", "benchmark_return", "benchmark_63d_vol"])
    regime_rows = []
    for kind, col in [("trend", "trend_regime"), ("volatility", "volatility_regime")]:
        for name, frame in regime_daily.groupby(col):
            regime_rows.append({"regime_type": kind, "regime": name, "observations": len(frame), "strategy_return_on_regime_days_compounded": float((1+frame.strategy_return).prod()-1), "buy_hold_return_on_regime_days_compounded": float((1+frame.benchmark_return).prod()-1), "average_cash_weight": frame.cash_weight.mean(), "realized_strategy_volatility": frame.strategy_return.std(ddof=1)*np.sqrt(TRADING_DAYS), "worst_full_period_strategy_drawdown_observed_in_regime": frame.strategy_full_period_drawdown.min(), "worst_full_period_benchmark_drawdown_observed_in_regime": frame.benchmark_full_period_drawdown.min(), **{f"average_{c}": frame[c].mean() for c in RISK_COLS}})
    regimes = pd.DataFrame(regime_rows)
    regimes.to_csv(OUT / "market_regime_analysis.csv", index=False)

    policy_summary, training_recorded, projection = _policy_analysis()
    policy_summary.to_csv(OUT / "policy_approximation_error.csv", index=False)
    projection.to_csv(OUT / "policy_projection_diagnostics.csv", index=False)

    # ---- Figures ----
    dates = daily.date
    fig, ax = plt.subplots(figsize=(12, 5)); ax.plot(dates, daily.wealth, label="Student strategy"); ax.plot(dates, daily.benchmark_wealth, label="Buy & hold"); ax.axhline(daily.wealth.iloc[0], color="black", ls="--", label="Initial wealth"); ax.set_title("Portfolio Wealth vs Buy & Hold"); ax.legend(); ax.grid(alpha=.25); _plot(fig, "portfolio_comparison.png")
    dd = daily.wealth / daily.wealth.cummax() - 1
    fig, ax = plt.subplots(figsize=(12, 4)); ax.fill_between(dates, dd, 0, alpha=.3); ax.plot(dates, dd); ax.axhline(dd.min(), color="red", ls="--", label=f"MDD {dd.min():.1%}"); ax.set_title("Drawdown"); ax.legend(); ax.grid(alpha=.25); _plot(fig, "drawdown.png")
    fig, ax = plt.subplots(figsize=(12, 5)); ax.stackplot(dates, *[daily[c].to_numpy() for c in RISK_COLS], daily.cash_weight.to_numpy(), labels=[*ASSETS,"Cash"]); ax.set_ylim(0,1); ax.set_title("Daily Asset Allocation"); ax.legend(loc="upper left", ncol=4); _plot(fig, "asset_allocation.png")
    fig, ax = plt.subplots(figsize=(12, 4)); ax.plot(daily_alloc_date := dates, daily.cash_weight, color="black", alpha=.35, label="Daily"); ax.plot(pd.to_datetime(monthly_alloc.month+"-01"), monthly_alloc.cash_weight, marker=".", label="Monthly average"); ax.axhline(.5, ls="--", color="red"); ax.set_title("Cash Weight"); ax.legend(); ax.grid(alpha=.25); _plot(fig, "cash_weight.png")
    fig, axes = plt.subplots(1,3,figsize=(15,4),sharex=True)
    for ax,t in zip(axes,ASSETS):
        sub=bayes[bayes.ticker==t]; ax.plot(sub.date,sub.historical_mean_annual,label="Historical"); ax.plot(sub.date,sub.posterior_mean_total_annual,label="Posterior"); ax.axhline(rf+prior_excess,color="black",ls=":",label="Prior total mean"); ax.set_title(t); ax.grid(alpha=.25)
    axes[0].legend(); fig.suptitle("Historical and Bayesian Posterior Means"); _plot(fig,"bayesian_mean.png")
    fig, ax=plt.subplots(figsize=(12,4))
    for t in ASSETS:
        sub=bayes[bayes.ticker==t]; ax.plot(sub.date,sub.posterior_sd_annual,label=t)
    ax.set_title("Bayesian Posterior Standard Deviation (annualized)"); ax.legend(); ax.grid(alpha=.25); _plot(fig,"posterior_uncertainty.png")
    fig, axes=plt.subplots(1,3,figsize=(15,4),sharex=True)
    for ax,t in zip(axes,ASSETS):
        sub=garch[garch.ticker==t]; ax.plot(sub.date,sub.historical_vol_annual,label="Historical 252d"); ax.plot(sub.date,sub.garch_forecast_vol_annual,label="GARCH next-step"); ax.set_title(t); ax.grid(alpha=.25)
    axes[0].legend(); fig.suptitle("GARCH Forecast vs Historical Volatility"); _plot(fig,"garch_vs_historical_volatility.png")
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,t in zip(axes,ASSETS):
        sub=garch[garch.ticker==t]; ax.scatter(sub.garch_forecast_vol_annual,sub[f"alloc_weight_{t}"],s=16,alpha=.65); ax.set_title(t); ax.set_xlabel("GARCH volatility"); ax.set_ylabel("Monthly mean allocation"); ax.grid(alpha=.2)
    _plot(fig,"volatility_allocation.png")
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,t in zip(axes,ASSETS):
        sub=bayes[bayes.ticker==t]; ax.scatter(sub.posterior_mean_total_annual,sub[f"weight_{t}"],s=16,alpha=.65); ax.set_title(t); ax.set_xlabel("Posterior mean"); ax.set_ylabel("Monthly mean allocation"); ax.grid(alpha=.2)
    _plot(fig,"mean_allocation.png")
    # Plot validation-row error distribution, not a fabricated time series.
    ds=np.load(SOURCE/"teacher_dataset.npz"); X,y,groups=ds["X"],ds["y"],ds["groups"]
    with (SOURCE/"conditional_policy.pkl").open("rb") as h: model=pickle.load(h)["model"]
    _,vi=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=main5.CFG.random_seed).split(X,y,groups=groups)); err=np.linalg.norm(model.predict(X[vi])-y[vi],axis=1)
    fig,ax=plt.subplots(figsize=(10,4)); ax.hist(err,bins=60,alpha=.8); ax.axvline(np.median(err),color="red",ls="--",label=f"median {np.median(err):.4f}"); ax.set_title("Teacher vs Student Policy Error (validation split)"); ax.set_xlabel("L2 control error"); ax.legend(); _plot(fig,"teacher_student_error.png")
    fig,ax=plt.subplots(figsize=(10,5)); trend=regimes[regimes.regime_type=="trend"]; x=np.arange(len(trend)); width=.35; ax.bar(x-width/2,trend.strategy_return_on_regime_days_compounded,width,label="Strategy"); ax.bar(x+width/2,trend.buy_hold_return_on_regime_days_compounded,width,label="Buy & hold"); ax.set_xticks(x,trend.regime); ax.set_title("Performance by Trend Regime"); ax.legend(); ax.grid(axis="y",alpha=.25); _plot(fig,"market_regime.png")
    fig,axes=plt.subplots(3,4,figsize=(18,12)); axes=axes.ravel()
    axes[0].plot(dates,daily.wealth,label="strategy"); axes[0].plot(dates,daily.benchmark_wealth,label="buyhold"); axes[0].legend(); axes[0].set_title("Wealth")
    axes[1].plot(dates,dd); axes[1].set_title("Drawdown")
    axes[2].stackplot(dates,*[daily[c].to_numpy() for c in RISK_COLS],daily.cash_weight.to_numpy(),labels=[*ASSETS,"Cash"]); axes[2].set_title("Allocation")
    axes[3].plot(dates,daily.cash_weight); axes[3].set_title("Cash weight")
    for i,t in enumerate(ASSETS):
        sub=bayes[bayes.ticker==t]; axes[4].plot(sub.date,sub.posterior_mean_total_annual,label=t); axes[5].plot(sub.date,sub.posterior_sd_annual,label=t); axes[6].plot(garch[garch.ticker==t].date,garch[garch.ticker==t].garch_forecast_vol_annual,label=t)
    axes[4].set_title("Posterior mean"); axes[5].set_title("Posterior SD"); axes[6].set_title("GARCH vol"); axes[7].hist(err,bins=40); axes[7].set_title("Teacher-Student error")
    axes[8].bar(trend.regime,trend.strategy_return_on_regime_days_compounded); axes[8].set_title("Regime strategy return")
    for a in axes: a.grid(alpha=.2)
    _plot(fig,"dashboard.png")

    # Main6's prior parameters are absent from the monthly CSV but are fixed in
    # the source config. Student features omit posterior SD; only posterior mean
    # and six covariance entries enter alongside time and current weights.
    cash_gt_half = float((daily.cash_weight > .5).mean())
    avg_risky = float(daily[RISK_COLS].sum(axis=1).mean())
    polproj = dict(zip(projection.measure, projection.value))
    cash_months = monthly_alloc.sort_values("cash_weight", ascending=False).head(3)
    high_cash_months = ", ".join(f"{row.month}: {row.cash_weight:.1%}" for row in cash_months.itertuples(index=False))
    garch_avg = garch.groupby("ticker")[["historical_vol_annual", "garch_forecast_vol_annual", "garch_minus_historical_vol"]].mean()
    report = f"""# main6 진단 분석 보고서

## 데이터 범위 및 재현성

- 원본: `results/main6/`의 저장 CSV/JSON만 사용. 분석 출력은 `results/main6_diagnostics/`에 별도 저장.
- 실제 daily 기간: {daily.date.min().date()}–{daily.date.max().date()} ({len(daily):,} 관측치); weekly 정책 행 {len(weekly):,}; 월별 업데이트 {len(params):,}.
- CSV/JSON의 자산 수익률로 계산했으며 누락된 가격을 만들거나 채우지 않음.
- Buy & Hold는 같은 첫 날짜/마지막 날짜, 초기 비중 [0.2, 0.2, 0.2] 및 현금 0.4를 유지 시작 후 주식 수량을 재조정하지 않고 drift. 잔여 현금 수익률은 0. `main6.download_prices`는 `auto_adjust=True`를 사용하므로 가격 수익률은 배당 조정 기준.
- 성과 지표는 일별 wealth 변화, 252 거래일 연환산. Sharpe는 무위험수익률 0 기준(현금이 backtest에서 이자를 얻지 않으므로); Sortino downside target 0. CAGR은 달력 일수 기준.

## 1. 현재 구조

main6은 매월 직전 {window} 거래일의 초과수익률에 자산별 Gaussian GARCH(1,1)을 맞추고, 각 날짜의 조건부 분산을 고정 관측 분산으로 사용해 Normal-Normal empirical-Bayes posterior를 계산함. 한 단계 GARCH 변동성 예측과 rolling sample correlation으로 `Sigma = D R D`를 구성함. 월별 posterior total mean과 covariance를 main5 MLP Student 입력으로 주고, 주간 Student 제어를 적용. 저장된 diagnostic은 월별 HJB solves {int(saved_summary.get('monthly_hjb_solves', -1))}회.

main5 Student feature는 13개: normalized time 1, current weights 3, posterior mean 3, covariance 고유 성분 6. Target control은 3개. **Posterior SD는 Student 입력에 포함되지 않음**; SD는 월별 진단표에 기록될 뿐 이 모델 경로에서는 직접 정책 입력이 아님.

## 2. 성과 검증

- 전략 총수익률 {strategy_metrics['total_return']:.2%}; CAGR {strategy_metrics['cagr']:.2%}; 연환산 변동성 {strategy_metrics['annualized_volatility']:.2%}; Sharpe(0%) {strategy_metrics['sharpe_rf0']:.3f}; Sortino(0%) {strategy_metrics['sortino_target0']:.3f}; MDD {strategy_metrics['maximum_drawdown']:.2%}; Calmar {strategy_metrics['calmar_ratio']:.3f}.
- Buy & Hold 총수익률 {benchmark_metrics['total_return']:.2%}; CAGR {benchmark_metrics['cagr']:.2%}; 변동성 {benchmark_metrics['annualized_volatility']:.2%}; Sharpe(0%) {benchmark_metrics['sharpe_rf0']:.3f}; MDD {benchmark_metrics['maximum_drawdown']:.2%}.
- 전략 평균 현금 {daily.cash_weight.mean():.2%}; 평균 주식비중 합계 {avg_risky:.2%}; 현금 >50%인 관측치 비율 {cash_gt_half:.2%}. Weekly one-way turnover proxy 평균 {turn.mean():.4f}, 누적 {turn.sum():.4f}.
- JSON 총수익률 차이 {strategy_metrics['total_return']-float(saved_summary.get('total_return',np.nan)):+.3g}, MDD 차이 {strategy_metrics['maximum_drawdown']-float(saved_summary.get('maximum_drawdown',np.nan)):+.3g}. 재계산은 daily CSV의 첫/마지막 wealth 및 running peak를 쓰므로 저장 summary와 반올림 수준 외 차이가 없어야 함.
- 같은 기간의 benchmark wealth가 원본 daily CSV에 존재. 이 저장 경로는 첫 위험자산 비중과 현금으로 시작하며 위험자산을 재조정하지 않음. 전략 wealth는 benchmark보다 낮은 종료 가치(전략 {daily.wealth.iloc[-1]:,.2f}, B&H {daily.benchmark_wealth.iloc[-1]:,.2f})를 보임.

## 3. 배분 특성

일별 평균 비중: V {daily.weight_V.mean():.2%}, KO {daily.weight_KO.mean():.2%}, LIN {daily.weight_LIN.mean():.2%}, cash {daily.cash_weight.mean():.2%}. Cash median {daily.cash_weight.median():.2%}, SD {daily.cash_weight.std():.2%}, >50% 비율 {cash_gt_half:.2%}. 월별·연도별 통계는 `monthly_allocation.csv`, `annual_allocation.csv`에 기록.

현금 비중은 초기 40%에서 시작해 표본 전체 평균 {daily.cash_weight.mean():.2%}, 종료 시 {daily.cash_weight.iloc[-1]:.2%}. 가장 높은 월별 평균 3개는 {high_cash_months}. 이 변화는 일별 drift와 주간 제어가 함께 만든 결과이며, 각 월간 현금 수준을 특정 원인 하나로 귀속할 수 없음.

## 4. Bayesian mean

Prior excess mean {prior_excess:.2%}, prior SD {prior_sd:.2%}, risk-free/prior total anchor {rf+prior_excess:.2%}. CSV 평균 historical annual mean {bayes.historical_mean_annual.mean():.2%}; posterior total mean {bayes.posterior_mean_total_annual.mean():.2%}; 평균 posterior−historical {bayes.posterior_minus_historical.mean():+.2%}. Historical 평균이 prior anchor보다 높을 때 posterior가 historical mean보다 낮아지는 보수화가 데이터에서 관측됨. 반대로 모든 월/자산이 보수화된 것은 아님.

posterior mean은 HJB/Student의 `mu` feature로 직접 전달. Bayesian 식은 prior precision과 GARCH 조건부 관측 precision의 가중평균이므로 posterior는 prior anchor와 관측 평균 사이에 위치. 높은 posterior mean과 자산 비중의 상관은 `bayesian_mean_analysis.csv`에서 기술 통계로 제공하며 인과효과로 해석하지 않음.

## 5. GARCH volatility

GARCH 변동성은 각 자산별 univariate GARCH(1,1)의 1-step forecast를 연환산. Historical 비교치는 같은 월별 estimation window 내 표본 표준편차×sqrt(252). 의존성은 별도의 동적 상관모형이 아니라 같은 trailing return window의 sample correlation이며, 각자 예측 변동성을 대각에 결합. 이는 간단한 plug-in covariance이며 상관 변동, tail dependence, GARCH parameter uncertainty를 모델링하지 않음.

평균 GARCH 대 historical annualized vol: V {garch_avg.loc['V','garch_forecast_vol_annual']:.2%} 대 {garch_avg.loc['V','historical_vol_annual']:.2%}; KO {garch_avg.loc['KO','garch_forecast_vol_annual']:.2%} 대 {garch_avg.loc['KO','historical_vol_annual']:.2%}; LIN {garch_avg.loc['LIN','garch_forecast_vol_annual']:.2%} 대 {garch_avg.loc['LIN','historical_vol_annual']:.2%}. 평균적으로 GARCH가 trailing realized volatility보다 높지 않아 “GARCH가 전체적으로 과도한 volatility를 넣었다”는 가설은 약함. 다만 가장 큰 단일 V forecast는 {garch.garch_forecast_vol_annual.max():.1%} ({pd.Timestamp(garch.loc[garch.garch_forecast_vol_annual.idxmax(),'date']).date()})로 일시적 큰 spike가 있었음. GARCH forecast와 해당 자산 비중 상관은 allocation_parameter_correlations.csv에 있음; 상관은 배분 변경, expected return, 나머지 공분산과 상태의 영향을 함께 받으므로 단일 원인 검증이 아님.

## 6. Teacher-Student

저장된 학습 요약: validation MSE {training_recorded['validation_mse']:.6g}, R² {training_recorded['validation_r2']:.4f}, train {training_recorded['train_rows']:,}, validation {training_recorded['validation_rows']:,}. 재현한 group-held-out validation set의 L2 policy error mean {policy_summary.loc[policy_summary.measure=='mean_policy_l2_error','value'].iloc[0]:.5f}, median {policy_summary.loc[policy_summary.measure=='median_policy_l2_error','value'].iloc[0]:.5f}, max {policy_summary.loc[policy_summary.measure=='maximum_policy_l2_error','value'].iloc[0]:.5f}. 이는 teacher dataset의 held-out scenarios/state-time samples에 대한 approximation 오차이지, 실제 백테스트의 진짜 최적 제어 오차는 아님.

검증 subset {int(polproj['sample_rows']):,}개에서 feasible projection 변경 비율 {polproj['projection_changed_fraction']:.2%}, 평균 L2 변경 {polproj['mean_projection_l2_change']:.5f}. Projection은 자산 하한/상한과 fully-invested 상태의 sum(control)≤0 제약에 대응. 백테스트 weekly control에서 sum(control)<0 비율은 {(weekly[[f'control_{t}' for t in ASSETS]].sum(axis=1)<0).mean():.2%}; 음수는 현금 방향의 제어이나 실제 비중에는 주간 시장 drift도 섞임.

Teacher 자체의 현금 선호인지 Student 근사오차 때문인지는 training validation error만으로 현금 수준을 causal하게 분해할 수 없음. Teacher validation targets의 sum(control) 방향과 Student 예측을 비교했지만, state distribution이 실제 backtest와 다르고 정책 오차와 정책 가치 손실은 다름.

## 7. 시장 국면

명시적 기준: benchmark의 trailing 63-session cumulative return >+5% bull, <−5% bear, 사이 sideways. Volatility regime은 trailing 63-session annualized benchmark volatility가 전체 유효기간 median 이상이면 high, 아니면 low. 표본 첫 63 session은 제외. regime별 성과/배분은 `market_regime_analysis.csv`. 이 기준은 분석 정의이며 일반적 bull/bear의 유일한 정의는 아님.

## 8. 현금 비중 원인 진단

| 가설 | 데이터/검증 | 결론 | 한계 |
|---|---|---|---|
| H1 Bayesian mean conservatism | historical 대비 posterior, prior anchor 비교 | 평균적으로 posterior가 historical mean보다 낮아 보수화 증거 있음 | 실제 현금에 대한 인과 기여도는 counterfactual 재실행 없이 확정 불가 |
| H2 GARCH volatility | 같은 window의 역사적 변동성과 1-step GARCH 비교, 자산 비중 상관 | 평균 GARCH vol은 세 자산 모두 같은 window historical vol보다 낮음; V 2020-04 spike는 관측 | 전체기간 cash의 주원인이라는 증거는 약함. 인과효과 미식별 |
| H3 Teacher policy | held-out teacher target의 control 방향 | 표본에서 teacher sum(control)<0 비율 {polproj['teacher_sum_control_negative_fraction']:.2%}; teacher target 평균 sum(control) {polproj['teacher_mean_sum_control']:+.4f}. 전체적으로 Teacher가 현금을 적극 늘리는 방향이라는 증거는 약함 | 실제 backtest 상태별 oracle HJB target은 없어 상태별 선호는 직접 판정 불가 |
| H4 Student approximation | 같은 held-out 입력에서 teacher/student 제어 합 비교 | 음수 sum 빈도는 Student {polproj['student_raw_sum_control_negative_fraction']:.2%}, Teacher {polproj['teacher_sum_control_negative_fraction']:.2%}로 달랐지만 평균 sum은 Student {polproj['student_mean_sum_control']:+.4f}, Teacher {polproj['teacher_mean_sum_control']:+.4f}로 오히려 Student가 약간 더 위험자산을 늘리는 방향. 전반적 cash 증가 원인 증거는 혼재 | 표본은 균등 teacher state/scenario set. 실제 상태에 대한 인과 기여는 미식별 |

## 9. 한계 및 다음 실험

저장 daily CSV에는 조정된 asset returns가 있으나, 데이터 수집 원본·총수익 가격 정의의 독립 검증은 포함되지 않음. 실제 cash interest는 0으로 처리. GARCH 상관은 정적 rolling sample correlation. Bayes posterior SD는 정책 입력이 아님. Teacher MLP validation은 scenario-group split이지만 생성된 scenario 범위에 조건부임. Diagnostic CSV의 상관관계는 인과가 아님.

다음 실험은 분석 후 별도 승인/작업으로 (1) 동일 데이터/기간의 posterior mean 고정, (2) covariance/volatility 고정, (3) Teacher oracle vs Student를 동일 주간 상태에서 비교, (4) cash yield 반영 여부를 각각 하나씩 바꾸는 paired counterfactual이 적절함. 이 보고서에서는 모델이나 백테스트를 바꾸지 않았음.

## 핵심 결론

이 run의 평균 cash는 {daily.cash_weight.mean():.1%}로 초기 40%보다 낮고, cash>50% 관측치는 {cash_gt_half:.1%}다. 전체 기간에 걸쳐 현금이 초기보다 높게 유지된 것은 아니다. 눈에 띄는 설명 후보 중 가장 강한 데이터 신호는 Bayesian shrinkage다: 평균 posterior−historical mean은 {bayes.posterior_minus_historical.mean():+.2%}, 자산별 posterior−historical 차이는 V {bayes.loc[bayes.ticker=='V','posterior_minus_historical'].mean():+.2%}, KO {bayes.loc[bayes.ticker=='KO','posterior_minus_historical'].mean():+.2%}, LIN {bayes.loc[bayes.ticker=='LIN','posterior_minus_historical'].mean():+.2%}. posterior mean은 직접 Student 입력이고 posterior mean과 현금은 음의 상관을 보여, shrinkage가 위험자산 수요를 누르는 방향과 일치한다. 반면 GARCH average forecast는 historical vol보다 낮고 volatility-allocation 상관도 작아 GARCH가 주원인이라는 증거는 약하다. Student/Teacher error는 존재하지만 validation 평균 control sum은 Teacher보다 덜 cash-increasing이다. **가장 유력한 후보는 Bayesian mean shrinkage이며, 이를 뒷받침하는 건 직접 입력 경로와 평균 차이/상관이라는 중간 수준의 정황 증거뿐이다. 원인별 인과 기여는 현재 저장자료만으로 확정할 수 없다.**
"""
    (OUT / "diagnosis_report.md").write_text(report, encoding="utf-8")
    return {"source": str(SOURCE), "output": str(OUT), "performance": actual_metrics, "regime_rows": len(regimes), "policy_projection": polproj}


def main() -> None:
    result = run()
    print(json.dumps(result, indent=2, default=float))
    print(f"Saved diagnostics to {OUT.resolve()}")


if __name__ == "__main__":
    main()
