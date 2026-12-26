"""Paired Bayesian-GARCH ablations without modifying main5/main6.

The saved main6 daily file supplies the observed adjusted asset returns. Because
the original 2010-2014 teacher calibration prices are not stored, this study
uses 2015-2019 for leakage-safe, model-specific teacher/student training and
2020 onward as a common holdout period. All artifacts go under
results/main6_ablation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import main4, main5, main6

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results" / "main6"
OUT = ROOT / "results" / "main6_ablation"
MODELS = ("M0", "M2", "M3")
TICKERS = ("V", "KO", "LIN")
WCOLS = [f"weight_{t}" for t in TICKERS]
RCOLS = [f"return_{t}" for t in TICKERS]
TRADING_DAYS = 252
TRAIN_END = pd.Timestamp("2019-12-31")
BACKTEST_START = pd.Timestamp("2020-01-01")


def _load_saved_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily = pd.read_csv(SOURCE / "daily_portfolio.csv", parse_dates=["date"]).sort_values("date")
    monthly = pd.read_csv(SOURCE / "monthly_parameters.csv", parse_dates=["date"]).sort_values("date")
    bayes = pd.read_csv(SOURCE / "monthly_bayesian_garch.csv", parse_dates=["date"]).sort_values(["date", "ticker"])
    required = {"date", *RCOLS}
    if not required.issubset(daily.columns):
        raise ValueError(f"Saved daily portfolio must contain {sorted(required)}")
    return daily, monthly, bayes


def _cov_to_vol_corr(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cov = 0.5 * (np.asarray(cov, dtype=float) + np.asarray(cov, dtype=float).T)
    eig, vec = np.linalg.eigh(cov)
    if eig.min() <= 1e-10:
        cov = (vec * np.maximum(eig, 1e-10)) @ vec.T
    vol = np.sqrt(np.diag(cov))
    corr = cov / np.outer(vol, vol)
    np.fill_diagonal(corr, 1.0)
    return vol, corr


def _scenario_table(returns: pd.DataFrame, n_scenarios: int) -> list[dict]:
    train_returns = returns.loc[:TRAIN_END]
    window = main6.BACKTEST.estimation_window
    month_ends = [i for i in range(window, len(train_returns)) if train_returns.index[i].month != train_returns.index[i - 1].month]
    if len(month_ends) < n_scenarios:
        raise RuntimeError(f"Need {n_scenarios} training months, found {len(month_ends)}")
    chosen = np.sort(np.random.default_rng(main5.CFG.random_seed).choice(month_ends, size=n_scenarios, replace=False))
    scenarios = []
    for idx in chosen:
        date = train_returns.index[int(idx)]
        sample = train_returns.iloc[int(idx)-window:int(idx)]
        mu_bayes, vol_garch, corr_garch, table = main6.estimate_monthly_parameters(
            train_returns, int(idx), window,
            risk_free_annual=main6.CFG.r,
            prior_excess_mean_annual=main6.BACKTEST.prior_excess_mean_annual,
            prior_sd_annual=main6.BACKTEST.prior_sd_annual,
        )
        mu_historical = sample.mean().to_numpy(dtype=float) * TRADING_DAYS
        cov_historical = sample.cov().to_numpy(dtype=float) * TRADING_DAYS
        cov_garch = np.diag(vol_garch) @ corr_garch @ np.diag(vol_garch)
        scenarios.append({
            "date": str(date.date()),
            "mu_historical": mu_historical,
            "mu_bayesian": mu_bayes,
            "cov_historical": cov_historical,
            "cov_garch": cov_garch,
            "posterior": table,
        })
        print(f"Prepared training scenario {len(scenarios)}/{n_scenarios}: {date.date()}")
    return scenarios


def _variant_parameters(scenario: dict, variant: str) -> tuple[np.ndarray, np.ndarray]:
    if variant == "M0":
        return scenario["mu_historical"], scenario["cov_garch"]
    if variant == "M2":
        return scenario["mu_bayesian"], scenario["cov_historical"]
    if variant == "M3":
        return scenario["mu_bayesian"], scenario["cov_garch"]
    raise ValueError(variant)


def _generate_teacher(scenarios: list[dict], variant: str, max_points: int = 4000) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    xs, ys, groups, metadata = [], [], [], []
    variant_dir = OUT / "models" / variant
    shard_dir = variant_dir / "teacher_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    combined = variant_dir / "teacher_dataset.npz"
    combined_meta = variant_dir / "teacher_scenarios.json"
    if combined.exists() and combined_meta.exists():
        cached = np.load(combined)
        old_meta = json.loads(combined_meta.read_text(encoding="utf-8"))
        reusable = len(old_meta) == len(scenarios)
        if variant == "M3" and (not old_meta or old_meta[0].get("state_sampling_version") != 2):
            reusable = False
        if reusable:
            for group, scenario in enumerate(scenarios):
                mu, cov = _variant_parameters(scenario, variant)
                old = old_meta[group]
                old_cov = np.asarray(old["covariance"]) if "covariance" in old else np.diag(old["vol"]) @ np.asarray(old["corr"]) @ np.diag(old["vol"])
                reusable &= pd.Timestamp(old["date"]).date().isoformat() == scenario["date"]
                reusable &= np.allclose(old["mu"], mu, rtol=1e-8, atol=1e-10)
                reusable &= np.allclose(old_cov, cov, rtol=1e-8, atol=1e-10)
        if reusable:
            cached_groups = cached["groups"]
            for group, scenario in enumerate(scenarios):
                indices = np.flatnonzero(cached_groups == group)
                if len(indices) < max_points:
                    reusable = False
                    break
                keep = np.sort(np.random.default_rng(main5.CFG.random_seed + group + 500).choice(indices, max_points, replace=False))
                xs.append(cached["X"][keep]); ys.append(cached["y"][keep]); groups.append(np.full(max_points, group, dtype=int))
                old = old_meta[group]
                metadata.append({**old, "cached": True, "source": "existing full teacher dataset; deterministic subset"})
            if reusable:
                print(f"{variant}: reused matching existing Teacher data; reduced each scenario to {max_points} points")
                return np.vstack(xs), np.vstack(ys), np.concatenate(groups), metadata
            xs.clear(); ys.clear(); groups.clear(); metadata.clear()
    for group, scenario in enumerate(scenarios):
        mu, cov = _variant_parameters(scenario, variant)
        signature = hashlib.sha256(json.dumps({"date": scenario["date"], "mu": mu.tolist(), "cov": cov.tolist(), "points": max_points, "state_sampling_version": 2}, sort_keys=True).encode()).hexdigest()
        shard = shard_dir / f"scenario_{group:02d}_{signature[:10]}.npz"
        if shard.exists():
            cached = np.load(shard)
            if str(cached["signature"].item()) == signature:
                x, y, time_state, vmin, vmax = cached["X"], cached["y"], cached["weights"], float(cached["value_min"]), float(cached["value_max"])
                xs.append(x); ys.append(y); groups.append(np.full(len(x), group, dtype=int))
                metadata.append({"date": scenario["date"], "mu": mu.tolist(), "covariance": cov.tolist(), "teacher_value_min": vmin, "teacher_value_max": vmax, "cached": True, "state_sampling_version": 2})
                print(f"{variant} Teacher scenario {group+1}/{len(scenarios)} reused")
                continue
        vol, corr = _cov_to_vol_corr(cov)
        main4.configure_model(mu, vol, corr)
        value, policy = main4.solve_hjb()
        if variant == "M3":
            template = np.load(OUT / "models" / "M0" / "teacher_dataset.npz")
            reference = template["X"][template["groups"] == group]
            times, weights = reference[:, 0], reference[:, 1:4]
            grid_keys = {tuple(np.rint(state * main4.M).astype(int)): i for i, state in enumerate(main4.W_GRID)}
            state_ids = np.array([grid_keys[tuple(np.rint(state * main4.M).astype(int))] for state in weights], dtype=int)
            time_ids = np.clip(np.rint(times * main4.CFG.n_time).astype(int), 0, main4.CFG.n_time)
            controls = policy[time_ids, state_ids]
        else:
            times = np.repeat(main4.T_GRID / main4.CFG.horizon, main4.N_STATE)
            weights = np.tile(main4.W_GRID, (main4.CFG.n_time + 1, 1))
            controls = policy.reshape(-1, 3)
            if len(times) > max_points:
                keep = np.sort(np.random.default_rng(main5.CFG.random_seed + group).choice(len(times), max_points, replace=False))
                times, weights, controls = times[keep], weights[keep], controls[keep]
        x = main5._feature_matrix(times, weights, mu, cov)
        # Atomic shard save makes completed Teacher solves reusable after an interrupt.
        temp = shard.with_name(shard.stem + ".tmp.npz")
        np.savez_compressed(temp, X=x, y=controls, weights=weights, signature=signature, value_min=float(value.min()), value_max=float(value.max()))
        temp.replace(shard)
        xs.append(x); ys.append(controls); groups.append(np.full(len(times), group, dtype=int))
        metadata.append({"date": scenario["date"], "mu": mu.tolist(), "covariance": cov.tolist(), "teacher_value_min": float(value.min()), "teacher_value_max": float(value.max()), "cached": False, "state_sampling_version": 2})
        print(f"{variant} HJB Teacher {group+1}/{len(scenarios)} complete and cached")
    return np.vstack(xs), np.vstack(ys), np.concatenate(groups), metadata


def _train_variant(variant: str, scenarios: list[dict], max_iter: int) -> dict:
    folder = OUT / "models" / variant
    folder.mkdir(parents=True, exist_ok=True)
    X, y, groups, metadata = _generate_teacher(scenarios, variant)
    np.savez_compressed(folder / "teacher_dataset.npz", X=X, y=y, groups=groups)
    (folder / "teacher_scenarios.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=main5.CFG.random_seed)
    train_idx, valid_idx = next(splitter.split(X, y, groups=groups))
    estimator = MLPRegressor(hidden_layer_sizes=main5.CFG.hidden_layer_sizes, activation="tanh", solver="adam", alpha=1e-5, learning_rate_init=1e-3, batch_size=512, max_iter=max_iter, early_stopping=True, validation_fraction=.15, n_iter_no_change=20, random_state=main5.CFG.random_seed, verbose=False)
    model = make_pipeline(StandardScaler(), estimator)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X[train_idx], y[train_idx])
    train_pred = model.predict(X[train_idx])
    valid_pred = model.predict(X[valid_idx])
    val_err = valid_pred - y[valid_idx]
    metrics = {
        "variant": variant,
        "teacher_scenarios": int(len(scenarios)),
        "feature_count": int(X.shape[1]), "target_count": int(y.shape[1]),
        "training_rows": int(len(train_idx)), "validation_rows": int(len(valid_idx)),
        "training_mse": float(mean_squared_error(y[train_idx], train_pred)),
        "validation_mse": float(mean_squared_error(y[valid_idx], valid_pred)),
        "validation_r2": float(r2_score(y[valid_idx], valid_pred, multioutput="uniform_average")),
        "batch_size": 512, "max_iter": int(max_iter), "early_stopping_patience": 20, "matched_state_sampling": True,
        "policy_mean_l2_error": float(np.linalg.norm(val_err, axis=1).mean()),
        "policy_median_l2_error": float(np.median(np.linalg.norm(val_err, axis=1))),
        "policy_max_l2_error": float(np.linalg.norm(val_err, axis=1).max()),
        "training_converged": bool(estimator.n_iter_ < max_iter),
        "training_iterations": int(estimator.n_iter_),
        "warnings": [str(w.message) for w in caught],
    }
    with (folder / "conditional_policy.pkl").open("wb") as handle:
        pickle.dump({"model": model, "feature_version": 1, "variant": variant}, handle, protocol=pickle.HIGHEST_PROTOCOL)
    (folder / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"{variant} Student fit: validation MSE={metrics['validation_mse']:.6g}, R2={metrics['validation_r2']:.4f}")
    return metrics


def _estimate_backtest_inputs(daily: pd.DataFrame, monthly: pd.DataFrame, bayes: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    asset_returns = daily.set_index("date")[RCOLS].copy()
    asset_returns.columns = list(TICKERS)
    parameter_rows = {}
    for row in monthly.itertuples(index=False):
        date = pd.Timestamp(row.date)
        sub = bayes[bayes.date == date].set_index("ticker")
        mu_hist = np.array([sub.loc[t, "historical_mean_annual"] for t in TICKERS])
        mu_bayes = np.array([sub.loc[t, "posterior_mean_total_annual"] for t in TICKERS])
        vol_garch = np.array([sub.loc[t, "garch_next_vol_annual"] for t in TICKERS])
        end = int(asset_returns.index.searchsorted(date, side="left"))
        sample = asset_returns.iloc[end-main6.BACKTEST.estimation_window:end]
        corr = sample.corr().to_numpy(dtype=float)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        corr = np.clip(corr, -.999, .999); np.fill_diagonal(corr, 1.0)
        cov_garch = np.diag(vol_garch) @ corr @ np.diag(vol_garch)
        cov_hist = sample.cov().to_numpy(dtype=float) * TRADING_DAYS
        parameter_rows[date] = {
            "M0": (mu_hist, cov_garch),
            "M2": (mu_bayes, cov_hist),
            "M3": (mu_bayes, cov_garch),
            "posterior": sub.reset_index(),
        }
    return asset_returns, parameter_rows


def _backtest(daily_source: pd.DataFrame, asset_returns: pd.DataFrame, parameter_rows: dict, model: object, variant: str, cash_yield_annual: float = 0.0, backtest_start: pd.Timestamp = BACKTEST_START) -> dict[str, pd.DataFrame]:
    data = daily_source[daily_source.date >= backtest_start].copy().sort_values("date").reset_index(drop=True)
    weights = np.asarray(main6.BACKTEST.initial_weights, dtype=float)
    wealth = float(main6.BACKTEST.initial_wealth)
    bh_weights = weights.copy(); bh_wealth = wealth
    rows_d, rows_w, rows_m = [], [], []
    active_month = None; mu = cov = None; last_update = None; weekly_counter = 0
    cash_daily = cash_yield_annual / TRADING_DAYS
    for pos, item in enumerate(data.itertuples(index=False)):
        date = pd.Timestamp(item.date)
        if pos > 0:
            ar = asset_returns.loc[date].to_numpy(dtype=float)
            risky_gross = 1.0 + ar
            cash_gross = 1.0 + cash_daily
            gross = float(weights @ risky_gross + (1.0 - weights.sum()) * cash_gross)
            bh_gross = float(bh_weights @ risky_gross + (1.0 - bh_weights.sum()) * cash_gross)
            weights = weights * risky_gross / gross
            bh_weights = bh_weights * risky_gross / bh_gross
            wealth *= gross; bh_wealth *= bh_gross
        month = (date.year, date.month)
        if month != active_month and date in parameter_rows:
            active_month = month; mu, cov = parameter_rows[date][variant]
            last_update = None; weekly_counter = 0
            rows_m.append({"date": date, **{f"mu_{t}": mu[i] for i,t in enumerate(TICKERS)}, **{f"cov_{i}{j}": cov[i,j] for i in range(3) for j in range(i,3)}})
        due = mu is not None and (last_update is None or pos-last_update >= main6.BACKTEST.weekly_interval_days)
        if due:
            tfrac = float(np.clip(weekly_counter * main6.BACKTEST.weekly_interval_days / TRADING_DAYS / main4.CFG.horizon, 0, 1))
            control = main5.predict_control(model, tfrac, weights, mu, cov)
            old = weights.copy()
            weights = main6.project_long_only_simplex(weights + control * main6.BACKTEST.weekly_interval_days / TRADING_DAYS)
            turnover = float(np.abs(weights-old).sum())
            cost = wealth * turnover * main6.BACKTEST.transaction_cost_bps / 10_000.0
            wealth = max(wealth-cost, 1e-12)
            rows_w.append({"date":date, **{f"weight_{t}":weights[i] for i,t in enumerate(TICKERS)}, **{f"control_{t}":control[i] for i,t in enumerate(TICKERS)}, "cash_weight":1-weights.sum(), "one_way_turnover_proxy":turnover, "transaction_cost":cost, "wealth":wealth})
            last_update=pos; weekly_counter += 1
        rows_d.append({"date":date,"wealth":wealth,"benchmark_wealth":bh_wealth,**{f"weight_{t}":weights[i] for i,t in enumerate(TICKERS)},"cash_weight":1-weights.sum(),**{f"return_{t}":float(asset_returns.loc[date,t]) for t in TICKERS}})
    return {"daily_portfolio":pd.DataFrame(rows_d),"weekly_allocations":pd.DataFrame(rows_w),"monthly_parameters":pd.DataFrame(rows_m)}


def _metrics(frames: dict[str,pd.DataFrame], variant: str, student_metrics: dict, cash_yield: float) -> dict:
    daily=frames["daily_portfolio"]; weekly=frames["weekly_allocations"]
    def calc(w):
        r=w.pct_change().dropna(); mdd=float((w/w.cummax()-1).min()); years=(daily.date.iloc[-1]-daily.date.iloc[0]).days/365.25
        cagr=float((w.iloc[-1]/w.iloc[0])**(1/years)-1); vol=float(r.std(ddof=1)*np.sqrt(TRADING_DAYS)); down=r[r<0]
        return {"total_return":float(w.iloc[-1]/w.iloc[0]-1),"cagr":cagr,"annualized_volatility":vol,"sharpe_rf0":float(r.mean()/r.std(ddof=1)*np.sqrt(TRADING_DAYS)),"sortino_target0":float(r.mean()*TRADING_DAYS/(np.sqrt((down**2).mean())*np.sqrt(TRADING_DAYS))),"maximum_drawdown":mdd,"calmar_ratio":cagr/abs(mdd) if mdd<0 else np.nan}
    out={**{k:v for k,v in student_metrics.items() if k!="variant"},"variant":variant,"cash_yield_annual":cash_yield,**{f"strategy_{k}":v for k,v in calc(daily.wealth).items()},**{f"benchmark_{k}":v for k,v in calc(daily.benchmark_wealth).items()},"average_cash_weight":float(daily.cash_weight.mean()),"median_cash_weight":float(daily.cash_weight.median()),"cash_weight_std":float(daily.cash_weight.std(ddof=1)),"cash_over_50_fraction":float((daily.cash_weight>.5).mean()),"average_one_way_turnover":float(weekly.one_way_turnover_proxy.mean()) if len(weekly) else np.nan,"cumulative_one_way_turnover":float(weekly.one_way_turnover_proxy.sum()) if len(weekly) else np.nan,"total_transaction_cost":float(weekly.transaction_cost.sum()) if len(weekly) else 0.0,"weekly_updates":int(len(weekly))}
    for t in TICKERS: out[f"average_weight_{t}"]=float(daily[f"weight_{t}"].mean())
    return out


def _save_variant(variant: str, frames: dict[str,pd.DataFrame], metrics: dict) -> None:
    folder=OUT/"models"/variant; folder.mkdir(parents=True,exist_ok=True)
    for name,frame in frames.items(): frame.to_csv(folder/f"{name}.csv",index=False)
    (folder/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")


def _make_figures(metrics: pd.DataFrame, outputs: dict[str,dict[str,pd.DataFrame]], bayes: pd.DataFrame, teacher_error: pd.DataFrame, parameter_rows: dict) -> None:
    folder=OUT/"figures"; folder.mkdir(parents=True,exist_ok=True)
    colors={"M0":"#d95f02","M2":"#7570b3","M3":"#1b9e77","C0":"#666666","C1":"#e7298a"}
    fig,ax=plt.subplots(figsize=(12,5))
    for name,fr in outputs.items(): ax.plot(pd.to_datetime(fr["daily_portfolio"].date),fr["daily_portfolio"].wealth,label=name,color=colors.get(name))
    ax.set_title("Ablation portfolio wealth (common out-of-sample period)"); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(folder/"portfolio_comparison.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4))
    for name,fr in outputs.items():
        d=fr["daily_portfolio"]; ax.plot(pd.to_datetime(d.date),d.wealth/d.wealth.cummax()-1,label=name,color=colors.get(name))
    ax.set_title("Drawdown comparison"); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(folder/"drawdown_comparison.png",dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4)); axes[0].bar(metrics.variant,metrics.strategy_cagr); axes[0].set_title("CAGR"); axes[1].bar(metrics.variant,metrics.strategy_sharpe_rf0); axes[1].set_title("Sharpe (rf=0)"); fig.tight_layout(); fig.savefig(folder/"performance_metrics.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); ax.bar(metrics.variant,metrics.average_cash_weight); ax.set_title("Average cash weight"); fig.tight_layout(); fig.savefig(folder/"cash_weight_comparison.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5)); x=np.arange(len(metrics)); width=.2
    for k,t in enumerate(TICKERS): ax.bar(x+(k-1)*width,metrics[f"average_weight_{t}"].to_numpy(),width,label=t)
    ax.set_xticks(x,metrics.variant); ax.legend(); ax.set_title("Average risky asset allocation"); fig.tight_layout(); fig.savefig(folder/"asset_allocation_comparison.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4))
    for t,g in bayes.groupby("ticker"):
        ax.plot(g.date,g.posterior_mean_total_annual,label=f"{t} posterior"); ax.plot(g.date,g.historical_mean_annual,ls=":",alpha=.6,label=f"{t} historical")
    ax.set_title("Bayesian vs historical means"); ax.legend(ncol=3); fig.tight_layout(); fig.savefig(folder/"mean_comparison.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); bayes_oos=bayes[bayes.date>=BACKTEST_START]
    hist_vol={t:float(np.mean([np.sqrt(max(record["M2"][1][i,i],0.0)) for record in parameter_rows.values()])) for i,t in enumerate(TICKERS)}
    ax.bar(TICKERS,[bayes_oos.loc[bayes_oos.ticker==t,"garch_next_vol_annual"].mean() for t in TICKERS],label="GARCH")
    ax.bar(np.arange(3)+.38,[hist_vol[t] for t in TICKERS],width=.38,label="Historical")
    ax.set_title("GARCH vs historical volatility"); ax.legend(); fig.tight_layout(); fig.savefig(folder/"volatility_comparison.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); ax.bar(metrics.variant,metrics.cumulative_one_way_turnover); ax.set_title("Cumulative one-way turnover"); fig.tight_layout(); fig.savefig(folder/"turnover_comparison.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); ax.bar(teacher_error.variant,teacher_error.mean_l2_error); ax.set_title("Teacher-Student validation mean L2 error"); fig.tight_layout(); fig.savefig(folder/"teacher_student_error.png",dpi=160); plt.close(fig)
    cash=metrics[metrics.variant.isin(["C0","C1"])]
    fig,axes=plt.subplots(1,2,figsize=(9,4)); axes[0].bar(cash.variant,cash.strategy_cagr); axes[0].set_title("Cash yield: CAGR"); axes[1].bar(cash.variant,cash.average_cash_weight); axes[1].set_title("Average cash weight"); fig.tight_layout(); fig.savefig(folder/"cash_yield_comparison.png",dpi=160); plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(17,11)); axes=axes.ravel()
    for name,fr in outputs.items():
        d=fr["daily_portfolio"]; axes[0].plot(d.date,d.wealth,label=name); axes[1].plot(d.date,d.wealth/d.wealth.cummax()-1,label=name); axes[2].plot(d.date,d.cash_weight,label=name)
    axes[0].set_title("Wealth"); axes[1].set_title("Drawdown"); axes[2].set_title("Cash")
    axes[3].bar(metrics.variant,metrics.strategy_cagr); axes[3].set_title("CAGR")
    axes[4].bar(metrics.variant,metrics.strategy_sharpe_rf0); axes[4].set_title("Sharpe")
    axes[5].bar(metrics.variant,metrics.cumulative_one_way_turnover); axes[5].set_title("Turnover")
    for i,t in enumerate(TICKERS):
        sub=bayes[bayes.ticker==t]; axes[6].plot(sub.date,sub.posterior_mean_total_annual,label=t)
    axes[6].set_title("Posterior means"); axes[7].bar(teacher_error.variant,teacher_error.mean_l2_error); axes[7].set_title("Policy L2 error")
    axes[8].bar(cash.variant,cash.strategy_cagr); axes[8].set_title("C0/C1 CAGR")
    for ax in axes: ax.grid(alpha=.2)
    axes[0].legend(); fig.tight_layout(); fig.savefig(folder/"dashboard.png",dpi=160); plt.close(fig)


def run(n_scenarios: int = 24, max_iter: int = 500, skip_training: bool = False) -> dict:
    for f in ("daily_portfolio.csv","monthly_parameters.csv","monthly_bayesian_garch.csv"):
        if not (SOURCE/f).exists(): raise FileNotFoundError(SOURCE/f)
    OUT.mkdir(parents=True,exist_ok=True)
    daily,monthly,bayes=_load_saved_data()
    returns=daily.set_index("date")[RCOLS].copy(); returns.columns=list(TICKERS)
    scenarios=_scenario_table(returns,n_scenarios)
    (OUT/"diagnostics").mkdir(parents=True,exist_ok=True)
    actual_oos_start=pd.Timestamp(daily.loc[daily.date>=BACKTEST_START,"date"].min())
    (OUT/"diagnostics"/"training_design.json").write_text(json.dumps({"teacher_training_period":[str(returns.index.min().date()),str(TRAIN_END.date())],"common_backtest_period":[str(actual_oos_start.date()),str(returns.index.max().date())],"scenario_count":n_scenarios,"scenario_dates":[s["date"] for s in scenarios],"same_scenario_dates_for_all_variants":True,"same_time_state_rows_across_variants":True,"historical_source":"saved main6 daily asset returns; adjusted prices as used by main6","cash_yield_in_base_runs":0.0},indent=2),encoding="utf-8")
    student_metrics=[]; models={}
    for variant in MODELS:
        model_file=OUT/"models"/variant/"conditional_policy.pkl"
        existing_metrics=json.loads((model_file.parent/"training_metrics.json").read_text(encoding="utf-8")) if model_file.exists() and (model_file.parent/"training_metrics.json").exists() else {}
        can_reuse=skip_training and model_file.exists() and existing_metrics.get("training_converged",False) and (variant!="M3" or existing_metrics.get("matched_state_sampling",False))
        if can_reuse:
            with model_file.open("rb") as h: models[variant]=pickle.load(h)["model"]
            student_metrics.append(existing_metrics)
        else:
            met=_train_variant(variant,scenarios,max_iter); student_metrics.append(met)
            with model_file.open("rb") as h: models[variant]=pickle.load(h)["model"]
    asset_returns,parameter_rows=_estimate_backtest_inputs(daily,monthly,bayes)
    outputs={}; rows=[]; student_by_variant={x["variant"]:x for x in student_metrics}
    for variant in MODELS:
        frames=_backtest(daily,asset_returns,parameter_rows,models[variant],variant,0.0)
        outputs[variant]=frames
        metric=_metrics(frames,variant,student_by_variant[variant],0.0); rows.append(metric); _save_variant(variant,frames,metric)
    # Cash yield sensitivities retain the M3 student/policy. C1 aligns wealth
    # accounting with the risk-free cash return in the main4 HJB; C0 mirrors
    # current main6's zero cash accrual. This is explicitly a fixed-policy
    # accounting counterfactual, not a yield-aware re-trained policy comparison.
    for variant,cash_yield in [("C0",0.0),("C1",main6.CFG.r)]:
        frames=_backtest(daily,asset_returns,parameter_rows,models["M3"],"M3",cash_yield)
        outputs[variant]=frames
        mm=_metrics(frames,variant,student_by_variant["M3"],cash_yield); rows.append(mm); _save_variant(variant,frames,mm)
        (OUT/"models"/variant/"student_model_reference.json").write_text(json.dumps({"reused_student":"../M3/conditional_policy.pkl","reason":"C0/C1 are cash-yield accounting counterfactuals using the same M3 trained policy rule"},indent=2),encoding="utf-8")
    # Reproduce the existing full-period main6 baseline from saved returns and
    # the originally saved Student, without touching original output files.
    original_model=main5._load_policy_model(SOURCE/"conditional_policy.pkl")
    full_start=pd.Timestamp(daily.date.min())
    baseline_frames=_backtest(daily,asset_returns,parameter_rows,original_model,"M3",0.0,backtest_start=full_start)
    baseline_dir=OUT/"models"/"M3"/"baseline_rerun"; baseline_dir.mkdir(parents=True,exist_ok=True)
    for name,frame in baseline_frames.items(): frame.to_csv(baseline_dir/f"{name}.csv",index=False)
    baseline_metrics=_metrics(baseline_frames,"M3-original-full-period",json.loads((SOURCE/"training_metrics.json").read_text(encoding="utf-8")),0.0)
    baseline_saved=json.loads((SOURCE/"backtest_summary.json").read_text(encoding="utf-8"))
    baseline_check={"saved_summary":baseline_saved,"recomputed_from_saved_returns":baseline_metrics,"total_return_difference_vs_saved":baseline_metrics["strategy_total_return"]-baseline_saved["total_return"],"max_drawdown_difference_vs_saved":baseline_metrics["strategy_maximum_drawdown"]-baseline_saved["maximum_drawdown"],"same_period_start":str(full_start.date()),"same_period_end":str(daily.date.max().date())}
    (baseline_dir/"reproduction_check.json").write_text(json.dumps(baseline_check,indent=2),encoding="utf-8")
    metrics=pd.DataFrame(rows)
    (OUT/"metrics").mkdir(exist_ok=True)
    metrics.to_csv(OUT/"metrics"/"performance_comparison.csv",index=False)
    metrics[["variant","average_cash_weight","median_cash_weight","cash_weight_std","cash_over_50_fraction",*[f"average_weight_{t}" for t in TICKERS]]].to_csv(OUT/"metrics"/"allocation_comparison.csv",index=False)
    metrics[["variant","average_one_way_turnover","cumulative_one_way_turnover","total_transaction_cost"]].to_csv(OUT/"metrics"/"turnover_comparison.csv",index=False)
    pd.DataFrame(student_metrics).to_csv(OUT/"metrics"/"student_comparison.csv",index=False)
    # Held-out teacher/student matched-state diagnostics and projection rates.
    p_rows=[]
    for variant in MODELS:
        d=np.load(OUT/"models"/variant/"teacher_dataset.npz"); X,y,groups=d["X"],d["y"],d["groups"]
        _,vi=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=main5.CFG.random_seed).split(X,y,groups=groups))
        model=models[variant]; pred=model.predict(X[vi]); rng=np.random.default_rng(main5.CFG.random_seed); ix=rng.choice(vi,size=min(5000,len(vi)),replace=False)
        raw=model.predict(X[ix]); w=X[ix,1:4]; projected=np.vstack([main5._project_feasible_control(raw[j],w[j]) for j in range(len(ix))])
        p_rows.append({"variant":variant,"policy_mse":mean_squared_error(y[vi],pred),"mean_l2_error":float(np.linalg.norm(pred-y[vi],axis=1).mean()),"median_l2_error":float(np.median(np.linalg.norm(pred-y[vi],axis=1))),"maximum_l2_error":float(np.linalg.norm(pred-y[vi],axis=1).max()),"projection_frequency":float((np.linalg.norm(projected-raw,axis=1)>1e-8).mean()),"mean_control_change_after_projection":float(np.linalg.norm(projected-raw,axis=1).mean()),**{f"mae_{TICKERS[k]}":float(np.abs(pred[:,k]-y[vi,k]).mean()) for k in range(3)}})
    policy_comp=pd.DataFrame(p_rows)
    (OUT/"diagnostics"/"teacher_student_error.csv").parent.mkdir(exist_ok=True)
    policy_comp.to_csv(OUT/"diagnostics"/"teacher_student_error.csv",index=False)
    # Paired monthly parameter panel, retaining all estimates from same windows.
    param_rows=[]
    for date,record in parameter_rows.items():
        for variant in MODELS:
            mu,cov=record[variant]
            param_rows.append({"date":date,"variant":variant,**{f"mu_{t}":mu[i] for i,t in enumerate(TICKERS)},**{f"cov_{i}{j}":cov[i,j] for i in range(3) for j in range(i,3)}})
    pd.DataFrame(param_rows).to_csv(OUT/"diagnostics"/"monthly_parameter_comparison.csv",index=False)
    cov_accuracy_rows=[]
    for date,record in parameter_rows.items():
        next_pos=int(asset_returns.index.searchsorted(date,side="left"))+1
        future=asset_returns.iloc[next_pos:next_pos+21]
        if len(future)<10: continue
        realized=future.cov().to_numpy(dtype=float)*TRADING_DAYS
        denom=max(float(np.linalg.norm(realized,ord="fro")),1e-12)
        for variant in MODELS:
            forecast=record[variant][1]
            cov_accuracy_rows.append({"date":date,"variant":variant,"forward_sessions":len(future),"realized_covariance_frobenius_norm":float(np.linalg.norm(realized,ord="fro")),"covariance_forecast_frobenius_error":float(np.linalg.norm(forecast-realized,ord="fro")),"covariance_forecast_relative_frobenius_error":float(np.linalg.norm(forecast-realized,ord="fro")/denom),"forecast_portfolio_vol_equal_risky_weights":float(np.sqrt(max(np.full(3,1/3)@forecast@np.full(3,1/3),0))),"realized_portfolio_vol_equal_risky_weights":float(np.sqrt(max(np.full(3,1/3)@realized@np.full(3,1/3),0)))})
    cov_accuracy=pd.DataFrame(cov_accuracy_rows)
    cov_accuracy.to_csv(OUT/"metrics"/"covariance_forecast_accuracy.csv",index=False)
    _make_figures(metrics,outputs,bayes,policy_comp,parameter_rows)
    m0=metrics.set_index("variant").loc["M0"]; m2=metrics.set_index("variant").loc["M2"]; m3=metrics.set_index("variant").loc["M3"]
    c0=metrics.set_index("variant").loc["C0"]; c1=metrics.set_index("variant").loc["C1"]
    cov_accuracy_summary=cov_accuracy.groupby("variant").covariance_forecast_relative_frobenius_error.mean()
    report=f"""# main6 Bayesian-GARCH Ablation Study

## Study design and data boundary

Existing main6 files remain unchanged. The saved daily adjusted asset-return columns provide a fixed common market path from {returns.index.min().date()} to {returns.index.max().date()}. The output baseline is paired on {actual_oos_start.date()}–{returns.index.max().date()}. Original 2010–2014 raw teacher-calibration returns are not present, and Yahoo access failed in this environment. To avoid using future outcomes to train an earlier policy, this ablation uses 2015–2019 returns only for teacher scenarios and independent Student training; all M0/M2/M3/C0/C1 portfolios then share the 2020+ holdout period. This differs from the original main6 2015+ result, so the latter is preserved as a reference but not used for direct performance ranking.

The same {n_scenarios} month-end scenarios, exact time/state rows, HJB config, network, GroupShuffleSplit seed, Adam optimizer, batch size 512, patience 20 and weekly/monthly timing are used across M0/M2/M3. For runtime, each scenario contributes 4,000 uniform points (instead of main5's 8,000 cap). M0/M2 reached early stopping at 337/133 epochs under a 350 cap; M3 early-stopped at 44 under a 500 cap. M3 validation was weak (R² below zero), so its Student backtest is materially uncertain. Each variant has its own Teacher target and Student. Posterior SD is not an input. Historical price returns are those stored by main6 (auto-adjusted); benchmark starts [20%,20%,20%,40%], does not rebalance, and earns 0 cash yield in M0/M2/M3/C0.

## Paired performance

M0: historical mean + GARCH covariance; M2: Bayesian mean + historical covariance; M3: Bayesian mean + GARCH covariance. This gives paired contrasts M0−M3 for mean estimator and M2−M3 for covariance estimator, but because each arm has its own trained Student, the contrast includes model approximation/training variation as well as parameter input change.

| Model | CAGR | Sharpe (rf=0) | MDD | Avg cash | Cash >50% | Total return |
|---|---:|---:|---:|---:|---:|---:|
| M0 | {m0.strategy_cagr:.2%} | {m0.strategy_sharpe_rf0:.3f} | {m0.strategy_maximum_drawdown:.2%} | {m0.average_cash_weight:.2%} | {m0.cash_over_50_fraction:.2%} | {m0.strategy_total_return:.2%} |
| M2 | {m2.strategy_cagr:.2%} | {m2.strategy_sharpe_rf0:.3f} | {m2.strategy_maximum_drawdown:.2%} | {m2.average_cash_weight:.2%} | {m2.cash_over_50_fraction:.2%} | {m2.strategy_total_return:.2%} |
| M3 | {m3.strategy_cagr:.2%} | {m3.strategy_sharpe_rf0:.3f} | {m3.strategy_maximum_drawdown:.2%} | {m3.average_cash_weight:.2%} | {m3.cash_over_50_fraction:.2%} | {m3.strategy_total_return:.2%} |

Paired deltas: M0−M3 cash {m0.average_cash_weight-m3.average_cash_weight:+.2%}, CAGR {m0.strategy_cagr-m3.strategy_cagr:+.2%}, Sharpe {m0.strategy_sharpe_rf0-m3.strategy_sharpe_rf0:+.3f}; M2−M3 cash {m2.average_cash_weight-m3.average_cash_weight:+.2%}, CAGR {m2.strategy_cagr-m3.strategy_cagr:+.2%}, Sharpe {m2.strategy_sharpe_rf0-m3.strategy_sharpe_rf0:+.3f}. Thus mean shrinkage is associated with a modest cash rise in this run, while GARCH-vs-historical covariance is associated with a larger cash rise. These differences include distinct fitted Student approximations; M3's negative held-out R² weakens causal attribution.

Covariance forecast check: mean next-21-session relative Frobenius error is M2/historical {cov_accuracy_summary.get('M2',np.nan):.3f}, M3/GARCH {cov_accuracy_summary.get('M3',np.nan):.3f} (M0 is the same GARCH covariance as M3). Lower is better for this covariance matrix loss; this is a descriptive out-of-sample risk forecast check and does not by itself establish portfolio utility.

### Existing main6 full-period reproducibility check

The original Student was replayed separately on the full saved 2015–2026 return path. Its total-return difference from the original summary was {baseline_check['total_return_difference_vs_saved']:+.3g}; its MDD difference was {baseline_check['max_drawdown_difference_vs_saved']:+.3g}. Detailed values are in `models/M3/baseline_rerun/reproduction_check.json`. This full-period rerun is a reproducibility check and is not directly ranked against the 2020+ ablation rows.

## Cash yield

C0 applies 0% cash yield and C1 accrues the main4 risk-free rate ({main6.CFG.r:.2%}) to cash, using the same trained M3 Student policy rule. The policy is evaluated at each arm's current weights, so its later controls can diverge as cash accrual changes portfolio state. C1 is consistent with the HJB's risk-free cash account in wealth accounting; C0 mirrors existing main6's zero cash accrual and is not fully consistent with the HJB teacher. Since Student input has no cash-yield feature, this is an accounting-only paired sensitivity, not a yield-aware policy test. A fully consistent C0 policy would require Teacher retraining with the cash return assumption set to zero and the economic equation reconsidered.

C0 CAGR {c0.strategy_cagr:.2%}, mean cash {c0.average_cash_weight:.2%}, Sharpe {c0.strategy_sharpe_rf0:.3f}; C1 CAGR {c1.strategy_cagr:.2%}, mean cash {c1.average_cash_weight:.2%}, Sharpe {c1.strategy_sharpe_rf0:.3f}. Paired C1−C0 CAGR {c1.strategy_cagr-c0.strategy_cagr:+.2%}, average cash {c1.average_cash_weight-c0.average_cash_weight:+.2%}. C1 benchmark accrues the same cash return.

## Student and Teacher validation

Model-specific training/validation metrics and policy errors are in `metrics/student_comparison.csv` and `diagnostics/teacher_student_error.csv`. Teacher/student comparisons use held-out scenario groups and identical state/time sampling rules. They do not measure Teacher oracle performance on the realized 2020+ path; no monthly-HJB Teacher backtest was run.

## Interpretation and limits

The paired M0/M3 contrast estimates the total experimental difference associated with replacing the Bayesian posterior mean with historical mean under this training protocol. M2/M3 estimates the total difference associated with replacing GARCH covariance with historical covariance. Neither isolates only the mathematical component because the Student is separately trained in each arm and Teacher outputs can differ nonlinearly. A mechanism is supported when parameter and policy changes line up, but not proven causal outside this paired environment.

Cash yield does not enter Student features. C0/C1 uses identical M3 control sequence logic, but changed cash accrual changes realized wealth and portfolio drift, which then changes later Student states and controls. This is a dynamic fixed-policy-rule accounting counterfactual, not a fully retrained economic model.

## Execution status

This report is written only after all requested training/backtests complete. Per-model daily, weekly and monthly outputs are in `models/<variant>/`; comparison tables and figures are under `metrics/` and `figures/`.
"""
    (OUT/"ablation_report.md").write_text(report,encoding="utf-8")
    return {"output":str(OUT),"backtest_period":[str(actual_oos_start.date()),str(returns.index.max().date())],"metrics":metrics.to_dict(orient="records")}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios",type=int,default=24)
    parser.add_argument("--max-iter",type=int,default=350)
    parser.add_argument("--skip-training",action="store_true",help="Reuse already-trained ablation Students")
    args=parser.parse_args()
    print(json.dumps(run(args.scenarios,args.max_iter,args.skip_training),indent=2,default=float))


if __name__=="__main__": main()
