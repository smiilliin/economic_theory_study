"""Main11: empirical calibration and out-of-sample backtest of Main10 policy."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .main10 import CFG as MAIN10_CFG, MacroModel, _check_config, derivatives, hjb_residual, train


@dataclass(frozen=True)
class Main11Config:
    output_dir: Path = Path(__file__).resolve().parents[2] / "results" / "main11"
    source_daily_csv: Path = Path(__file__).resolve().parents[2] / "results" / "main6" / "daily_portfolio.csv"
    macro_source: str = "fred"  # fred | neutral | csv
    macro_csv: Path | None = None
    tickers: tuple[str, ...] = ("V", "KO", "LIN")
    train_start: str = "2015-01-01"
    train_end: str = "2019-01-01"
    validation_end: str = "2020-01-01"
    backtest_start: str = "2020-01-01"
    end_date: str | None = None
    initial_wealth: float = 100_000.0
    risk_free_rate: float = 0.02
    gamma: float = 3.0
    horizon: float = 7.0
    rebalance_days: int = 5
    transaction_cost_bps: float = 0.0
    macro_state_scale: float = 0.5
    beta_shrinkage_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    rolling_min_train_days: int = 500
    rolling_validation_days: int = 126
    terminal_focus_fraction: float = 0.65
    iterations: int = 1000
    seed: int = 1111


CFG = Main11Config()
TRADING_DAYS = 252.0


def _load_returns(cfg: Main11Config) -> pd.DataFrame:
    if not cfg.source_daily_csv.exists():
        raise FileNotFoundError(f"Actual adjusted-return source not found: {cfg.source_daily_csv}")
    frame = pd.read_csv(cfg.source_daily_csv, parse_dates=["date"]).sort_values("date")
    columns = [f"return_{ticker}" for ticker in cfg.tickers]
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"The saved Main6 file is missing return columns: {missing}")
    returns = frame.set_index("date")[columns].astype(float)
    returns.columns = list(cfg.tickers)
    returns = returns.loc[~returns.index.duplicated(keep="last")].dropna()
    if cfg.end_date:
        returns = returns.loc[returns.index <= pd.Timestamp(cfg.end_date)]
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Actual daily returns contain NaN or infinity")
    return returns


def _load_macro(cfg: Main11Config, dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    if cfg.macro_source == "neutral":
        raw = pd.DataFrame(0.0, index=dates, columns=["TS", "CS"])
        meta = {"source": "neutral", "meaning": "z=0 at every date; macro-conditional effects are not tested"}
    elif cfg.macro_source == "csv":
        if cfg.macro_csv is None or not cfg.macro_csv.exists():
            raise FileNotFoundError("--macro-source csv requires --macro-csv with date,TS,CS columns")
        source = pd.read_csv(cfg.macro_csv, parse_dates=["date"]).set_index("date").sort_index()
        if not {"TS", "CS"}.issubset(source.columns):
            raise ValueError("Macro CSV must contain date, TS, and CS columns")
        raw = source[["TS", "CS"]].reindex(dates).ffill()
        meta = {"source": str(cfg.macro_csv), "meaning": "user supplied term and credit spread series"}
    elif cfg.macro_source == "fred":
        cache=cfg.output_dir/"fred_macro_spreads.csv"
        if cache.exists():
            source=pd.read_csv(cache,parse_dates=["date"]).set_index("date").sort_index()[["TS","CS"]]
            url=str(cache)
        else:
            url = ("https://fred.stlouisfed.org/graph/fredgraph.csv?"
                   f"id=T10Y2Y,BAA10Y&cosd={dates.min():%Y-%m-%d}&coed={dates.max():%Y-%m-%d}")
            try:
                source = pd.read_csv(url, parse_dates=["observation_date"])
            except Exception as exc:
                raise RuntimeError(
                    "Could not download FRED TS/CS data. Use --macro-source neutral for a clearly labeled neutral-state run, "
                    "or pass a local CSV with --macro-source csv --macro-csv PATH."
                ) from exc
            source = source.rename(columns={"observation_date": "date", "DATE": "date", "T10Y2Y": "TS", "BAA10Y": "CS"})
            if "date" not in source or not {"TS", "CS"}.issubset(source.columns):
                raise ValueError(f"Unexpected FRED CSV columns: {list(source.columns)}")
            source = source.set_index("date").sort_index()[["TS", "CS"]].replace(".", np.nan).astype(float)
        # FRED spread series are in percent units. Convert to decimal yields.
        source /= 100.0
        raw = source.reindex(dates).ffill()
        meta = {"source": "FRED T10Y2Y and BAA10Y", "cache_or_url": url,
                "units": "source percent converted to decimal; state standardized on train split"}
    else:
        raise ValueError("macro_source must be fred, neutral, or csv")
    if raw.isna().any().any():
        raise ValueError("Macro series do not cover all stock dates after forward fill")
    # Information available at the previous close only; no same-day release lookahead.
    lagged = raw.shift(1)
    lagged.iloc[0] = raw.iloc[0]
    return lagged, meta


def _fit_empirical_model(returns: pd.DataFrame, raw_macro: pd.DataFrame, cfg: Main11Config):
    train_mask = (returns.index >= pd.Timestamp(cfg.train_start)) & (returns.index < pd.Timestamp(cfg.train_end))
    validation_mask = (returns.index >= pd.Timestamp(cfg.train_end)) & (returns.index < pd.Timestamp(cfg.validation_end))
    if train_mask.sum() < 500:
        raise ValueError(f"Need at least 500 training days; found {int(train_mask.sum())}")
    if validation_mask.sum() < 50:
        raise ValueError(f"Need at least 50 validation days; found {int(validation_mask.sum())}")
    train_dates = returns.index[train_mask]
    macro_train_raw = raw_macro.loc[train_dates]
    center = macro_train_raw.mean().to_numpy(float)
    scale = macro_train_raw.std(ddof=1).to_numpy(float)
    if cfg.macro_source == "neutral":
        scale = np.ones(2)
    scale = np.maximum(scale, 1e-8)
    macro = ((raw_macro.to_numpy(float)-center)/scale)*cfg.macro_state_scale
    z_frame = pd.DataFrame(macro,index=returns.index,columns=["TS_state","CS_state"])
    z = z_frame.to_numpy(float)
    x_train = np.column_stack((np.ones(int(train_mask.sum())),z[train_mask]))
    daily_rf = float(np.expm1(cfg.risk_free_rate/TRADING_DAYS))
    y_train = returns.to_numpy(float)[train_mask]-daily_rf
    coefficients, *_ = np.linalg.lstsq(x_train,y_train,rcond=None)
    # Select a global beta shrinkage factor using expanding, time-ordered folds
    # inside the training period. The 2019 validation year remains untouched.
    train_positions=np.flatnonzero(train_mask)
    fold_records=[];candidate_errors={float(s):[] for s in cfg.beta_shrinkage_grid}
    for fold_start in range(cfg.rolling_min_train_days,len(train_positions),cfg.rolling_validation_days):
        fold_end=min(fold_start+cfg.rolling_validation_days,len(train_positions))
        fit_pos=train_positions[:fold_start];val_pos=train_positions[fold_start:fold_end]
        if len(val_pos)<30: continue
        x_fit=np.column_stack((np.ones(len(fit_pos)),z[fit_pos]))
        y_fit=returns.to_numpy(float)[fit_pos]-daily_rf
        fold_coef,*_=np.linalg.lstsq(x_fit,y_fit,rcond=None)
        x_val=np.column_stack((np.ones(len(val_pos)),z[val_pos]))
        y_val=returns.to_numpy(float)[val_pos]-daily_rf
        row={"train_end":str(returns.index[fit_pos[-1]].date()),"validation_start":str(returns.index[val_pos[0]].date()),
             "validation_end":str(returns.index[val_pos[-1]].date()),"training_observations":len(fit_pos),"validation_observations":len(val_pos)}
        for shrink in candidate_errors:
            beta_fold=fold_coef[1:]*shrink
            alpha_fold=y_fit.mean(axis=0)-z[fit_pos].mean(axis=0)@beta_fold
            mse=float(np.mean((y_val-(alpha_fold+x_val[:,1:]@beta_fold))**2))
            candidate_errors[shrink].append(mse);row[f"mse_beta_scale_{shrink:g}"]=mse
        fold_records.append(row)
    if not fold_records:
        raise ValueError("Rolling beta-shrinkage selection produced no validation folds")
    rolling_mse={str(shrink):float(np.mean(losses)) for shrink,losses in candidate_errors.items()}
    selected_shrink=float(min(candidate_errors,key=lambda s:(np.mean(candidate_errors[s]),s)))
    beta_daily=coefficients[1:]*selected_shrink
    alpha_daily=y_train.mean(axis=0)-z[train_mask].mean(axis=0)@beta_daily
    alpha = alpha_daily*TRADING_DAYS
    beta = beta_daily.T*TRADING_DAYS
    fitted=np.vstack((alpha_daily[None,:],beta_daily))
    residual = y_train-x_train@fitted
    covariance = np.cov(residual,rowvar=False)*TRADING_DAYS
    # Small diagonal shrinkage protects a short, collinear sample while retaining
    # the empirical correlation structure.
    shrinkage=0.05
    covariance=(1-shrinkage)*covariance+shrinkage*np.diag(np.diag(covariance))
    covariance=0.5*(covariance+covariance.T)
    min_eig=float(np.linalg.eigvalsh(covariance).min())
    if min_eig<=1e-9:
        covariance+=np.eye(len(cfg.tickers))*(1e-9-min_eig+1e-9)
    chol=np.linalg.cholesky(covariance)
    log_diag=np.log(np.diag(chol))
    lower=(chol[1,0],chol[2,0],chol[2,1])

    if cfg.macro_source=="neutral":
        kappa=(.65,.8);macro_mean=(0.0,0.0);macro_vol=(0.0,0.0);macro_corr=0.0
        shock_corr=np.zeros((len(cfg.tickers),2))
        ou_residual=np.zeros((int(train_mask.sum())-1,2))
    else:
        z_train=z[train_mask]
        ou_residuals=[]; kappas=[]; means=[]
        for j in range(2):
            lag=z_train[:-1,j]; change=z_train[1:,j]-lag
            design=np.column_stack((np.ones(len(lag)),lag))
            intercept,slope=np.linalg.lstsq(design,change,rcond=None)[0]
            phi=1.0+float(slope)
            if not 0.0<phi<1.0:
                raise ValueError(f"Estimated OU persistence for state {j} is not stable: phi={phi:.6g}")
            kj=-TRADING_DAYS*np.log(phi)
            kappas.append(float(kj));means.append(float(intercept/(1-phi)))
            ou_residuals.append(change-(intercept+slope*lag))
        ou_residual=np.column_stack(ou_residuals)
        q=np.cov(ou_residual,rowvar=False)*TRADING_DAYS
        q=0.5*(q+q.T)
        macro_vol=np.sqrt(np.maximum(np.diag(q),1e-10))
        macro_corr=float(q[0,1]/(macro_vol[0]*macro_vol[1]))
        macro_corr=float(np.clip(macro_corr,-.98,.98))
        # Use the same rows for asset and OU innovations; standardized sample
        # correlation estimates C. Global scaling preserves the joint structure.
        asset_eps=residual[1:]
        cross=np.corrcoef(np.column_stack((asset_eps,ou_residual)).T)[:len(cfg.tickers),len(cfg.tickers):]
        cross=np.nan_to_num(cross,nan=0.0)
        norm=float(np.linalg.svd(cross,compute_uv=False)[0])
        cross_scale=min(1.0,.98/norm) if norm>0 else 1.0
        shock_corr=cross*cross_scale
        kappa=tuple(kappas);macro_mean=tuple(means);macro_vol=tuple(macro_vol.tolist())
    params=replace(MAIN10_CFG,tickers=cfg.tickers,gamma=cfg.gamma,risk_free_rate=cfg.risk_free_rate,
        horizon=cfg.horizon,alpha=tuple(alpha.tolist()),beta_mu=tuple(map(tuple,beta.tolist())),
        macro_mean=tuple(macro_mean),ou_kappa=tuple(kappa),macro_vol=tuple(macro_vol),macro_correlation=macro_corr,
        log_diag0=tuple(log_diag.tolist()),log_diag_ts=(0.0,)*len(cfg.tickers),log_diag_cs=(0.0,)*len(cfg.tickers),
        lower0=tuple(lower),lower_ts=(0.0,)*len(lower),lower_cs=(0.0,)*len(lower),
        shock_correlation=tuple(map(tuple,shock_corr.tolist())),iterations=cfg.iterations,seed=cfg.seed,
        output_dir=cfg.output_dir/"hjb")
    _check_config(params)
    validation_x=np.column_stack((np.ones(int(validation_mask.sum())),z[validation_mask]))
    validation_y=returns.to_numpy(float)[validation_mask]-daily_rf
    prediction=validation_x@fitted
    mse=float(np.mean((validation_y-prediction)**2))
    r2=[]
    for j in range(len(cfg.tickers)):
        denom=float(np.sum((validation_y[:,j]-validation_y[:,j].mean())**2))
        r2.append(float(1-np.sum((validation_y[:,j]-prediction[:,j])**2)/denom) if denom>0 else 0.0)
    details={"training_observations":int(train_mask.sum()),"validation_observations":int(validation_mask.sum()),
        "train_dates":[str(train_dates.min().date()),str(train_dates.max().date())],
        "validation_dates":[str(returns.index[validation_mask].min().date()),str(returns.index[validation_mask].max().date())],
        "annualized_excess_mean":alpha.tolist(),"annualized_mean_macro_slopes":beta.tolist(),
        "annualized_covariance":covariance.tolist(),"covariance_min_eigenvalue":float(np.linalg.eigvalsh(covariance).min()),
        "covariance_diagonal_shrinkage":shrinkage,"macro_center_raw":center.tolist(),"macro_scale_raw":scale.tolist(),
        "macro_state_scale":cfg.macro_state_scale,"ou_kappa":list(kappa),"ou_mean":list(macro_mean),
        "macro_diffusion_vol":list(macro_vol),"macro_diffusion_correlation":macro_corr,
        "asset_macro_shock_correlation":shock_corr.tolist(),
        "joint_shock_min_eigenvalue":float(np.linalg.eigvalsh(np.block([[np.eye(len(cfg.tickers)),shock_corr],[shock_corr.T,np.eye(2)]])).min()),
        "validation_daily_excess_mse":mse,"validation_r2_by_asset":dict(zip(cfg.tickers,r2)),
        "beta_shrinkage_selection":{"method":"expanding time-ordered CV within training split","candidate_scales":list(candidate_errors),
            "mean_daily_mse_by_scale":rolling_mse,"selected_scale":selected_shrink,"folds":fold_records},
        "estimation_caveat":"constant conditional covariance; macro slopes enter expected excess returns; parameters estimated only on training dates"}
    return params,z_frame,details


def _terminal_diagnostics(model,econ,model_cfg):
    # Focus on the final 0.15 years over the empirical state support used by
    # Main10's domain sampler, and separately record the exact terminal value.
    axis=np.linspace(-.65,.65,9);ts,cs=np.meshgrid(axis,axis,indexing="xy")
    states=np.column_stack((ts.ravel(),cs.ravel()))
    rows=[]
    for delta in (.15,.05,.01,.001,0.0):
        time=max(0.0,model_cfg.horizon-delta)
        t=torch.full((len(states),),time,dtype=torch.float64)
        z=torch.tensor(states,dtype=torch.float64)
        with torch.enable_grad():
            g,_,residual=hjb_residual(model,econ,t,z,create_graph=False)
        values=residual.detach().cpu().numpy()
        rows.append({"time_years":time,"time_to_terminal_years":delta,"grid_points":len(states),
            "G_min":float(g.min().detach()),"G_max":float(g.max().detach()),
            "residual_rms":float(np.sqrt(np.mean(values**2))),"residual_mean_abs":float(np.mean(np.abs(values))),
            "residual_max_abs":float(np.max(np.abs(values))),"finite":bool(np.isfinite(values).all())})
    return rows


def _policy_parts(model,econ,time_years,z_values):
    t=torch.tensor([time_years],dtype=torch.float64)
    z=torch.tensor(np.asarray(z_values,dtype=float)[None,:],dtype=torch.float64)
    with torch.enable_grad():
        _,_,g,_,grad,_=derivatives(model,t,z,False)
        return tuple(x.detach().cpu().numpy()[0] for x in econ.policy(grad/g[:,None],z))


def _metrics(returns: np.ndarray, wealth: np.ndarray, initial: float, rf: float) -> dict:
    count=len(returns);years=count/TRADING_DAYS
    vol=float(np.std(returns,ddof=1)*np.sqrt(TRADING_DAYS)) if count>1 else 0.0
    excess=returns-float(np.expm1(rf/TRADING_DAYS))
    sharpe=float(np.sqrt(TRADING_DAYS)*excess.mean()/np.std(returns,ddof=1)) if count>1 and np.std(returns,ddof=1)>0 else 0.0
    drawdown=wealth/np.maximum.accumulate(wealth)-1
    downside=np.sqrt(np.mean(np.minimum(excess,0)**2)*TRADING_DAYS)
    return {"initial_wealth":initial,"final_wealth":float(wealth[-1]),"total_return":float(wealth[-1]/initial-1),
        "cagr":float((wealth[-1]/initial)**(1/years)-1) if years>0 and wealth[-1]>0 else float("nan"),
        "annualized_volatility":vol,"sharpe_excess_rf":sharpe,
        "sortino":float(excess.mean()*TRADING_DAYS/downside) if downside>0 else 0.0,
        "maximum_drawdown":float(drawdown.min()),"positive_day_fraction":float(np.mean(returns>0)),"observations":count}


def _constrain_weights(weights: np.ndarray) -> np.ndarray:
    values=np.asarray(weights,dtype=float)
    values=np.maximum(values,0.0)
    if values.sum()>1.0:
        ordered=np.sort(values)[::-1]; cumulative=np.cumsum(ordered)
        active=np.flatnonzero(ordered-(cumulative-1.0)/np.arange(1,len(values)+1)>0)
        theta=(cumulative[active[-1]]-1.0)/(active[-1]+1)
        values=np.maximum(values-theta,0.0)
    # Leave a tiny nonnegative cash remainder to absorb floating-point roundoff.
    total=float(values.sum())
    if total>=1.0:
        index=int(np.argmax(values))
        values[index]=max(0.0,values[index]-(total-1.0+1e-12))
    return values


def _backtest(returns,macro_z,model,econ,cfg):
    start=pd.Timestamp(cfg.backtest_start)
    days=returns.loc[returns.index>=start].copy()
    if days.empty: raise ValueError("No actual return observations in the backtest period")
    if cfg.end_date: days=days.loc[days.index<=pd.Timestamp(cfg.end_date)]
    if len(days)<100: raise ValueError(f"Backtest too short: {len(days)} sessions")
    n=len(cfg.tickers);cash_daily=float(np.expm1(cfg.risk_free_rate/TRADING_DAYS))
    z_by_date=macro_z.reindex(days.index).to_numpy(float)
    first_z=z_by_date[0]
    raw_weights,myopic,hedge=_policy_parts(model,econ,0.0,first_z)
    weights=_constrain_weights(raw_weights)
    buyhold=np.full(n,1/n);equal=np.full(n,1/n)
    wealth=float(cfg.initial_wealth);wealth_bh=wealth_eq=wealth
    cash_bh=1-buyhold.sum();cash_eq=1-equal.sum()
    daily_rows=[];weekly_rows=[];last_rebalance=-1
    for i,(date,row) in enumerate(days.iterrows()):
        realized=row.to_numpy(float)
        applied_weights=weights.copy()
        old=wealth;old_bh=wealth_bh;old_eq=wealth_eq
        gross=float(weights@(1+realized)+(1-weights.sum())*(1+cash_daily))
        gross_bh=float(buyhold@(1+realized)+cash_bh*(1+cash_daily))
        gross_eq=float(equal@(1+realized)+cash_eq*(1+cash_daily))
        if min(gross,gross_bh,gross_eq)<=0 or not np.isfinite([gross,gross_bh,gross_eq]).all():
            raise FloatingPointError(f"Non-positive/invalid wealth factor on {date.date()} (long-only fully funded policy)")
        wealth*=gross;wealth_bh*=gross_bh;wealth_eq*=gross_eq
        weights=weights*(1+realized)/gross
        buyhold=buyhold*(1+realized)/gross_bh
        equal=equal*(1+realized)/gross_eq
        traded=False;turnover=0.0;tc=0.0
        if i-last_rebalance>=cfg.rebalance_days and i<len(days)-1:
            elapsed=(i+1)/TRADING_DAYS
            total,myopic,hedge=_policy_parts(model,econ,min(elapsed,cfg.horizon),z_by_date[i])
            new_weights=_constrain_weights(total)
            turnover=float(np.abs(new_weights-weights).sum())
            tc=wealth*turnover*cfg.transaction_cost_bps/10000.0
            wealth-=tc
            weights=new_weights;last_rebalance=i;traded=True
            weekly_rows.append({"date":date,"time_years":elapsed,"TS_state":z_by_date[i,0],"CS_state":z_by_date[i,1],
                "turnover_two_way":turnover,"transaction_cost":tc,"cash_weight":1-weights.sum(),
                **{f"weight_{ticker}":weights[j] for j,ticker in enumerate(cfg.tickers)},
                **{f"myopic_{ticker}":myopic[j] for j,ticker in enumerate(cfg.tickers)},
                **{f"hedge_{ticker}":hedge[j] for j,ticker in enumerate(cfg.tickers)}})
        if (i+1)%cfg.rebalance_days==0 and i<len(days)-1:
            equal=np.full(n,1.0/n)
        daily_rows.append({"date":date,"wealth":wealth,"buyhold_wealth":wealth_bh,"equal_weight_weekly_wealth":wealth_eq,
            "portfolio_return":wealth/old-1,"buyhold_return":wealth_bh/old_bh-1,"equal_weight_weekly_return":wealth_eq/old_eq-1,
            "weekly_rebalance":traded,"turnover_two_way":turnover,"transaction_cost":tc,
            "TS_state":z_by_date[i,0],"CS_state":z_by_date[i,1],"cash_weight":1-applied_weights.sum(),
            **{f"return_{ticker}":realized[j] for j,ticker in enumerate(cfg.tickers)},
            **{f"weight_{ticker}":applied_weights[j] for j,ticker in enumerate(cfg.tickers)}})
    daily=pd.DataFrame(daily_rows);weekly=pd.DataFrame(weekly_rows)
    summaries={}
    for name,ret_col,wealth_col in (("Main11_policy","portfolio_return","wealth"),("Buy_and_hold_equal_initial","buyhold_return","buyhold_wealth"),
                                    ("Equal_weight_weekly","equal_weight_weekly_return","equal_weight_weekly_wealth")):
        summaries[name]=_metrics(daily[ret_col].to_numpy(float),daily[wealth_col].to_numpy(float),cfg.initial_wealth,cfg.risk_free_rate)
    summary={"backtest_start":str(days.index.min().date()),"backtest_end":str(days.index.max().date()),
        "daily_observations":len(days),"weekly_rebalances":len(weekly),"mean_two_way_turnover":float(weekly.turnover_two_way.mean()) if len(weekly) else 0.0,
        "total_transaction_cost":float(weekly.transaction_cost.sum()) if len(weekly) else 0.0,
        "mean_cash_weight":float(daily.cash_weight.mean()),"minimum_cash_weight":float(daily.cash_weight.min()),
        "fraction_negative_cash":float((daily.cash_weight < -1e-9).mean()),
        "maximum_gross_risky_exposure":float(daily[[f"weight_{t}" for t in cfg.tickers]].abs().sum(axis=1).max()),
        "policy_constraint":"long_only_fully_funded",
        "executed_weights_vary_over_time":bool(len(weekly)>1 and weekly[[f"weight_{t}" for t in cfg.tickers]].std().max()>1e-8),
        "benchmarks":summaries}
    return daily,weekly,summary


def _save_outputs(cfg,returns,macro_raw,macro_z,macro_meta,model,model_cfg,fit_info,training_info,history,daily,weekly,summary):
    out=cfg.output_dir;fig_dir=out/"figures";out.mkdir(parents=True,exist_ok=True);fig_dir.mkdir(exist_ok=True)
    returns.rename_axis("date").to_csv(out/"actual_daily_returns.csv")
    macro_raw.to_csv(out/"lagged_macro_spreads_raw.csv")
    macro_z.to_csv(out/"lagged_macro_states.csv")
    weekly.to_csv(out/"weekly_allocations_and_demand.csv",index=False)
    daily.to_csv(out/"daily_backtest.csv",index=False)
    pd.DataFrame(history).to_csv(out/"hjb_training_history.csv",index=False)
    config_json={k:(str(v) if isinstance(v,Path) else v) for k,v in asdict(cfg).items()}
    (out/"config.json").write_text(json.dumps(config_json,indent=2),encoding="utf-8")
    fit_payload={"macro_data":macro_meta,"empirical_fit":fit_info,"main10_hjb_config":{k:(str(v) if isinstance(v,Path) else v) for k,v in asdict(model_cfg).items()},"training":training_info}
    (out/"calibration_and_training.json").write_text(json.dumps(fit_payload,indent=2),encoding="utf-8")
    (out/"backtest_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    pd.DataFrame(fit_info.get("terminal_diagnostics",[])).to_csv(out/"terminal_solver_diagnostics.csv",index=False)
    selection=fit_info["beta_shrinkage_selection"]
    pd.DataFrame(selection["folds"]).to_csv(out/"rolling_beta_shrinkage_folds.csv",index=False)
    strategy=summary["benchmarks"]["Main11_policy"]
    bh=summary["benchmarks"]["Buy_and_hold_equal_initial"]
    ew=summary["benchmarks"]["Equal_weight_weekly"]
    lines=["# Main11 actual-data backtest", "",
        f"- Assets: {', '.join(cfg.tickers)}; adjusted daily returns from `{cfg.source_daily_csv}`.",
        f"- Calibration: {fit_info['train_dates'][0]} through {fit_info['train_dates'][1]}; validation ends {fit_info['validation_dates'][1]}.",
        f"- Backtest: {summary['backtest_start']} through {summary['backtest_end']} ({summary['daily_observations']} sessions). Policy rebalances every {cfg.rebalance_days} sessions.",
        f"- Macro source: {macro_meta['source']}. {macro_meta.get('meaning',macro_meta.get('units',''))}.",
        f"- Risk free rate: {cfg.risk_free_rate:.2%}; transaction costs: {cfg.transaction_cost_bps:.2f} bps per two-way turnover unit.",
        "", "## Results", "",
        "| Strategy | Final wealth | CAGR | Ann. volatility | Sharpe | Max drawdown |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Main11 policy | {strategy['final_wealth']:,.0f} | {strategy['cagr']:.2%} | {strategy['annualized_volatility']:.2%} | {strategy['sharpe_excess_rf']:.3f} | {strategy['maximum_drawdown']:.2%} |",
        f"| Buy-and-hold equal initial | {bh['final_wealth']:,.0f} | {bh['cagr']:.2%} | {bh['annualized_volatility']:.2%} | {bh['sharpe_excess_rf']:.3f} | {bh['maximum_drawdown']:.2%} |",
        f"| Equal weight, weekly rebalance | {ew['final_wealth']:,.0f} | {ew['cagr']:.2%} | {ew['annualized_volatility']:.2%} | {ew['sharpe_excess_rf']:.3f} | {ew['maximum_drawdown']:.2%} |",
        "", f"Weekly policy rebalance count: {summary['weekly_rebalances']}; mean two-way turnover: {summary['mean_two_way_turnover']:.2%}; mean cash weight: {summary['mean_cash_weight']:.2%}.",
        f"HJB best validation residual MSE: {training_info['best_validation_hjb_mse']:.6g} after {training_info['iterations_completed']} updates.",
        f"Rolling expanding-window CV selected beta scale {selection['selected_scale']:.2f}; mean daily MSE by candidate scale: {json.dumps(selection['mean_daily_mse_by_scale'])}.",
        f"Terminal-focused collocation fraction: {cfg.terminal_focus_fraction:.0%}. Terminal diagnostics are saved in `terminal_solver_diagnostics.csv`.",
        f"Validation return-regression R-squared: {json.dumps(fit_info['validation_r2_by_asset'])}.",
        f"Executed risky weights vary over time: {summary['executed_weights_vary_over_time']}. The selected expected-return beta scale is {selection['selected_scale']:.2f}; any remaining macro hedge signal is still projected onto the long-only fully funded simplex.",
        "", "## Interpretation limits", "",
        ("This run uses the neutral macro state; it is an actual-stock, neutral-macro baseline, not a test of macro-conditioned hedging demand." if cfg.macro_source=="neutral" else "This run uses observed, lagged TS/CS states and macro-conditioned return and shock-correlation estimates."),
        "Main10's analytical policy is used as a signal, then projected onto the long-only, fully funded simplex. Risky weights are nonnegative and sum to at most one; the remainder stays in cash. This execution constraint is not solved inside the HJB, so it is not the constrained HJB optimum.",
        "The HJB has no transaction-cost term, so costs are zero in this run.",
        "A zero selected beta scale can make the constrained executed portfolio static even though the model retains asset/macro shock correlations.",
        "The expected-return regression has low/negative validation R² in this sample. Backtest performance is historical and does not establish predictive performance.",
        "The downloaded FRED cache is `fred_macro_spreads.csv`; `--macro-source fred` reuses it and downloads only when the cache is absent. Use `--macro-source csv --macro-csv PATH` with daily `date,TS,CS` data to substitute another source."]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    torch.save({"state_dict":model.state_dict(),"config":asdict(model_cfg),"main11_config":config_json,"training":training_info},out/"main11_value_network.pt")
    dates=pd.to_datetime(daily.date)
    fig,ax=plt.subplots(figsize=(10,5))
    for key,label in (("wealth","Main11 policy"),("buyhold_wealth","Buy and hold"),("equal_weight_weekly_wealth","Equal weight weekly")):
        ax.plot(dates,daily[key],label=label)
    ax.set(xlabel="Date",ylabel="Wealth",title="Main11 actual-data backtest");ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(fig_dir/"wealth_comparison.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    for key,label in (("wealth","Main11"),("buyhold_wealth","Buy and hold"),("equal_weight_weekly_wealth","Equal weight weekly")):
        wealth=daily[key].to_numpy(float);ax.plot(dates,wealth/np.maximum.accumulate(wealth)-1,label=label)
    ax.set(xlabel="Date",ylabel="Drawdown",title="Drawdown comparison");ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(fig_dir/"drawdown_comparison.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    ax.stackplot(dates,*[daily[f"weight_{t}"].to_numpy(float) for t in cfg.tickers],daily.cash_weight.to_numpy(float),labels=[*cfg.tickers,"Cash"])
    ax.set(xlabel="Date",ylabel="Portfolio share",title="Main11 portfolio exposures");ax.legend(ncol=2);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(fig_dir/"portfolio_weights.png",dpi=150);plt.close(fig)
    if len(weekly):
        fig,axs=plt.subplots(len(cfg.tickers),1,figsize=(10,2.8*len(cfg.tickers)),sharex=True,squeeze=False)
        for i,ticker in enumerate(cfg.tickers):
            axs[i,0].plot(weekly.date,weekly[f"myopic_{ticker}"],label="Myopic")
            axs[i,0].plot(weekly.date,weekly[f"hedge_{ticker}"],label="Hedging")
            axs[i,0].set(ylabel="Weight",title=f"{ticker} policy decomposition");axs[i,0].grid(alpha=.2);axs[i,0].legend()
        axs[-1,0].set_xlabel("Date");fig.tight_layout();fig.savefig(fig_dir/"myopic_hedging_demand.png",dpi=150);plt.close(fig)


def run(cfg: Main11Config, macro_source: str | None = None, macro_csv: Path | None = None):
    if macro_source is not None: cfg=replace(cfg,macro_source=macro_source,macro_csv=macro_csv)
    returns=_load_returns(cfg)
    macro_raw,macro_meta=_load_macro(cfg,returns.index)
    model_cfg,z_frame,fit_info=_fit_empirical_model(returns,macro_raw,cfg)
    # The model's z values are the standardized, lagged states; calibration uses
    # those same lagged values to avoid a close-to-close lookahead.
    model_cfg=replace(model_cfg,horizon=cfg.horizon,output_dir=cfg.output_dir/"hjb")
    model_cfg=replace(model_cfg,terminal_focus_fraction=cfg.terminal_focus_fraction)
    _check_config(model_cfg)
    started=perf_counter()
    model,econ,history,training_info=train(model_cfg)
    training_info["training_seconds"]=perf_counter()-started
    training_info["macro_source"]=cfg.macro_source
    model.eval()
    terminal_diagnostics=_terminal_diagnostics(model,econ,model_cfg)
    fit_info["terminal_diagnostics"]=terminal_diagnostics
    daily,weekly,summary=_backtest(returns,z_frame,model,econ,cfg)
    summary.update({"tickers":list(cfg.tickers),"macro_source":cfg.macro_source,
        "macro_conditional_effects_used":cfg.macro_source!="neutral",
        "policy":"Main10 analytical CRRA portfolio policy followed by long-only fully funded simplex projection; weekly rebalancing",
        "actual_return_source":str(cfg.source_daily_csv),"risk_free_rate_annual":cfg.risk_free_rate,
        "selected_beta_shrinkage":fit_info["beta_shrinkage_selection"]["selected_scale"],
        "terminal_solver_diagnostics":fit_info["terminal_diagnostics"],
        "hjb_training":training_info,"empirical_validation_r2":fit_info["validation_r2_by_asset"]})
    _save_outputs(cfg,returns,macro_raw,z_frame,macro_meta,model,model_cfg,fit_info,training_info,history,daily,weekly,summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description="Calibrate Main10 from actual stock returns and backtest Main11")
    parser.add_argument("--output-dir",type=Path,default=CFG.output_dir)
    parser.add_argument("--macro-source",choices=("fred","neutral","csv"),default=CFG.macro_source)
    parser.add_argument("--macro-csv",type=Path,default=CFG.macro_csv)
    parser.add_argument("--iterations",type=int,default=CFG.iterations)
    parser.add_argument("--backtest-start",default=CFG.backtest_start)
    parser.add_argument("--end-date",default=CFG.end_date)
    args=parser.parse_args()
    cfg=replace(CFG,output_dir=args.output_dir,iterations=args.iterations,backtest_start=args.backtest_start,end_date=args.end_date)
    result=run(cfg,args.macro_source,args.macro_csv)
    print(json.dumps(result,indent=2))
    print("Saved Main11 outputs to:",cfg.output_dir.resolve())


if __name__=="__main__":main()
