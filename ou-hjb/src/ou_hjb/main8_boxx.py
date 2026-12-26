"""Seven-asset CRRA value-network portfolio with BOXX as constant-yield cash."""

from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from . import main6
from .engine7.config import Engine7Config


@dataclass(frozen=True)
class BoxxConfig(Engine7Config):
    gamma: float = 2.0
    tickers: tuple[str, ...] = ("V", "KO", "TMO", "MMM", "LIN")
    output_dir: Path = Path(__file__).resolve().parents[2] / "results" / "main8_boxx"
    start_date: str = "2010-01-01"
    end_date: str = "2026-12-25"
    train_start: str = "2010-01-01"
    train_end: str = "2018-01-01"
    validation_end: str = "2019-01-01"
    backtest_start: str = "2019-01-01"
    estimation_window: int = 252
    weekly_interval_days: int = 5
    initial_weights: tuple[float, ...] = (1 / 6,) * 5
    initial_wealth: float = 100_000.0
    boxx_annual_return: float = 0.03
    prior_excess_mean_annual: float = 0.0
    prior_sd_annual: float = 0.10
    hidden_layer_sizes: tuple[int, ...] = (96, 96)
    collocation_batch_size: int = 192
    validation_collocation_points: int = 384
    max_iterations: int = 240
    validation_interval: int = 10
    patience: int = 8
    learning_rate: float = 8e-4
    market_input_scale_floor: float = 1e-3
    state_boundary_fraction: float = 0.2
    random_seed: int = 817


CFG = BoxxConfig()


def _cov_features(c: torch.Tensor) -> torch.Tensor:
    n = c.shape[-1]
    return torch.stack([c[..., i, j] for i in range(n) for j in range(i, n)], dim=-1)


def _cov_features_np(c: np.ndarray) -> np.ndarray:
    n = c.shape[-1]
    return np.asarray([c[i, j] for i in range(n) for j in range(i, n)], float)


def _project_controls(
    raw: torch.Tensor, w: torch.Tensor, cfg: BoxxConfig
) -> torch.Tensor:
    # Tangent-cone projection for w_i >= 0 and sum(w_i) <= 1.
    lower = torch.where(w <= 1e-6, torch.zeros_like(w), torch.full_like(w, -cfg.u_max))
    upper = torch.full_like(w, cfg.u_max)
    u = torch.maximum(torch.minimum(raw, upper), lower)
    full = w.sum(-1) >= 1.0 - 1e-6
    # Projection onto sum(u)<=0, respecting coordinate bounds by bisection.
    lo = torch.zeros_like(u[:, 0])
    hi = torch.clamp((raw - lower).amax(-1), min=0.0)
    for _ in range(32):
        mid = (lo + hi) / 2
        candidate = torch.maximum(torch.minimum(raw - mid[:, None], upper), lower)
        positive = candidate.sum(-1) > 0
        lo = torch.where(positive, mid, lo)
        hi = torch.where(positive, hi, mid)
    corrected = torch.maximum(
        torch.minimum(raw - ((lo + hi) / 2)[:, None], upper), lower
    )
    return torch.where((full & (u.sum(-1) > 0))[:, None], corrected, u)


class BoxxValueNetwork(nn.Module):
    def __init__(self, cfg: BoxxConfig, center: np.ndarray, scale: np.ndarray):
        super().__init__()
        n = len(cfg.tickers)
        width = 1 + n + n + n * (n + 1) // 2
        layers: list[nn.Module] = []
        for h in cfg.hidden_layer_sizes:
            layers.extend((nn.Linear(width, h), nn.Tanh()))
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.horizon = float(cfg.horizon)
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, t, w, mu, cov):
        market = torch.cat((mu, _cov_features(cov)), -1)
        market = (market - self.center) / self.scale
        x = torch.cat(((2 * t / self.horizon - 1)[:, None], 2 * w - 1, market), -1)
        return (self.horizon - t) * F.softplus(self.net(x).squeeze(-1))

    def policy(self, t, w, mu, cov, cfg):
        t = t.detach().clone().requires_grad_(True)
        w = w.detach().clone().requires_grad_(True)
        val = self(t, w, mu, cov)
        grad = torch.autograd.grad(val.sum(), w)[0]
        return _project_controls(-grad / (2 * cfg.control_cost), w, cfg).detach()


def _market_arrays(frame, cfg):
    means = frame[[f"mu_{t}" for t in cfg.tickers]].to_numpy(float)
    covs = np.asarray(
        [
            [[r[f"cov_{a}_{b}"] for b in cfg.tickers] for a in cfg.tickers]
            for _, r in frame.iterrows()
        ],
        float,
    )
    return means, covs


def _states(count: int, cfg, gen):
    n = len(cfg.tickers)
    draws = -torch.log(torch.rand(count, n + 1, generator=gen).clamp_min(1e-7))
    simplex = draws / draws.sum(-1, keepdim=True)
    w = simplex[:, :n]
    face_draw = -torch.log(torch.rand(count, n, generator=gen).clamp_min(1e-7))
    face = face_draw / face_draw.sum(-1, keepdim=True)
    mask = torch.rand(count, generator=gen) < cfg.state_boundary_fraction
    return torch.where(mask[:, None], face, w)


def _residual(model, t, w, mu, cov, cfg, graph):
    t = t.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    value = model(t, w, mu, cov)
    vt, gw = torch.autograd.grad(
        value.sum(), (t, w), create_graph=graph, retain_graph=True
    )
    u = _project_controls(-gw / (2 * cfg.control_cost), w, cfg)
    p = 1 - cfg.gamma
    cash_rate = getattr(cfg, "effective_cash_return", cfg.boxx_annual_return)
    growth = cash_rate + (w * (mu - cash_rate)).sum(-1)
    variance = torch.einsum("bi,bij,bj->b", w, cov, w)
    a = p * growth - 0.5 * cfg.gamma * p * variance - cfg.rho
    r = vt + 1 + a * value + (u * gw).sum(-1) + cfg.control_cost * u.square().sum(-1)
    return value, u, r


def _download_returns(cfg):
    price_file = cfg.output_dir / "adjusted_prices.csv"
    if price_file.exists():
        px = pd.read_csv(price_file, parse_dates=["date"]).set_index("date")
        px = px.reindex(columns=list(cfg.tickers)).dropna(how="any")
        if len(px) > cfg.estimation_window:
            return px.pct_change().dropna()
    import yfinance as yf

    cache = cfg.output_dir / "yf_cache"
    cache.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(cache.resolve()))
    raw = yf.download(
        list(cfg.tickers),
        start=cfg.start_date,
        end=cfg.end_date,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no price data for the six equities.")
    px = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    px = px.reindex(columns=list(cfg.tickers)).dropna(how="any")
    if len(px) < cfg.estimation_window + 100:
        raise RuntimeError(f"Insufficient complete price history: {len(px)} rows.")
    px.index.name = "date"
    px.to_csv(price_file)
    return px.pct_change().dropna()


def _estimate_markets(returns, cfg):
    rows, diagnostic = [], []
    first = cfg.estimation_window
    monthly_dates = returns.index[first:]
    month_starts = (
        pd.Series(monthly_dates, index=monthly_dates)
        .groupby([monthly_dates.year, monthly_dates.month])
        .first()
        .tolist()
    )
    for date in month_starts:
        end = returns.index.get_indexer([date])[0]
        sample = returns.iloc[end - cfg.estimation_window : end]
        rf = getattr(cfg, "effective_cash_return", cfg.boxx_annual_return)
        mus, vols, post_sds = [], [], []
        for ticker in cfg.tickers:
            excess = sample[ticker].astype(float) - rf / 252
            cond, next_var, diag = main6.fit_garch_conditional_variance(excess)
            post_mean, post_sd = main6.bayesian_normal_mean(
                excess.to_numpy(),
                cond,
                cfg.prior_excess_mean_annual,
                cfg.prior_sd_annual,
            )
            mus.append(rf + post_mean)
            vols.append(math.sqrt(next_var * 252))
            post_sds.append(post_sd)
            diagnostic.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "historical_mean_annual": float(sample[ticker].mean() * 252),
                    "posterior_mean_excess_annual": post_mean,
                    "posterior_mean_total_annual": rf + post_mean,
                    "posterior_sd_annual": post_sd,
                    "garch_next_vol_annual": math.sqrt(next_var * 252),
                    **diag,
                }
            )
        corr = sample.corr().to_numpy(float)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        cov = np.diag(vols) @ corr @ np.diag(vols)
        eigmin = np.linalg.eigvalsh(cov).min()
        if eigmin <= 1e-10:
            cov += np.eye(len(cfg.tickers)) * (1e-10 - eigmin + 1e-10)
        row = {"date": date}
        for i, a in enumerate(cfg.tickers):
            row[f"mu_{a}"] = mus[i]
            row[f"garch_vol_{a}"] = vols[i]
            for j, b in enumerate(cfg.tickers):
                row[f"cov_{a}_{b}"] = cov[i, j]
                row[f"corr_{a}_{b}"] = corr[i, j]
        rows.append(row)
        print(f"GARCH/Bayesian estimate {date.date()} complete")
    return pd.DataFrame(rows), pd.DataFrame(diagnostic)


def _train(train, validation, cfg):
    torch.manual_seed(cfg.random_seed)
    torch.set_num_threads(max(1, cfg.torch_threads))
    mus, covs = _market_arrays(train, cfg)
    vmus, vcovs = _market_arrays(validation, cfg)
    features = np.concatenate((mus, np.stack([_cov_features_np(c) for c in covs])), 1)
    center = features.mean(0)
    scale = np.maximum(features.std(0), cfg.market_input_scale_floor)
    model = BoxxValueNetwork(cfg, center, scale)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    gen = torch.Generator().manual_seed(cfg.random_seed + 1)
    vgen = torch.Generator().manual_seed(cfg.random_seed + 2)
    mt = torch.tensor(mus, dtype=torch.float32)
    ct = torch.tensor(covs, dtype=torch.float32)
    vmt = torch.tensor(vmus, dtype=torch.float32)
    vct = torch.tensor(vcovs, dtype=torch.float32)
    history = []
    best = math.inf
    best_state = None
    stale = 0
    best_it = 0
    started = time.perf_counter()
    for it in range(1, cfg.max_iterations + 1):
        ix = torch.randint(len(mus), (cfg.collocation_batch_size,), generator=gen)
        t = torch.rand(cfg.collocation_batch_size, generator=gen) * cfg.horizon
        w = _states(cfg.collocation_batch_size, cfg, gen)
        _, _, r = _residual(model, t, w, mt[ix], ct[ix], cfg, True)
        terminal_t = torch.full_like(t, cfg.horizon)
        terminal = model(terminal_t, w, mt[ix], ct[ix]).square().mean()
        loss = r.square().mean() + 10 * terminal
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        opt.step()
        checked = (
            it == 1 or it % cfg.validation_interval == 0 or it == cfg.max_iterations
        )
        val = float("nan")
        if checked:
            vi = torch.randint(
                len(vmus), (cfg.validation_collocation_points,), generator=vgen
            )
            vt = (
                torch.rand(cfg.validation_collocation_points, generator=vgen)
                * cfg.horizon
            )
            vw = _states(cfg.validation_collocation_points, cfg, vgen)
            _, _, vr = _residual(model, vt, vw, vmt[vi], vct[vi], cfg, False)
            val = float(vr.square().mean().item())
            if val < best - 1e-7:
                best = val
                best_it = it
                best_state = deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
        history.append(
            {
                "iteration": it,
                "train_residual_mse": float(r.square().mean().item()),
                "terminal_loss": float(terminal.item()),
                "validation_residual_mse": val,
            }
        )
        if it == 1 or it % 20 == 0:
            print(
                f"value network {it}/{cfg.max_iterations}: residual RMS={math.sqrt(float(r.square().mean().detach())):.5g}"
            )
        if checked and stale >= cfg.patience:
            break
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint produced.")
    model.load_state_dict(best_state)
    model.eval()
    info = {
        "iterations_completed": len(history),
        "best_iteration": best_it,
        "best_validation_residual_rms": math.sqrt(best),
        "training_seconds": time.perf_counter() - started,
        "train_months": len(train),
        "validation_months": len(validation),
        "input_shape": 1
        + len(cfg.tickers) * 2
        + len(cfg.tickers) * (len(cfg.tickers) + 1) // 2,
        "output_shape": 1,
    }
    return model, history, info


def _backtest(model, returns, markets, diag, cfg):
    start = pd.Timestamp(cfg.backtest_start)
    days = returns[returns.index >= start]
    if days.empty:
        raise ValueError("No returns in requested backtest period")
    market_map = {
        (r.date.year, r.date.month): r for r in markets.itertuples(index=False)
    }
    n = len(cfg.tickers)
    w = np.asarray(cfg.initial_weights, float)
    bw = w.copy()
    wealth = bwth = cfg.initial_wealth
    monthly = []
    weekly = []
    daily = []
    active = None
    last = -(10**6)
    week = 0
    mu = cov = None
    boxx_daily = math.expm1(cfg.boxx_annual_return / 252)
    for i, (date, rr) in enumerate(days.iterrows()):
        r = rr.to_numpy(float)
        old = wealth
        oldb = bwth
        gross = float(w @ (1 + r) + (1 - w.sum()) * (1 + boxx_daily))
        bgross = float(bw @ (1 + r) + (1 - bw.sum()) * (1 + boxx_daily))
        wealth *= gross
        bwth *= bgross
        w = w * (1 + r) / gross
        bw = bw * (1 + r) / bgross
        key = (date.year, date.month)
        if key != active:
            mr = market_map.get(key)
            if mr is None:
                raise ValueError(f"Missing monthly market estimate for {key}")
            mu = np.asarray([getattr(mr, f"mu_{t}") for t in cfg.tickers])
            cov = np.asarray(
                [
                    [getattr(mr, f"cov_{a}_{b}") for b in cfg.tickers]
                    for a in cfg.tickers
                ]
            )
            active = key
            last = -(10**6)
            week = 0
            monthly.append(
                {
                    "date": date,
                    **{f"mu_{t}": mu[j] for j, t in enumerate(cfg.tickers)},
                    **{
                        f"garch_vol_{t}": getattr(mr, f"garch_vol_{t}")
                        for t in cfg.tickers
                    },
                    "boxx_annual_return": cfg.boxx_annual_return,
                }
            )
        due = i - last >= cfg.weekly_interval_days
        cost = turnover = 0.0
        u = np.zeros(n)
        if due:
            dt = cfg.weekly_interval_days / 252
            t = min(week * dt, cfg.horizon)
            with torch.enable_grad():
                u = model.policy(
                    torch.tensor([t]),
                    torch.tensor(w[None, :], dtype=torch.float32),
                    torch.tensor(mu[None, :], dtype=torch.float32),
                    torch.tensor(cov[None, :, :], dtype=torch.float32),
                    cfg,
                )[0].numpy()
            trial = np.maximum(w + u * dt, 0.0)
            if trial.sum() > 1.0:
                sort = np.sort(trial)[::-1]
                cs = np.cumsum(sort)
                idx = np.arange(1, len(sort) + 1)
                active_idx = np.flatnonzero(sort - (cs - 1) / idx > 0)
                theta = (cs[active_idx[-1]] - 1) / (active_idx[-1] + 1)
                trial = np.maximum(trial - theta, 0.0)
            nw = trial
            if nw.sum() > 1.0:
                nw = nw / nw.sum()
            u = (nw - w) / dt
            turnover = float(np.abs(nw - w).sum())
            w = nw
            last = i
            week += 1
            weekly.append(
                {
                    "date": date,
                    **{f"weight_{t}": w[j] for j, t in enumerate(cfg.tickers)},
                    "weight_BOXX": max(0.0, 1 - w.sum()),
                    **{f"control_{t}": u[j] for j, t in enumerate(cfg.tickers)},
                    "control_BOXX": -u.sum(),
                    "turnover": turnover,
                    "wealth": wealth,
                    "policy_time": t,
                }
            )
        daily.append(
            {
                "date": date,
                "wealth": wealth,
                "benchmark_wealth": bwth,
                **{f"weight_{t}": w[j] for j, t in enumerate(cfg.tickers)},
                "weight_BOXX": max(0.0, 1 - w.sum()),
                **{f"return_{t}": r[j] for j, t in enumerate(cfg.tickers)},
                "return_BOXX": boxx_daily,
                "portfolio_return": wealth / old - 1,
                "benchmark_return": bwth / oldb - 1,
                "weekly_policy_applied": due,
            }
        )
    d = pd.DataFrame(daily)
    wk = pd.DataFrame(weekly)
    m = pd.DataFrame(monthly)
    dd = d.wealth / d.wealth.cummax() - 1
    summary = {
        "initial_wealth": cfg.initial_wealth,
        "final_wealth": float(d.wealth.iloc[-1]),
        "final_benchmark_wealth": float(d.benchmark_wealth.iloc[-1]),
        "total_return": float(d.wealth.iloc[-1] / cfg.initial_wealth - 1),
        "benchmark_total_return": float(
            d.benchmark_wealth.iloc[-1] / cfg.initial_wealth - 1
        ),
        "maximum_drawdown": float(dd.min()),
        "monthly_parameter_updates": len(m),
        "weekly_policy_updates": len(wk),
        "monthly_hjb_solves": 0,
        "policy_model": "main8 CRRA conditional value network",
        "cash_asset": "BOXX",
        "boxx_annual_return_assumption": cfg.boxx_annual_return,
        "boxx_daily_return": boxx_daily,
        "boxx_return_applied_before_listing": True,
        "tickers": list(cfg.tickers) + ["BOXX"],
        "backtest_start": str(d.date.iloc[0].date()),
        "backtest_end": str(d.date.iloc[-1].date()),
        "daily_observations": len(d),
        "minimum_weight": float(
            d[[f"weight_{t}" for t in cfg.tickers] + ["weight_BOXX"]].min().min()
        ),
        "maximum_weight_sum_error": float(
            (d[[f"weight_{t}" for t in cfg.tickers] + ["weight_BOXX"]].sum(axis=1) - 1)
            .abs()
            .max()
        ),
    }
    return {"daily": d, "weekly": wk, "monthly": m, "summary": summary}


def _save(result, markets, diagnostics, history, model, info, cfg):
    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    result["daily"].to_csv(out / "daily_portfolio.csv", index=False)
    result["weekly"].to_csv(out / "weekly_allocations.csv", index=False)
    result["monthly"].to_csv(out / "monthly_parameters.csv", index=False)
    markets.to_csv(out / "market_scenarios.csv", index=False)
    diagnostics.to_csv(out / "monthly_bayesian_garch.csv", index=False)
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    cfgj = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()}
    (out / "config.json").write_text(json.dumps(cfgj, indent=2), encoding="utf8")
    summ = result["summary"] | {"training": info}
    (out / "backtest_summary.json").write_text(
        json.dumps(summ, indent=2), encoding="utf8"
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "center": model.center,
            "scale": model.scale,
            "config": cfgj,
        },
        out / "value_network.pt",
    )
    d = result["daily"]
    dates = pd.to_datetime(d.date)
    weight_cols = [f"weight_{t}" for t in cfg.tickers] + ["weight_BOXX"]
    w = [d[c].to_numpy(float) for c in weight_cols]
    dd = d.wealth / d.wealth.cummax() - 1
    figs = []
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(dates, d.wealth, label="Strategy")
    ax.plot(dates, d.benchmark_wealth, label="Buy and hold")
    ax.axhline(cfg.initial_wealth, color="black", ls="--", label="Initial wealth")
    ax.legend()
    ax.grid(alpha=0.25)
    ax.set_title("Portfolio Performance")
    figs.append((fig, "portfolio_performance.png"))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(dates, dd, 0, color="tab:red", alpha=0.3)
    ax.plot(dates, dd, color="tab:red")
    ax.axhline(dd.min(), ls="--", color="black", label=f"MDD {dd.min():.1%}")
    ax.legend()
    ax.grid(alpha=0.25)
    ax.set_title("Drawdown")
    figs.append((fig, "drawdown.png"))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.stackplot(dates, *w, labels=[*cfg.tickers, "BOXX"])
    ax.set_ylim(0, 1)
    ax.legend(ncol=4)
    ax.grid(alpha=0.2)
    ax.set_title("Asset Allocation")
    figs.append((fig, "asset_allocation.png"))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dates, d.portfolio_return, label="Daily return", lw=0.7)
    ax2 = ax.twinx()
    ax2.plot(
        dates,
        d.wealth / cfg.initial_wealth - 1,
        color="black",
        alpha=0.7,
        label="Cumulative",
    )
    ax.grid(alpha=0.2)
    ax.set_title("Portfolio Returns")
    figs.append((fig, "portfolio_returns.png"))
    diag = diagnostics.copy()
    diag.date = pd.to_datetime(diag.date)
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for t in cfg.tickers:
        z = diag[diag.ticker == t]
        axs[0].plot(z.date, z.posterior_mean_total_annual, label=t)
        axs[1].plot(z.date, z.posterior_sd_annual, label=t)
        axs[2].plot(z.date, z.garch_next_vol_annual, label=t)
    for ax, title in zip(
        axs,
        [
            "Bayesian posterior mean",
            "Posterior standard deviation",
            "GARCH conditional volatility",
        ],
    ):
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(ncol=3)
    figs.append((fig, "bayesian_garch_diagnostics.png"))
    for fig, name in figs:
        fig.tight_layout()
        fig.savefig(out / name, dpi=150)
        plt.close(fig)
    fig, axs = plt.subplots(3, 2, figsize=(15, 11))
    axs = axs.ravel()
    axs[0].plot(dates, d.wealth, label="Strategy")
    axs[0].plot(dates, d.benchmark_wealth, label="B&H")
    axs[0].legend()
    axs[0].set_title("Wealth")
    axs[1].plot(dates, dd)
    axs[1].set_title("Drawdown")
    axs[2].stackplot(dates, *w, labels=[*cfg.tickers, "BOXX"])
    axs[2].legend(ncol=3)
    axs[2].set_title("Allocation")
    axs[3].plot(dates, d.portfolio_return)
    axs[3].set_title("Daily returns")
    for t in cfg.tickers:
        z = diag[diag.ticker == t]
        axs[4].plot(z.date, z.posterior_mean_total_annual, label=t)
        axs[5].plot(z.date, z.garch_next_vol_annual, label=t)
    axs[4].set_title("Posterior means")
    axs[5].set_title("GARCH volatility")
    for ax in axs:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "dashboard.png", dpi=150)
    plt.close(fig)


def run(cfg=CFG):
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    returns = _download_returns(cfg)
    markets, diagnostics = _estimate_markets(returns, cfg)
    train = markets[
        (markets.date >= pd.Timestamp(cfg.train_start))
        & (markets.date < pd.Timestamp(cfg.train_end))
    ]
    validation = markets[
        (markets.date >= pd.Timestamp(cfg.train_end))
        & (markets.date < pd.Timestamp(cfg.validation_end))
    ]
    if len(train) < 12 or len(validation) < 3:
        raise ValueError(
            f"Insufficient train/validation months: {len(train)}/{len(validation)}"
        )
    model, history, info = _train(train, validation, cfg)
    result = _backtest(model, returns, markets, diagnostics, cfg)
    _save(result, markets, diagnostics, history, model, info, cfg)
    print(json.dumps(result["summary"], indent=2))
    print("Saved:", cfg.output_dir.resolve())
    return result


def main():
    parser = argparse.ArgumentParser(
        description="main8 CRRA portfolio with BOXX constant yield"
    )
    parser.add_argument("--iterations", type=int, default=CFG.max_iterations)
    parser.add_argument("--output-dir", type=Path, default=CFG.output_dir)
    args = parser.parse_args()
    run(replace(CFG, max_iterations=args.iterations, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
