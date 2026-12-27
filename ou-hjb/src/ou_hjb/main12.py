"""Main12-A: Log-Value PINN for the macro-conditional OU-HJB problem.

This is an independent experiment. It reads a saved Main11 calibration and
checkpoint, trains the log-value PDE with the same economic parameters, then
compares both models on shared grids and the same executable backtest rules.
"""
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
from torch import nn

from .main10 import Main10Config, MacroModel, ValueNetwork, _sample_collocation, derivatives as g_derivatives, hjb_residual as g_hjb_residual
from .main11 import Main11Config, _backtest, _load_returns


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Main12Config:
    output_dir: Path = ROOT / "results" / "main12_log_value"
    main11_dir: Path = ROOT / "results" / "main11_shrunk"
    iterations: int | None = None
    dense_time_points: int = 9
    dense_state_points: int = 17
    dense_state_bound: float = 1.25
    seed: int | None = None


CFG = Main12Config()


class LogValueNetwork(nn.Module):
    """Learn g=log(G), with g(T,z)=0 enforced by construction."""
    def __init__(self, cfg: Main10Config):
        super().__init__()
        layers: list[nn.Module] = []
        width = 3
        for size in cfg.hidden:
            layers.extend((nn.Linear(width, size), nn.Tanh()))
            width = size
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.horizon = cfg.horizon

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        features = torch.cat(((2*t/self.horizon-1).unsqueeze(-1), z), dim=-1)
        return (self.horizon-t) * self.net(features).squeeze(-1)


class ExponentiatedLogValue(nn.Module):
    """Adapter for Main11's backtest API, whose policy uses grad(G)/G."""
    def __init__(self, model: LogValueNetwork):
        super().__init__()
        self.model = model

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.model(t, z))


def log_derivatives(model: LogValueNetwork, t: torch.Tensor, z: torch.Tensor, create_graph: bool):
    # Inputs may already carry a graph; clone preserves it while ensuring that
    # time and state derivatives are available for ordinary collocation tensors.
    t = t.clone().requires_grad_(True)
    z = z.clone().requires_grad_(True)
    g = model(t, z)
    gt, gz = torch.autograd.grad(g.sum(), (t, z), create_graph=True, retain_graph=True, allow_unused=True)
    if gt is None:
        gt = torch.zeros_like(t)
    if gz is None:
        gz = torch.zeros_like(z)
    rows = []
    for j in range(z.shape[-1]):
        if not gz[:, j].requires_grad:
            second = torch.zeros_like(z)
        else:
            result = torch.autograd.grad(gz[:, j].sum(), z, create_graph=create_graph,
                                         retain_graph=True, allow_unused=True)[0]
            second = torch.zeros_like(z) if result is None else result
        rows.append(second)
    hess = torch.stack(rows, dim=1)
    return t, z, g, gt, gz, hess


def log_policy(econ: MacroModel, z: torch.Tensor, grad_g: torch.Tensor):
    mu, sigma, cross, _ = econ.opportunities(z)
    adjusted_mu = mu + (cross @ grad_g.unsqueeze(-1)).squeeze(-1)
    return torch.linalg.solve(sigma, adjusted_mu.unsqueeze(-1)).squeeze(-1) / econ.cfg.gamma


def log_hjb_residual(model: LogValueNetwork, econ: MacroModel, t: torch.Tensor, z: torch.Tensor,
                     *, create_graph: bool):
    """Log-transformed Main10 HJB residual and unconstrained policy."""
    t, z, g, gt, gz, hess = log_derivatives(model, t, z, create_graph)
    mu, sigma, cross, _ = econ.opportunities(z)
    q = econ.a.to(z) @ econ.a.to(z).T
    drift = econ.k.to(z) * (econ.zbar.to(z) - z)
    adjusted_mu = mu + (cross @ gz.unsqueeze(-1)).squeeze(-1)
    solved = torch.linalg.solve(sigma, adjusted_mu.unsqueeze(-1)).squeeze(-1)
    policy = log_policy(econ, z, gz)
    log_hessian_ratio = hess + gz.unsqueeze(-1) * gz.unsqueeze(-2)
    diffusion = 0.5 * torch.einsum("ij,bji->b", q, log_hessian_ratio)
    portfolio = (econ.p / (2.0*econ.cfg.gamma)) * (adjusted_mu*solved).sum(-1)
    residual = (gt + (drift*gz).sum(-1) + diffusion
                - econ.cfg.discount_rate + econ.p*econ.cfg.risk_free_rate + portfolio)
    return g, policy, residual


def train_log_value(cfg: Main10Config):
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(cfg.seed)
    model = LogValueNetwork(cfg).double()
    econ = MacroModel(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.iterations, 1), eta_min=cfg.learning_rate*.08)
    val_generator = torch.Generator().manual_seed(cfg.seed+991)
    val_t, val_z = _sample_collocation(cfg, 2048, generator=val_generator, mode="improved")
    history = []
    best_state = None
    best_validation = float("inf")
    best_iteration = 0
    stale = 0
    for iteration in range(1, cfg.iterations+1):
        t, z = _sample_collocation(cfg, cfg.batch_size, generator=generator, mode="improved")
        _, _, residual = log_hjb_residual(model, econ, t, z, create_graph=True)
        loss = residual.square().mean()
        if not torch.isfinite(loss) or not torch.isfinite(residual).all():
            raise FloatingPointError(f"Non-finite Log-Value HJB loss at iteration {iteration}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f"Non-finite or missing gradients at iteration {iteration}")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
        if not np.isfinite(grad_norm):
            raise FloatingPointError(f"Invalid gradient norm at iteration {iteration}")
        optimizer.step()
        scheduler.step()
        checked = iteration == 1 or iteration % cfg.validation_interval == 0 or iteration == cfg.iterations
        val_loss = float("nan")
        if checked:
            _, _, val_residual = log_hjb_residual(model, econ, val_t, val_z, create_graph=False)
            val_loss = float(val_residual.square().mean().detach())
            if not np.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite validation residual at iteration {iteration}")
            if val_loss < best_validation-1e-10:
                best_validation = val_loss
                best_iteration = iteration
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
        history.append({"iteration": iteration, "loss": float(loss.detach()), "hjb_loss": float(loss.detach()),
                        "validation_loss": val_loss, "validation_checked": checked,
                        "gradient_norm_before_clip": grad_norm,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        if checked and stale >= cfg.patience:
            break
    if best_state is None:
        raise RuntimeError("Log-Value training did not produce a finite validation checkpoint")
    model.load_state_dict(best_state)
    info = {"iterations_completed": len(history), "best_iteration": best_iteration,
            "best_validation_hjb_mse": best_validation, "sampling_mode": "improved",
            "optimizer": "Adam with cosine learning-rate decay", "dtype": "float64",
            "gradient_clip_norm": 5.0, "warm_started": False}
    return model, econ, history, info


def _stats(values):
    a = np.asarray(values, dtype=float).ravel()
    finite = a[np.isfinite(a)]
    return {"count": int(a.size), "finite_count": int(finite.size),
            "mean": float(np.mean(finite)) if finite.size else float("nan"),
            "mean_abs": float(np.mean(np.abs(finite))) if finite.size else float("nan"),
            "rms": float(np.sqrt(np.mean(finite**2))) if finite.size else float("nan"),
            "std": float(np.std(finite)) if finite.size else float("nan"),
            "max_abs": float(np.max(np.abs(finite))) if finite.size else float("nan"),
            "p95_abs": float(np.percentile(np.abs(finite), 95)) if finite.size else float("nan")}


def _dense_comparison(main11_model, main12_model, econ, cfg: Main12Config):
    axis = np.linspace(-cfg.dense_state_bound, cfg.dense_state_bound, cfg.dense_state_points)
    ts, cs = np.meshgrid(axis, axis, indexing="xy")
    state_grid = np.column_stack((ts.ravel(), cs.ravel()))
    time_grid = np.linspace(0.0, econ.cfg.horizon*(1-1e-5), cfg.dense_time_points)
    t_all = np.repeat(time_grid, len(state_grid))
    z_all = np.tile(state_grid, (len(time_grid), 1))
    records = []
    grad_identity = []
    for start in range(0, len(t_all), 256):
        t = torch.tensor(t_all[start:start+256], dtype=torch.float64)
        z = torch.tensor(z_all[start:start+256], dtype=torch.float64)
        with torch.enable_grad():
            g12, policy12, residual12 = log_hjb_residual(main12_model, econ, t, z, create_graph=False)
            _, _, G11, _, gradG11, hessG11 = g_derivatives(main11_model, t, z, False)
            policy11, _, _ = econ.policy(gradG11/G11[:, None], z)
            residual11 = g_hjb_residual(main11_model, econ, t, z, create_graph=False)[2]
            # Independently differentiate G=exp(g) to verify grad(g)=grad(G)/G.
            t2 = t.clone().requires_grad_(True)
            z2 = z.clone().requires_grad_(True)
            g2 = main12_model(t2, z2)
            G12 = torch.exp(g2)
            gradG12 = torch.autograd.grad(G12.sum(), z2, create_graph=False)[0]
            grad12 = log_derivatives(main12_model, t, z, False)[4]
        g11 = torch.log(G11)
        grad_ratio_12 = gradG12/G12[:, None]
        grad_identity.extend((grad12-grad_ratio_12).detach().cpu().numpy())
        g12_np = g12.detach().cpu().numpy()
        G12_np = G12.detach().cpu().numpy()
        grad12_np = grad12.detach().cpu().numpy()
        hess12 = log_derivatives(main12_model, t, z, False)[5]
        residual11_np = residual11.detach().cpu().numpy()
        residual12_np = residual12.detach().cpu().numpy()
        for i in range(len(t)):
            records.append({"time_years": float(t_all[start+i]), "time_to_terminal_years": float(econ.cfg.horizon-t_all[start+i]),
                "TS_state": float(z_all[start+i,0]), "CS_state": float(z_all[start+i,1]),
                "main11_G": float(G11[i].detach()), "main11_g": float(g11[i].detach()),
                "main11_residual": float(residual11_np[i]), "main11_policy_norm": float(torch.linalg.vector_norm(policy11[i]).detach()),
                "main11_log_residual": float(residual11_np[i]/G11[i].detach()),
                "main11_gradient_norm": float(torch.linalg.vector_norm(gradG11[i]/G11[i]).detach()),
                "main12_g": float(g12_np[i]), "main12_G": float(G12_np[i]), "main12_residual": float(residual12_np[i]),
                "main12_gradient_TS": float(grad12_np[i,0]), "main12_gradient_CS": float(grad12_np[i,1]),
                "main12_gradient_norm": float(np.linalg.norm(grad12_np[i])),
                "main12_hessian_frobenius": float(torch.linalg.matrix_norm(hess12[i],ord="fro").detach()),
                "main12_policy_norm": float(torch.linalg.vector_norm(policy12[i]).detach()),
                "policy_difference_norm": float(torch.linalg.vector_norm(policy12[i]-policy11[i]).detach()),
                **{f"main11_weight_{j}": float(policy11[i,j].detach()) for j in range(econ.n)},
                **{f"main12_weight_{j}": float(policy12[i,j].detach()) for j in range(econ.n)}})
    frame = pd.DataFrame(records)
    terminal_t = torch.full((len(state_grid),), econ.cfg.horizon, dtype=torch.float64)
    terminal_z = torch.tensor(state_grid, dtype=torch.float64)
    with torch.no_grad():
        terminal_g12 = main12_model(terminal_t, terminal_z).cpu().numpy()
        terminal_G12 = np.exp(terminal_g12)
        terminal_G11 = main11_model(terminal_t, terminal_z).cpu().numpy()
    time_rows = []
    for t in time_grid:
        part = frame[np.isclose(frame.time_years, t)]
        time_rows.append({"time_years": float(t), "time_to_terminal_years": float(econ.cfg.horizon-t),
            "main11_residual_rms": float(np.sqrt(np.mean(part.main11_residual**2))),
            "main11_log_residual_rms": float(np.sqrt(np.mean(part.main11_log_residual**2))),
            "main12_residual_rms": float(np.sqrt(np.mean(part.main12_residual**2))),
            "main11_G_min": float(part.main11_G.min()), "main11_G_max": float(part.main11_G.max()),
            "main12_G_min": float(part.main12_G.min()), "main12_G_max": float(part.main12_G.max()),
            "main12_gradient_norm_mean": float(part.main12_gradient_norm.mean()),
            "main12_hessian_frobenius_mean": float(part.main12_hessian_frobenius.mean()),
            "policy_difference_rms": float(np.sqrt(np.mean(part.policy_difference_norm**2)))})
    summary = {}
    for name in ("main11", "main12"):
        r = frame[f"{name}_residual"].to_numpy()
        G = frame[f"{name}_G"].to_numpy()
        summary[name] = {"dense_hjb_residual": _stats(r), "G_min": float(np.min(G)), "G_max": float(np.max(G)),
            "log_normalized_hjb_residual": _stats(frame["main11_log_residual"] if name=="main11" else frame["main12_residual"]),
            "terminal_condition_error": float(np.max(np.abs((terminal_G11 if name=="main11" else terminal_G12)-1.0))),
            "gradient_norm": _stats(frame[f"{name}_gradient_norm"]),
            "policy_norm": _stats(frame[f"{name}_policy_norm"]),
            "policy_change_adjacent_time_rms": float(np.sqrt(np.mean(np.diff(np.stack([
                frame.loc[np.isclose(frame.time_years,t),[f"{name}_weight_{j}" for j in range(econ.n)]].to_numpy()
                for t in time_grid]), axis=0)**2)))}
    summary["main12"].update({"g_min": float(frame.main12_g.min()), "g_max": float(frame.main12_g.max()),
        "terminal_g_error": float(np.max(np.abs(terminal_g12), initial=0.0)),
        "gradient_norm": _stats(frame.main12_gradient_norm),
        "hessian_frobenius": _stats(frame.main12_hessian_frobenius),
        "gradient_identity_error": _stats(grad_identity),
        "policy_difference_vs_main11": _stats(frame.policy_difference_norm),
        "overflow_count": int(np.sum(frame.main12_g.to_numpy()>np.log(np.finfo(float).max))),
        "underflow_count": int(np.sum(frame.main12_g.to_numpy()<np.log(np.finfo(float).tiny)))})
    return frame, pd.DataFrame(time_rows), summary


def _merton_benchmark(cfg: Main10Config, iterations: int):
    merton_cfg = replace(cfg, beta_mu=tuple((0.0,0.0) for _ in cfg.tickers), macro_mean=(0.0,0.0),
        log_diag_ts=(0.0,)*len(cfg.tickers), log_diag_cs=(0.0,)*len(cfg.tickers),
        lower_ts=(0.0,)*len(cfg.lower0), lower_cs=(0.0,)*len(cfg.lower0),
        shock_correlation=tuple((0.0,0.0) for _ in cfg.tickers), iterations=iterations)
    model,econ,history,training=train_log_value(merton_cfg)
    axis=np.linspace(-1.25,1.25,17);ts,cs=np.meshgrid(axis,axis,indexing="xy")
    z_np=np.column_stack((ts.ravel(),cs.ravel()))
    time=np.linspace(0.0,merton_cfg.horizon*(1-1e-5),9)
    t_np=np.repeat(time,len(z_np));z_all=np.tile(z_np,(len(time),1))
    z0=torch.zeros((1,2),dtype=torch.float64)
    mu,sigma,_,_=econ.opportunities(z0)
    mu=mu[0];sigma=sigma[0]
    optimal=torch.linalg.solve(sigma,mu)/(merton_cfg.gamma)
    p=1.0-merton_cfg.gamma
    rate=(-merton_cfg.discount_rate+p*merton_cfg.risk_free_rate
          +p/(2*merton_cfg.gamma)*(mu*torch.linalg.solve(sigma,mu)).sum()).item()
    t=torch.tensor(t_np,dtype=torch.float64);z=torch.tensor(z_all,dtype=torch.float64)
    with torch.enable_grad():
        g,policy,residual=log_hjb_residual(model,econ,t,z,create_graph=False)
        G=torch.exp(g)
    exact_g=rate*(merton_cfg.horizon-t)
    exact_G=torch.exp(exact_g)
    with torch.no_grad():
        terminal=model(torch.full((len(z_np),),merton_cfg.horizon,dtype=torch.float64),torch.tensor(z_np,dtype=torch.float64))
    err_g=(g-exact_g).detach().cpu().numpy();err_G=(G-exact_G).detach().cpu().numpy()
    policy_error=(policy-optimal[None,:]).detach().cpu().numpy()
    diagnostics={"analytic_log_growth_rate":rate,
        "g_rmse":float(np.sqrt(np.mean(err_g**2))),"g_max_abs_error":float(np.max(np.abs(err_g))),
        "G_rmse":float(np.sqrt(np.mean(err_G**2))),"G_max_abs_error":float(np.max(np.abs(err_G))),
        "policy_max_abs_error":float(np.max(np.abs(policy_error))),
        "policy_error_norm_max":float(np.max(np.linalg.norm(policy_error,axis=1))),
        "dense_hjb_residual_rms":float(torch.sqrt(residual.square().mean()).detach()),
        "dense_hjb_max_abs_residual":float(residual.abs().max().detach()),
        "terminal_g_max_abs_error":float(terminal.abs().max()),
        "terminal_G_max_abs_error":float(torch.max(torch.abs(torch.exp(terminal)-1.0))),
        "exact_policy":optimal.detach().cpu().tolist(),"training":training}
    return model,econ,history,diagnostics


def run(cfg: Main12Config = CFG):
    baseline_dir=cfg.main11_dir
    payload=json.loads((baseline_dir/"calibration_and_training.json").read_text(encoding="utf-8"))
    m10_data=payload["main10_hjb_config"]
    tuple_fields=("tickers","alpha","beta_mu","ou_kappa","macro_mean","macro_vol","log_diag0","log_diag_ts",
                  "log_diag_cs","lower0","lower_ts","lower_cs","shock_correlation","hidden")
    for key in tuple_fields:
        m10_data[key]=tuple(tuple(x) if isinstance(x,list) else x for x in m10_data[key])
    m10_data["output_dir"]=cfg.output_dir/"hjb"
    model_cfg=Main10Config(**m10_data)
    if cfg.iterations is not None:
        model_cfg=replace(model_cfg,iterations=cfg.iterations)
    if cfg.seed is not None:
        model_cfg=replace(model_cfg,seed=cfg.seed)
    main11_model=ValueNetwork(model_cfg).double()
    checkpoint=torch.load(baseline_dir/"main11_value_network.pt",map_location="cpu",weights_only=False)
    main11_model.load_state_dict(checkpoint["state_dict"]);main11_model.eval()
    started=perf_counter()
    model,econ,history,training=train_log_value(model_cfg)
    training["training_seconds"]=perf_counter()-started
    model.eval()

    dense,dense_by_time,dense_summary=_dense_comparison(main11_model,model,econ,cfg)
    merton_model,merton_econ,merton_history,merton=_merton_benchmark(model_cfg,model_cfg.iterations)

    main11_cfg_data=json.loads((baseline_dir/"config.json").read_text(encoding="utf-8"))
    for key in ("tickers","beta_shrinkage_grid"):
        if key in main11_cfg_data and isinstance(main11_cfg_data[key],list): main11_cfg_data[key]=tuple(main11_cfg_data[key])
    for key in ("output_dir","source_daily_csv","macro_csv"):
        if main11_cfg_data.get(key) is not None: main11_cfg_data[key]=Path(main11_cfg_data[key])
    main11_cfg=Main11Config(**main11_cfg_data)
    returns=_load_returns(main11_cfg)
    states=pd.read_csv(baseline_dir/"lagged_macro_states.csv",parse_dates=["date"]).set_index("date")[["TS_state","CS_state"]]
    baseline_daily,baseline_weekly,baseline_bt=_backtest(returns,states,main11_model,econ,main11_cfg)
    log_adapter=ExponentiatedLogValue(model)
    main12_daily,main12_weekly,main12_bt=_backtest(returns,states,log_adapter,econ,main11_cfg)
    for bt,weekly in ((baseline_bt,baseline_weekly),(main12_bt,main12_weekly)):
        bt["executed_weight_distribution"]={ticker:{"mean":float(weekly[f"weight_{ticker}"].mean()),
            "min":float(weekly[f"weight_{ticker}"].min()),"max":float(weekly[f"weight_{ticker}"].max())}
            for ticker in main11_cfg.tickers} if len(weekly) else {}
        bt["executed_weight_distribution"]["cash"]={"mean":bt["mean_cash_weight"],
            "min":bt["minimum_cash_weight"],"max":float(weekly.cash_weight.max()) if len(weekly) else 0.0}

    out=cfg.output_dir;fig_dir=out/"figures";out.mkdir(parents=True,exist_ok=True);fig_dir.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(out/"training_history.csv",index=False)
    pd.DataFrame(merton_history).to_csv(out/"merton_training_history.csv",index=False)
    dense.to_csv(out/"dense_grid_diagnostics.csv",index=False)
    dense_by_time.to_csv(out/"residual_by_time.csv",index=False)
    pd.DataFrame([merton]).to_json(out/"merton_benchmark.json",orient="records",indent=2)
    baseline_daily.to_csv(out/"main11_daily_backtest.csv",index=False)
    main12_daily.to_csv(out/"main12_daily_backtest.csv",index=False)
    baseline_weekly.to_csv(out/"main11_weekly_allocations.csv",index=False)
    main12_weekly.to_csv(out/"main12_weekly_allocations.csv",index=False)
    backtest={"Main11":baseline_bt,"Main12-A_Log_Value":main12_bt}
    pd.DataFrame([{ "model":name,**summary["benchmarks"][strategy]} for name,summary in backtest.items()
        for strategy in ("Main11_policy" if name=="Main11" else "Main11_policy",)]).to_csv(out/"backtest_comparison.csv",index=False)
    (out/"backtest_metrics.json").write_text(json.dumps(backtest,indent=2),encoding="utf-8")
    cfg_out={k:(str(v) if isinstance(v,Path) else v) for k,v in asdict(cfg).items()}
    cfg_out["model_config"]={k:(str(v) if isinstance(v,Path) else v) for k,v in asdict(model_cfg).items()}
    (out/"config.json").write_text(json.dumps(cfg_out,indent=2),encoding="utf-8")
    torch.save({"state_dict":model.state_dict(),"config":cfg_out,"training":training},out/"main12_log_value.pt")
    comparison_rows=[]
    for metric,label in (("log_normalized_hjb_residual","Log-normalized HJB RMS"),("G_min","Minimum G"),("terminal_condition_error","Terminal error"),("policy_norm","Policy norm (mean)")):
        if metric=="log_normalized_hjb_residual":
            a=dense_summary["main11"][metric]["rms"];b=dense_summary["main12"][metric]["rms"]
        elif metric=="policy_norm":
            a=dense_summary["main11"][metric]["mean"];b=dense_summary["main12"][metric]["mean"]
        else:
            a=dense_summary["main11"][metric];b=dense_summary["main12"][metric]
        comparison_rows.append({"metric":label,"Main11":a,"Main12-A":b})
    comparison_rows.extend([
        {"metric":"Main11 raw HJB RMS","Main11":dense_summary["main11"]["dense_hjb_residual"]["rms"],"Main12-A":np.nan},
        {"metric":"Maximum absolute log-normalized residual","Main11":dense_summary["main11"]["log_normalized_hjb_residual"]["max_abs"],"Main12-A":dense_summary["main12"]["log_normalized_hjb_residual"]["max_abs"]},
        {"metric":"Mean gradient norm","Main11":dense_summary["main11"]["gradient_norm"]["mean"],"Main12-A":dense_summary["main12"]["gradient_norm"]["mean"]},
        {"metric":"Policy difference RMS vs Main11","Main11":0.0,"Main12-A":dense_summary["main12"]["policy_difference_vs_main11"]["rms"]},
        {"metric":"Merton policy max error","Main11":np.nan,"Main12-A":merton["policy_max_abs_error"]}])
    comparison=pd.DataFrame(comparison_rows);comparison.to_csv(out/"main11_vs_main12_comparison.csv",index=False)
    summary={"training":training,"dense_grid":dense_summary,"merton_benchmark":merton,"backtest":backtest,
        "comparison_table":comparison_rows,"same_baseline_dir":str(baseline_dir),
        "math_note":"Main10 already parameterizes G=exp((T-t)N). Main12 uses the same network family and exact terminal envelope but forms the HJB residual directly in g=log(G)."}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    _plot_outputs(fig_dir,history,dense_by_time,baseline_daily,main12_daily,dense)
    _write_report(out/"report.md",summary,comparison)
    return summary


def _plot_outputs(fig_dir,history,by_time,baseline_daily,main12_daily,dense):
    h=pd.DataFrame(history)
    fig,ax=plt.subplots(figsize=(8,4.5));ax.semilogy(h.iteration,h.hjb_loss,label="Train")
    checked=h.validation_checked.astype(bool);ax.semilogy(h.loc[checked,"iteration"],h.loc[checked,"validation_loss"],marker="o",label="Validation")
    ax.set(xlabel="Iteration",ylabel="HJB MSE",title="Main12-A Log-Value training");ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(fig_dir/"training_loss.png",dpi=145);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(by_time.time_to_terminal_years,by_time.main11_log_residual_rms,label="Main11, R_G/G")
    ax.plot(by_time.time_to_terminal_years,by_time.main12_residual_rms,label="Main12-A")
    ax.set(xlabel="Time to maturity (years)",ylabel="Log-normalized residual RMS",title="Dense HJB residual by time");ax.invert_xaxis();ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(fig_dir/"residual_by_time.png",dpi=145);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5));
    for name,frame,col in (("Main11",baseline_daily,"wealth"),("Main12-A",main12_daily,"wealth")):
        ax.plot(pd.to_datetime(frame.date),frame[col],label=name)
    ax.plot(pd.to_datetime(baseline_daily.date),baseline_daily.equal_weight_weekly_wealth,label="Equal weight weekly")
    ax.set(xlabel="Date",ylabel="Wealth",title="Main11 / Main12-A actual-data backtest");ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(fig_dir/"wealth_comparison.png",dpi=145);plt.close(fig)
    by_asset=[c for c in dense if c.startswith("main12_weight_")]
    fig,ax=plt.subplots(figsize=(8,4.5));
    for c in by_asset: ax.plot(dense.groupby("time_years")[c].mean().index,dense.groupby("time_years")[c].mean().values,label=c.replace("main12_weight_","Asset "))
    ax.set(xlabel="Time (years)",ylabel="Mean unconstrained policy weight",title="Main12-A theoretical policy");ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(fig_dir/"policy_time.png",dpi=145);plt.close(fig)


def _write_report(path,summary,comparison):
    m=summary["merton_benchmark"];bt=summary["backtest"]
    table_lines=["| "+" | ".join(map(str,comparison.columns))+" |",
        "|"+"|".join(["---"]*len(comparison.columns))+"|"]
    for _,row in comparison.iterrows():
        table_lines.append("| "+" | ".join("n/a" if pd.isna(v) else (f"{v:.6g}" if isinstance(v,(int,float,np.number)) else str(v)) for v in row)+" |")
    lines=["# Main12-A Log-Value PINN", "",
        "## Method", "",
        "Main12-A learns g=log(G) with g=(T-t)N(t,z), so g(T,z)=0 exactly and G=exp(g)>0. It evaluates the transformed HJB directly and computes the policy from a batched linear solve. The economics, empirical Main11 calibration, collocation sampler, optimizer, seed, and backtest rules are reused.",
        "Main10's existing network already has G=exp((T-t)N). Therefore, the architecture and terminal envelope are mathematically equivalent; this experiment isolates direct log-PDE residual evaluation and its numerical behavior.",
        "", "## Analytical Merton benchmark", "",
        f"- RMSE(g): {m['g_rmse']:.6g}; max absolute g error: {m['g_max_abs_error']:.6g}.",
        f"- RMSE(G): {m['G_rmse']:.6g}; max policy-component error: {m['policy_max_abs_error']:.6g}.",
        f"- Dense HJB residual RMS: {m['dense_hjb_residual_rms']:.6g}; terminal G error: {m['terminal_G_max_abs_error']:.3g}.",
        f"- Gradient identity max error on the empirical dense grid: {summary['dense_grid']['main12']['gradient_identity_error']['max_abs']:.3g}.",
        "The zero Merton policy error follows from H=0 and constant mu and Sigma, which make the policy independent of the learned value gradient. It verifies the linear solve, while g/G errors and HJB residual assess value approximation.",
        "", "## Shared-grid comparison", "", *table_lines,
        "", "The shared grid contains 9 time points and 17x17 macro states on [-1.25,1.25] per state. Main11's raw residual is R_G and Main12-A's is R_g=R_G/G, so the comparable metric divides Main11's residual by its G. Policy difference is measured against Main11 on identical points. The Merton policy error is unavailable for the empirical Main11 checkpoint because it was not trained as a Merton benchmark; no value is imputed.",
        "", "## Backtest", "",
        "Both models use the same historical dates, assets, long-only fully-funded projection, five-session rebalancing, initial wealth, and zero transaction-cost assumption. The unconstrained HJB policy is recorded separately from the projected executable weights.",
        "", "| Model | Final wealth | CAGR | Ann. vol. | Sharpe | Max drawdown | Mean turnover |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("Main11","Main12-A_Log_Value"):
        x=bt[name];r=x["benchmarks"]["Main11_policy"]
        lines.append(f"| {name} | {r['final_wealth']:,.0f} | {r['cagr']:.2%} | {r['annualized_volatility']:.2%} | {r['sharpe_excess_rf']:.3f} | {r['maximum_drawdown']:.2%} | {x['mean_two_way_turnover']:.2%} |")
    equal=bt["Main11"]["benchmarks"]["Equal_weight_weekly"]
    lines.append(f"| Equal weight weekly | {equal['final_wealth']:,.0f} | {equal['cagr']:.2%} | {equal['annualized_volatility']:.2%} | {equal['sharpe_excess_rf']:.3f} | {equal['maximum_drawdown']:.2%} | n/a |")
    lines += ["", "Executed projected weight distribution (mean / min / max):", ""]
    for name in ("Main11","Main12-A_Log_Value"):
        dist=bt[name]["executed_weight_distribution"]
        lines.append(f"- {name}: "+", ".join(f"{ticker} {v['mean']:.3f}/{v['min']:.3f}/{v['max']:.3f}" for ticker,v in dist.items()))
    lines += ["", "## Interpretation", "", "Lower HJB residual does not by itself establish better portfolio performance. The log transform can improve value-scale handling, but Main10 already uses an exponential value envelope, so the empirical comparison tests the residual formulation rather than a new positivity guarantee.", ""]
    path.write_text("\n".join(lines),encoding="utf-8")


def main() -> None:
    parser=argparse.ArgumentParser(description="Run Main12-A Log-Value PINN experiment")
    parser.add_argument("--output-dir",type=Path,default=CFG.output_dir)
    parser.add_argument("--main11-dir",type=Path,default=CFG.main11_dir)
    parser.add_argument("--iterations",type=int,default=None)
    parser.add_argument("--seed",type=int,default=None)
    args=parser.parse_args()
    summary=run(replace(CFG,output_dir=args.output_dir,main11_dir=args.main11_dir,iterations=args.iterations,seed=args.seed))
    print(json.dumps({"training":summary["training"],"merton_benchmark":summary["merton_benchmark"],
        "backtest":{k:v["benchmarks"]["Main11_policy"] for k,v in summary["backtest"].items()}},indent=2))
    print("Saved Main12-A outputs to:",args.output_dir.resolve())


if __name__=="__main__":main()
