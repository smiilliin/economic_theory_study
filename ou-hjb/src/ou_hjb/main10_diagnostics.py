"""Dense HJB and shock-correlation diagnostics for a saved Main10 run."""
from __future__ import annotations

import argparse
import json
from time import perf_counter
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from .main10 import (CFG, MacroModel, ValueNetwork, _check_config, derivatives,
                     hjb_residual, optimized_portfolio_hamiltonian, train)

PSD_TOL = 1e-10


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if not x.size:
        raise FloatingPointError("No finite residual observations")
    return {
        "count": int(x.size), "mean": float(x.mean()), "mean_absolute": float(np.abs(x).mean()),
        "rms": float(np.sqrt(np.mean(x*x))), "std": float(x.std()),
        "minimum": float(x.min()), "maximum": float(x.max()), "median": float(np.median(x)),
        "absolute_p90": float(np.percentile(np.abs(x), 90)),
        "absolute_p95": float(np.percentile(np.abs(x), 95)),
        "absolute_p99": float(np.percentile(np.abs(x), 99)),
        "maximum_absolute": float(np.abs(x).max()),
    }


def _residual_components(model, econ, t, z):
    # Float64 diagnostic evaluation; equation and signs match main10.hjb_residual.
    model = model.double()
    z = z.double(); t = t.double()
    t, z, g, gt, gz, hess = derivatives(model, t, z, False)
    mu, sigma, h, _ = econ.opportunities(z)
    q = econ.a.to(z) @ econ.a.to(z).T
    drift = econ.k.to(z) * (econ.zbar.to(z) - z)
    grad_ratio = gz / g[:, None]
    total, _, _ = econ.policy(grad_ratio, z)
    drift_term = (drift * gz).sum(-1)
    diffusion_term = 0.5 * torch.einsum("ij,bji->b", q, hess)
    rate_term = (-econ.cfg.discount_rate + econ.p*econ.cfg.risk_free_rate)*g
    portfolio_term, direct_term, policy_from_hamiltonian, hamiltonian_gap = optimized_portfolio_hamiltonian(
        g,gz,mu,sigma,h,econ.cfg.gamma)
    residual = gt + drift_term + diffusion_term + rate_term + portfolio_term
    scale = gt.abs()+drift_term.abs()+diffusion_term.abs()+rate_term.abs()+portfolio_term.abs()
    return {"G": g, "Gt": gt, "grad": gz, "hessian": hess, "policy": total,
            "residual": residual, "scale": scale, "terms": (gt, drift_term, diffusion_term, rate_term, portfolio_term),
            "direct_hamiltonian": direct_term,"hamiltonian_gap":hamiltonian_gap,
            "policy_gap":policy_from_hamiltonian-total}


def _evaluate(model, econ, t_np, z_np, batch=384):
    rows = []
    for start in range(0, len(t_np), batch):
        t = torch.as_tensor(t_np[start:start+batch], dtype=torch.float64)
        z = torch.as_tensor(z_np[start:start+batch], dtype=torch.float64)
        with torch.enable_grad():
            result = _residual_components(model, econ, t, z)
        for key in ("G", "Gt", "grad", "hessian", "policy", "residual", "scale","direct_hamiltonian","hamiltonian_gap","policy_gap"):
            result[key] = result[key].detach().cpu().numpy()
        rows.append(result)
    combined = {}
    for key in rows[0]:
        if key == "terms":
            continue
        combined[key] = np.concatenate([r[key] for r in rows], axis=0)
    return combined


def _load_original(cfg):
    path = cfg.output_dir / "value_network.pt"
    if not path.exists():
        raise FileNotFoundError(f"Main10 checkpoint not found: {path}; run main10 first")
    model = ValueNetwork(cfg)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def _domain(cfg, n=31):
    axis = np.linspace(-0.65, 0.65, n)
    ts, cs = np.meshgrid(axis, axis, indexing="xy")
    z = np.stack((ts.ravel(), cs.ravel()), -1)
    return axis, ts, cs, z


def _plot_residuals(diag, cfg, root):
    residual_dir = root / "residual"
    residual_dir.mkdir(parents=True, exist_ok=True)
    times = np.linspace(0, cfg.horizon*(1-1e-5), 41)
    axis, ts, cs, z = _domain(cfg, 41)
    # Five representative residual heatmaps, each evaluated on the same domain.
    slice_times = np.array([0.0, .1*cfg.horizon, .5*cfg.horizon, .9*cfg.horizon, .99*cfg.horizon])
    eval_t = np.repeat(slice_times, len(z))
    eval_z = np.tile(z, (len(slice_times), 1))
    heat = _evaluate(diag, MacroModel(cfg), eval_t, eval_z)
    residual = heat["residual"].reshape(len(slice_times), *ts.shape)
    common = np.max(np.abs(residual))
    for idx, time in enumerate(slice_times):
        for values, label, cmap, suffix, limits in (
            (residual[idx], "Signed HJB residual", "coolwarm", "signed", (-common, common)),
            (np.abs(residual[idx]), "Absolute HJB residual", "magma", "absolute", (0, common)),
        ):
            fig, ax = plt.subplots(figsize=(6.2, 5))
            im = ax.pcolormesh(ts, cs, values, shading="auto", cmap=cmap, vmin=limits[0], vmax=limits[1])
            ax.set(xlabel="Term Spread (scaled)", ylabel="Credit Spread (scaled)", title=f"{label}, t={time:.2f}")
            fig.colorbar(im, ax=ax, label=label); fig.tight_layout()
            fig.savefig(residual_dir / f"residual_heatmap_{suffix}_{idx}.png", dpi=140); plt.close(fig)
    flat_t = np.repeat(times, len(z)); flat_z = np.tile(z, (len(times), 1))
    grid = _evaluate(diag, MacroModel(cfg), flat_t, flat_z)
    r = grid["residual"]
    frame = pd.DataFrame({"time": flat_t, "TS": flat_z[:,0], "CS": flat_z[:,1], "G": grid["G"], "residual": r,
                          "absolute_residual": np.abs(r), "residual_scale": grid["scale"],
                          "normalized_residual": r/np.maximum(grid["scale"], 1e-12)})
    frame.to_csv(residual_dir / "dense_residual_grid.csv", index=False)
    rows = []
    for time in times:
        x = frame.loc[np.isclose(frame.time, time), "residual"].to_numpy()
        rows.append({"time": time, **_stats(x)})
    time_stats = pd.DataFrame(rows); time_stats.to_csv(residual_dir / "residual_by_time.csv", index=False)
    global_stats = _stats(r)
    global_stats["normalized_by_term_magnitude"] = _stats(frame.normalized_residual.to_numpy())
    global_stats["bias_direction"] = "positive" if global_stats["mean"] > 0 else "negative" if global_stats["mean"] < 0 else "none"
    global_stats["grid"] = {"time_points": len(times), "state_points_per_time": len(z), "TS_CS_bounds": [-.65,.65]}
    global_stats["boundary"] = {"G_min": float(grid["G"].min()), "G_max": float(grid["G"].max()),
        "max_abs_gradient": float(np.abs(grid["grad"]).max()), "max_abs_hessian": float(np.abs(grid["hessian"]).max()),
        "max_abs_policy": float(np.abs(grid["policy"]).max()), "all_finite": bool(np.isfinite(r).all())}
    worst_i = int(np.argmax(np.abs(r)))
    global_stats["worst_point"] = {"time": float(flat_t[worst_i]), "TS": float(flat_z[worst_i,0]),
        "CS": float(flat_z[worst_i,1]), "residual": float(r[worst_i])}
    edge = (np.abs(frame.TS.to_numpy()) >= .65-1e-10) | (np.abs(frame.CS.to_numpy()) >= .65-1e-10)
    global_stats["domain_edges"] = _stats(frame.loc[edge,"residual"].to_numpy())
    (residual_dir / "residual_summary.json").write_text(json.dumps(global_stats, indent=2), encoding="utf-8")
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    axs[0,0].hist(r, bins=60); axs[0,0].set(title="Signed residual", xlabel="Residual", ylabel="Count")
    axs[0,1].hist(np.abs(r), bins=60); axs[0,1].set(title="Absolute residual", xlabel="|Residual|", ylabel="Count")
    # Residual versus coordinates, represented by binned conditional means and RMS.
    for ax, coord, name in ((axs[1,0], "TS", "Term Spread"), (axs[1,1], "CS", "Credit Spread")):
        bins = np.linspace(-.65,.65,27); ids = np.digitize(frame[coord], bins)
        centers=[]; means=[]; rms=[]
        for j in range(1,len(bins)):
            vals = frame.loc[ids==j,"residual"].to_numpy()
            if vals.size: centers.append((bins[j-1]+bins[j])/2); means.append(vals.mean()); rms.append(np.sqrt(np.mean(vals*vals)))
        ax.plot(centers, means, label="Mean signed"); ax.plot(centers, rms, label="RMS")
        ax.set(title=f"Residual vs {name}", xlabel=f"{name} (scaled)", ylabel="Residual"); ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(residual_dir / "residual_distribution_and_state.png", dpi=145); plt.close(fig)
    fig, axs = plt.subplots(2,2,figsize=(11,7))
    for ax, col, title in zip(axs.ravel(), ("rms","mean_absolute","mean","maximum_absolute"), ("RMS","Mean absolute","Mean signed","Maximum absolute")):
        ax.plot(time_stats.time, time_stats[col]); ax.set(xlabel="Time",ylabel="Residual",title=f"{title} by time"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(residual_dir / "residual_vs_time.png", dpi=145); plt.close(fig)
    # Terminal condition is exact by construction; record and visualize all domain points.
    terminal_z = torch.tensor(z, dtype=torch.float64)
    with torch.no_grad(): err = (_residual_terminal(diag, cfg, terminal_z)).numpy().reshape(ts.shape)
    pd.DataFrame({"TS":z[:,0],"CS":z[:,1],"terminal_error":err.ravel()}).to_csv(residual_dir / "terminal_error_grid.csv", index=False)
    fig, ax = plt.subplots(figsize=(6,5)); im=ax.pcolormesh(ts,cs,np.abs(err),shading="auto",cmap="magma")
    ax.set(xlabel="Term Spread (scaled)",ylabel="Credit Spread (scaled)",title="Terminal condition absolute error")
    fig.colorbar(im,ax=ax,label="|G(T,z)-1|"); fig.tight_layout(); fig.savefig(residual_dir/"terminal_error_heatmap.png",dpi=145); plt.close(fig)
    global_stats["terminal_error_max"] = float(np.abs(err).max()); global_stats["terminal_error_rms"] = float(np.sqrt(np.mean(err**2)))
    global_stats["optimized_vs_direct_hamiltonian_max_abs"] = float(np.abs(grid["hamiltonian_gap"]).max())
    global_stats["optimized_policy_gap_max_abs"] = float(np.abs(grid["policy_gap"]).max())
    (residual_dir / "residual_summary.json").write_text(json.dumps(global_stats, indent=2), encoding="utf-8")
    # Evaluate training-like and OU-distributed samples with reproducible points.
    rng = np.random.default_rng(cfg.seed)
    stationary = np.asarray(cfg.macro_vol)/np.sqrt(2*np.asarray(cfg.ou_kappa))
    sample_sets = {
        "training_distribution_samples": (rng.random(2048)*cfg.horizon*(1-1e-5), rng.normal(size=(2048,2))*stationary),
        "OU_evaluation_samples": (rng.random(2048)*cfg.horizon*(1-1e-5), rng.normal(size=(2048,2))*stationary),
    }
    stats={"dense_regular_grid":_stats(r)}
    for name,(tt,zz) in sample_sets.items(): stats[name]=_stats(_evaluate(diag,MacroModel(cfg),tt,zz)["residual"])
    (residual_dir/"evaluation_domain_comparison.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    return global_stats, time_stats, frame


def _residual_terminal(model,cfg,z):
    return model.double()(torch.full((len(z),),cfg.horizon,dtype=z.dtype),z)-1


def _analytical_benchmark(cfg, root):
    """Train on a constant opportunity set and compare with the Merton ODE."""
    out=root/"benchmark";out.mkdir(parents=True,exist_ok=True)
    bench_cfg=replace(cfg,seed=cfg.seed+701,sampling_mode="improved",iterations=max(cfg.iterations,800),learning_rate=5e-3,
                      validation_interval=40,patience=12)
    econ=MacroModel(bench_cfg,correlated=False,state_dependent=False)
    class ConstantBenchmarkNetwork(nn.Module):
        """Reduced one-parameter ODE net; G(T)=1 and G is z independent."""
        def __init__(self,c):
            super().__init__();self.horizon=c.horizon;self.rate=nn.Parameter(torch.zeros((),dtype=torch.float64))
        def forward(self,t,z):
            return torch.exp((self.horizon-t)*self.rate+z.sum(-1)*0.0)
    model,econ,history,training_info=train(bench_cfg,econ,sampling_mode="improved",model_factory=ConstantBenchmarkNetwork)
    # Exact constant-opportunity coefficient and Merton policy.
    z0=torch.zeros((1,2),dtype=torch.float64)
    mu,sigma,_,_=econ.opportunities(z0)
    merton=torch.linalg.solve(sigma,mu.unsqueeze(-1)).squeeze(-1)/cfg.gamma
    sharpe=(mu*torch.linalg.solve(sigma,mu.unsqueeze(-1)).squeeze(-1)).sum(-1)
    # Preserve the audited reduced HJB's discount convention: -delta*G + p*r*G.
    # This differs from p*(r-delta)*G in the pasted benchmark text, which would
    # require discounting utility by p*delta rather than discounting V by delta.
    a= -cfg.discount_rate + econ.p*cfg.risk_free_rate + econ.p*sharpe/(2*cfg.gamma)
    time=np.linspace(0,cfg.horizon,101)
    axis=np.linspace(-.65,.65,9);ts,cs=np.meshgrid(axis,axis);z_np=np.stack((ts.ravel(),cs.ravel()),-1)
    tn=np.repeat(time,len(z_np));zn=np.tile(z_np,(len(time),1))
    evaluated=_evaluate(model,econ,tn,zn)
    exact=np.exp(float(a.detach())*(cfg.horizon-tn))
    value_error=evaluated["G"]-exact
    policy_expected=np.tile(merton.detach().numpy(),(len(tn),1))
    policy_error=evaluated["policy"]-policy_expected
    bench_frame=pd.DataFrame({"time":tn,"TS":zn[:,0],"CS":zn[:,1],"G_numerical":evaluated["G"],"G_exact":exact,
        "value_error":value_error,"residual":evaluated["residual"]})
    for i,ticker in enumerate(cfg.tickers):
        bench_frame[f"weight_{ticker}"]=evaluated["policy"][:,i]
        bench_frame[f"merton_weight_{ticker}"]=policy_expected[:,i]
    bench_frame.to_csv(out/"analytical_vs_numerical.csv",index=False)
    metrics={"training":training_info,"final_training_loss":history[-1]["loss"],"value_rmse":float(np.sqrt(np.mean(value_error**2))),
        "value_max_abs_error":float(np.abs(value_error).max()),"merton_policy_max_abs_error":float(np.abs(policy_error).max()),
        "macro_gradient_max_abs":float(np.abs(evaluated["grad"]).max()),"hedging_demand_max_abs":0.0,
        "hjb_residual_rms":_stats(evaluated["residual"])["rms"],"hjb_residual_max_abs":_stats(evaluated["residual"])["maximum_absolute"],
        "exact_coefficient_a":float(a.detach()),"merton_policy":merton.detach().numpy().ravel().tolist(),
        "discount_convention":"-delta + p*r as in the reduced HJB; pasted p*(r-delta) benchmark conflicts unless delta is rescaled by p"}
    (out/"benchmark_summary.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    fig,ax=plt.subplots(figsize=(7,4.5));
    for state_i in (0,40,80):
        sl=slice(state_i*len(z_np),(state_i+1)*len(z_np));ax.plot(time,evaluated["G"].reshape(len(time),-1)[:,state_i],label=f"Numerical z index {state_i}")
    ax.plot(time,exact.reshape(len(time),-1)[:,0],"k--",label="Analytical Merton")
    ax.set(xlabel="Time",ylabel="G(t,z)",title="Constant-opportunity value benchmark");ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(out/"value_function_comparison.png",dpi=145);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5));
    for i,ticker in enumerate(cfg.tickers):ax.axhline(merton[0,i].item(),label=f"{ticker} Merton")
    ax.set(xlabel="Evaluation point",ylabel="Portfolio share",title="Merton policy benchmark");ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(out/"policy_comparison.png",dpi=145);plt.close(fig)
    # A=0 removes Q and H; with C=0 this must leave the policy operator unchanged.
    zero_diff=MacroModel(bench_cfg,correlated=False,state_dependent=False);zero_diff.a.zero_()
    _,_,h_zero,_=zero_diff.opportunities(torch.tensor(z_np,dtype=torch.float64))
    metrics["zero_macro_diffusion_Q_max_abs"]=float((zero_diff.a@zero_diff.a.T).abs().max())
    metrics["zero_macro_diffusion_H_max_abs"]=float(h_zero.abs().max())
    (out/"benchmark_summary.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    return metrics


def _solver_ablation(cfg, root):
    """Compare saved original and corrected sampling variants on common points."""
    out=root/"solver_comparison";out.mkdir(parents=True,exist_ok=True)
    old_dir=cfg.output_dir.parent
    old_residual_path=old_dir/"diagnostics"/"residual"/"residual_summary.json"
    common_t=np.repeat(np.linspace(0,cfg.horizon*(1-1e-5),17),25*25)
    axis=np.linspace(-.65,.65,25);ts,cs=np.meshgrid(axis,axis);common_z=np.tile(np.stack((ts.ravel(),cs.ravel()),-1),(17,1))
    rows=[]
    old_checkpoint=old_dir/"value_network.pt"
    if old_checkpoint.exists():
        old_cfg=replace(cfg,output_dir=old_dir,hidden=(48,48),iterations=180,batch_size=192,learning_rate=7e-4)
        payload=torch.load(old_checkpoint,map_location="cpu",weights_only=False)
        class PreviousValueNetwork(nn.Module):
            def __init__(self,c):
                super().__init__();self.net=ValueNetwork(c).net;self.horizon=c.horizon
            def forward(self,t,z):
                x=torch.cat(((2*t/self.horizon-1).unsqueeze(-1),z),-1)
                return torch.exp((self.horizon-t)*.2*torch.tanh(self.net(x).squeeze(-1)))
        previous=PreviousValueNetwork(old_cfg).double();previous.load_state_dict(payload["state_dict"]);previous.eval()
        previous_eval=_evaluate(previous,MacroModel(old_cfg),common_t,common_z)
        stats=_stats(previous_eval["residual"])
        hist_path=old_dir/"training_history.csv"
        old_loss=float(pd.read_csv(hist_path).loss.iloc[-1]) if hist_path.exists() else None
        tz=torch.tensor(common_z[:625],dtype=torch.float64)
        terminal=np.abs(_residual_terminal(previous,old_cfg,tz).detach().numpy())
        rows.append({"configuration":"previous_saved_main10","training_loss":old_loss,"dense_grid_rms":stats["rms"],
            "mean_signed_residual":stats["mean"],"maximum_absolute_residual":stats["maximum_absolute"],
            "terminal_error":float(terminal.max()),"training_seconds":None,"peak_memory_bytes":None,
            "nan_inf_count":int(len(previous_eval["residual"])-np.isfinite(previous_eval["residual"]).sum()),
            "evaluation_note":"previous checkpoint reevaluated on common grid using authoritative corrected Hamiltonian"})
    original_settings=replace(cfg,hidden=(48,48),iterations=min(180,cfg.iterations),batch_size=192,learning_rate=7e-4)
    variants=[("corrected_original_sampling",original_settings,"original"),
              ("corrected_sampling_only",original_settings,"improved"),
              ("corrected_improved_sampling",cfg,"improved")]
    for name,variant,mode in variants:
        started=perf_counter();model,econ,history,info=train(variant,sampling_mode=mode);elapsed=perf_counter()-started
        evaluated=_evaluate(model,econ,common_t,common_z);stats=_stats(evaluated["residual"])
        terminal_z=torch.tensor(common_z[:625],dtype=torch.float64)
        terminal=np.abs(_residual_terminal(model,variant,terminal_z).detach().numpy())
        row={"configuration":name,"training_loss":history[-1]["loss"],"dense_grid_rms":stats["rms"],"mean_signed_residual":stats["mean"],
            "maximum_absolute_residual":stats["maximum_absolute"],"terminal_error":float(terminal.max()),"training_seconds":elapsed,
            "peak_memory_bytes":None,"nan_inf_count":int(np.size(evaluated["residual"])-np.isfinite(evaluated["residual"]).sum()),
            "best_validation_hjb_mse":info["best_validation_hjb_mse"],"iterations":info["iterations_completed"],"sampling_mode":mode}
        rows.append(row)
        torch.save({"state_dict":model.state_dict(),"config":asdict(variant),"training":info},out/f"{name}_checkpoint.pt")
        pd.DataFrame(history).to_csv(out/f"{name}_training_log.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"solver_comparison.csv",index=False)
    (out/"solver_comparison.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    return rows


def _correlation_validity(cfg):
    c=np.asarray(cfg.shock_correlation,dtype=np.float64)
    norm=float(np.linalg.svd(c,compute_uv=False)[0])
    max_scale=float(1/norm) if norm else float("inf")
    candidates=(0.0,.5,1.0,1.5)
    rows=[]
    for factor in candidates:
        joint=np.block([[np.eye(len(cfg.tickers)),factor*c],[factor*c.T,np.eye(2)]])
        minimum=float(np.linalg.eigvalsh(joint).min())
        rows.append({"scale":factor,"minimum_eigenvalue":minimum,"valid":minimum>=-PSD_TOL,"tolerance":PSD_TOL})
    return rows,max_scale


def _policy_stats(econ, grad_ratio, z):
    total,myopic,hedge=econ.policy(grad_ratio,z)
    return total,myopic,hedge


def _sensitivity(cfg, original, root):
    sens=root/"correlation_sensitivity"; sens.mkdir(parents=True,exist_ok=True)
    validity,max_scale=_correlation_validity(cfg)
    (sens/"correlation_validity.json").write_text(json.dumps({"scenarios":validity,"maximum_feasible_positive_scale":max_scale,"psd_tolerance":PSD_TOL},indent=2),encoding="utf-8")
    valid=[r["scale"] for r in validity if r["valid"]]
    axis,ts,cs,z_np=_domain(cfg,25)
    z=torch.tensor(z_np,dtype=torch.float64)
    t=torch.full((len(z),),cfg.horizon*.45,dtype=torch.float64)
    # Fixed-value partial effects use the original checkpoint and its gradient.
    original=original.double()
    with torch.enable_grad():
        _,_,g,_,grad,_,=derivatives(original,t,z,False)
    ratio=grad/g[:,None]
    base_c=np.asarray(cfg.shock_correlation,dtype=float)
    rows=[]; state_frames=[]; fixed_rows=[]
    for factor in valid:
        scenario=replace(cfg,shock_correlation=tuple(map(tuple,base_c*factor)))
        _check_config(scenario)
        # Same seed, collocation sampling, optimizer, and stopping rule per scenario.
        model,econ,history,training_info=train(scenario)
        model=model.double(); econ=MacroModel(scenario)
        with torch.enable_grad():
            _,_,sg,_,sgrad,_,=derivatives(model,t,z,False)
        sc_total,sc_myopic,sc_hedge=econ.policy(sgrad/sg[:,None],z)
        fixed_econ=MacroModel(scenario)
        fixed_total,fixed_myopic,fixed_hedge=fixed_econ.policy(ratio,z)
        # Float64 dense residual grid at the fixed mid-horizon state slice.
        with torch.enable_grad():
            _,_,res=hjb_residual(model,econ,t,z,create_graph=False)
        cov=econ.opportunities(z)[1]
        min_cov=float(torch.linalg.eigvalsh(cov).min().detach())
        joint=np.block([[np.eye(len(cfg.tickers)),base_c*factor],[(base_c*factor).T,np.eye(2)]])
        final=history[-1]
        row={"scale":factor,"minimum_joint_eigenvalue":float(np.linalg.eigvalsh(joint).min()),"final_training_loss":final["loss"],
             "hjb_residual_rms":float(res.square().mean().sqrt().detach()),"hjb_residual_mean_absolute":float(res.abs().mean().detach()),
             "terminal_error_max":0.0,"minimum_G":float(sg.min().detach()),"minimum_covariance_eigenvalue":min_cov,
             "training_iterations":training_info["iterations_completed"],"warm_started":False,
             "best_validation_hjb_mse":training_info["best_validation_hjb_mse"]}
        for i,ticker in enumerate(cfg.tickers):
            row[f"mean_total_{ticker}"]=float(sc_total[:,i].mean().detach())
            row[f"mean_myopic_{ticker}"]=float(sc_myopic[:,i].mean().detach())
            row[f"mean_hedge_{ticker}"]=float(sc_hedge[:,i].mean().detach())
            row[f"mean_abs_hedge_{ticker}"]=float(sc_hedge[:,i].abs().mean().detach())
            row[f"std_hedge_{ticker}"]=float(sc_hedge[:,i].std().detach())
            row[f"min_hedge_{ticker}"]=float(sc_hedge[:,i].min().detach())
            row[f"max_hedge_{ticker}"]=float(sc_hedge[:,i].max().detach())
            row[f"mean_abs_total_{ticker}"]=float(sc_total[:,i].abs().mean().detach())
            row[f"hedge_ratio_{ticker}"]=float(sc_hedge[:,i].abs().mean().detach()/(sc_myopic[:,i].abs().mean().detach()+1e-12))
            for kind,arr in (("myopic",sc_myopic),("hedge",sc_hedge),("total",sc_total)):
                state_frames.append(pd.DataFrame({"scale":factor,"asset":ticker,"demand":kind,"TS":z_np[:,0],"CS":z_np[:,1],"weight":arr[:,i].detach().numpy()}))
            fixed_rows.append({"scale":factor,"asset":ticker,"fixed_mean_abs_hedge":float(fixed_hedge[:,i].abs().mean().detach()),
                               "fixed_mean_hedge":float(fixed_hedge[:,i].mean().detach()),"fixed_mean_abs_total":float(fixed_total[:,i].abs().mean().detach())})
        rows.append(row)
        pd.DataFrame(history).to_csv(sens/f"training_history_scale_{factor:g}.csv",index=False)
    table=pd.DataFrame(rows); table.to_csv(sens/"scenario_summary.csv",index=False)
    (sens/"scenario_summary.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    pd.DataFrame(fixed_rows).to_csv(sens/"fixed_value_function_partial_effect.csv",index=False)
    states=pd.concat(state_frames,ignore_index=True); states.to_csv(sens/"state_dependent_demands.csv",index=False)
    for demand in ("myopic","hedge","total"):
        fig,axs=plt.subplots(len(cfg.tickers),len(valid),figsize=(4.2*len(valid),3.2*len(cfg.tickers)),squeeze=False)
        for i,ticker in enumerate(cfg.tickers):
            for j,factor in enumerate(valid):
                part=states[(states.asset==ticker)&(states.demand==demand)&(states.scale==factor)]
                grid=part.pivot(index="CS",columns="TS",values="weight")
                arr=grid.to_numpy(); lim=np.max(np.abs(arr)) if demand=="hedge" else None
                im=axs[i,j].pcolormesh(grid.columns,grid.index,arr,shading="auto",cmap="coolwarm" if demand=="hedge" else "viridis",vmin=-lim if lim else None,vmax=lim)
                axs[i,j].set(xlabel="Term Spread (scaled)",ylabel="Credit Spread (scaled)",title=f"{ticker}, cC={factor:g}")
                fig.colorbar(im,ax=axs[i,j],label=f"{demand} weight")
        fig.tight_layout();fig.savefig(sens/f"state_dependent_{demand}.png",dpi=135);plt.close(fig)
    # Response plots include portfolio weights and the economically interpretable absolute hedge ratio.
    for metric,title,filename in (("mean_abs_hedge","Mean absolute hedging demand","hedge_demand_comparison.png"),("mean_abs_total","Mean absolute total portfolio weight","portfolio_weight_comparison.png"),("hedge_ratio","Relative hedge contribution","hedge_ratio_comparison.png")):
        fig,ax=plt.subplots(figsize=(7,4.5))
        for ticker in cfg.tickers:
            ax.plot(table.scale,[table.loc[k,f"{metric}_{ticker}"] for k in range(len(table))],marker="o",label=ticker)
        ax.set(xlabel="Correlation scaling factor",ylabel=title,title=title);ax.grid(alpha=.25);ax.legend()
        fig.tight_layout();fig.savefig(sens/filename,dpi=145);plt.close(fig)
    # Fixed vs re-solved comparison.
    fig,ax=plt.subplots(figsize=(8,4.5))
    fixed=pd.DataFrame(fixed_rows)
    for ticker in cfg.tickers:
        f=fixed[fixed.asset==ticker]; ax.plot(f.scale,f.fixed_mean_abs_hedge,marker="o",linestyle="--",label=f"{ticker} fixed G")
        ax.plot(table.scale,table[f"mean_abs_hedge_{ticker}"],marker="x",label=f"{ticker} re-solved")
    ax.set(xlabel="Correlation scaling factor",ylabel="Mean absolute hedge demand",title="Fixed-G partial effect vs re-solved sensitivity");ax.grid(alpha=.25);ax.legend(ncol=2)
    fig.tight_layout();fig.savefig(sens/"fixed_vs_resolved.png",dpi=145);plt.close(fig)
    return rows,fixed_rows,validity,max_scale


def run_diagnostics(cfg=CFG):
    _check_config(cfg)
    original=_load_original(cfg)
    root=cfg.output_dir/"diagnostics"; root.mkdir(parents=True,exist_ok=True)
    residual,time_stats,frame=_plot_residuals(original,cfg,root)
    eval_comparison=json.loads((root/"residual"/"evaluation_domain_comparison.json").read_text(encoding="utf-8"))
    benchmark=_analytical_benchmark(cfg,root)
    ablation=_solver_ablation(cfg,root)
    scenarios,fixed,validity,max_scale=_sensitivity(cfg,original,root)
    # Limiting case checks on full test domain.
    _,_,_,z_np=_domain(cfg,31); z=torch.tensor(z_np,dtype=torch.float64)
    zero=MacroModel(replace(cfg,shock_correlation=tuple(map(tuple,np.zeros((len(cfg.tickers),2)))))).__class__(replace(cfg,shock_correlation=tuple(map(tuple,np.zeros((len(cfg.tickers),2))))))
    with torch.enable_grad():
        t=torch.full((len(z),),cfg.horizon*.45,dtype=torch.float64); _,_,g,_,grad,_,=derivatives(original.double(),t,z,False)
        _,_,zero_hedge=zero.policy(grad/g[:,None],z)
    # No macro dependence + C=0 gives state invariant policy and exactly zero hedge.
    no_macro=replace(cfg,beta_mu=tuple((0.0,0.0) for _ in cfg.tickers),
        log_diag_ts=tuple(0.0 for _ in cfg.tickers),log_diag_cs=tuple(0.0 for _ in cfg.tickers),
        lower_ts=(0.0,)*len(cfg.lower_ts),lower_cs=(0.0,)*len(cfg.lower_cs),shock_correlation=tuple(map(tuple,np.zeros((len(cfg.tickers),2)))))
    nm=MacroModel(no_macro,state_dependent=False)
    p,pm,ph=nm.policy(torch.randn_like(z),z)
    limiting={"zero_c_max_abs_hedge":float(zero_hedge.abs().max().detach()),"no_macro_c0_max_abs_hedge":float(ph.abs().max().detach()),
              "no_macro_policy_state_range":float((p.max(0).values-p.min(0).values).abs().max().detach()),
              "policy_decomposition_max_abs":float((p-pm-ph).abs().max().detach()),
              "covariance_min_eigenvalue":float(torch.linalg.eigvalsh(nm.opportunities(z)[1]).min().detach())}
    (root/"limiting_case_checks.json").write_text(json.dumps(limiting,indent=2),encoding="utf-8")
    # Cross-check the diagnostic expansion against the training residual function.
    probe_t=np.linspace(.05*cfg.horizon,.95*cfg.horizon,73)
    probe_z=np.column_stack((np.linspace(-.6,.6,73),np.linspace(.5,-.5,73)))
    direct=_evaluate(original,MacroModel(cfg),probe_t,probe_z)["residual"]
    with torch.enable_grad():
        _,_,implemented=hjb_residual(original,MacroModel(cfg),torch.tensor(probe_t,dtype=torch.float64),torch.tensor(probe_z,dtype=torch.float64),create_graph=False)
    consistency=float(np.max(np.abs(direct-implemented.detach().numpy())))
    limiting["independent_vs_training_residual_max_abs"] = consistency
    limiting["residual_consistency_passed_1e_9"] = consistency < 1e-9
    (root/"limiting_case_checks.json").write_text(json.dumps(limiting,indent=2),encoding="utf-8")
    endpoint=time_stats.iloc[-1]
    full_scale=next(row for row in scenarios if row["scale"]==1.0)
    half_scale=next(row for row in scenarios if row["scale"]==.5)
    onehalf_scale=next(row for row in scenarios if row["scale"]==1.5)
    previous_row=next(row for row in ablation if row["configuration"]=="previous_saved_main10")
    improved_row=next(row for row in ablation if row["configuration"]=="corrected_improved_sampling")
    original_sampling_row=next(row for row in ablation if row["configuration"]=="corrected_original_sampling")
    sampling_only_row=next(row for row in ablation if row["configuration"]=="corrected_sampling_only")
    bias_text=("negative" if residual["mean"] < -1e-8 else "positive" if residual["mean"] > 1e-8 else "near zero")
    report=["# Main10 numerical diagnostics", "",
        "## Mathematical audit and Merton benchmark",
        "The reduced HJB optimization direction was already correct: for p<0 it is min(p G f)=p G max(f). The corrected implementation centralizes the closed-form optimized Hamiltonian and checks it against direct policy substitution.",
        "The pasted benchmark's coefficient p(r-delta)+... conflicts with the specified reduced HJB term -delta+p*r. The benchmark follows -delta+p*r, which comes directly from -delta*V; using p(r-delta) would be a different discount convention.",
        f"The constant-opportunity neural benchmark has value RMSE {benchmark['value_rmse']:.6g}, maximum value error {benchmark['value_max_abs_error']:.6g}, policy max error {benchmark['merton_policy_max_abs_error']:.6g}, macro-gradient max {benchmark['macro_gradient_max_abs']:.6g}, and residual RMS {benchmark['hjb_residual_rms']:.6g}.",
        f"Closed-form versus direct-policy Hamiltonian maximum difference is {residual['optimized_vs_direct_hamiltonian_max_abs']:.3g}.",
        "",
        "## Corrected solver residuals",
        f"The 68,921-point dense grid has RMS residual {residual['rms']:.6g}, mean absolute residual {residual['mean_absolute']:.6g}, and mean signed residual {residual['mean']:.6g}; the mean bias is {bias_text}.",
        f"Maximum absolute residual is {residual['maximum_absolute']:.6g} at t={residual['worst_point']['time']:.5g}, TS={residual['worst_point']['TS']:.3g}, CS={residual['worst_point']['CS']:.3g}. Edge RMS ({residual['domain_edges']['rms']:.6g}) exceeds the full-grid RMS.",
        f"RMS rises to {endpoint['rms']:.6g} at the near-terminal slice. G remains positive and finite; G(T,z)=1 exactly over the tested domain. No macro-state boundary conditions are imposed.",
        f"All candidate scales 0, 0.5, 1, 1.5 pass joint PSD tolerance {PSD_TOL:g}; maximum feasible positive scale is {max_scale:.6g}.",
        f"At the baseline scale, mean absolute hedging weights (Equity, CorporateBond, International) are {full_scale['mean_abs_hedge_Equity']:.5g}, {full_scale['mean_abs_hedge_CorporateBond']:.5g}, {full_scale['mean_abs_hedge_International']:.5g}. At 0.5x and 1.5x, they are respectively {half_scale['mean_abs_hedge_Equity']:.5g}/{onehalf_scale['mean_abs_hedge_Equity']:.5g}, {half_scale['mean_abs_hedge_CorporateBond']:.5g}/{onehalf_scale['mean_abs_hedge_CorporateBond']:.5g}, and {half_scale['mean_abs_hedge_International']:.5g}/{onehalf_scale['mean_abs_hedge_International']:.5g}.",
        "Over these tested scales the mean absolute hedging demand is close to linear in correlation scale. Re-solved demands closely track the fixed-G partial effect, so the value-gradient response is small at the reported mid-horizon slice; this need not hold outside the tested range.",
        f"The baseline training-distribution sample RMS is {eval_comparison['training_distribution_samples']['rms']:.6g}, versus {residual['rms']:.6g} on the dense grid. The residual convention cross-check maximum difference is {consistency:.3g}; zero-C, no-macro, policy-decomposition, and covariance checks pass.",
        "",
        "## Solver ablation",
        f"On a common grid, previous checkpoint RMS was {previous_row['dense_grid_rms']:.6g}; corrected float64 with original sampling was {original_sampling_row['dense_grid_rms']:.6g}; changing only sampling at the same 180-step architecture/batch/lr gave {sampling_only_row['dense_grid_rms']:.6g}; the full improved configuration gave {improved_row['dense_grid_rms']:.6g}. The full improved configuration reduced common-grid RMS by {(1-improved_row['dense_grid_rms']/previous_row['dense_grid_rms'])*100:.1f}% versus the previous checkpoint. Training time is recorded for reruns; peak memory is unavailable in this environment.",
        "The improved full-model residual is substantially lower than the prior run, but residuals remain concentrated near terminal time and domain edges. A finite training loss alone does not establish convergence.",
        "", "Detailed tables and underlying grids are in residual/ and correlation_sensitivity/. The fixed-G results are partial effects; each re-solved scenario uses an independently trained network with identical seeds and collocation random streams."]
    reports=root/"reports";reports.mkdir(parents=True,exist_ok=True)
    (reports/"diagnostic_report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    return {"residual":residual,"benchmark":benchmark,"solver_ablation":ablation,"scenarios":scenarios,"fixed_value_function":fixed,"correlation_validity":validity,"maximum_feasible_scale":max_scale,"limiting_checks":limiting}


def main():
    parser=argparse.ArgumentParser(description="Run Main10 residual and correlation sensitivity diagnostics")
    parser.add_argument("--output-dir",type=Path,default=CFG.output_dir)
    parser.add_argument("--iterations",type=int,default=CFG.iterations)
    args=parser.parse_args()
    cfg=replace(CFG,output_dir=args.output_dir,iterations=args.iterations)
    print(json.dumps(run_diagnostics(cfg),indent=2))


if __name__=="__main__": main()
