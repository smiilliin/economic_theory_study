"""Macro-conditional terminal-wealth CRRA portfolio optimization.

This experiment keeps risky-asset shares unconstrained and solves the reduced
HJB for the positive homogeneity factor G(t, TS, CS).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Main10Config:
    output_dir: Path = Path(__file__).resolve().parents[2] / "results" / "main10" / "corrected_solver"
    tickers: tuple[str, ...] = ("Equity", "CorporateBond", "International")
    gamma: float = 3.0
    risk_free_rate: float = 0.02
    discount_rate: float = 0.02
    horizon: float = 5.0
    alpha: tuple[float, ...] = (0.055, 0.025, 0.045)
    beta_mu: tuple[tuple[float, float], ...] = ((0.018, -0.010), (0.006, -0.016), (0.012, -0.008))
    ou_kappa: tuple[float, float] = (0.65, 0.8)
    macro_mean: tuple[float, float] = (0.0, 0.0)
    macro_vol: tuple[float, float] = (0.22, 0.28)
    macro_correlation: float = -0.25
    # log diagonal parameters and affine lower off-diagonal parameters.
    log_diag0: tuple[float, ...] = (-2.0, -2.2, -2.0)
    log_diag_ts: tuple[float, ...] = (0.12, -0.08, 0.05)
    log_diag_cs: tuple[float, ...] = (-0.06, 0.12, 0.08)
    lower0: tuple[float, ...] = (0.08, -0.03, 0.06)
    lower_ts: tuple[float, ...] = (0.02, 0.01, -0.01)
    lower_cs: tuple[float, ...] = (-0.01, 0.02, 0.01)
    shock_correlation: tuple[tuple[float, float], ...] = ((0.25, -0.12), (0.10, 0.20), (-0.15, 0.08))
    hidden: tuple[int, ...] = (64, 64)
    iterations: int = 400
    batch_size: int = 256
    learning_rate: float = 5e-4
    validation_interval: int = 20
    patience: int = 8
    sampling_mode: str = "improved"
    terminal_focus_fraction: float = 0.40
    domain_fraction: float = 0.50
    seed: int = 1010


CFG = Main10Config()


def _check_config(cfg: Main10Config) -> None:
    n = len(cfg.tickers)
    if n < 1 or len(set(cfg.tickers)) != n:
        raise ValueError("tickers must contain distinct risky assets")
    if cfg.gamma <= 1 or cfg.horizon <= 0:
        raise ValueError("This terminal-wealth CRRA solver requires gamma > 1 and positive horizon")
    for name in ("alpha", "log_diag0", "log_diag_ts", "log_diag_cs"):
        if len(getattr(cfg, name)) != n:
            raise ValueError(f"{name} must have one entry per risky asset")
    for name in ("beta_mu", "shock_correlation"):
        if np.asarray(getattr(cfg, name)).shape != (n, 2):
            raise ValueError(f"{name} must have shape ({n}, 2)")
    c = np.asarray(cfg.shock_correlation, float)
    joint = np.block([[np.eye(n), c], [c.T, np.eye(2)]])
    if np.linalg.eigvalsh(joint).min() < -1e-10:
        raise ValueError("joint asset/macro shock correlation is not PSD")


class MacroModel:
    def __init__(self, cfg: Main10Config, *, correlated: bool = True, state_dependent: bool = True):
        self.cfg = cfg
        self.n = len(cfg.tickers)
        self.p = 1.0 - cfg.gamma
        self.k = torch.tensor(cfg.ou_kappa, dtype=torch.float32)
        self.zbar = torch.tensor(cfg.macro_mean, dtype=torch.float32)
        rho = cfg.macro_correlation
        self.a = torch.tensor([[cfg.macro_vol[0], 0.0], [rho * cfg.macro_vol[1], cfg.macro_vol[1] * np.sqrt(1-rho*rho)]], dtype=torch.float32)
        self.c = torch.tensor(cfg.shock_correlation if correlated else np.zeros((self.n, 2)), dtype=torch.float32)
        self.state_dependent = state_dependent

    def opportunities(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg, n = self.cfg, self.n
        alpha = torch.tensor(cfg.alpha, dtype=z.dtype, device=z.device)
        beta = torch.tensor(cfg.beta_mu, dtype=z.dtype, device=z.device)
        mu = alpha + z @ beta.T if self.state_dependent else alpha.expand(*z.shape[:-1], n)
        l = torch.zeros((*z.shape[:-1], n, n), dtype=z.dtype, device=z.device)
        d0 = torch.tensor(cfg.log_diag0, dtype=z.dtype, device=z.device)
        d1 = torch.tensor(cfg.log_diag_ts, dtype=z.dtype, device=z.device)
        d2 = torch.tensor(cfg.log_diag_cs, dtype=z.dtype, device=z.device)
        for i in range(n):
            diag = torch.exp(d0[i] + (z[..., 0] * d1[i] + z[..., 1] * d2[i] if self.state_dependent else 0.0))
            l[..., i, i] = diag
            for j in range(i):
                idx = i * (i - 1) // 2 + j
                vals = torch.tensor(cfg.lower0, dtype=z.dtype, device=z.device)
                ts = torch.tensor(cfg.lower_ts, dtype=z.dtype, device=z.device)
                cs = torch.tensor(cfg.lower_cs, dtype=z.dtype, device=z.device)
                val = vals[idx] + z[..., 0] * ts[idx] + z[..., 1] * cs[idx] if self.state_dependent else vals[idx]
                l[..., i, j] = val
        sigma = l @ l.transpose(-1, -2)
        h = l @ self.c.to(z) @ self.a.to(z).T
        return mu, sigma, h, l

    def policy(self, grad_over_g: torch.Tensor, z: torch.Tensor, *, include_hedge: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, sigma, h, _ = self.opportunities(z)
        hedge_signal = (h @ grad_over_g.unsqueeze(-1)).squeeze(-1) if include_hedge else torch.zeros_like(mu)
        rhs = (mu + hedge_signal) / self.cfg.gamma
        total = torch.linalg.solve(sigma, rhs.unsqueeze(-1)).squeeze(-1)
        myopic = torch.linalg.solve(sigma, (mu / self.cfg.gamma).unsqueeze(-1)).squeeze(-1)
        hedge = total - myopic
        return total, myopic, hedge


class ValueNetwork(nn.Module):
    """Positive G network with exact terminal value and unbounded log-value rate."""
    def __init__(self, cfg: Main10Config):
        super().__init__()
        layers: list[nn.Module] = []
        width = 3
        for size in cfg.hidden:
            layers += [nn.Linear(width, size), nn.Tanh()]
            width = size
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.horizon = cfg.horizon

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        features = torch.cat(((2*t/self.horizon-1).unsqueeze(-1), z), -1)
        # G=exp((T-t)F) is positive and equals one exactly at T. Unlike the
        # earlier tanh output, F is not artificially bounded; finite checks in
        # training catch overflow rather than masking it with clipping.
        return torch.exp((self.horizon-t) * self.net(features).squeeze(-1))


def optimized_portfolio_hamiltonian(
    g: torch.Tensor,
    grad_g: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    cross: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return p*G*max(f), its direct-policy form, policy, and difference.

    For p=1-gamma<0, the reduced HJB operator is min_w p*G*f(w).
    Since f is strictly concave, this equals p*G*max_w f(w). Keeping this
    scalar optimized form authoritative avoids an ambiguous max/min sign.
    """
    if gamma <= 1:
        raise ValueError("optimized terminal-wealth operator requires gamma > 1")
    p = 1.0 - gamma
    grad_ratio = grad_g / g.unsqueeze(-1)
    q = mu + (cross @ grad_ratio.unsqueeze(-1)).squeeze(-1)
    solved = torch.linalg.solve(sigma, q.unsqueeze(-1)).squeeze(-1)
    policy = solved / gamma
    max_f = 0.5 / gamma * (q * solved).sum(-1)
    closed = p * g * max_f
    direct_f = (policy * mu).sum(-1)
    direct_f = direct_f + (p - 1.0) * 0.5 * torch.einsum("bi,bij,bj->b", policy, sigma, policy)
    direct_f = direct_f + torch.einsum("bi,bij,bj->b", policy, cross, grad_ratio)
    direct = p * g * direct_f
    return closed, direct, policy, closed-direct


def derivatives(model: ValueNetwork, t: torch.Tensor, z: torch.Tensor, create_graph: bool):
    t = t.detach().clone().requires_grad_(True)
    z = z.detach().clone().requires_grad_(True)
    g = model(t, z)
    gt, gz = torch.autograd.grad(g.sum(), (t, z), create_graph=True, retain_graph=True)
    rows = []
    for j in range(2):
        second = torch.autograd.grad(gz[:, j].sum(), z, create_graph=create_graph, retain_graph=True)[0]
        rows.append(second)
    hess = torch.stack(rows, dim=1)
    return t, z, g, gt, gz, hess


def hjb_residual(model: ValueNetwork, econ: MacroModel, t: torch.Tensor, z: torch.Tensor, *, create_graph: bool):
    t, z, g, gt, gz, hess = derivatives(model, t, z, create_graph)
    mu, sigma, h, _ = econ.opportunities(z)
    q = econ.a.to(z) @ econ.a.to(z).T
    drift = econ.k.to(z) * (econ.zbar.to(z) - z)
    portfolio_term, _, total, _ = optimized_portfolio_hamiltonian(g, gz, mu, sigma, h, econ.cfg.gamma)
    diff = 0.5 * torch.einsum("ij,bji->b", q, hess)
    residual = gt + (drift * gz).sum(-1) + diff + (-econ.cfg.discount_rate + econ.p*econ.cfg.risk_free_rate)*g + portfolio_term
    return g, total, residual


def _sample_collocation(cfg: Main10Config, count: int, *, generator: torch.Generator, mode: str):
    if mode == "original":
        t = torch.rand(count, generator=generator, dtype=torch.float64) * cfg.horizon * (1-1e-5)
        stationary_sd = np.array(cfg.macro_vol) / np.sqrt(2*np.array(cfg.ou_kappa))
        z = torch.randn(count, 2, generator=generator, dtype=torch.float64) * torch.tensor(stationary_sd)
        return t, z
    n_domain = int(count * cfg.domain_fraction)
    n_ou = count - n_domain
    n_terminal = int(n_domain * cfg.terminal_focus_fraction)
    n_uniform_domain = n_domain - n_terminal
    stationary_sd = np.array(cfg.macro_vol) / np.sqrt(2*np.array(cfg.ou_kappa))
    # Mix domain coverage and stationary OU samples; concentrate a portion of
    # time points near T because terminal-adjacent residuals were the worst.
    t_domain = torch.rand(n_uniform_domain, generator=generator, dtype=torch.float64) * cfg.horizon
    u = torch.rand(n_terminal, generator=generator, dtype=torch.float64)
    t_terminal = cfg.horizon * (1.0 - 0.15*u.square())
    t_ou = torch.rand(n_ou, generator=generator, dtype=torch.float64) * cfg.horizon
    t = torch.cat((t_domain, t_terminal, t_ou)).clamp_max(cfg.horizon*(1-1e-7))
    z_domain = (torch.rand(n_uniform_domain+n_terminal, 2, generator=generator, dtype=torch.float64)*1.3)-.65
    z_ou = torch.randn(n_ou, 2, generator=generator, dtype=torch.float64) * torch.tensor(stationary_sd)
    z = torch.cat((z_domain,z_ou))
    order=torch.randperm(count,generator=generator)
    return t[order],z[order]


def train(cfg: Main10Config, econ: MacroModel | None = None, *, sampling_mode: str | None = None,
          model_factory=ValueNetwork):
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(cfg.seed)
    model = model_factory(cfg).double()
    econ = econ or MacroModel(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(cfg.iterations,1),eta_min=cfg.learning_rate*.08)
    mode=sampling_mode or cfg.sampling_mode
    # Fixed validation cloud for reproducible early stopping and ablations.
    val_gen=torch.Generator().manual_seed(cfg.seed+991)
    val_t,val_z=_sample_collocation(cfg,2048,generator=val_gen,mode="improved")
    history = []
    best_state=None; best_validation=float("inf"); stale=0; best_iteration=0
    for it in range(1, cfg.iterations + 1):
        t,z=_sample_collocation(cfg,cfg.batch_size,generator=generator,mode=mode)
        _, _, residual = hjb_residual(model, econ, t, z, create_graph=True)
        loss_hjb = residual.square().mean()
        if not torch.isfinite(loss_hjb) or not torch.isfinite(residual).all():
            raise FloatingPointError(f"Non-finite loss at iteration {it}")
        opt.zero_grad(set_to_none=True)
        loss_hjb.backward()
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f"Non-finite or missing network gradients at iteration {it}")
        # Clipping is retained to control occasional high-curvature Hessian
        # gradients; the pre-clip norm is logged and clipping is not used to
        # alter the residual itself.
        gradient_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.0))
        if not np.isfinite(gradient_norm):
            raise FloatingPointError(f"Non-finite gradient norm at iteration {it}")
        opt.step()
        scheduler.step()
        validation_checked=it==1 or it%cfg.validation_interval==0 or it==cfg.iterations
        val_loss=float("nan")
        if validation_checked:
            _,_,val_res=hjb_residual(model,econ,val_t,val_z,create_graph=False)
            val_loss=float(val_res.square().mean().detach())
            if not np.isfinite(val_loss): raise FloatingPointError(f"Non-finite validation loss at iteration {it}")
            if val_loss < best_validation-1e-10:
                best_validation=val_loss;best_iteration=it;best_state={k:v.detach().clone() for k,v in model.state_dict().items()};stale=0
            else: stale+=1
        history.append({"iteration":it,"loss":float(loss_hjb.detach()),"hjb_loss":float(loss_hjb.detach()),"validation_loss":val_loss,
                        "validation_checked":validation_checked,"gradient_norm_before_clip":gradient_norm,"learning_rate":opt.param_groups[0]["lr"]})
        if validation_checked and stale>=cfg.patience: break
    if best_state is None: raise RuntimeError("Training did not produce a finite validation checkpoint")
    model.load_state_dict(best_state)
    info={"iterations_completed":len(history),"best_iteration":best_iteration,"best_validation_hjb_mse":best_validation,
          "sampling_mode":mode,"optimizer":"Adam with cosine learning-rate decay","dtype":"float64",
          "gradient_clip_norm":5.0,"warm_started":False}
    return model, econ, history, info


def _run(cfg: Main10Config) -> dict:
    model, econ, history, training_info = train(cfg)
    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    axis = np.linspace(-0.65, 0.65, 31)
    ts, cs = np.meshgrid(axis, axis)
    z_np = np.stack([ts.ravel(), cs.ravel()], -1)
    z = torch.tensor(z_np, dtype=torch.float64)
    t = torch.full((len(z),), cfg.horizon * 0.45,dtype=torch.float64)
    with torch.enable_grad():
        _, _, _, _, grad, _ = derivatives(model, t, z, False)
        g = model(t, z)
        policy_c, myopic, hedge = econ.policy(grad/g[:, None], z)
        policy_b, _, _ = MacroModel(cfg, correlated=False).policy(grad/g[:, None], z)
        baseline = MacroModel(cfg, correlated=False, state_dependent=False)
        _, _, _, _ = baseline.opportunities(z)
        base_policy, _, _ = baseline.policy(torch.zeros_like(z), z, include_hedge=False)
        _, _, residual = hjb_residual(model, econ, t, z, create_graph=False)
    # Matrices and joint shock covariance checks on the tested grid.
    mu, sigma, _, _ = econ.opportunities(z)
    eigs = torch.linalg.eigvalsh(sigma)
    joint = np.block([[np.eye(econ.n), np.asarray(cfg.shock_correlation)], [np.asarray(cfg.shock_correlation).T, np.eye(2)]])
    terminal_z = torch.tensor([[0., 0.], [0.4, -0.3], [-0.5, 0.5]],dtype=torch.float64)
    with torch.no_grad():
        terminal_error = float((model(torch.full((3,), cfg.horizon), terminal_z)-1).abs().max())
    arrays = {"TS": ts.ravel(), "CS": cs.ravel(), "G": g.detach().numpy(), "hjb_residual": residual.detach().numpy()}
    for i, ticker in enumerate(cfg.tickers):
        arrays[f"weight_A_{ticker}"] = base_policy[:, i].detach().numpy()
        arrays[f"weight_B_{ticker}"] = policy_b[:, i].detach().numpy()
        arrays[f"weight_C_{ticker}"] = policy_c[:, i].detach().numpy()
        arrays[f"myopic_{ticker}"] = myopic[:, i].detach().numpy()
        arrays[f"hedge_{ticker}"] = hedge[:, i].detach().numpy()
    import pandas as pd
    frame = pd.DataFrame(arrays)
    frame.to_csv(out / "policy_grid.csv", index=False)
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot([h["iteration"] for h in history], [h["loss"] for h in history], label="Total")
    axes[0].plot([h["iteration"] for h in history], [h["hjb_loss"] for h in history], label="HJB")
    axes[0].set(xlabel="Iteration", ylabel="Loss", title="Value network training")
    axes[0].set_yscale("log"); axes[0].grid(alpha=.25); axes[0].legend()
    axes[1].hist(residual.detach().numpy(), bins=40)
    axes[1].set(xlabel="HJB residual", ylabel="Count", title="Full model residuals")
    axes[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out / "figures" / "training_and_residual.png", dpi=150); plt.close(fig)
    fig, axs = plt.subplots(econ.n, 3, figsize=(12, 3.2*econ.n), squeeze=False)
    for i, ticker in enumerate(cfg.tickers):
        for j, (key, title) in enumerate(((f"weight_A_{ticker}", "A: baseline"), (f"weight_B_{ticker}", "B: macro myopic"), (f"weight_C_{ticker}", "C: dynamic"))):
            image = axs[i,j].tricontourf(ts.ravel(), cs.ravel(), frame[key], levels=18)
            axs[i,j].set(xlabel="Term Spread (scaled)", ylabel="Credit Spread (scaled)", title=f"{ticker}: {title}")
            fig.colorbar(image, ax=axs[i,j], label="Portfolio share")
    fig.tight_layout(); fig.savefig(out / "figures" / "portfolio_weights.png", dpi=150); plt.close(fig)
    summary = {
        "model_comparison": {"A": "constant opportunity set; zero macro hedge", "B": "macro-dependent mean/covariance; C=0", "C": "macro-dependent mean/covariance and correlated shocks"},
        "hjb_residual_rms": float(torch.sqrt(residual.square().mean()).detach()),
        "hjb_residual_mean_abs": float(residual.abs().mean().detach()),
        "terminal_condition_max_abs": terminal_error,
        "minimum_covariance_eigenvalue": float(eigs.min().detach()),
        "maximum_covariance_asymmetry": float((sigma-sigma.transpose(-1,-2)).abs().max().detach()),
        "joint_shock_minimum_eigenvalue": float(np.linalg.eigvalsh(joint).min()),
        "policy_shape": list(policy_c.shape),
        "max_decomposition_error": float((policy_c-myopic-hedge).abs().max().detach()),
        "max_zero_c_hedge": float(MacroModel(cfg, correlated=False).policy(grad/g[:,None], z)[2].abs().max().detach()),
        "minimum_G": float(g.min().detach()),
        "finite_residual": bool(torch.isfinite(residual).all()),
        "iterations": len(history),
        "training": training_info,
        "assumptions": ["Macro states are scaled stationary OU coordinates (zero mean).", "Model A uses the configured intercept mean and covariance at z=0.", "Training uses configured parameters and synthetic OU collocation states; no external estimation."]
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k,v in asdict(cfg).items()}, indent=2), encoding="utf-8")
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg),"training":training_info}, out / "value_network.pt")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Macro-conditional terminal wealth HJB portfolio experiment")
    parser.add_argument("--iterations", type=int, default=CFG.iterations)
    parser.add_argument("--output-dir", type=Path, default=CFG.output_dir)
    args = parser.parse_args()
    cfg = replace(CFG, iterations=args.iterations, output_dir=args.output_dir)
    _check_config(cfg)
    print("Experiment: Main10 macro-conditional dynamic portfolio optimization")
    result = _run(cfg)
    print(json.dumps(result, indent=2))
    print("Saved to:", cfg.output_dir.resolve())


if __name__ == "__main__":
    main()
