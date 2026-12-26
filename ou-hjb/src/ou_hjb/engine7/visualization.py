from __future__ import annotations

import json
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import Engine7Config
from .policy import DirectPolicy


def _policy_mesh(policy, times: np.ndarray, states: np.ndarray) -> np.ndarray:
    time_mesh, state_mesh = np.meshgrid(times, states, indexing="ij")
    device = next(policy.parameters()).device
    with torch.no_grad():
        prediction = policy(
            torch.as_tensor(time_mesh.reshape(-1), dtype=torch.float32, device=device),
            torch.as_tensor(state_mesh.reshape(-1), dtype=torch.float32, device=device),
        )
    return time_mesh, state_mesh, prediction.cpu().numpy().reshape(time_mesh.shape)


def save_outputs(
    policy: DirectPolicy,
    history: list[dict],
    results: dict,
    train_info: dict,
    cfg: Engine7Config,
) -> None:
    output_dir = cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    metrics = dict(results["metrics"])
    metrics["training"] = train_info
    metrics["config"] = {
        key: str(value) if key == "output_dir" else value
        for key, value in asdict(cfg).items()
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Store just the state dict and config; no executable pickle is needed.
    torch.save(
        {"state_dict": policy.state_dict(), "config": metrics["config"]},
        output_dir / "direct_policy.pt",
    )

    time_grid = np.linspace(0.0, cfg.horizon, cfg.n_time + 1)
    state_grid = results["hjb_states"]
    time_mesh, state_mesh, direct_surface = _policy_mesh(policy, time_grid, state_grid)
    hjb_surface = results["hjb_policy"]
    pd.DataFrame(
        {
            "time": time_mesh.reshape(-1),
            "weight": state_mesh.reshape(-1),
            "direct_control": direct_surface.reshape(-1),
            "hjb_control": hjb_surface.reshape(-1),
        }
    ).to_csv(output_dir / "policy.csv", index=False)

    times = np.broadcast_to(time_grid[None, :], results["direct_state_paths"].shape)
    trajectory_rows = []
    for path_index, initial_weight in enumerate(results["sample_initial_weights"]):
        for step, time in enumerate(time_grid):
            trajectory_rows.append(
                {
                    "initial_weight": float(initial_weight),
                    "time": float(time),
                    "direct_weight": float(results["direct_state_paths"][path_index, step]),
                    "hjb_weight": float(results["hjb_state_paths"][path_index, step]),
                    "direct_control": (
                        float(results["direct_control_paths"][path_index, step])
                        if step < cfg.n_time
                        else 0.0
                    ),
                    "hjb_control": (
                        float(results["hjb_control_paths"][path_index, step])
                        if step < cfg.n_time
                        else 0.0
                    ),
                }
            )
    pd.DataFrame(trajectory_rows).to_csv(output_dir / "trajectories.csv", index=False)

    # A. Training objective.
    history_frame = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history_frame["iteration"], history_frame["training_objective"], label="Train")
    ax.plot(
        history_frame["iteration"],
        history_frame["validation_objective"],
        label="Validation",
    )
    ax.set(title="Direct Policy Training Objective", xlabel="Iteration", ylabel="Objective")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "training_objective.png", dpi=160)
    plt.close(fig)

    # B. Policy comparison at the requested horizons.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for index, (time, ax) in enumerate(zip(results["comparison_times"], axes.flat)):
        ax.plot(
            results["comparison_weights"],
            results["direct_policy_comparison"][index],
            label="Direct policy",
        )
        ax.plot(
            results["comparison_weights"],
            results["hjb_policy_comparison"][index],
            linestyle="--",
            label="HJB benchmark",
        )
        ax.set(title=f"t = {time:.1f}", xlabel="Risky weight", ylabel="Control")
        ax.grid(alpha=0.25)
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "policy_comparison.png", dpi=160)
    plt.close(fig)

    # C. Direct policy surface.
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    surface = ax.plot_surface(time_mesh, state_mesh, direct_surface, cmap="viridis")
    ax.set(title="Direct Policy Surface", xlabel="Time", ylabel="Risky weight", zlabel="Control")
    fig.colorbar(surface, ax=ax, shrink=0.65, label="Control")
    fig.tight_layout()
    fig.savefig(figures_dir / "policy_surface.png", dpi=160)
    plt.close(fig)

    # D. State trajectories from multiple starting weights.
    fig, ax = plt.subplots(figsize=(9, 5))
    for index, initial_weight in enumerate(results["sample_initial_weights"]):
        ax.plot(
            time_grid,
            results["direct_state_paths"][index],
            label=f"Direct w0={initial_weight:.2f}",
        )
        ax.plot(
            time_grid,
            results["hjb_state_paths"][index],
            linestyle="--",
            alpha=0.8,
            label=f"HJB w0={initial_weight:.2f}",
        )
    ax.set(title="State Trajectories", xlabel="Time", ylabel="Risky weight", ylim=(-0.02, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "state_trajectories.png", dpi=160)
    plt.close(fig)

    # E. Objective error by initial weight.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(
        results["validation_initial_weights"],
        results["objective_errors"],
        label="Direct objective − HJB objective",
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set(title="Objective Error by Initial Weight", xlabel="Initial risky weight", ylabel="Objective error")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "objective_error.png", dpi=160)
    plt.close(fig)

