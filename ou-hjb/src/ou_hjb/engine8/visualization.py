from __future__ import annotations

import json
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import Engine8Config
from .value_network import ValueNetwork


def save_outputs(
    model: ValueNetwork,
    history: list[dict],
    results: dict,
    training_info: dict,
    cfg: Engine8Config,
) -> None:
    output_dir = cfg.output_dir
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    config_data = {
        key: str(value) if key == "output_dir" else value
        for key, value in asdict(cfg).items()
    }
    config_data["model_equation"] = "F_t + 1 + a(w)F + min_u(u F_w + c u^2) = 0"
    config_data["policy_equation"] = "u* = -F_w/(2c)"
    config_data["value_normalization"] = "F=(T-t)*softplus(MLP(2t/T-1, 2w-1))"
    (output_dir / "config.json").write_text(
        json.dumps(config_data, indent=2, allow_nan=False), encoding="utf-8"
    )
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    metrics = dict(results["metrics"])
    metrics["training"] = training_info
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_dir / "execution_summary.json").write_text(
        json.dumps(
            {
                "experiment": "Experiment 8 - CRRA Reduced HJB Value Network",
                "training": training_info,
                "benchmark": {
                    "seconds": results["metrics"]["benchmark_seconds"],
                    "time_steps": cfg.n_time,
                    "state_points": cfg.n_state,
                    "action_points": cfg.hjb_action_points,
                },
                "output_dir": str(output_dir.resolve()),
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    torch.save(
        {"state_dict": model.state_dict(), "config": config_data},
        output_dir / "value_network.pt",
    )

    times = results["times"]
    states = results["states"]
    time_mesh, state_mesh = np.meshgrid(times, states, indexing="ij")
    pd.DataFrame(
        {
            "time": time_mesh.reshape(-1),
            "weight": state_mesh.reshape(-1),
            "value_network": results["network_values"].reshape(-1),
            "hjb_benchmark": results["benchmark_values"].reshape(-1),
            "absolute_value_error": np.abs(results["value_error"]).reshape(-1),
        }
    ).to_csv(output_dir / "value_comparison.csv", index=False)
    policy_time_mesh, policy_state_mesh = np.meshgrid(
        times[:-1], states, indexing="ij"
    )
    pd.DataFrame(
        {
            "time": policy_time_mesh.reshape(-1),
            "weight": policy_state_mesh.reshape(-1),
            "value_gradient_policy": results["network_controls"][:-1].reshape(-1),
            "hjb_policy": results["benchmark_controls"][:-1].reshape(-1),
            "policy_error": results["policy_error"].reshape(-1),
            "hjb_residual": results["residual_grid"].reshape(-1),
        }
    ).to_csv(output_dir / "policy_comparison.csv", index=False)
    consistency_frame = pd.DataFrame(
        {
            "initial_weight": results["initial_weights"],
            "F_network_0": results["initial_values"],
            "J_network": results["network_objective"],
            "J_hjb_policy": results["benchmark_objective"],
            "signed_consistency_gap": results["consistency_gap"],
            "residual_integral": results["residual_integral"],
            "identity_defect": results["identity_defect"],
        }
    )
    consistency_frame.to_csv(output_dir / "trajectory_consistency.csv", index=False)

    # Figure 1: value function overlays at representative dates.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for index, ax in enumerate(axes.flat):
        time_index = int(round(index * 0.5 / cfg.dt))
        ax.plot(states, results["benchmark_values"][time_index], label="Numerical HJB")
        ax.plot(states, results["network_values"][time_index], "--", label="Value network")
        ax.set(
            title=f"t={times[time_index]:.2f}",
            xlabel="Risky weight w",
            ylabel="Normalized value F",
        )
        ax.grid(alpha=0.25)
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "value_function_comparison.png", dpi=160)
    plt.close(fig)

    # Figure 2: absolute value-function error across time and state.
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(
        np.abs(results["value_error"]),
        origin="lower",
        aspect="auto",
        extent=[states[0], states[-1], times[0], times[-1]],
        cmap="magma",
    )
    ax.set(title="Absolute Value Function Error", xlabel="Risky weight w", ylabel="Time t")
    fig.colorbar(image, ax=ax, label="|F_network - F_HJB|")
    fig.tight_layout()
    fig.savefig(figure_dir / "value_function_error.png", dpi=160)
    plt.close(fig)

    # Figure 3: policies from the value gradient and numerical HJB.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for index, ax in enumerate(axes.flat):
        time_index = min(int(round(index * 0.5 / cfg.dt)), cfg.n_time - 1)
        ax.plot(states, results["benchmark_controls"][time_index], label="Numerical HJB")
        ax.plot(states, results["network_controls"][time_index], "--", label="Value gradient")
        ax.set(
            title=f"t={times[time_index]:.2f}",
            xlabel="Risky weight w",
            ylabel="Control u",
        )
        ax.grid(alpha=0.25)
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "policy_comparison.png", dpi=160)
    plt.close(fig)

    # Figure 4: signed HJB residual field.
    fig, ax = plt.subplots(figsize=(8, 5))
    scale = max(float(np.max(np.abs(results["residual_grid"]))), 1e-12)
    image = ax.imshow(
        results["residual_grid"],
        origin="lower",
        aspect="auto",
        extent=[states[0], states[-1], times[0], times[-2]],
        cmap="coolwarm",
        vmin=-scale,
        vmax=scale,
    )
    ax.set(title="HJB Residual R(t,w)", xlabel="Risky weight w", ylabel="Time t")
    fig.colorbar(image, ax=ax, label="Residual")
    fig.tight_layout()
    fig.savefig(figure_dir / "hjb_residual.png", dpi=160)
    plt.close(fig)

    # Figure 5: total, residual and terminal losses.
    history_frame = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(history_frame["iteration"], history_frame["total_loss"], label="Total")
    ax.semilogy(
        history_frame["iteration"],
        np.maximum(history_frame["hjb_residual_loss"], 1e-18),
        label="HJB residual",
    )
    ax.semilogy(
        history_frame["iteration"],
        np.maximum(history_frame["terminal_loss"], 1e-18),
        label="Terminal",
    )
    ax.set(title="Value Network Training History", xlabel="Iteration", ylabel="Loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "training_history.png", dpi=160)
    plt.close(fig)

    # Figure 6: trajectory identity and consistency gaps.
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(
        results["initial_weights"], results["initial_values"], label="F_network(0,w0)"
    )
    axes[0].plot(
        results["initial_weights"], results["network_objective"], label="J_network"
    )
    axes[0].set(ylabel="Value / objective", title="Trajectory Consistency")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(
        results["initial_weights"],
        np.abs(results["consistency_gap"]),
        label="|J - F(0,w0)|",
    )
    axes[1].plot(
        results["initial_weights"],
        np.abs(results["identity_defect"]),
        label="|gap - integral(qR)|",
    )
    axes[1].set(xlabel="Initial risky weight w0", ylabel="Absolute error")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "trajectory_consistency.png", dpi=160)
    plt.close(fig)

