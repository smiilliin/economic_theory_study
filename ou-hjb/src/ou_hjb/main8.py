"""Experiment 8: CRRA reduced-HJB value-network approximation."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .engine8.config import CFG
from .engine8.optimizer import train_value_network
from .engine8.validation import run_validation
from .engine8.visualization import save_outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a value network from the CRRA reduced-HJB residual."
    )
    parser.add_argument("--iterations", type=int, default=CFG.max_iterations)
    parser.add_argument("--time-steps", type=int, default=CFG.n_time)
    parser.add_argument("--output-dir", type=Path, default=CFG.output_dir)
    args = parser.parse_args()
    cfg = replace(
        CFG,
        max_iterations=args.iterations,
        n_time=args.time_steps,
        output_dir=args.output_dir,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    print("Experiment: Experiment 8 - CRRA Reduced HJB Value Network")
    print("Model: single risky asset, normalized CRRA value F(t,w)")
    print(f"Network: input=(time, weight), hidden={cfg.hidden_layer_sizes}, output=F")
    print("Policy: u=-F_w/(2c), projected onto the state-feasible set")
    print(
        f"Training: collocation_batch={cfg.collocation_batch_size}, "
        f"iterations<={cfg.max_iterations}, lr={cfg.learning_rate:g}"
    )
    print(f"Output: {cfg.output_dir.resolve()}")

    model, history, training_info = train_value_network(cfg)
    results = run_validation(model, cfg)
    save_outputs(model, history, results, training_info, cfg)
    for key in (
        "value_rmse",
        "policy_rmse",
        "hjb_residual_rms",
        "terminal_condition_max_abs",
        "trajectory_objective_mean",
        "consistency_gap_mean_abs",
        "residual_identity_defect_mean_abs",
        "max_state_violation",
        "max_control_violation",
    ):
        print(f"{key}: {results['metrics'][key]:.8g}")
    print("Saved to:", cfg.output_dir.resolve())
    print(json.dumps(results["metrics"], indent=2))


if __name__ == "__main__":
    main()

