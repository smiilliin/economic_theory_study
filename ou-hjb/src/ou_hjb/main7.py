"""Experiment 7: direct trajectory-based policy optimization."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .engine7.config import CFG
from .engine7.optimizer import train_policy
from .engine7.validation import run_validation
from .engine7.visualization import save_outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and validate a direct 1D CRRA portfolio policy."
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

    print("Experiment: Experiment 7 - Direct Policy Optimization")
    print("Model: 1 risky asset, CRRA reduced objective")
    print(
        f"Network: input=(time, weight), hidden={cfg.hidden_layer_sizes}, output=control"
    )
    print(
        f"Training: steps={cfg.n_time}, initial_states={cfg.train_initial_states}, "
        f"max_iterations={cfg.max_iterations}, lr={cfg.learning_rate:g}"
    )
    print(f"Output: {cfg.output_dir.resolve()}")

    model, history, train_info = train_policy(cfg)
    results = run_validation(model, cfg)
    save_outputs(model, history, results, train_info, cfg)

    print(f"Final direct objective: {results['metrics']['direct_objective_mean']:.8f}")
    print(f"HJB benchmark objective: {results['metrics']['hjb_objective_mean']:.8f}")
    print(f"Mean absolute objective error: {results['metrics']['objective_error_mean_abs']:.8g}")
    print(f"Policy RMSE: {results['metrics']['policy_rmse']:.8g}")
    print(
        "Constraint check: "
        f"state_violation={results['metrics']['max_state_violation']:.3e}, "
        f"control_violation={results['metrics']['max_control_violation']:.3e}"
    )
    print("HJB solves during training: 0 (benchmark computed once after training)")
    print("Saved to:", cfg.output_dir.resolve())
    print(json.dumps(results["metrics"], indent=2))


if __name__ == "__main__":
    main()
