"""Run a tabular external-sampling CFR control on reduced Junqi."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import REDUCED_ACTION_MODES, ReducedJunqiTree
from junqi.train.reduced_neural_cfr import (
    build_canonical_dataset,
    solve_sampled_linear_cfr,
    strategy_to_rows,
)


def _strategy_report(tree: ReducedJunqiTree, strategy) -> dict[str, object]:
    return {
        **tree.exploitability(strategy).as_dict(),
        "outcomes": tree.outcome_probabilities(strategy),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tabular linear CFR with exact-game external sampling"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--action-mode", choices=REDUCED_ACTION_MODES, default=None)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--traversals-per-player", type=int, default=100)
    parser.add_argument("--averaging-delay", type=int, default=0)
    parser.add_argument(
        "--chance-sampling",
        choices=("random", "stratified"),
        default="random",
    )
    parser.add_argument("--report-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.iterations <= 0 or args.traversals_per_player <= 0:
        raise ValueError("training dimensions must be positive")
    if args.averaging_delay < 0 or args.report_every <= 0:
        raise ValueError("averaging settings must be valid")

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    action_mode = args.action_mode or config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    started = time.perf_counter()
    result = solve_sampled_linear_cfr(
        tree,
        iterations=args.iterations,
        traversals_per_player=args.traversals_per_player,
        seed=args.seed,
        averaging_delay=args.averaging_delay,
        report_every=args.report_every,
        chance_sampling=args.chance_sampling,
    )
    elapsed = time.perf_counter() - started
    for checkpoint in result.checkpoints:
        print(json.dumps(checkpoint, sort_keys=True), flush=True)

    dataset = build_canonical_dataset(tree)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    strategy_path = out_path.with_suffix(".strategy.npz")
    np.savez_compressed(
        strategy_path,
        average_strategy=strategy_to_rows(
            result.average_strategy, dataset.action_counts
        ),
        current_strategy=strategy_to_rows(
            result.current_strategy, dataset.action_counts
        ),
        action_counts=dataset.action_counts,
    )
    exact_control = tree.solve_cfr_plus(args.iterations)
    report = {
        "format": "reduced-external-sampling-linear-cfr-v1",
        "config": str(Path(args.config).resolve()),
        "action_mode": action_mode,
        "seed": args.seed,
        "iterations": args.iterations,
        "traversals_per_player": args.traversals_per_player,
        "averaging_delay": args.averaging_delay,
        "chance_sampling": args.chance_sampling,
        "tree": tree.stats(),
        "memory": {
            "advantage_samples": result.memory.advantage_samples,
            "strategy_samples": result.memory.strategy_samples,
            "advantage_coverage": float(
                np.mean(result.memory.advantage_weights > 0.0)
            ),
            "strategy_coverage": float(
                np.mean(result.memory.average_strategy_weights > 0.0)
            ),
            "traversals": result.memory.traversals.tolist(),
        },
        "checkpoints": result.checkpoints,
        "final": {
            "sampled_average": _strategy_report(tree, result.average_strategy),
            "sampled_current": _strategy_report(tree, result.current_strategy),
            "full_tree_cfr_plus_same_iterations": _strategy_report(
                tree, exact_control.strategy
            ),
        },
        "elapsed_seconds": elapsed,
        "strategy_path": str(strategy_path.resolve()),
    }
    out_path.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"phase": "final", **report["final"]}, sort_keys=True))


if __name__ == "__main__":
    main()
