"""Audit outcome-sampling regret estimates against the exact reduced tree."""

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
from scripts.analyze_reduced_external_sampling import (
    _parse_budgets,
    _player_metrics,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Outcome-sampling unbiasedness audit on reduced Junqi"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--action-mode", choices=REDUCED_ACTION_MODES, default=None)
    parser.add_argument("--strategy", choices=("uniform", "cfr"), default="uniform")
    parser.add_argument("--cfr-iterations", type=int, default=100)
    parser.add_argument(
        "--budgets", type=_parse_budgets, default=[1000, 10000, 50000]
    )
    parser.add_argument("--exploration", type=float, default=0.2)
    parser.add_argument(
        "--baseline",
        choices=("none", "exact", "infoset", "file"),
        default="none",
    )
    parser.add_argument("--baseline-file")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.cfr_iterations <= 0:
        raise ValueError("CFR iterations must be positive")
    if not 0.0 < args.exploration <= 1.0:
        raise ValueError("exploration must be in (0, 1]")

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    action_mode = args.action_mode or config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    strategy = (
        tree.uniform_strategy()
        if args.strategy == "uniform"
        else tree.solve_cfr_plus(args.cfr_iterations).strategy
    )
    exact = tree.counterfactual_regret_deltas(strategy)
    baseline_file_values = None
    if args.baseline == "file":
        if args.baseline_file is None:
            raise ValueError("file baseline requires --baseline-file")
        with np.load(args.baseline_file, allow_pickle=False) as source:
            baseline_file_values = np.asarray(
                source["actor_action_values"], dtype=np.float64
            )
            baseline_file_counts = np.asarray(
                source["action_counts"], dtype=np.int64
            )
        if baseline_file_values.shape[0] != len(tree.nodes) or (
            baseline_file_counts.shape != (len(tree.nodes),)
        ):
            raise ValueError("baseline file does not match the reduced tree")
    elif args.baseline_file is not None:
        raise ValueError("--baseline-file is only valid with baseline=file")
    rng = np.random.default_rng(args.seed)
    checkpoints = []
    started = time.perf_counter()

    for player in (0, 1):
        if args.baseline == "exact":
            baseline_action_values = tree.exact_node_action_values(
                strategy, player
            )
        elif args.baseline == "infoset":
            baseline_action_values = tree.exact_infoset_action_baselines(
                strategy, player
            )
        elif args.baseline == "file":
            assert baseline_file_values is not None
            baseline_action_values = {
                node_id: (
                    1.0 if node.player == player else -1.0
                )
                * baseline_file_values[
                    node_id, : int(baseline_file_counts[node_id])
                ]
                for node_id, node in enumerate(tree.nodes)
                if not node.terminal
            }
        else:
            baseline_action_values = None
        sums = [np.zeros(len(info.actions)) for info in tree.infosets]
        square_sums = [np.zeros(len(info.actions)) for info in tree.infosets]
        visits = np.zeros(len(tree.infosets), dtype=np.int64)
        utility_sum = 0.0
        utility_square_sum = 0.0
        visited_nodes = 0
        importance_weights = []
        completed = 0
        for budget in args.budgets:
            reports = tree.sample_outcome_regret_batch(
                strategy,
                player,
                rng,
                samples=budget - completed,
                exploration=args.exploration,
                baseline_action_values=baseline_action_values,
            )
            for report in reports:
                for infoset_id, delta in report.deltas.items():
                    sums[infoset_id] += delta
                    square_sums[infoset_id] += np.square(delta)
                    visits[infoset_id] += 1
                utility_sum += report.sampled_profile_utility
                utility_square_sum += report.sampled_profile_utility**2
                visited_nodes += report.visited_nodes
                importance_weights.append(
                    report.maximum_absolute_importance_weight
                )
            completed = budget
            metrics = _player_metrics(
                tree,
                exact,
                player,
                budget,
                sums,
                square_sums,
                visits,
                utility_sum,
                utility_square_sum,
                visited_nodes,
                budget,
            )
            weights = np.asarray(importance_weights, dtype=np.float64)
            metrics["importance_weight"] = {
                "median": float(np.median(weights)),
                "p90": float(np.quantile(weights, 0.90)),
                "p99": float(np.quantile(weights, 0.99)),
                "max": float(np.max(weights)),
            }
            checkpoints.append(metrics)
            if not args.quiet:
                print(json.dumps(metrics, sort_keys=True), flush=True)

    result = {
        "format": "reduced-outcome-sampling-audit-v1",
        "config": str(Path(args.config).resolve()),
        "action_mode": action_mode,
        "strategy": args.strategy,
        "cfr_iterations": args.cfr_iterations if args.strategy == "cfr" else None,
        "exploration": args.exploration,
        "baseline": args.baseline,
        "baseline_file": (
            str(Path(args.baseline_file).resolve())
            if args.baseline_file is not None
            else None
        ),
        "seed": args.seed,
        "budgets": args.budgets,
        "tree": tree.stats(),
        "profile": {
            "exact": tree.exploitability(strategy).as_dict(),
            "outcomes": tree.outcome_probabilities(strategy),
        },
        "checkpoints": checkpoints,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"saved={output} elapsed={result['elapsed_seconds']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
