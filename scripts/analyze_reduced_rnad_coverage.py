"""Audit best-response coverage for an R-NaD reduced-game checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import REDUCED_ACTION_MODES, ReducedJunqiTree
from junqi.train.reduced_neural_cfr import rows_to_strategy
from junqi.train.rnad_learner import load_rnad_deployment_probability_provider


def _training_weight_coverage(tree, strategy, player, row_weights):
    _value, choices = tree._best_response_plan(strategy, player)
    response_reach = tree._infoset_reaches(
        strategy,
        best_response_player=player,
        choices=choices,
    )
    player_rows = np.asarray(
        [info.player == player for info in tree.infosets], dtype=bool
    )
    decision_mass = float(response_reach[player_rows].sum())
    if decision_mass <= 0.0:
        raise RuntimeError("best response has no decision mass")
    weights = np.asarray(row_weights, dtype=np.float64)
    positive_player_weights = weights[player_rows & (weights > 0.0)]
    thresholds = (
        np.quantile(positive_player_weights, [0.1, 0.25, 0.5, 0.75])
        if len(positive_player_weights)
        else np.zeros(4, dtype=np.float64)
    )
    response_by_weight = {
        "zero": float(
            response_reach[player_rows & (weights <= 0.0)].sum() / decision_mass
        )
    }
    for quantile, threshold in zip((10, 25, 50, 75), thresholds, strict=True):
        response_by_weight[f"at_or_below_positive_p{quantile}"] = float(
            response_reach[player_rows & (weights <= threshold)].sum()
            / decision_mass
        )
    return {
        "player": player,
        "trained_infoset_fraction": float(
            np.mean(weights[player_rows] > 0.0)
        ),
        "positive_weight_quantiles": {
            "p10": float(thresholds[0]),
            "p25": float(thresholds[1]),
            "p50": float(thresholds[2]),
            "p75": float(thresholds[3]),
        },
        "best_response_mass_by_training_weight": response_by_weight,
    }


def _policy_error_by_depth(tree, strategy, target_rows, row_weights):
    weights = np.asarray(row_weights, dtype=np.float64)
    total_weight = float(weights.sum())
    records = []
    for player in (0, 1):
        depths = sorted(
            {info.depth for info in tree.infosets if info.player == player}
        )
        for depth in depths:
            row_ids = np.asarray(
                [
                    index
                    for index, info in enumerate(tree.infosets)
                    if info.player == player and info.depth == depth
                ],
                dtype=np.int64,
            )
            row_kl = []
            row_l1 = []
            for row in row_ids:
                count = len(tree.infosets[int(row)].actions)
                target = target_rows[row, :count]
                deployed = np.asarray(strategy[int(row)], dtype=np.float64)
                positive = target > 0.0
                row_kl.append(
                    float(
                        np.sum(
                            target[positive]
                            * (
                                np.log(target[positive])
                                - np.log(deployed[positive].clip(min=1.0e-12))
                            )
                        )
                    )
                )
                row_l1.append(float(np.abs(target - deployed).sum()))
            row_kl = np.asarray(row_kl, dtype=np.float64)
            row_l1 = np.asarray(row_l1, dtype=np.float64)
            group_weights = weights[row_ids]
            group_weight = float(group_weights.sum())
            records.append(
                {
                    "player": player,
                    "depth": int(depth),
                    "rows": int(len(row_ids)),
                    "trained_rows": int(np.count_nonzero(group_weights)),
                    "training_weight_fraction": group_weight / total_weight,
                    "weighted_kl": (
                        float(np.dot(group_weights, row_kl) / group_weight)
                        if group_weight > 0.0
                        else 0.0
                    ),
                    "global_weighted_kl_contribution": (
                        float(np.dot(group_weights, row_kl) / total_weight)
                        if total_weight > 0.0
                        else 0.0
                    ),
                    "weighted_l1": (
                        float(np.dot(group_weights, row_l1) / group_weight)
                        if group_weight > 0.0
                        else 0.0
                    ),
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact reduced-game coverage audit")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--action-mode", choices=REDUCED_ACTION_MODES, default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--memory-targets")
    parser.add_argument("--target-key", default="average_strategy")
    parser.add_argument("--weight-key", default="average_strategy_weights")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    action_mode = args.action_mode or config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    provider = load_rnad_deployment_probability_provider(
        args.checkpoint,
        cfg,
        device=args.device,
        eagerness_alpha=float(
            config.get("deployment", {}).get("eagerness_alpha", 2.0)
        ),
    )
    strategy = tree.strategy_from_provider(provider, batch_size=args.batch_size)
    player_reports = [
        tree.best_response_coverage(strategy, player, top_k=args.top_k)
        for player in (0, 1)
    ]
    report = {
        "format": "reduced-junqi-coverage-v1",
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "tree": tree.stats(),
        "exploitability": tree.exploitability(strategy).as_dict(),
        "outcomes": tree.outcome_probabilities(strategy),
        "players": player_reports,
    }
    if args.memory_targets is not None:
        memory_path = Path(args.memory_targets).resolve()
        memory = np.load(memory_path)
        if args.target_key not in memory.files or args.weight_key not in memory.files:
            raise ValueError("requested policy target or weight is absent from artifact")
        row_weights = np.asarray(memory[args.weight_key], dtype=np.float64)
        target_rows = np.asarray(memory[args.target_key], dtype=np.float64)
        if row_weights.shape != (len(tree.infosets),):
            raise ValueError("strategy memory weights do not match reduced tree")
        if target_rows.shape[0] != len(tree.infosets):
            raise ValueError("strategy memory targets do not match reduced tree")
        memory_strategy = rows_to_strategy(
            target_rows,
            np.asarray([len(info.actions) for info in tree.infosets]),
        )
        report["memory_targets"] = str(memory_path)
        report["target_key"] = args.target_key
        report["weight_key"] = args.weight_key
        report["training_weight_coverage"] = [
            _training_weight_coverage(tree, strategy, player, row_weights)
            for player in (0, 1)
        ]
        report["policy_error_by_player_depth"] = _policy_error_by_depth(
            tree, strategy, target_rows, row_weights
        )
        for player_report in player_reports:
            for record in player_report["top_coverage_pressure"]:
                infoset = record["infoset"]
                info = tree.infosets[infoset]
                action_index = info.actions.index(record["best_response_action"])
                target_probability = float(memory_strategy[infoset][action_index])
                record["strategy_training_weight"] = float(row_weights[infoset])
                record["memory_target_probability"] = target_probability
                record["deployed_minus_target_probability"] = (
                    record["current_choice_probability"] - target_probability
                )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
