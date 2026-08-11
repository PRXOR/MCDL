"""Audit external-sampling regret estimates against the exact reduced tree."""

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


def _parse_budgets(value: str) -> list[int]:
    budgets = sorted({int(part.strip()) for part in value.split(",")})
    if not budgets or budgets[0] <= 0:
        raise argparse.ArgumentTypeError("sample budgets must be positive")
    return budgets


def _player_metrics(
    tree: ReducedJunqiTree,
    exact,
    player: int,
    samples: int,
    sums: list[np.ndarray],
    square_sums: list[np.ndarray],
    visits: np.ndarray,
    utility_sum: float,
    utility_square_sum: float,
    visited_nodes: int,
    visited_terminals: int,
) -> dict:
    action_errors = []
    action_standard_errors = []
    exact_values = []
    action_records = []
    covered_infosets = 0
    player_infosets = 0
    visit_rates = []
    for infoset_id, info in enumerate(tree.infosets):
        if info.player != player:
            continue
        player_infosets += 1
        if visits[infoset_id] > 0:
            covered_infosets += 1
        visit_rates.append(float(visits[infoset_id]) / samples)
        mean = sums[infoset_id] / samples
        second_moment = square_sums[infoset_id] / samples
        variance = np.maximum(second_moment - np.square(mean), 0.0)
        standard_error = np.sqrt(variance / samples)
        row_errors = mean - exact.deltas[infoset_id]
        action_errors.extend(row_errors.tolist())
        action_standard_errors.extend(standard_error.tolist())
        exact_values.extend(exact.deltas[infoset_id].tolist())
        for action_index, action in enumerate(info.actions):
            action_records.append(
                {
                    "infoset": infoset_id,
                    "depth": info.depth,
                    "action": int(action),
                    "visit_rate": float(visits[infoset_id]) / samples,
                    "exact": float(exact.deltas[infoset_id][action_index]),
                    "sample_mean": float(mean[action_index]),
                    "standard_error": float(standard_error[action_index]),
                    "error": float(row_errors[action_index]),
                    "absolute_error": float(abs(row_errors[action_index])),
                    "absolute_z": float(
                        abs(row_errors[action_index]) / standard_error[action_index]
                        if standard_error[action_index] > 0.0
                        else 0.0
                    ),
                }
            )

    errors = np.asarray(action_errors, dtype=np.float64)
    standard_errors = np.asarray(action_standard_errors, dtype=np.float64)
    exact_array = np.asarray(exact_values, dtype=np.float64)
    calibrated = standard_errors > 0.0
    z_scores = np.divide(
        np.abs(errors),
        standard_errors,
        out=np.zeros_like(errors),
        where=calibrated,
    )
    expected_utility = (
        exact.profile_value_player0
        if player == 0
        else -exact.profile_value_player0
    )
    utility_mean = utility_sum / samples
    utility_variance = max(
        utility_square_sum / samples - utility_mean * utility_mean, 0.0
    )
    action_records_by_error = sorted(
        action_records, key=lambda record: record["absolute_error"], reverse=True
    )
    action_records_by_z = sorted(
        action_records, key=lambda record: record["absolute_z"], reverse=True
    )
    standard_error_rms = float(
        np.sqrt(np.mean(np.square(standard_errors)))
    )
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    return {
        "player": player,
        "samples": samples,
        "player_infosets": player_infosets,
        "covered_infosets": covered_infosets,
        "coverage": covered_infosets / max(player_infosets, 1),
        "visit_rate": {
            "min": float(np.min(visit_rates)),
            "p10": float(np.quantile(visit_rates, 0.10)),
            "median": float(np.median(visit_rates)),
            "p90": float(np.quantile(visit_rates, 0.90)),
            "max": float(np.max(visit_rates)),
        },
        "regret": {
            "rmse": rmse,
            "mae": float(np.mean(np.abs(errors))),
            "max_abs_error": float(np.max(np.abs(errors))),
            "exact_rms": float(np.sqrt(np.mean(np.square(exact_array)))),
            "standard_error_rms": standard_error_rms,
            "rmse_over_standard_error_rms": (
                rmse / standard_error_rms if standard_error_rms > 0.0 else 0.0
            ),
            "calibrated_actions": int(np.sum(calibrated)),
            "within_1_96_se_actions": int(
                np.sum(z_scores[calibrated] <= 1.96)
            ),
            "within_1_96_se": float(np.mean(z_scores[calibrated] <= 1.96)),
            "max_abs_z": float(np.max(z_scores[calibrated])),
            "top_absolute_errors": action_records_by_error[:10],
            "top_absolute_z": action_records_by_z[:10],
        },
        "profile_utility": {
            "exact": float(expected_utility),
            "sample_mean": float(utility_mean),
            "standard_error": float(np.sqrt(utility_variance / samples)),
            "absolute_error": float(abs(utility_mean - expected_utility)),
        },
        "mean_visited_nodes": visited_nodes / samples,
        "mean_visited_terminals": visited_terminals / samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="External-sampling unbiasedness audit on reduced Junqi"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--action-mode", choices=REDUCED_ACTION_MODES, default=None)
    parser.add_argument("--strategy", choices=("uniform", "cfr"), default="uniform")
    parser.add_argument("--cfr-iterations", type=int, default=100)
    parser.add_argument("--budgets", type=_parse_budgets, default=[1000, 10000, 100000])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.cfr_iterations <= 0:
        raise ValueError("cfr iterations must be positive")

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
    rng = np.random.default_rng(args.seed)
    checkpoints = []
    started = time.perf_counter()

    for player in (0, 1):
        sums = [np.zeros(len(info.actions)) for info in tree.infosets]
        square_sums = [np.zeros(len(info.actions)) for info in tree.infosets]
        visits = np.zeros(len(tree.infosets), dtype=np.int64)
        utility_sum = 0.0
        utility_square_sum = 0.0
        visited_nodes = 0
        visited_terminals = 0
        budget_index = 0
        for sample in range(1, args.budgets[-1] + 1):
            report = tree.sample_external_regrets(strategy, player, rng)
            for infoset_id, delta in report.deltas.items():
                sums[infoset_id] += delta
                square_sums[infoset_id] += np.square(delta)
                visits[infoset_id] += 1
            utility_sum += report.sampled_profile_utility
            utility_square_sum += report.sampled_profile_utility**2
            visited_nodes += report.visited_nodes
            visited_terminals += report.visited_terminals
            if sample == args.budgets[budget_index]:
                metrics = _player_metrics(
                    tree,
                    exact,
                    player,
                    sample,
                    sums,
                    square_sums,
                    visits,
                    utility_sum,
                    utility_square_sum,
                    visited_nodes,
                    visited_terminals,
                )
                checkpoints.append(metrics)
                if not args.quiet:
                    print(json.dumps(metrics, sort_keys=True), flush=True)
                budget_index += 1
                if budget_index == len(args.budgets):
                    break

    result = {
        "format": "reduced-external-sampling-audit-v1",
        "config": str(Path(args.config).resolve()),
        "action_mode": action_mode,
        "strategy": args.strategy,
        "cfr_iterations": args.cfr_iterations if args.strategy == "cfr" else None,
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
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
