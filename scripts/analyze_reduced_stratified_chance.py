"""Compare random and stratified chance roots for external regret estimates."""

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
from junqi.game.reduced_benchmark import ReducedJunqiTree
from junqi.train.reduced_neural_cfr import sample_external_regret_iteration


def _replicate(tree, strategy, exact, samples, rng, mode):
    reports = sample_external_regret_iteration(
        tree,
        strategy,
        traversals_per_player=samples,
        rng=rng,
        chance_sampling=mode,
    )
    result = {}
    for player in (0, 1):
        sums = [np.zeros(len(info.actions)) for info in tree.infosets]
        selected = [report for report in reports if report.traverser == player]
        roots = np.asarray([report.sampled_root_index for report in selected])
        for report in selected:
            for infoset, delta in report.deltas.items():
                sums[infoset] += delta
        errors = np.concatenate(
            [
                sums[index] / samples - exact.deltas[index]
                for index, info in enumerate(tree.infosets)
                if info.player == player
            ]
        )
        root_counts = np.bincount(roots, minlength=len(tree.root_nodes))
        result[str(player)] = {
            "regret_rmse": float(np.sqrt(np.mean(np.square(errors)))),
            "regret_mae": float(np.mean(np.abs(errors))),
            "root_count_std": float(root_counts.std()),
            "root_count_range": int(root_counts.max() - root_counts.min()),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified chance variance audit")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--samples-per-player", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.repeats <= 1 or args.samples_per_player <= 0:
        raise ValueError("chance audit dimensions are invalid")
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    action_mode = config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    started = time.perf_counter()
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    strategy = tree.uniform_strategy()
    exact = tree.counterfactual_regret_deltas(strategy)
    seed_sequence = np.random.SeedSequence(args.seed)
    child_seeds = seed_sequence.spawn(2 * args.repeats)
    records = {"random": [], "stratified": []}
    for mode_index, mode in enumerate(records):
        for repeat in range(args.repeats):
            records[mode].append(
                _replicate(
                    tree,
                    strategy,
                    exact,
                    args.samples_per_player,
                    np.random.default_rng(
                        child_seeds[mode_index * args.repeats + repeat]
                    ),
                    mode,
                )
            )
    summary = {}
    for player in ("0", "1"):
        random_rmse = np.asarray(
            [record[player]["regret_rmse"] for record in records["random"]]
        )
        stratified_rmse = np.asarray(
            [record[player]["regret_rmse"] for record in records["stratified"]]
        )
        summary[player] = {
            "random_mean_rmse": float(random_rmse.mean()),
            "stratified_mean_rmse": float(stratified_rmse.mean()),
            "stratified_over_random_rmse": float(
                stratified_rmse.mean() / random_rmse.mean()
            ),
            "stratified_better_fraction": float(
                np.mean(stratified_rmse < random_rmse)
            ),
            "random_mean_root_count_std": float(
                np.mean(
                    [
                        record[player]["root_count_std"]
                        for record in records["random"]
                    ]
                )
            ),
            "stratified_mean_root_count_std": float(
                np.mean(
                    [
                        record[player]["root_count_std"]
                        for record in records["stratified"]
                    ]
                )
            ),
        }
    report = {
        "format": "reduced-stratified-chance-audit-v1",
        "config": str(Path(args.config).resolve()),
        "tree": tree.stats(),
        "profile": "uniform",
        "repeats": args.repeats,
        "samples_per_player": args.samples_per_player,
        "seed": args.seed,
        "summary": summary,
        "records": records,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
