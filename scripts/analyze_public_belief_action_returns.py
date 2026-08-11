"""Diagnose expected action-return signal before registering a learner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.rnad_network import factorized_policy_components
from junqi.game.config import game_config_from_dict
from junqi.train.public_belief_action_value import (
    aggregate_public_belief_action_returns,
    paired_action_return_bootstrap,
    split_half_action_return_agreement,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sibling_value import build_sibling_pairs, sibling_pair_metrics


@torch.no_grad()
def _policy_probabilities(network, arrays, cfg, *, device: str) -> np.ndarray:
    probabilities = []
    batch_size = 512
    for start in range(0, len(arrays["observations"]), batch_size):
        stop = min(start + batch_size, len(arrays["observations"]))
        observations = torch.as_tensor(
            arrays["observations"][start:stop], device=device
        )
        masks = torch.as_tensor(
            arrays["legal_masks"][start:stop].reshape(
                -1, cfg.num_cells, cfg.num_cells
            ),
            dtype=torch.bool,
            device=device,
        )
        output = network(observations)
        _source, _destination, joint = factorized_policy_components(output, masks)
        actions = torch.as_tensor(arrays["actions"][start:stop], device=device)
        probabilities.append(
            joint[torch.arange(stop - start, device=device), actions].cpu().numpy()
        )
    return np.concatenate(probabilities)


def main() -> None:
    parser = argparse.ArgumentParser(description="Public-belief action-return audit")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--minimum-difference", type=float, default=0.25)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.minimum_difference < 0.0:
        raise ValueError("minimum difference cannot be negative")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    eagerness_alpha = float(
        config_dict.get("deployment", {}).get("eagerness_alpha", 2.0)
    )
    with np.load(args.dataset, allow_pickle=False) as source:
        data = {name: source[name] for name in source.files}
    arrays = aggregate_public_belief_action_returns(
        data, cfg, eagerness_alpha=eagerness_alpha
    )
    try:
        pairs = build_sibling_pairs(
            arrays["root_ids"],
            arrays["mean_returns"],
            minimum_difference=args.minimum_difference,
        )
    except ValueError as error:
        if "no decisive pairs" not in str(error):
            raise
        pairs = None
    if pairs is None:
        policy_metrics = {
            "pairs": 0.0,
            "pair_accuracy": 0.0,
            "pair_loss": 0.0,
            "mean_margin": 0.0,
        }
    else:
        network = load_rnad_network_checkpoint(
            args.checkpoint, cfg, device=args.device
        )
        policy_probabilities = _policy_probabilities(
            network, arrays, cfg, device=args.device
        )
        pair_indices = np.arange(len(pairs["preferred"]))
        policy_metrics = sibling_pair_metrics(
            policy_probabilities,
            pairs,
            pair_indices,
            temperature=0.25,
        )
    root_spreads = []
    best_margins = []
    for root_id in np.unique(arrays["root_ids"]):
        selected = arrays["mean_returns"][arrays["root_ids"] == root_id]
        ordered = np.sort(selected)
        root_spreads.append(float(ordered[-1] - ordered[0]))
        best_margins.append(float(ordered[-1] - ordered[-2]))
    absolute_differences = []
    for root_id in np.unique(arrays["root_ids"]):
        values = arrays["mean_returns"][arrays["root_ids"] == root_id]
        for left in range(len(values) - 1):
            for right in range(left + 1, len(values)):
                absolute_differences.append(abs(float(values[left] - values[right])))
    differences = np.asarray(absolute_differences, dtype=np.float64)
    report = {
        "format": "public-belief-action-return-diagnostic-v2",
        "dataset": str(Path(args.dataset).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "roots": int(len(np.unique(arrays["root_ids"]))),
        "action_values": int(len(arrays["mean_returns"])),
        "rollouts_per_action": sorted(
            int(value) for value in np.unique(arrays["rollout_counts"])
        ),
        "mean_return_se": float(np.mean(arrays["return_ses"])),
        "median_return_se": float(np.median(arrays["return_ses"])),
        "p90_return_se": float(np.quantile(arrays["return_ses"], 0.9)),
        "mean_root_spread": float(np.mean(root_spreads)),
        "median_root_spread": float(np.median(root_spreads)),
        "mean_best_action_margin": float(np.mean(best_margins)),
        "pair_counts": {
            str(threshold): int(np.sum(differences >= threshold))
            for threshold in (0.125, 0.25, 0.375, 0.5, 0.75, 1.0)
        },
        "registered_pair_threshold": args.minimum_difference,
        "registered_pairs": (
            int(len(pairs["preferred"])) if pairs is not None else 0
        ),
        "incumbent_policy_pair_metrics": policy_metrics,
        "paired_bootstrap": paired_action_return_bootstrap(
            data,
            minimum_difference=args.minimum_difference,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        ),
        "split_half": {
            split_axis: [
                split_half_action_return_agreement(
                    data,
                    minimum_difference=threshold,
                    split_axis=split_axis,
                )
                for threshold in (0.25, 0.5)
            ]
            for split_axis in ("belief", "continuation")
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
