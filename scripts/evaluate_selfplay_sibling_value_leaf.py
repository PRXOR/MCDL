"""Independent game-level gate for terminal self-play sibling value leaves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.spatial_value_leaf import load_value_leaf_model
from junqi.train.sibling_value import (
    audit_terminal_selfplay_sibling_dataset,
    build_sibling_pairs,
    canonicalize_sibling_value_dataset,
    game_balanced_pair_comparison,
    sibling_pair_metrics,
)


@torch.no_grad()
def _predict(network, arrays, *, device: str, batch_size: int) -> np.ndarray:
    network.eval()
    predictions = []
    for start in range(0, len(arrays["observations"]), batch_size):
        stop = min(start + batch_size, len(arrays["observations"]))
        observations = torch.as_tensor(
            arrays["observations"][start:stop], device=device
        )
        signs = torch.as_tensor(arrays["root_signs"][start:stop], device=device)
        predictions.append((torch.tanh(network(observations)) * signs).cpu().numpy())
    return np.concatenate(predictions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent sibling-value gate")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--promoted-checkpoint", default=None)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--minimum-difference", type=float, default=1.0e-3)
    parser.add_argument("--min-pair-accuracy", type=float, default=0.55)
    parser.add_argument("--min-game-balanced-gain", type=float, default=0.02)
    parser.add_argument("--min-gain-ci90-low", type=float, default=0.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.bootstrap_samples <= 0:
        raise ValueError("evaluation dimensions must be positive")
    if args.temperature <= 0.0 or args.minimum_difference < 0.0:
        raise ValueError("evaluation ranking settings are invalid")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    eagerness_alpha = float(
        config_dict.get("deployment", {}).get("eagerness_alpha", 2.0)
    )
    with np.load(args.dataset, allow_pickle=False) as source:
        data = {name: source[name] for name in source.files}
    dataset_audit = audit_terminal_selfplay_sibling_dataset(
        data, cfg, eagerness_alpha=eagerness_alpha
    )
    arrays = canonicalize_sibling_value_dataset(
        data, cfg, eagerness_alpha=eagerness_alpha
    )
    pairs = build_sibling_pairs(
        arrays["group_ids"],
        arrays["target_utilities"],
        minimum_difference=args.minimum_difference,
    )

    checkpoint_path = Path(args.checkpoint).resolve()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("format") not in {
        "rnad-v4-value-leaf-v1",
        "rnad-v4-spatial-value-leaf-v1",
    }:
        raise ValueError("independent sibling gate requires a value-leaf checkpoint")
    if payload.get("status") != "development_accepted":
        raise ValueError("value leaf did not pass its development gate")
    training = dict(payload.get("training", {}))
    if training.get("target_schema") != "terminal_selfplay_policy_evaluation_v2":
        raise ValueError("value leaf was not trained on terminal self-play targets")
    training_dataset = Path(str(training.get("dataset", ""))).resolve()
    if training_dataset == Path(args.dataset).resolve():
        raise ValueError("independent evaluation dataset equals the training dataset")
    provenance = dict(training.get("dataset_provenance") or {})
    holdout_checkpoint = str(np.asarray(data["continuation_checkpoint"]).item())
    if str(Path(provenance.get("continuation_checkpoint", "")).resolve()) != str(
        Path(holdout_checkpoint).resolve()
    ):
        raise ValueError("training and holdout continuation checkpoints differ")
    if provenance.get("continuation_policy_mode") != str(
        np.asarray(data["continuation_policy_mode"]).item()
    ):
        raise ValueError("training and holdout continuation policy modes differ")
    if int(provenance.get("generation_seed", -1)) == int(
        np.asarray(data["seed"]).item()
    ):
        raise ValueError("training and holdout generation seeds are not independent")

    baseline_path = Path(str(payload["base_checkpoint"])).resolve()
    candidate = load_value_leaf_model(checkpoint_path, cfg, device=args.device)
    baseline = load_value_leaf_model(baseline_path, cfg, device=args.device)
    candidate_predictions = _predict(
        candidate, arrays, device=args.device, batch_size=args.batch_size
    )
    baseline_predictions = _predict(
        baseline, arrays, device=args.device, batch_size=args.batch_size
    )
    pair_indices = np.arange(len(pairs["preferred"]))
    candidate_metrics = sibling_pair_metrics(
        candidate_predictions, pairs, pair_indices, temperature=args.temperature
    )
    baseline_metrics = sibling_pair_metrics(
        baseline_predictions, pairs, pair_indices, temperature=args.temperature
    )
    pair_game_ids = arrays["game_ids"][pairs["preferred"]]
    comparison = game_balanced_pair_comparison(
        candidate_predictions,
        baseline_predictions,
        pairs,
        pair_game_ids,
        temperature=args.temperature,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    accepted = bool(
        comparison["candidate_pair_accuracy"] >= args.min_pair_accuracy
        and comparison["pair_accuracy_gain"] >= args.min_game_balanced_gain
        and comparison["pair_accuracy_gain_ci90_low"] >= args.min_gain_ci90_low
        and comparison["pair_loss_gain"] > 0.0
    )
    report = {
        "format": "terminal-selfplay-sibling-independent-gate-v1",
        "status": "independent_accepted" if accepted else "rejected_independent",
        "checkpoint": str(checkpoint_path),
        "baseline_checkpoint": str(baseline_path),
        "dataset": str(Path(args.dataset).resolve()),
        "dataset_audit": dataset_audit,
        "candidate": candidate_metrics,
        "baseline": baseline_metrics,
        "game_balanced_comparison": comparison,
        "gates": {
            "min_pair_accuracy": args.min_pair_accuracy,
            "min_game_balanced_gain": args.min_game_balanced_gain,
            "min_gain_ci90_low": args.min_gain_ci90_low,
            "require_positive_pair_loss_gain": True,
        },
        "seed": args.seed,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if accepted and args.promoted_checkpoint is not None:
        promoted = dict(payload)
        promoted["status"] = "independent_accepted"
        promoted["independent_evaluation"] = report
        destination = Path(args.promoted_checkpoint)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(promoted, destination)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
