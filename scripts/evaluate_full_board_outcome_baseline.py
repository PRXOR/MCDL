"""Evaluate a value checkpoint strictly as an outcome-sampling baseline."""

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
from junqi.train.full_board_outcome_baseline import (
    group_balanced_baseline_metrics,
    paired_group_bootstrap_mse,
)
from junqi.train.sibling_value import (
    audit_terminal_selfplay_action_return_dataset,
    canonicalize_sibling_value_dataset,
)
from junqi.train.spatial_value_leaf import load_value_leaf_model


@torch.no_grad()
def _predict(network, observations, root_signs, *, device: str, batch_size: int):
    network.eval()
    predictions = []
    for start in range(0, len(observations), batch_size):
        stop = min(start + batch_size, len(observations))
        batch = torch.as_tensor(observations[start:stop], device=device)
        signs = torch.as_tensor(root_signs[start:stop], device=device)
        predictions.append((torch.tanh(network(batch)) * signs).cpu().numpy())
    return np.concatenate(predictions).astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-board outcome baseline gate")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--predictions-output", default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--bootstrap-samples", type=int, default=5_000)
    parser.add_argument("--confidence-level", type=float, default=0.90)
    parser.add_argument("--max-zero-ratio", type=float, default=0.95)
    parser.add_argument("--max-zero-ratio-ci-high", type=float, default=1.0)
    parser.add_argument("--min-positive-gain-probability", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    eagerness_alpha = float(
        config_dict.get("deployment", {}).get("eagerness_alpha", 2.0)
    )
    with np.load(args.dataset, allow_pickle=False) as source:
        data = {name: source[name] for name in source.files}
    audit = audit_terminal_selfplay_action_return_dataset(
        data, cfg, eagerness_alpha=eagerness_alpha
    )
    arrays = canonicalize_sibling_value_dataset(
        data, cfg, eagerness_alpha=eagerness_alpha
    )
    root_ids = np.asarray(data["root_id"], dtype=np.int64)
    candidate_indices = np.asarray(data["candidate_index"], dtype=np.int64)
    action_group_ids = np.unique(
        np.stack([root_ids, candidate_indices], axis=1), axis=0, return_inverse=True
    )[1]
    targets = arrays["target_utilities"].astype(np.float64)
    zero_predictions = np.zeros_like(targets)

    checkpoint_path = Path(args.checkpoint).resolve()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    candidate = load_value_leaf_model(checkpoint_path, cfg, device=args.device)
    candidate_predictions = _predict(
        candidate,
        arrays["observations"],
        arrays["root_signs"],
        device=args.device,
        batch_size=args.batch_size,
    )
    base_path = Path(str(payload.get("base_checkpoint", checkpoint_path))).resolve()
    base = load_value_leaf_model(base_path, cfg, device=args.device)
    base_predictions = _predict(
        base,
        arrays["observations"],
        arrays["root_signs"],
        device=args.device,
        batch_size=args.batch_size,
    )

    metrics = {
        name: {
            "root_balanced": group_balanced_baseline_metrics(
                targets, predictions, root_ids
            ),
            "root_action_balanced": group_balanced_baseline_metrics(
                targets, predictions, action_group_ids
            ),
        }
        for name, predictions in (
            ("zero", zero_predictions),
            ("base", base_predictions),
            ("candidate", candidate_predictions),
        )
    }
    candidate_vs_zero = paired_group_bootstrap_mse(
        targets,
        candidate_predictions,
        zero_predictions,
        root_ids,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        confidence_level=args.confidence_level,
    )
    candidate_vs_base = paired_group_bootstrap_mse(
        targets,
        candidate_predictions,
        base_predictions,
        root_ids,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed + 1,
        confidence_level=args.confidence_level,
    )
    accepted = bool(
        candidate_vs_zero["mse_ratio"] <= args.max_zero_ratio
        and candidate_vs_zero["mse_ratio_ci_high"] < args.max_zero_ratio_ci_high
        and candidate_vs_zero["probability_positive_gain"]
        >= args.min_positive_gain_probability
    )
    report = {
        "format": "full-board-outcome-baseline-gate-v1",
        "status": "accepted_algorithm_component" if accepted else "rejected",
        "checkpoint": str(checkpoint_path),
        "base_checkpoint": str(base_path),
        "dataset": str(Path(args.dataset).resolve()),
        "dataset_audit": audit,
        "metrics": metrics,
        "candidate_vs_zero": candidate_vs_zero,
        "candidate_vs_base": candidate_vs_base,
        "gates": {
            "max_zero_ratio": args.max_zero_ratio,
            "max_zero_ratio_ci_high": args.max_zero_ratio_ci_high,
            "min_positive_gain_probability": args.min_positive_gain_probability,
            "base_improvement_required": False,
        },
        "seed": args.seed,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if args.predictions_output is not None:
        predictions_output = Path(args.predictions_output)
        predictions_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            predictions_output,
            target=targets.astype(np.float32),
            zero=zero_predictions.astype(np.float32),
            base=base_predictions.astype(np.float32),
            candidate=candidate_predictions.astype(np.float32),
            root_id=root_ids,
            action_group_id=action_group_ids,
        )
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
