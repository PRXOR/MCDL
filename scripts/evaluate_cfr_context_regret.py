"""Evaluate a frozen CFR context-regret checkpoint on an independent dataset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.cfr_advantage import CFRContextRegretNetwork
from junqi.game.config import game_config_from_dict
from junqi.train.cfr_advantage import resolve_cfr_dataset_paths
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from scripts.train_cfr_advantage import _build_frozen_feature_cache, _evaluate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Independent evaluation for a frozen CFR context-regret model"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True, nargs="+")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--promoted-checkpoint",
        help="Write an independently accepted checkpoint only when all gates pass",
    )
    parser.add_argument(
        "--config", default="configs/junqi_full_belief_v4_rnad.yaml"
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")

    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(
        checkpoint_path, map_location=args.device, weights_only=False
    )
    if checkpoint.get("format") != "rnad-v4-cfr-context-regret-v2":
        raise ValueError("independent evaluation requires a context-regret checkpoint")
    if checkpoint.get("target") != "instantaneous_regrets":
        raise ValueError("context-regret checkpoint has the wrong target")
    if checkpoint.get("status") not in {
        "development_heldout",
        "heldout_calibrated",
    }:
        raise ValueError("checkpoint is not eligible for independent evaluation")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    eagerness_alpha = float(
        config_dict.get("deployment", {}).get("eagerness_alpha", 1.0)
    )
    dataset_paths = resolve_cfr_dataset_paths(args.dataset)
    backbone = load_rnad_network_checkpoint(
        checkpoint["backbone_checkpoint"], cfg, device=args.device
    )
    prepared, arrays, cache_manifest = _build_frozen_feature_cache(
        backbone,
        dataset_paths,
        cfg=cfg,
        eagerness_alpha=eagerness_alpha,
        target="instantaneous_regrets",
        information_role=checkpoint["information_role"],
        cache_dir=Path(args.cache_dir).resolve(),
        device=args.device,
        batch_size=args.batch_size,
        require_preupdate_regrets=True,
        iteration_scope=checkpoint.get("iteration_scope", "all"),
    )
    checkpoint_regret_target = checkpoint.get("instantaneous_regret_target")
    dataset_regret_target = cache_manifest.get("instantaneous_regret_target")
    if (
        checkpoint_regret_target is not None
        and checkpoint_regret_target != dataset_regret_target
    ):
        raise ValueError(
            "checkpoint and independent dataset use different regret semantics"
        )
    checkpoint_regret_schema = checkpoint.get("instantaneous_regret_schema")
    dataset_regret_schema = cache_manifest.get("instantaneous_regret_schema")
    if (
        checkpoint_regret_schema is not None
        and checkpoint_regret_schema != dataset_regret_schema
    ):
        raise ValueError(
            "checkpoint and independent dataset use different regret schemas"
        )

    network = CFRContextRegretNetwork(cfg, **checkpoint["network_kwargs"]).to(
        args.device
    )
    network.load_state_dict(checkpoint["ranker"])
    network.eval()
    rows = np.arange(len(arrays["actions"]), dtype=np.int64)
    common = {
        "device": args.device,
        "batch_size": args.batch_size,
        "target_scale": float(checkpoint["target_scale"]),
        "pairwise_coefficient": 1.0,
        "center_regression": False,
        "condition_on_solver_context": True,
        "sign_coefficient": float(checkpoint.get("sign_coefficient", 0.0)),
        "regret_policy_coefficient": float(
            checkpoint.get("regret_policy_coefficient", 0.0)
        ),
        "regret_policy_temperature": float(
            checkpoint.get("regret_policy_temperature", 1.0)
        ),
    }
    baseline = _evaluate(
        network,
        prepared,
        arrays,
        rows,
        **common,
        use_zero_scores=True,
    )
    metrics = _evaluate(
        network,
        prepared,
        arrays,
        rows,
        **common,
        regret_policy_blend=float(checkpoint["regret_policy_blend"]),
    )

    by_iteration = {}
    fractions = np.asarray(arrays["solver_iteration_fractions"])
    first_iteration = float(np.min(fractions))
    scopes = (
        ("iteration_1", 0.0, first_iteration + 1.0e-7),
        ("q1", 0.0, 0.25),
        ("q2", 0.25, 0.5),
        ("q3", 0.5, 0.75),
        ("q4", 0.75, 1.0),
    )
    for label, lower, upper in scopes:
        scoped_rows = np.flatnonzero((fractions > lower) & (fractions <= upper))
        if not len(scoped_rows):
            continue
        scoped_baseline = _evaluate(
            network,
            prepared,
            arrays,
            scoped_rows,
            **common,
            use_zero_scores=True,
        )
        scoped_metrics = _evaluate(
            network,
            prepared,
            arrays,
            scoped_rows,
            **common,
            regret_policy_blend=float(checkpoint["regret_policy_blend"]),
        )
        by_iteration[label] = {
            "fraction_range": [lower, upper],
            "rows": int(len(scoped_rows)),
            "baseline_regret_update_kl": scoped_baseline["regret_update_kl"],
            "model": scoped_metrics,
        }

    accepted = (
        metrics["pair_accuracy"] >= 0.55
        and metrics["pair_accuracy"] >= baseline["pair_accuracy"] + 0.02
        and metrics["balanced_sign_accuracy"] >= 0.55
        and metrics["regret_update_kl"]
        <= baseline["regret_update_kl"] - 0.05
    )
    created_utc = datetime.now(timezone.utc).isoformat()
    dataset_hashes = [
        {"path": str(path), "sha256": _sha256(path)} for path in dataset_paths
    ]
    report = {
        "format": "cfr-context-regret-independent-evaluation-v1",
        "created_utc": created_utc,
        "accepted": accepted,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_status": checkpoint.get("status"),
        "datasets": [str(path) for path in dataset_paths],
        "dataset_hashes": dataset_hashes,
        "feature_cache": str(Path(args.cache_dir).resolve()),
        "feature_cache_manifest": cache_manifest,
        "information_role": checkpoint["information_role"],
        "instantaneous_regret_target": dataset_regret_target,
        "instantaneous_regret_schema": dataset_regret_schema,
        "rows": int(len(rows)),
        "games": int(len(np.unique(arrays["game_ids"]))),
        "regret_policy_blend": float(checkpoint["regret_policy_blend"]),
        "baseline": baseline,
        "metrics": metrics,
        "regret_update_kl_improvement": baseline["regret_update_kl"]
        - metrics["regret_update_kl"],
        "by_iteration": by_iteration,
        "gate": {
            "min_pair_accuracy": 0.55,
            "min_pair_accuracy_gain": 0.02,
            "min_balanced_sign_accuracy": 0.55,
            "min_regret_update_kl_gain": 0.05,
        },
    }
    promoted_path = None
    if accepted and args.promoted_checkpoint:
        promoted_path = Path(args.promoted_checkpoint).resolve()
        if promoted_path == checkpoint_path:
            raise ValueError("promoted checkpoint must not overwrite its source")
        promoted_path.parent.mkdir(parents=True, exist_ok=True)
        promoted = dict(checkpoint)
        promoted["ranker"] = {
            key: value.detach().cpu() for key, value in checkpoint["ranker"].items()
        }
        promoted["status"] = "independent_accepted"
        promoted["independent_evaluation"] = {
            "created_utc": created_utc,
            "source_checkpoint": str(checkpoint_path),
            "source_checkpoint_sha256": _sha256(checkpoint_path),
            "datasets": dataset_hashes,
            "baseline": baseline,
            "metrics": metrics,
            "gate": report["gate"],
        }
        torch.save(promoted, promoted_path)
        report["promoted_checkpoint"] = str(promoted_path)
        report["promoted_checkpoint_sha256"] = _sha256(promoted_path)
    else:
        report["promoted_checkpoint"] = None
        report["promoted_checkpoint_sha256"] = None
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
