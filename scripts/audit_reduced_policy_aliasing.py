"""Measure irreducible policy loss from reduced-game input aliases."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import ReducedJunqiTree
from junqi.train.reduced_neural_cfr import (
    build_canonical_dataset,
    rows_to_strategy,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _kl_rows(targets: np.ndarray, reference: np.ndarray) -> np.ndarray:
    positive = targets > 0.0
    terms = np.zeros_like(targets, dtype=np.float64)
    terms[positive] = targets[positive] * (
        np.log(targets[positive])
        - np.log(np.broadcast_to(reference, targets.shape)[positive])
    )
    return terms.sum(axis=1)


def alias_projection(
    observations: np.ndarray,
    legal_masks: np.ndarray,
    action_indices: np.ndarray,
    action_valid: np.ndarray,
    target_rows: np.ndarray,
    row_weights: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    """Return the KL-optimal policy shared by every identical network input."""
    rows = len(observations)
    if rows == 0:
        raise ValueError("alias audit requires at least one row")
    if any(len(value) != rows for value in (legal_masks, action_indices, action_valid, target_rows, row_weights)):
        raise ValueError("alias audit arrays must have the same row count")
    if action_indices.shape != action_valid.shape or target_rows.shape != action_valid.shape:
        raise ValueError("local action arrays must have identical shapes")
    weights = np.asarray(row_weights, dtype=np.float64)
    if np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("alias row weights must be finite and nonnegative")
    if weights.sum() <= 0.0:
        raise ValueError("alias audit requires positive total weight")

    groups: dict[tuple[bytes, bytes], list[int]] = {}
    for row, (observation, mask) in enumerate(
        zip(observations, legal_masks, strict=True)
    ):
        groups.setdefault((observation.tobytes(), mask.tobytes()), []).append(row)

    collapsed = np.asarray(target_rows, dtype=np.float64).copy()
    weighted_kl_sum = 0.0
    unweighted_kl_sum = 0.0
    duplicate_weight = 0.0
    conflicting_weight = 0.0
    duplicate_groups = 0
    conflicting_groups = 0
    group_records = []
    for group_rows in groups.values():
        reference_actions = np.sort(
            action_indices[group_rows[0]][action_valid[group_rows[0]]]
        )
        aligned = np.zeros((len(group_rows), len(reference_actions)), dtype=np.float64)
        for offset, row in enumerate(group_rows):
            actions = action_indices[row][action_valid[row]]
            if not np.array_equal(np.sort(actions), reference_actions):
                raise ValueError("identical legal masks have different action support")
            positions = np.searchsorted(reference_actions, actions)
            aligned[offset, positions] = target_rows[row][action_valid[row]]
        if not np.allclose(aligned.sum(axis=1), 1.0, atol=1.0e-8):
            raise ValueError("alias target rows must be probability distributions")

        group_weights = weights[group_rows]
        group_weight = float(group_weights.sum())
        unweighted_mean = aligned.mean(axis=0)
        weighted_mean = (
            np.average(aligned, axis=0, weights=group_weights)
            if group_weight > 0.0
            else unweighted_mean
        )
        unweighted_kl = _kl_rows(aligned, unweighted_mean)
        weighted_kl = _kl_rows(aligned, weighted_mean)
        unweighted_kl_sum += float(unweighted_kl.sum())
        weighted_contribution = float(np.dot(group_weights, weighted_kl))
        weighted_kl_sum += weighted_contribution

        deviations = np.abs(aligned - unweighted_mean).sum(axis=1)
        max_l1 = float(deviations.max(initial=0.0))
        duplicate = len(group_rows) > 1
        conflicting = max_l1 > 1.0e-8
        if duplicate:
            duplicate_groups += 1
            duplicate_weight += group_weight
        if conflicting:
            conflicting_groups += 1
            conflicting_weight += group_weight

        projection = weighted_mean if group_weight > 0.0 else unweighted_mean
        for row in group_rows:
            actions = action_indices[row][action_valid[row]]
            positions = np.searchsorted(reference_actions, actions)
            collapsed[row, action_valid[row]] = projection[positions]
        if conflicting:
            group_records.append(
                {
                    "rows": group_rows[:20],
                    "size": len(group_rows),
                    "positive_weight_rows": int(np.count_nonzero(group_weights)),
                    "weight": group_weight,
                    "max_l1_from_unweighted_mean": max_l1,
                    "weighted_kl_contribution": weighted_contribution,
                }
            )

    group_records.sort(
        key=lambda record: record["weighted_kl_contribution"], reverse=True
    )
    total_weight = float(weights.sum())
    return (
        {
            "rows": rows,
            "unique_inputs": len(groups),
            "duplicate_groups": duplicate_groups,
            "conflicting_groups": conflicting_groups,
            "weighted_irreducible_kl": weighted_kl_sum / total_weight,
            "unweighted_irreducible_kl": unweighted_kl_sum / float(rows),
            "duplicate_weight_fraction": duplicate_weight / total_weight,
            "conflicting_weight_fraction": conflicting_weight / total_weight,
            "top_conflicting_groups": group_records[:20],
        },
        collapsed,
    )


def _profile(tree: ReducedJunqiTree, strategy) -> dict[str, object]:
    return {
        **tree.exploitability(strategy).as_dict(),
        "outcomes": tree.outcome_probabilities(strategy),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit observation aliases in a reduced CFR policy target"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--memory-targets", required=True)
    parser.add_argument("--source-report", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    targets_path = Path(args.memory_targets).resolve()
    source_report_path = Path(args.source_report).resolve()
    output_path = Path(args.out).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)
    cfg = game_config_from_dict(raw_config["game"])
    action_mode = raw_config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))

    started = time.perf_counter()
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    dataset = build_canonical_dataset(tree)
    targets = np.load(targets_path)
    target_rows = np.asarray(targets["average_strategy"], dtype=np.float64)
    row_weights = np.asarray(targets["average_strategy_weights"], dtype=np.float64)
    np.testing.assert_array_equal(targets["action_indices"], dataset.action_indices)
    np.testing.assert_array_equal(targets["action_valid"], dataset.action_valid)
    alias_report, collapsed_rows = alias_projection(
        dataset.observations,
        dataset.legal_masks,
        dataset.action_indices,
        dataset.action_valid,
        target_rows,
        row_weights,
    )

    action_counts = dataset.action_valid.sum(axis=1)
    memory_strategy = rows_to_strategy(target_rows, action_counts)
    collapsed_strategy = rows_to_strategy(collapsed_rows, action_counts)
    observed_kl = float(source_report["final"]["policy_fit"]["weighted_policy_kl"])
    irreducible_kl = float(alias_report["weighted_irreducible_kl"])
    report = {
        "format": "reduced-policy-input-alias-audit-v1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "memory_targets": str(targets_path),
        "memory_targets_sha256": _sha256(targets_path),
        "source_report": str(source_report_path),
        "source_report_sha256": _sha256(source_report_path),
        "tree": tree.stats(),
        "aliases": alias_report,
        "observed_weighted_policy_kl": observed_kl,
        "optimistic_reducible_kl_gap": max(observed_kl - irreducible_kl, 0.0),
        "memory_average": _profile(tree, memory_strategy),
        "kl_optimal_alias_projection": _profile(tree, collapsed_strategy),
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
