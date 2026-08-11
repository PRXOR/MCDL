"""Build and seal a conservative blend of reduced-game strategy targets."""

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
from scripts.audit_reduced_policy_aliasing import alias_projection


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def conservative_blend(
    average: np.ndarray,
    direct: np.ndarray,
    valid: np.ndarray,
    direct_fraction: float,
) -> np.ndarray:
    """Mix aligned strategy rows while keeping invalid action slots at zero."""
    if not 0.0 <= direct_fraction <= 1.0:
        raise ValueError("direct fraction must be in [0, 1]")
    if average.shape != direct.shape or average.shape != valid.shape:
        raise ValueError("strategy and validity arrays must have identical shapes")
    if np.any(valid.sum(axis=1) <= 0):
        raise ValueError("every strategy row must contain a valid action")
    for rows, name in ((average, "average"), (direct, "direct")):
        if np.any(rows < -1.0e-12) or np.any(np.abs(rows[~valid]) > 1.0e-12):
            raise ValueError(f"{name} rows are not valid action distributions")
        np.testing.assert_allclose(rows.sum(axis=1), 1.0, atol=1.0e-10)
    mixed = (1.0 - direct_fraction) * average + direct_fraction * direct
    mixed[~valid] = 0.0
    mixed /= mixed.sum(axis=1, keepdims=True)
    return mixed


def _weighted_distribution_metrics(
    target: np.ndarray,
    reference: np.ndarray,
    weights: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    if weights.shape != (target.shape[0],) or np.any(weights < 0.0):
        raise ValueError("row weights must be a nonnegative vector")
    weight_total = float(weights.sum())
    if weight_total <= 0.0:
        raise ValueError("row weights must have positive mass")
    eps = 1.0e-12
    target_safe = np.clip(target, eps, 1.0)
    reference_safe = np.clip(reference, eps, 1.0)
    entropy_rows = -np.sum(
        np.where(valid, target * np.log(target_safe), 0.0), axis=1
    )
    kl_rows = np.sum(
        np.where(valid, target * (np.log(target_safe) - np.log(reference_safe)), 0.0),
        axis=1,
    )
    tv_rows = 0.5 * np.sum(np.where(valid, np.abs(target - reference), 0.0), axis=1)
    normalized = weights / weight_total
    return {
        "weighted_entropy": float(np.dot(normalized, entropy_rows)),
        "weighted_kl_to_reference": float(np.dot(normalized, kl_rows)),
        "weighted_tv_to_reference": float(np.dot(normalized, tv_rows)),
    }


def _profile(tree: ReducedJunqiTree, rows: np.ndarray, action_counts: np.ndarray):
    strategy = rows_to_strategy(rows, action_counts)
    return {
        **tree.exploitability(strategy).as_dict(),
        "outcomes": tree.outcome_probabilities(strategy),
    }


def _source_profile(report: dict, key: str) -> dict:
    if key in report:
        return report[key]
    final = report.get("final")
    if isinstance(final, dict) and key in final:
        return final[key]
    raise ValueError(f"source report has no {key} strategy profile")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit a fixed direct/average conservative strategy blend"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--average-targets", required=True)
    parser.add_argument("--average-report", required=True)
    parser.add_argument("--direct-targets", required=True)
    parser.add_argument("--direct-report", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--direct-fraction", type=float, default=0.5)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    average_path = Path(args.average_targets).resolve()
    average_report_path = Path(args.average_report).resolve()
    direct_path = Path(args.direct_targets).resolve()
    direct_report_path = Path(args.direct_report).resolve()
    output_path = Path(args.out).resolve()
    target_path = output_path.with_suffix(".targets.npz")
    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)
    cfg = game_config_from_dict(raw_config["game"])
    action_mode = raw_config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    average_report = json.loads(average_report_path.read_text(encoding="utf-8"))
    direct_report = json.loads(direct_report_path.read_text(encoding="utf-8"))

    started = time.perf_counter()
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    dataset = build_canonical_dataset(tree)
    with np.load(average_path) as average_data, np.load(direct_path) as direct_data:
        average = np.asarray(average_data["average_strategy"], dtype=np.float64)
        direct = np.asarray(direct_data["policy_targets"], dtype=np.float64)
        weights = np.asarray(
            direct_data["equal_mixture_weights"], dtype=np.float64
        )
        for actual, expected, name in (
            (average_data["action_indices"], dataset.action_indices, "average actions"),
            (direct_data["action_indices"], dataset.action_indices, "direct actions"),
            (average_data["action_valid"], dataset.action_valid, "average validity"),
            (direct_data["action_valid"], dataset.action_valid, "direct validity"),
        ):
            if not np.array_equal(actual, expected):
                raise ValueError(f"{name} do not match the rebuilt tree")
        players = np.asarray(direct_data["infoset_players"], dtype=np.int8)

    if tree.stats() != average_report["tree"] or tree.stats() != direct_report["tree"]:
        raise ValueError("source report tree does not match the rebuilt tree")
    mixed = conservative_blend(
        average,
        direct,
        dataset.action_valid,
        args.direct_fraction,
    )
    action_counts = dataset.action_valid.sum(axis=1)
    profiles = {
        "average": _profile(tree, average, action_counts),
        "direct": _profile(tree, direct, action_counts),
        "conservative": _profile(tree, mixed, action_counts),
    }
    expected_average = _source_profile(average_report, "memory_average")
    expected_direct = _source_profile(direct_report, "direct_strategy")
    for name, expected in (("average", expected_average), ("direct", expected_direct)):
        for key in ("profile_value_player0", "exploitability"):
            if not np.isclose(profiles[name][key], expected[key], atol=1.0e-12):
                raise ValueError(f"reconstructed {name} strategy changed {key}")

    aliases, projected_rows = alias_projection(
        dataset.observations,
        dataset.legal_masks,
        dataset.action_indices,
        dataset.action_valid,
        mixed,
        weights,
    )
    projected_profile = _profile(tree, projected_rows, action_counts)
    distribution_metrics = {
        "average": _weighted_distribution_metrics(
            average, average, weights, dataset.action_valid
        ),
        "direct": _weighted_distribution_metrics(
            direct, average, weights, dataset.action_valid
        ),
        "conservative_vs_average": _weighted_distribution_metrics(
            mixed, average, weights, dataset.action_valid
        ),
        "conservative_vs_direct": _weighted_distribution_metrics(
            mixed, direct, weights, dataset.action_valid
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target_path,
        policy_targets=mixed,
        equal_mixture_weights=weights,
        action_indices=dataset.action_indices,
        action_valid=dataset.action_valid,
        infoset_players=players,
    )
    report = {
        "format": "reduced-conservative-strategy-audit-v1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "average_targets": str(average_path),
        "average_targets_sha256": _sha256(average_path),
        "average_report": str(average_report_path),
        "average_report_sha256": _sha256(average_report_path),
        "direct_targets": str(direct_path),
        "direct_targets_sha256": _sha256(direct_path),
        "direct_report": str(direct_report_path),
        "direct_report_sha256": _sha256(direct_report_path),
        "target_artifact": str(target_path),
        "target_artifact_sha256": _sha256(target_path),
        "direct_fraction": args.direct_fraction,
        "tree": tree.stats(),
        "profiles": profiles,
        "distribution_metrics": distribution_metrics,
        "aliases": aliases,
        "alias_projection": projected_profile,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
