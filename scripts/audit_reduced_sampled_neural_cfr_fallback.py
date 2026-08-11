"""Audit and correct the sampled-memory fallback metric without retraining."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import ReducedJunqiTree
from junqi.train.reduced_neural_cfr import (
    build_canonical_dataset,
    strategy_to_rows,
)
from scripts.train_reduced_sampled_neural_cfr import (
    _memory_regret_matching_strategy,
    _strategy_report,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Correct the sampled-memory nonpositive-fallback audit"
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--audit-out", required=True)
    parser.add_argument("--corrected-report-out", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    report_path = run_dir / "report.json"
    memory_path = run_dir / "memory_targets.npz"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    configured_fallback = report.get("nonpositive_fallback")
    if configured_fallback not in {"uniform", "argmax"}:
        raise ValueError("report has no valid nonpositive-fallback contract")

    config_path = Path(report["config"])
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    tree = ReducedJunqiTree(cfg, action_mode=report["action_mode"])
    if tree.stats() != report["tree"]:
        raise ValueError("fallback audit tree contract mismatch")
    dataset = build_canonical_dataset(tree)

    with np.load(memory_path) as memory:
        targets = np.asarray(memory["advantage_targets"], dtype=np.float64)
        valid = np.asarray(memory["action_valid"], dtype=bool)
        weights = np.asarray(memory["advantage_weights"], dtype=np.float64)
        if not np.array_equal(memory["action_indices"], dataset.action_indices):
            raise ValueError("fallback audit action-index contract mismatch")
        if not np.array_equal(valid, dataset.action_valid):
            raise ValueError("fallback audit action-mask contract mismatch")

    state_value = report.get("training_state_checkpoint")
    if state_value is not None:
        state_path = Path(state_value)
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if int(state.get("iteration", -1)) != int(report["iterations"]):
            raise ValueError("fallback audit training-state iteration mismatch")
        fallback_rows = np.asarray(state["current_strategy"], dtype=np.float64)
        fallback_row_source = "training_state.current_strategy"
    else:
        state_path = None
        fallback_rows = strategy_to_rows(
            tree.uniform_strategy(), dataset.action_counts
        )
        fallback_row_source = "initial uniform strategy for never-visited rows"

    strategies = {}
    for fallback in ("uniform", configured_fallback):
        strategy = _memory_regret_matching_strategy(
            targets,
            valid,
            weights,
            fallback_rows,
            dataset.action_counts,
            nonpositive_fallback=fallback,
        )
        strategies[fallback] = _strategy_report(tree, strategy)

    original_metric = report["cfr_history"][-1][
        "sampled_memory_regret_matching"
    ]
    legacy_metric = strategies["uniform"]
    if not np.isclose(
        original_metric["exploitability"],
        legacy_metric["exploitability"],
        atol=1.0e-12,
        rtol=0.0,
    ):
        raise ValueError("legacy uniform fallback does not reproduce the report")

    positive_mass = np.where(valid, np.maximum(targets, 0.0), 0.0).sum(axis=1)
    active_multi = (weights > 0.0) & (dataset.action_counts > 1)
    fallback_rows_mask = active_multi & (positive_mass <= 0.0)
    players = np.asarray([info.player for info in tree.infosets], dtype=np.int8)
    audit_path = Path(args.audit_out)
    corrected_path = Path(args.corrected_report_out)
    audit = {
        "format": "reduced-sampled-neural-cfr-fallback-audit-v1",
        "source": {
            "report": str(report_path.resolve()),
            "report_sha256": _sha256(report_path),
            "memory_targets": str(memory_path.resolve()),
            "memory_targets_sha256": _sha256(memory_path),
            "training_state": (
                str(state_path.resolve()) if state_path is not None else None
            ),
            "training_state_sha256": (
                _sha256(state_path) if state_path is not None else None
            ),
        },
        "unseen_fallback_row_source": fallback_row_source,
        "configured_nonpositive_fallback": configured_fallback,
        "legacy_recorded_fallback": "uniform",
        "legacy_metric_reproduced": True,
        "active_multi_action_infosets": int(active_multi.sum()),
        "nonpositive_fallback_infosets": int(fallback_rows_mask.sum()),
        "nonpositive_fallback_fraction": float(
            fallback_rows_mask.sum() / max(active_multi.sum(), 1)
        ),
        "by_player": {
            str(player): {
                "active_multi_action_infosets": int(
                    np.sum(active_multi & (players == player))
                ),
                "nonpositive_fallback_infosets": int(
                    np.sum(fallback_rows_mask & (players == player))
                ),
            }
            for player in (0, 1)
        },
        "legacy_uniform_strategy": legacy_metric,
        "configured_fallback_strategy": strategies[configured_fallback],
        "exploitability_correction": {
            "from": float(original_metric["exploitability"]),
            "to": float(strategies[configured_fallback]["exploitability"]),
        },
        "corrected_report": str(corrected_path.resolve()),
    }

    corrected = deepcopy(report)
    corrected["format"] = (
        f"{report['format']}-fallback-metric-corrected-v1"
    )
    corrected["source_report"] = str(report_path.resolve())
    corrected["source_report_sha256"] = audit["source"]["report_sha256"]
    corrected["metric_corrections"] = [
        {
            "metric": "cfr_history[-1].sampled_memory_regret_matching",
            "reason": (
                "legacy evaluator hard-coded uniform instead of the report's "
                "nonpositive_fallback contract"
            ),
            "audit": str(audit_path.resolve()),
            "original": original_metric,
            "corrected": strategies[configured_fallback],
        }
    ]
    corrected["cfr_history"][-1][
        "sampled_memory_regret_matching"
    ] = strategies[configured_fallback]

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    corrected_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8"
    )
    corrected_path.write_text(
        json.dumps(corrected, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
