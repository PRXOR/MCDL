"""Seal and diagnose cumulative-regret matching as a deployment target."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.game.reduced_benchmark import ReducedJunqiTree
from junqi.train.reduced_neural_cfr import (
    build_canonical_dataset,
    regret_matching_rows,
    rows_to_strategy,
)
from scripts.analyze_reduced_rnad_coverage import _training_weight_coverage
from scripts.audit_reduced_policy_aliasing import alias_projection


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _player_normalized(weights: np.ndarray, players: np.ndarray) -> np.ndarray:
    normalized = np.zeros_like(weights, dtype=np.float64)
    for player in (0, 1):
        selected = players == player
        total = float(weights[selected].sum())
        if total <= 0.0:
            raise ValueError(f"player {player} has no positive target weight")
        normalized[selected] = 0.5 * weights[selected] / total
    return normalized


def _profile(tree: ReducedJunqiTree, strategy) -> dict[str, object]:
    return {
        **tree.exploitability(strategy).as_dict(),
        "outcomes": tree.outcome_probabilities(strategy),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit a reduced cumulative-regret matching target"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--memory-targets", required=True)
    parser.add_argument("--training-state", required=True)
    parser.add_argument("--source-report", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    memory_path = Path(args.memory_targets).resolve()
    state_path = Path(args.training_state).resolve()
    source_report_path = Path(args.source_report).resolve()
    output_path = Path(args.out).resolve()
    target_path = output_path.with_suffix(".targets.npz")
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
    memory = np.load(memory_path)
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if int(state.get("iteration", -1)) != int(source_report["iterations"]):
        raise ValueError("training state is not the source report terminal state")
    advantages = np.asarray(memory["advantage_targets"], dtype=np.float64)
    advantage_weights = np.asarray(memory["advantage_weights"], dtype=np.float64)
    strategy_weights = np.asarray(
        memory["average_strategy_weights"], dtype=np.float64
    )
    players = np.asarray(memory["infoset_players"], dtype=np.int8)
    valid = np.asarray(memory["action_valid"], dtype=bool)
    current_rows = np.asarray(state["current_strategy"], dtype=np.float64)
    for actual, expected, name in (
        (memory["action_indices"], dataset.action_indices, "action indices"),
        (valid, dataset.action_valid, "action validity"),
    ):
        if not np.array_equal(actual, expected):
            raise ValueError(f"memory {name} do not match the rebuilt tree")
    if current_rows.shape != advantages.shape:
        raise ValueError("checkpoint current strategy shape does not match memory")

    direct_rows = regret_matching_rows(
        advantages,
        valid,
        nonpositive_fallback="argmax",
    )
    unseen = advantage_weights <= 0.0
    direct_rows[unseen] = current_rows[unseen]
    action_counts = valid.sum(axis=1)
    direct_strategy = rows_to_strategy(direct_rows, action_counts)
    direct_profile = _profile(tree, direct_strategy)
    if not source_report.get("cfr_history") or int(
        source_report["cfr_history"][-1]["iteration"]
    ) != int(source_report["iterations"]):
        raise ValueError("source report has no terminal CFR diagnostic")
    expected_profile = source_report["cfr_history"][-1][
        "sampled_memory_regret_matching"
    ]
    for key in (
        "profile_value_player0",
        "best_response_player0",
        "best_response_player1",
        "exploitability",
    ):
        if not np.isclose(direct_profile[key], expected_profile[key], atol=1.0e-12):
            raise ValueError(f"reconstructed direct strategy changed {key}")

    normalized_advantage = _player_normalized(advantage_weights, players)
    normalized_strategy = _player_normalized(strategy_weights, players)
    weight_schemes = {
        "advantage": normalized_advantage,
        "strategy_visit": normalized_strategy,
        "equal_mixture": 0.5 * (normalized_advantage + normalized_strategy),
    }
    schemes = {}
    for name, weights in weight_schemes.items():
        aliases, projected_rows = alias_projection(
            dataset.observations,
            dataset.legal_masks,
            dataset.action_indices,
            dataset.action_valid,
            direct_rows,
            weights,
        )
        projected = rows_to_strategy(projected_rows, action_counts)
        schemes[name] = {
            "aliases": aliases,
            "alias_projection": _profile(tree, projected),
            "best_response_training_coverage": [
                _training_weight_coverage(
                    tree,
                    direct_strategy,
                    player,
                    weights,
                )
                for player in (0, 1)
            ],
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target_path,
        policy_targets=direct_rows,
        advantage_weights=normalized_advantage,
        strategy_visit_weights=normalized_strategy,
        equal_mixture_weights=weight_schemes["equal_mixture"],
        action_indices=dataset.action_indices,
        action_valid=dataset.action_valid,
        infoset_players=players,
    )
    report = {
        "format": "reduced-direct-strategy-audit-v1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "memory_targets": str(memory_path),
        "memory_targets_sha256": _sha256(memory_path),
        "training_state": str(state_path),
        "training_state_sha256": _sha256(state_path),
        "source_report": str(source_report_path),
        "source_report_sha256": _sha256(source_report_path),
        "target_artifact": str(target_path),
        "target_artifact_sha256": _sha256(target_path),
        "tree": tree.stats(),
        "direct_strategy": direct_profile,
        "weight_schemes": schemes,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
