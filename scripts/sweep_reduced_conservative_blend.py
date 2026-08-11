"""Sweep one global average/direct blend over sealed reduced-game chains."""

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
from junqi.train.reduced_neural_cfr import build_canonical_dataset
from scripts.audit_reduced_conservative_strategy import conservative_blend, _profile


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_fractions(raw: str) -> list[float]:
    values = [float(value) for value in raw.split(",")]
    if not values or any(not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("blend fractions must be in [0, 1]")
    if values != sorted(set(values)):
        raise ValueError("blend fractions must be unique and increasing")
    return values


def _aggregate(profiles: list[dict[str, object]]) -> dict[str, object]:
    exploitabilities = [float(profile["exploitability"]) for profile in profiles]
    draws = [float(profile["outcomes"]["draw"]) for profile in profiles]
    player_gaps = [
        float(profile[key])
        for profile in profiles
        for key in ("player0_gap", "player1_gap")
    ]
    return {
        "max_exploitability": max(exploitabilities),
        "mean_exploitability": float(np.mean(exploitabilities)),
        "max_player_gap": max(player_gaps),
        "max_draw": max(draws),
        "chains_at_or_below_0_005": sum(value <= 0.005 for value in exploitabilities),
        "chains_at_or_below_0_0075": sum(
            value <= 0.0075 for value in exploitabilities
        ),
        "chains_at_or_below_0_01": sum(value <= 0.01 for value in exploitabilities),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep a global conservative blend over sealed exact chains"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--average-targets", nargs="+", required=True)
    parser.add_argument("--direct-targets", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--fractions", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    average_paths = [Path(value).resolve() for value in args.average_targets]
    direct_paths = [Path(value).resolve() for value in args.direct_targets]
    if len(average_paths) != len(direct_paths) or not average_paths:
        raise ValueError("average and direct target counts must match and be positive")
    labels = args.labels or [f"chain-{index}" for index in range(len(average_paths))]
    if len(labels) != len(average_paths) or len(set(labels)) != len(labels):
        raise ValueError("labels must be unique and match the chain count")
    fractions = _parse_fractions(args.fractions)

    config_path = Path(args.config).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)
    cfg = game_config_from_dict(raw_config["game"])
    action_mode = raw_config.get("reduced_benchmark", {}).get(
        "action_mode", "forced_contact"
    )
    started = time.perf_counter()
    tree = ReducedJunqiTree(cfg, action_mode=action_mode)
    dataset = build_canonical_dataset(tree)
    action_counts = dataset.action_valid.sum(axis=1)

    chains = []
    source_records = []
    for label, average_path, direct_path in zip(
        labels, average_paths, direct_paths, strict=True
    ):
        with np.load(average_path) as average_data, np.load(direct_path) as direct_data:
            for actual, expected, name in (
                (average_data["action_indices"], dataset.action_indices, "average actions"),
                (direct_data["action_indices"], dataset.action_indices, "direct actions"),
                (average_data["action_valid"], dataset.action_valid, "average validity"),
                (direct_data["action_valid"], dataset.action_valid, "direct validity"),
            ):
                if not np.array_equal(actual, expected):
                    raise ValueError(f"{label} {name} do not match the rebuilt tree")
            chains.append(
                (
                    label,
                    np.asarray(average_data["average_strategy"], dtype=np.float64),
                    np.asarray(direct_data["policy_targets"], dtype=np.float64),
                )
            )
        source_records.append(
            {
                "label": label,
                "average_targets": str(average_path),
                "average_targets_sha256": _sha256(average_path),
                "direct_targets": str(direct_path),
                "direct_targets_sha256": _sha256(direct_path),
            }
        )

    results = []
    for fraction in fractions:
        profiles = []
        for label, average, direct in chains:
            rows = conservative_blend(
                average,
                direct,
                dataset.action_valid,
                fraction,
            )
            profiles.append(
                {
                    "label": label,
                    **_profile(tree, rows, action_counts),
                }
            )
        results.append(
            {
                "direct_fraction": fraction,
                "aggregate": _aggregate(profiles),
                "profiles": profiles,
            }
        )

    ranking = sorted(
        results,
        key=lambda result: (
            result["aggregate"]["max_exploitability"],
            result["aggregate"]["mean_exploitability"],
            result["direct_fraction"],
        ),
    )
    report = {
        "format": "reduced-conservative-blend-sweep-v1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "tree": tree.stats(),
        "selection_rule": [
            "minimize max_exploitability",
            "then minimize mean_exploitability",
            "then choose lower direct_fraction",
        ],
        "development_only": True,
        "fractions": fractions,
        "sources": source_records,
        "results": results,
        "ranking": [result["direct_fraction"] for result in ranking],
        "selected_direct_fraction": ranking[0]["direct_fraction"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
