"""Audit sharded public-belief instantaneous-regret training data."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.cfr_advantage import (
    audit_instantaneous_regret_dataset,
    canonicalize_cfr_advantage_dataset,
    resolve_cfr_dataset_paths,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit public-belief CFR data")
    parser.add_argument("--dataset", required=True, nargs="+")
    parser.add_argument(
        "--config", default="configs/junqi_full_belief_v4_rnad.yaml"
    )
    parser.add_argument("--canonicalize", action="store_true")
    parser.add_argument("--residual-tolerance", type=float, default=1.0e-5)
    parser.add_argument("--output")
    args = parser.parse_args()

    paths = resolve_cfr_dataset_paths(args.dataset)
    cfg = None
    eagerness_alpha = None
    if args.canonicalize:
        with open(args.config, "r", encoding="utf-8") as handle:
            config_dict = yaml.safe_load(handle)
        cfg = game_config_from_dict(config_dict["game"])
        eagerness_alpha = float(
            config_dict.get("deployment", {}).get("eagerness_alpha", 1.0)
        )

    shard_records = []
    seen_games: set[int] = set()
    role_counts: Counter[str] = Counter()
    depth_counts: Counter[str] = Counter()
    totals = Counter()
    reach_ranges = {
        "chance_reach_min": float("inf"),
        "chance_reach_max": 0.0,
        "opponent_reach_min": float("inf"),
        "opponent_reach_max": 0.0,
    }
    max_residual = 0.0
    all_preupdate = True
    max_preupdate_strategy_residual = 0.0
    weighted_update_kl = 0.0
    regret_targets: set[str] = set()
    instantaneous_schemas: set[str | None] = set()
    consensus_repeats: set[int] = set()
    weighted_consensus_std = 0.0
    weighted_consensus_standard_error = 0.0
    consensus_candidate_labels = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            stats = audit_instantaneous_regret_dataset(
                data, residual_tolerance=args.residual_tolerance
            )
            regret_targets.add(str(stats["regret_target"]))
            if len(regret_targets) > 1:
                raise ValueError(
                    "CFR audit must not mix external and synchronous regret shards"
                )
            instantaneous_schemas.add(stats["instantaneous_regret_schema"])
            if len(instantaneous_schemas) > 1:
                raise ValueError(
                    "CFR audit must not mix instantaneous regret schemas"
                )
            consensus_repeats.add(int(stats["consensus_repeats"]))
            if len(consensus_repeats) > 1:
                raise ValueError("CFR audit must not mix consensus repeat counts")
            game_ids = set(
                np.unique(np.asarray(data["game_id"], dtype=np.int64)).tolist()
            )
            overlap = seen_games.intersection(game_ids)
            if overlap:
                preview = sorted(overlap)[:5]
                raise ValueError(
                    "CFR shards split or duplicate games across files; this would leak "
                    f"a game holdout: {preview}"
                )
            seen_games.update(game_ids)
            if cfg is not None and eagerness_alpha is not None:
                canonical = canonicalize_cfr_advantage_dataset(
                    data, cfg, eagerness_alpha=eagerness_alpha
                )
                if len(canonical["observations"]) != stats["rows"]:
                    raise RuntimeError("canonical CFR audit changed the row count")
                del canonical
        record = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "canonicalized": args.canonicalize,
            **stats,
        }
        shard_records.append(record)
        for key in (
            "rows",
            "games",
            "candidate_labels",
            "positive_labels",
            "negative_labels",
            "zero_labels",
        ):
            totals[key] += int(stats[key])
        role_counts.update(stats["role_counts"])
        depth_counts.update(stats["depth_counts"])
        for key in ("chance_reach_min", "opponent_reach_min"):
            if stats[key] is not None:
                reach_ranges[key] = min(reach_ranges[key], float(stats[key]))
        for key in ("chance_reach_max", "opponent_reach_max"):
            if stats[key] is not None:
                reach_ranges[key] = max(reach_ranges[key], float(stats[key]))
        max_residual = max(
            max_residual, float(stats["weighted_regret_residual_max"])
        )
        all_preupdate = all_preupdate and bool(
            stats["has_preupdate_cumulative_regrets"]
        )
        if stats["preupdate_strategy_residual_max"] is not None:
            max_preupdate_strategy_residual = max(
                max_preupdate_strategy_residual,
                float(stats["preupdate_strategy_residual_max"]),
            )
            weighted_update_kl += float(stats["current_to_target_update_kl"]) * int(
                stats["rows"]
            )
        if stats["consensus_regret_std_mean"] is not None:
            labels = int(stats["candidate_labels"])
            weighted_consensus_std += float(
                stats["consensus_regret_std_mean"]
            ) * labels
            weighted_consensus_standard_error += float(
                stats["consensus_regret_standard_error_mean"]
            ) * labels
            consensus_candidate_labels += labels

    candidate_labels = totals["candidate_labels"]
    for key in ("chance_reach_min", "opponent_reach_min"):
        if reach_ranges[key] == float("inf"):
            reach_ranges[key] = None
    for key in ("chance_reach_max", "opponent_reach_max"):
        if reach_ranges[key] == 0.0 and all(
            record[key] is None for record in shard_records
        ):
            reach_ranges[key] = None
    report = {
        "format": "public-belief-cfr-audit-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "accepted",
        "regret_target": next(iter(regret_targets)),
        "instantaneous_regret_schema": next(iter(instantaneous_schemas)),
        "consensus_repeats": next(iter(consensus_repeats)),
        "config": str(Path(args.config).resolve()) if args.canonicalize else None,
        "residual_tolerance": args.residual_tolerance,
        "shards": shard_records,
        "aggregate": {
            **dict(totals),
            "shard_count": len(paths),
            "role_counts": dict(sorted(role_counts.items())),
            "depth_counts": dict(sorted(depth_counts.items())),
            "positive_fraction": totals["positive_labels"] / candidate_labels,
            "negative_fraction": totals["negative_labels"] / candidate_labels,
            "zero_fraction": totals["zero_labels"] / candidate_labels,
            "weighted_regret_residual_max": max_residual,
            "all_shards_have_preupdate_cumulative_regrets": all_preupdate,
            "preupdate_strategy_residual_max": (
                max_preupdate_strategy_residual if all_preupdate else None
            ),
            "current_to_target_update_kl": (
                weighted_update_kl / totals["rows"] if all_preupdate else None
            ),
            "consensus_regret_std_mean": (
                weighted_consensus_std / consensus_candidate_labels
                if consensus_candidate_labels
                else None
            ),
            "consensus_regret_standard_error_mean": (
                weighted_consensus_standard_error / consensus_candidate_labels
                if consensus_candidate_labels
                else None
            ),
            **reach_ranges,
        },
    }
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded, flush=True)


if __name__ == "__main__":
    main()
