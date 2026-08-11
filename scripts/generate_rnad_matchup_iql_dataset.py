"""Generate sharded model-vs-recovered trajectories for offline IQL."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import torch
import yaml

from junqi.train.rnad_matchup_iql import collect_matchup_shard


DEFAULT_OPPONENT = (
    "recovered_belief_search:depth=1,top_k=4,samples=3,"
    "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,tt_size=50000"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate offline matchup IQL data")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--behavior-checkpoint", required=True)
    parser.add_argument("--gate-checkpoint")
    parser.add_argument("--teacher-mixture-probability", type=float, default=0.0)
    parser.add_argument("--opponent", default=DEFAULT_OPPONENT)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.games <= 0 or args.workers <= 0:
        raise ValueError("games and workers must be positive")
    if not 0.0 <= args.teacher_mixture_probability < 1.0:
        raise ValueError("teacher mixture probability must be in [0, 1)")
    if args.gate_checkpoint and args.teacher_mixture_probability > 0.0:
        raise ValueError("gate and teacher mixture modes are mutually exclusive")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    workers = min(args.workers, args.games)
    chunks = [list(range(index, args.games, workers)) for index in range(workers)]

    summaries = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                collect_matchup_shard,
                config_dict["game"],
                str(Path(args.behavior_checkpoint).resolve()),
                None
                if args.gate_checkpoint is None
                else str(Path(args.gate_checkpoint).resolve()),
                args.opponent,
                chunk,
                str((output_dir / f"part-{worker_index:03d}.npz").resolve()),
                base_seed=args.seed * 1_000_003 + 100_000,
                threshold=threshold,
                bins=bins,
                eagerness_alpha=eagerness_alpha,
                teacher_mixture_probability=args.teacher_mixture_probability,
            )
            for worker_index, chunk in enumerate(chunks)
        ]
        for future in as_completed(futures):
            summary = future.result()
            summaries.append(summary)
            print(json.dumps(summary, sort_keys=True), flush=True)

    summaries.sort(key=lambda row: row["file"])
    aggregate_keys = (
        "games",
        "wins",
        "losses",
        "draws",
        "decisions",
        "steps",
        "combats",
        "teacher_overrides",
        "support_escapes",
    )
    aggregate = {
        key: int(sum(int(row[key]) for row in summaries)) for key in aggregate_keys
    }
    manifest = {
        "format": "rnad-v4-matchup-iql-v1",
        "config": str(Path(args.config).resolve()),
        "behavior_checkpoint": str(Path(args.behavior_checkpoint).resolve()),
        "gate_checkpoint": (
            None
            if args.gate_checkpoint is None
            else str(Path(args.gate_checkpoint).resolve())
        ),
        "behavior": (
            "residual_gate"
            if args.gate_checkpoint
            else (
                "teacher_mixture"
                if args.teacher_mixture_probability > 0.0
                else "backbone"
            )
        ),
        "teacher_mixture_probability": args.teacher_mixture_probability,
        "treatment_action_context": args.teacher_mixture_probability > 0.0,
        "opponent": args.opponent,
        "games_requested": args.games,
        "workers": workers,
        "seed": args.seed,
        "base_seed": args.seed * 1_000_003 + 100_000,
        "deployment_threshold": threshold,
        "deployment_bins": bins,
        "eagerness_alpha": eagerness_alpha,
        "torch_version": torch.__version__,
        "aggregate": aggregate,
        "shards": summaries,
    }
    temporary = output_dir / "manifest.tmp.json"
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(output_dir / "manifest.json")
    print(json.dumps({"summary": aggregate}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
