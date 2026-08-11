"""Freeze phase-restricted OOF thresholds for an action-context FQI ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Retarget action-context FQI gate")
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--minimum-timestep", type=int, required=True)
    parser.add_argument("--gate-fraction", type=float, required=True)
    parser.add_argument("--minimum-votes", type=int, required=True)
    args = parser.parse_args()
    if args.minimum_timestep < 0:
        raise ValueError("minimum timestep must be non-negative")
    if not 0.0 < args.gate_fraction < 1.0:
        raise ValueError("gate fraction must be in (0, 1)")

    source = Path(args.source_dir)
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(source / "gate.pt", map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "rnad-v4-action-context-fqi-v1":
        raise ValueError("source is not an action-context FQI artifact")
    if not 1 <= args.minimum_votes <= int(checkpoint["folds"]):
        raise ValueError("minimum votes out of range")
    predictions = dict(np.load(source / "oof_predictions.npz", allow_pickle=False))
    delta = np.asarray(predictions["delta"], dtype=np.float32)
    fold_ids = np.asarray(predictions["fold_ids"], dtype=np.int64)
    timesteps = np.asarray(predictions["timesteps"], dtype=np.int64)
    eligible = np.asarray(predictions["eligible"], dtype=bool)
    members = []
    selected = np.zeros(len(delta), dtype=bool)
    for record in checkpoint["members"]:
        fold = int(record["fold"])
        pool = (fold_ids == fold) & eligible & (timesteps >= args.minimum_timestep)
        if not np.any(pool):
            raise ValueError(f"fold {fold} has no phase-eligible OOF rows")
        threshold = float(np.quantile(delta[pool], 1.0 - args.gate_fraction))
        selected |= pool & (delta >= threshold)
        updated = dict(record)
        updated["threshold"] = threshold
        updated["threshold_pool_rows"] = int(pool.sum())
        members.append(updated)
    checkpoint["source_artifact"] = str(source.resolve())
    checkpoint["gate_fraction"] = args.gate_fraction
    checkpoint["minimum_votes"] = args.minimum_votes
    checkpoint["minimum_timestep"] = args.minimum_timestep
    checkpoint["members"] = members
    checkpoint["status"] = "requires_independent_holdout"
    checkpoint["discovery_oof_selection"] = {
        "rows": int(selected.sum()),
        "games": int(len(np.unique(predictions["game_ids"][selected]))),
        "treated_rows": int(predictions["treatment"][selected].sum()),
        "selection_fraction_of_phase_eligible": float(
            selected.sum()
            / max((eligible & (timesteps >= args.minimum_timestep)).sum(), 1)
        ),
    }
    torch.save(checkpoint, output / "gate.pt")
    summary = {key: value for key, value in checkpoint.items() if key != "member_states"}
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
