"""Retarget a trained binary FQI ensemble to a preregistered OOF tail fraction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Retarget binary FQI gate thresholds")
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--gate-fraction", type=float, required=True)
    parser.add_argument("--minimum-votes", type=int, required=True)
    args = parser.parse_args()
    if not 0.0 < args.gate_fraction < 1.0:
        raise ValueError("gate fraction must be in (0, 1)")
    source = Path(args.source_dir)
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(source / "gate.pt", map_location="cpu", weights_only=False)
    predictions = dict(np.load(source / "oof_predictions.npz", allow_pickle=False))
    if checkpoint.get("format") != "rnad-v4-binary-treatment-fqi-v1":
        raise ValueError("source is not a binary treatment FQI artifact")
    if not 1 <= args.minimum_votes <= int(checkpoint["folds"]):
        raise ValueError("minimum votes out of range")
    delta = np.asarray(predictions["delta"], dtype=np.float32)
    fold_ids = np.asarray(predictions["fold_ids"], dtype=np.int64)
    members = []
    for record in checkpoint["members"]:
        fold = int(record["fold"])
        updated = dict(record)
        updated["threshold"] = float(
            np.quantile(delta[fold_ids == fold], 1.0 - args.gate_fraction)
        )
        members.append(updated)
    fraction_record = next(
        record
        for record in checkpoint["oof"]["fractions"]
        if np.isclose(record["fraction"], args.gate_fraction)
    )
    checkpoint["source_artifact"] = str(source.resolve())
    checkpoint["gate_fraction"] = args.gate_fraction
    checkpoint["minimum_votes"] = args.minimum_votes
    checkpoint["members"] = members
    checkpoint["status"] = (
        "qualified_for_gameplay_screen"
        if fraction_record["cluster_bootstrap_lower95"] > 0.0
        else "rejected_offline"
    )
    torch.save(checkpoint, output / "gate.pt")
    summary = {key: value for key, value in checkpoint.items() if key != "member_states"}
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

