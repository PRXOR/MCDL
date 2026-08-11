"""Promote a frozen action-context gate after an independent holdout pass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote confirmed action-context gate")
    parser.add_argument("--gate-dir", required=True)
    parser.add_argument("--holdout-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    gate_dir = Path(args.gate_dir)
    holdout_dir = Path(args.holdout_dir)
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(gate_dir / "gate.pt", map_location="cpu", weights_only=False)
    holdout = json.loads((holdout_dir / "summary.json").read_text(encoding="utf-8"))
    if checkpoint.get("status") != "requires_independent_holdout":
        raise ValueError("gate is not waiting for independent holdout")
    if holdout.get("status") != "confirmed" or not all(holdout["checks"].values()):
        raise ValueError("independent holdout did not confirm the gate")
    if Path(holdout["gate_checkpoint"]).resolve() != (gate_dir / "gate.pt").resolve():
        raise ValueError("holdout result belongs to a different gate")
    checkpoint["status"] = "holdout_confirmed"
    checkpoint["independent_holdout"] = holdout
    checkpoint["independent_holdout_artifact"] = str(holdout_dir.resolve())
    torch.save(checkpoint, output / "gate.pt")
    summary = {key: value for key, value in checkpoint.items() if key != "member_states"}
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
