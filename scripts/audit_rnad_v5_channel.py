"""Audit whether a belief-v5 checkpoint learned the inserted observation channel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def _state(checkpoint: dict, name: str) -> torch.Tensor:
    network = checkpoint.get("network")
    if not isinstance(network, dict) or name not in network:
        raise ValueError(f"checkpoint has no network tensor {name}")
    return network[name].detach().cpu().float()


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the R-NaD v5 inserted channel")
    parser.add_argument("--initialization", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    initialization_path = Path(args.initialization).resolve()
    candidate_path = Path(args.candidate).resolve()
    initialization = torch.load(
        initialization_path, map_location="cpu", weights_only=False
    )
    candidate = torch.load(candidate_path, map_location="cpu", weights_only=False)
    for name, checkpoint in (
        ("initialization", initialization),
        ("candidate", candidate),
    ):
        if checkpoint.get("format") != "rnad-v5-stage2":
            raise ValueError(f"{name} is not an R-NaD v5 checkpoint")
        if int(checkpoint.get("belief_version", -1)) != 5:
            raise ValueError(f"{name} has the wrong belief version")

    added_name = "torso.stem.0.added.weight"
    legacy_name = "torso.stem.0.legacy.weight"
    initial_added = _state(initialization, added_name)
    candidate_added = _state(candidate, added_name)
    initial_legacy = _state(initialization, legacy_name)
    candidate_legacy = _state(candidate, legacy_name)
    if bool((initial_added != 0.0).any()):
        raise ValueError("v5 initialization inserted channel is not exactly zero")
    added_delta = candidate_added - initial_added
    legacy_delta = candidate_legacy - initial_legacy
    report = {
        "format": "rnad-v5-channel-audit-v1",
        "status": "accepted" if float(torch.linalg.vector_norm(added_delta)) > 0.0 else "rejected",
        "initialization": str(initialization_path),
        "candidate": str(candidate_path),
        "initial_added_l2": float(torch.linalg.vector_norm(initial_added)),
        "candidate_added_l2": float(torch.linalg.vector_norm(candidate_added)),
        "added_delta_l2": float(torch.linalg.vector_norm(added_delta)),
        "added_delta_abs_max": float(added_delta.abs().max()),
        "legacy_delta_l2": float(torch.linalg.vector_norm(legacy_delta)),
        "candidate_update_count": int(candidate.get("update_count", -1)),
        "candidate_outer_iteration": int(candidate.get("outer_iteration", -1)),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
