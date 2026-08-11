"""Average independent one-step R-NaD replicas around one shared anchor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import RNADHyperparameters, RNADLearner


def _state_equal(first, second) -> bool:
    return first.keys() == second.keys() and all(
        torch.equal(first[key], second[key]) for key in first
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Average R-NaD replica deltas")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if len(args.checkpoints) < 2:
        raise ValueError("checkpoint averaging requires at least two replicas")

    anchor = torch.load(args.anchor, map_location="cpu", weights_only=False)
    replicas = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in args.checkpoints
    ]
    for path, replica in zip(args.checkpoints, replicas, strict=True):
        if replica.get("format") != "rnad-v4-stage2":
            raise ValueError(f"not an R-NaD checkpoint: {path}")
        if replica["network_kwargs"] != anchor["network_kwargs"]:
            raise ValueError(f"network architecture mismatch: {path}")
        if not _state_equal(replica["reference_network"], anchor["network"]):
            raise ValueError(f"replica does not use the requested anchor: {path}")
    hyperparameters = replicas[0]["hyperparameters"]
    if any(replica["hyperparameters"] != hyperparameters for replica in replicas):
        raise ValueError("replica hyperparameters do not match")

    averaged = {}
    for key in replicas[0]["network"]:
        tensors = [replica["network"][key] for replica in replicas]
        if tensors[0].is_floating_point():
            averaged[key] = torch.stack(tensors, dim=0).mean(dim=0)
        else:
            if not all(torch.equal(tensors[0], tensor) for tensor in tensors[1:]):
                raise ValueError(f"non-floating network state differs: {key}")
            averaged[key] = tensors[0].clone()

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = game_config_from_dict(yaml.safe_load(handle)["game"])
    learner = RNADLearner(
        cfg,
        **dict(anchor["network_kwargs"]),
        hyperparameters=RNADHyperparameters(**hyperparameters),
        device=args.device,
    )
    learner.network.load_state_dict(averaged)
    learner.target_network.load_state_dict(averaged)
    learner.reference_network.load_state_dict(averaged)
    learner.previous_reference_network.load_state_dict(averaged)
    learner.update_count = 0
    learner.outer_iteration = 0
    learner.reference_alpha = 1.0
    output = Path(args.output)
    learner.save(output)
    record = {
        "format": "rnad-v4-replica-average-v1",
        "anchor": str(Path(args.anchor).resolve()),
        "replicas": [str(Path(path).resolve()) for path in args.checkpoints],
        "output": str(output.resolve()),
        "replica_count": len(replicas),
        "hyperparameters": hyperparameters,
    }
    output.with_suffix(".average.json").write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
