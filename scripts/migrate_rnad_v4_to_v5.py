"""Create an initialization-only v5 checkpoint from a compatible v4 network."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.rnad_network import (
    RNaDPolicyValueNet,
    migrate_v4_network_state_to_v5,
)
from junqi.game import encoding
from junqi.game.config import game_config_from_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate R-NaD belief v4 to v5")
    parser.add_argument("--input", required=True)
    parser.add_argument("--v4-config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--v5-config", default="configs/junqi_full_belief_v5_rnad.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.v4_config, "r", encoding="utf-8") as handle:
        cfg4 = game_config_from_dict(yaml.safe_load(handle)["game"])
    with open(args.v5_config, "r", encoding="utf-8") as handle:
        cfg5 = game_config_from_dict(yaml.safe_load(handle)["game"])
    if cfg4.belief_version != 4 or cfg5.belief_version != 5:
        raise ValueError("migration requires belief-v4 and belief-v5 configs")
    checkpoint_path = Path(args.input).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "rnad-v4-stage2":
        raise ValueError("migration input is not an R-NaD v4 stage2 checkpoint")
    kwargs = dict(checkpoint.get("network_kwargs", {}))
    state_names = (
        "network",
        "target_network",
        "reference_network",
        "previous_reference_network",
    )
    if "network" not in checkpoint:
        raise ValueError("migration input has no deployable network")
    migrated_states = {
        name: migrate_v4_network_state_to_v5(checkpoint[name])
        for name in state_names
        if name in checkpoint
    }

    torch.manual_seed(args.seed)
    old_network = RNaDPolicyValueNet(cfg4, **kwargs).eval()
    old_network.load_state_dict(checkpoint["network"])
    new_network = RNaDPolicyValueNet(cfg5, **kwargs).eval()
    new_network.load_state_dict(migrated_states["network"])
    old_observation = torch.randn(3, encoding.obs_size(cfg4))
    old_planes = old_observation.reshape(3, *encoding.obs_shape(cfg4))
    new_planes = torch.zeros(3, *encoding.obs_shape(cfg5))
    insertion = 2 * encoding.NUM_PIECE_TYPES
    new_planes[:, :insertion] = old_planes[:, :insertion]
    new_planes[:, insertion] = torch.randn_like(new_planes[:, insertion])
    new_planes[:, insertion + 1 :] = old_planes[:, insertion:]
    with torch.no_grad():
        old_output = old_network(old_observation)
        new_output = new_network(new_planes.reshape(3, -1))
    differences = {
        name: float((getattr(old_output, name) - getattr(new_output, name)).abs().max())
        for name in (
            "source_logits",
            "destination_logits",
            "value",
            "destination_values",
        )
    }
    maximum_difference = max(differences.values())
    if maximum_difference > 1.0e-5:
        raise RuntimeError(
            "v4-to-v5 migration did not preserve network outputs: "
            f"{differences}"
        )

    migrated = dict(checkpoint)
    migrated.update(migrated_states)
    migrated.pop("optimizer", None)
    migrated.update(
        {
            "format": "rnad-v5-stage2",
            "belief_version": 5,
            "initialization_only": True,
            "migrated_from": str(checkpoint_path),
            "migration_contract": "insert_zero_revealed_commander_channel_v1",
            "migration_max_abs_difference": maximum_difference,
        }
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(migrated, output)
    report = {
        "format": "rnad-v4-to-v5-migration-audit-v1",
        "status": "accepted",
        "input": str(checkpoint_path),
        "output": str(output.resolve()),
        "old_observation_channels": encoding.num_obs_channels(cfg4),
        "new_observation_channels": encoding.num_obs_channels(cfg5),
        "inserted_channel": insertion,
        "output_max_abs_differences": differences,
        "maximum_abs_difference": maximum_difference,
        "initialization_only": True,
    }
    report_path = output.with_suffix(".migration.json")
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"saved={output} report={report_path} "
        f"max_abs_difference={maximum_difference:.3e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
