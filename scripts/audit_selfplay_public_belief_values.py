"""Audit terminal self-play sibling values before any model sees them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.sibling_value import (
    audit_terminal_selfplay_action_return_dataset,
    audit_terminal_selfplay_sibling_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit terminal self-play values")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    eagerness_alpha = float(
        config_dict.get("deployment", {}).get("eagerness_alpha", 2.0)
    )
    with np.load(args.dataset, allow_pickle=False) as source:
        data = {name: source[name] for name in source.files}
    schema = str(np.asarray(data["target_schema"]).item())
    audit = (
        audit_terminal_selfplay_action_return_dataset
        if schema == "terminal_selfplay_public_belief_action_return_v1"
        else audit_terminal_selfplay_sibling_dataset
    )
    report = audit(data, cfg, eagerness_alpha=eagerness_alpha)
    report.update(
        {
            "dataset": str(Path(args.dataset).resolve()),
            "config": str(Path(args.config).resolve()),
        }
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
