"""Compare full-legal and support-conditioned average-strategy fit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.full_board_deep_cfr import (
    evaluate_strategy_network,
    load_deep_cfr_replay,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    iteration = next(
        entry
        for entry in report["history"]
        if int(entry["iteration"]) == args.iteration
    )
    validation_games = set(int(game) for game in iteration["validation_games"])
    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = game_config_from_dict(yaml.safe_load(handle)["game"])
    network = load_rnad_network_checkpoint(
        run_dir / f"iteration_{args.iteration:03d}" / "average_policy.pt",
        cfg,
        device=args.device,
    )
    replay = load_deep_cfr_replay(run_dir / "replay_latest.pt")
    samples = tuple(
        sample
        for player in (0, 1)
        for sample in replay.strategy[player].snapshot()
        if sample.source_game_id in validation_games
    )
    metrics = evaluate_strategy_network(
        network,
        samples,
        cfg,
        chance_enumerated=True,
        batch_size=args.batch_size,
    )
    result = {
        "format": "full-board-deep-cfr-strategy-support-audit-v1",
        "run_dir": str(run_dir.resolve()),
        "iteration": args.iteration,
        "validation_games": sorted(validation_games),
        "metrics": metrics,
        "conditional_contract_improves_kl": (
            metrics["weighted_conditional_policy_kl"]
            < metrics["weighted_policy_kl"]
        ),
        "parameters_changed": False,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
