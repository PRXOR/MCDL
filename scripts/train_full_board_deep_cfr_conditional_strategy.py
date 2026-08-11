"""Fit the Deep CFR average policy under its actual candidate support."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.rnad_network import RNaDPolicyValueNet
from junqi.game.config import game_config_from_dict
from junqi.train.full_board_deep_cfr import (
    fit_average_strategy_network,
    load_deep_cfr_replay,
)
from scripts.train_full_board_deep_cfr import _save_network


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--validation-every", type=int, default=100)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--gradient-clip", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    source_report = json.loads(
        (run_dir / "report.json").read_text(encoding="utf-8")
    )
    source_iteration = next(
        entry
        for entry in source_report["history"]
        if int(entry["iteration"]) == args.iteration
    )
    validation_games = set(
        int(game) for game in source_iteration["validation_games"]
    )
    if not validation_games:
        raise ValueError("conditional strategy fit needs frozen validation games")
    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = game_config_from_dict(yaml.safe_load(handle)["game"])
    replay = load_deep_cfr_replay(run_dir / "replay_latest.pt")
    all_samples = tuple(
        sample
        for player in (0, 1)
        for sample in replay.strategy[player].snapshot()
    )
    training = tuple(
        sample
        for sample in all_samples
        if sample.source_game_id not in validation_games
    )
    validation = tuple(
        sample
        for sample in all_samples
        if sample.source_game_id in validation_games
    )
    if not training or not validation:
        raise RuntimeError("conditional strategy game split is empty")
    network_kwargs = dict(source_report["network_kwargs"])
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    network = RNaDPolicyValueNet(cfg, **network_kwargs).to(args.device)
    metrics = fit_average_strategy_network(
        network,
        training,
        cfg,
        chance_enumerated=True,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_clip=args.gradient_clip,
        rng=np.random.default_rng(args.seed),
        validation_samples=validation,
        evaluation_interval=args.validation_every,
        patience=args.patience,
        weight_decay=args.weight_decay,
        condition_on_support=True,
    )
    accepted = (
        float(metrics["validation_weighted_conditional_policy_kl"]) <= 0.50
        and float(metrics["validation_weighted_top1_accuracy"]) >= 0.55
    )
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / ("best.pt" if accepted else "rejected.pt")
    _save_network(
        network,
        checkpoint_path,
        network_kwargs=network_kwargs,
        source="support-conditioned full-board Deep CFR strategy replay",
        iteration=args.iteration,
    )
    result = {
        "format": "full-board-deep-cfr-conditional-strategy-v1",
        "status": "ACCEPTED_REPRESENTATION_COMPONENT" if accepted else "REJECTED_REPRESENTATION_COMPONENT",
        "source_run": str(run_dir.resolve()),
        "source_iteration": args.iteration,
        "validation_games": sorted(validation_games),
        "training_rows": len(training),
        "validation_rows": len(validation),
        "metrics": metrics,
        "gates": {
            "maximum_conditional_policy_kl": 0.50,
            "minimum_top1_accuracy": 0.55,
        },
        "checkpoint": str(checkpoint_path.resolve()),
        "gameplay_evaluation_performed": False,
    }
    (output_dir / "report.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
