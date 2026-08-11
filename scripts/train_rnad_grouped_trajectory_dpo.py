"""Train one conservative trajectory-DPO update from grouped R-NaD rollouts."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import RNADHyperparameters, RNADLearner
from junqi.train.rnad_teacher_ppo import evaluate_grouped_teacher_policy_shift
from junqi.train.rnad_trajectory_dpo import train_grouped_trajectory_dpo
from scripts.train_rnad_teacher_grpo import (
    _interpolate_network_state,
    _load_rollouts,
    _sync_networks,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grouped trajectory DPO")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--rollout-dataset", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--policy-mode", default="budgeted")
    parser.add_argument("--pair-minibatch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5.0e-8)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--anchor-kl-coefficient", type=float, default=0.1)
    parser.add_argument("--target-behavior-kl", type=float, default=0.005)
    parser.add_argument("--max-deployment-support-change", type=float, default=0.005)
    parser.add_argument("--trust-region-backtracks", type=int, default=8)
    parser.add_argument("--backtrack-factor", type=float, default=0.5)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.policy_mode not in {
        "anchored_budgeted",
        "budgeted",
        "thresholded",
        "continuous",
    }:
        raise ValueError("trajectory DPO requires a directly differentiable policy mode")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    checkpoint = torch.load(
        Path(args.init_checkpoint), map_location="cpu", weights_only=False
    )
    rnad_cfg = config_dict.get("rnad", {})
    learner = RNADLearner(
        cfg,
        **dict(checkpoint["network_kwargs"]),
        hyperparameters=RNADHyperparameters(
            learning_rate=float(rnad_cfg.get("learning_rate", 7.0e-6)),
            target_tau=float(rnad_cfg.get("target_tau", 1.0)),
            neurd_clip=float(rnad_cfg.get("neurd_clip", 200.0)),
        ),
        device=args.device,
    )
    learner.network.load_state_dict(checkpoint["network"])
    _sync_networks(learner)
    anchor = copy.deepcopy(learner.network).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        learner.network.parameters(), lr=args.learning_rate, weight_decay=1.0e-5
    )
    trajectories = _load_rollouts(args.rollout_dataset)
    behavior_state = copy.deepcopy(learner.network.state_dict())
    stats = train_grouped_trajectory_dpo(
        learner.network,
        anchor,
        optimizer,
        trajectories,
        cfg=cfg,
        device=args.device,
        pair_minibatch_size=args.pair_minibatch_size,
        beta=args.beta,
        anchor_kl_coefficient=args.anchor_kl_coefficient,
        gradient_clip=args.gradient_clip,
        deployment_mode=args.policy_mode,
        deployment_threshold=threshold,
        deployment_bins=bins,
        seed=args.seed,
    )
    proposed_state = copy.deepcopy(learner.network.state_dict())

    def diagnose():
        return evaluate_grouped_teacher_policy_shift(
            learner.network,
            anchor,
            trajectories,
            cfg=cfg,
            device=args.device,
            minibatch_size=512,
            clip_epsilon=0.1,
            deployment_threshold=threshold,
            deployment_bins=bins,
            deployment_mode=args.policy_mode,
        )

    stats.update(diagnose())

    def accepted():
        return bool(
            stats["behavior_kl"] <= args.target_behavior_kl
            and stats["deployment_support_change"]
            <= args.max_deployment_support_change
        )

    line_search_scale = 1.0
    backtracks = 0
    for backtrack in range(1, args.trust_region_backtracks + 1):
        if accepted():
            break
        line_search_scale = args.backtrack_factor**backtrack
        learner.network.load_state_dict(
            _interpolate_network_state(
                behavior_state, proposed_state, line_search_scale
            )
        )
        stats.update(diagnose())
        backtracks = backtrack
    is_accepted = accepted()
    stats["line_search_scale"] = line_search_scale
    stats["line_search_backtracks"] = float(backtracks)
    stats["accepted_update"] = is_accepted
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "format": "rnad-v4-grouped-trajectory-dpo-v1",
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()),
        "rollout_dataset": str(Path(args.rollout_dataset).resolve()),
        "policy_mode": args.policy_mode,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "anchor_kl_coefficient": args.anchor_kl_coefficient,
        "seed": args.seed,
        **stats,
    }
    (output_dir / "metrics.jsonl").write_text(
        json.dumps(record, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, sort_keys=True), flush=True)
    _sync_networks(learner)
    learner.save(
        output_dir / ("candidate.pt" if is_accepted else "rejected.pt")
    )


if __name__ == "__main__":
    main()
