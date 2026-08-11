"""Conservative anchored PPO against a fixed scripted or checkpoint policy."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import RNADHyperparameters, RNADLearner
from junqi.train.rnad_teacher_ppo import (
    collect_teacher_ppo_chunk,
    train_anchored_teacher_ppo,
)


DEFAULT_TEACHER = (
    "recovered_belief_search:depth=1,top_k=4,samples=3,"
    "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,tt_size=50000"
)


def _sync_networks(learner: RNADLearner) -> None:
    for frozen in (
        learner.target_network,
        learner.reference_network,
        learner.previous_reference_network,
    ):
        frozen.load_state_dict(learner.network.state_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description="Anchored R-NaD teacher PPO")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--teacher", default=DEFAULT_TEACHER)
    parser.add_argument("--opponent-checkpoint", default=None)
    parser.add_argument(
        "--opponent-policy-mode",
        choices=("discrete", "budgeted", "thresholded", "continuous"),
        default="budgeted",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--rollout-games", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--clip-epsilon", type=float, default=0.1)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--entropy-coefficient", type=float, default=0.001)
    parser.add_argument("--anchor-kl-coefficient", type=float, default=0.1)
    parser.add_argument("--target-behavior-kl", type=float, default=0.02)
    parser.add_argument(
        "--max-deployment-support-change", type=float, default=0.02
    )
    parser.add_argument(
        "--deployment-audit-mode",
        choices=("continuous", "thresholded", "budgeted", "discrete"),
        default=None,
    )
    parser.add_argument("--max-deployment-forward-kl", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=1.0)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--eagerness-alpha", type=float, default=2.0)
    parser.add_argument(
        "--policy-mode",
        choices=("discrete", "budgeted", "thresholded", "continuous"),
        default="discrete",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.updates <= 0 or args.rollout_games <= 0 or args.workers <= 0:
        raise ValueError("updates, rollout games, and workers must be positive")
    if not 0.0 <= args.max_deployment_support_change <= 1.0:
        raise ValueError("max deployment support change must be in [0, 1]")
    if (
        args.max_deployment_forward_kl is not None
        and args.max_deployment_forward_kl < 0.0
    ):
        raise ValueError("max deployment forward KL cannot be negative")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment = config_dict.get("deployment", {})
    deployment_threshold = float(
        deployment.get("probability_threshold", 0.03)
    )
    deployment_bins = int(deployment.get("probability_bins", 16))
    checkpoint = torch.load(
        args.init_checkpoint, map_location="cpu", weights_only=False
    )
    network_kwargs = dict(checkpoint["network_kwargs"])
    rnad_cfg = config_dict.get("rnad", {})
    learner = RNADLearner(
        cfg,
        **network_kwargs,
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
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    opponent_checkpoint = (
        str(Path(args.opponent_checkpoint).resolve())
        if args.opponent_checkpoint is not None
        else None
    )
    teacher_name = None if opponent_checkpoint is not None else args.teacher
    run_config = {
        "format": (
            "rnad-v4-frozen-policy-attacker-ppo"
            if opponent_checkpoint is not None
            else "rnad-v4-anchored-teacher-ppo"
        ),
        "config": str(Path(args.config).resolve()),
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()),
        "teacher": teacher_name,
        "opponent_checkpoint": opponent_checkpoint,
        "opponent_policy_mode": args.opponent_policy_mode,
        "network": network_kwargs,
        "updates": args.updates,
        "rollout_games": args.rollout_games,
        "workers": args.workers,
        "learning_rate": args.learning_rate,
        "clip_epsilon": args.clip_epsilon,
        "value_coefficient": args.value_coefficient,
        "entropy_coefficient": args.entropy_coefficient,
        "anchor_kl_coefficient": args.anchor_kl_coefficient,
        "target_behavior_kl": args.target_behavior_kl,
        "max_deployment_support_change": args.max_deployment_support_change,
        "deployment_audit_mode": args.deployment_audit_mode,
        "max_deployment_forward_kl": args.max_deployment_forward_kl,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "seed": args.seed,
        "deployment_threshold": deployment_threshold,
        "deployment_bins": deployment_bins,
        "policy_mode": args.policy_mode,
        "rnad_hyperparameters": asdict(learner.hyperparameters),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True), encoding="utf-8"
    )
    metrics_path = output_dir / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for update in range(1, args.updates + 1):
            _sync_networks(learner)
            behavior_checkpoint = output_dir / "behavior.pt"
            learner.save(behavior_checkpoint)
            workers = min(args.workers, args.rollout_games)
            chunks = [
                list(range(index, args.rollout_games, workers))
                for index in range(workers)
            ]
            trajectories = []
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(
                        collect_teacher_ppo_chunk,
                        config_dict["game"],
                        str(behavior_checkpoint.resolve()),
                        teacher_name,
                        chunk,
                        base_seed=args.seed * 1_000_000 + update * 100_000,
                        worker_index=worker_index,
                        eagerness_alpha=args.eagerness_alpha,
                        deployment_threshold=deployment_threshold,
                        deployment_bins=deployment_bins,
                        deployment_mode=args.policy_mode,
                        opponent_checkpoint=opponent_checkpoint,
                        opponent_policy_mode=args.opponent_policy_mode,
                    )
                    for worker_index, chunk in enumerate(chunks)
                ]
                for future in as_completed(futures):
                    trajectories.extend(future.result())
            behavior_network_state = copy.deepcopy(learner.network.state_dict())
            behavior_optimizer_state = copy.deepcopy(optimizer.state_dict())
            stats = train_anchored_teacher_ppo(
                learner.network,
                anchor,
                optimizer,
                trajectories,
                cfg=cfg,
                device=args.device,
                epochs=args.ppo_epochs,
                minibatch_size=args.minibatch_size,
                clip_epsilon=args.clip_epsilon,
                value_coefficient=args.value_coefficient,
                entropy_coefficient=args.entropy_coefficient,
                anchor_kl_coefficient=args.anchor_kl_coefficient,
                target_behavior_kl=args.target_behavior_kl,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                gradient_clip=args.gradient_clip,
                deployment_threshold=deployment_threshold,
                deployment_bins=deployment_bins,
                seed=args.seed * 1_000_000 + update,
                deployment_mode=args.policy_mode,
                deployment_audit_mode=args.deployment_audit_mode,
            )
            audited_support_change = float(
                stats.get(
                    "deployment_support_change",
                    stats["deployment_support_change"],
                )
            )
            audited_forward_kl = float(stats.get("deployment_forward_kl", 0.0))
            accepted_update = (
                audited_support_change <= args.max_deployment_support_change
                and (
                    args.target_behavior_kl <= 0.0
                    or stats["behavior_kl"] <= args.target_behavior_kl
                )
                and (
                    args.max_deployment_forward_kl is None
                    or audited_forward_kl <= args.max_deployment_forward_kl
                )
            )
            record = {
                "update": update,
                "accepted_update": accepted_update,
                **stats,
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            _sync_networks(learner)
            if accepted_update:
                learner.save(output_dir / f"update_{update:04d}.pt")
            else:
                learner.save(output_dir / f"rejected_update_{update:04d}.pt")
                learner.network.load_state_dict(behavior_network_state)
                optimizer.load_state_dict(behavior_optimizer_state)
                _sync_networks(learner)
    _sync_networks(learner)
    learner.save(output_dir / "latest.pt")


if __name__ == "__main__":
    main()
