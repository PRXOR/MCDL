"""Grouped outcome-relative policy optimization against corrected search."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import RNADHyperparameters, RNADLearner
from junqi.train.rnad_teacher_ppo import (
    TeacherPPOTrajectory,
    collect_grouped_teacher_chunk,
    evaluate_grouped_teacher_policy_shift,
    train_grouped_teacher_grpo,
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


def _interpolate_network_state(before, proposed, scale: float):
    state = {}
    for name, before_value in before.items():
        proposed_value = proposed[name]
        if torch.is_floating_point(before_value):
            state[name] = before_value + scale * (proposed_value - before_value)
        else:
            state[name] = proposed_value.clone()
    return state


def _save_rollouts(path: Path, trajectories) -> None:
    lengths = np.asarray([len(t.actions) for t in trajectories], dtype=np.int32)
    support_presence = [t.deployment_supports is not None for t in trajectories]
    if any(support_presence) and not all(support_presence):
        raise ValueError("cannot save a mixed rollout support contract")
    payload = {
        "episode_lengths": lengths,
        "group_id": np.asarray([t.group_id for t in trajectories], dtype=np.int32),
        "outcome": np.asarray([t.outcome for t in trajectories], dtype=np.float32),
        "model_player": np.asarray(
            [t.model_player for t in trajectories], dtype=np.int8
        ),
        "game_length": np.asarray([t.length for t in trajectories], dtype=np.int32),
        "combats": np.asarray([t.combats for t in trajectories], dtype=np.int32),
        "observations": np.concatenate([t.observations for t in trajectories]),
        "legal_masks": np.concatenate([t.legal_masks for t in trajectories]),
        "actions": np.concatenate([t.actions for t in trajectories]),
        "behavior_log_probs": np.concatenate(
            [t.behavior_log_probs for t in trajectories]
        ),
        "behavior_values": np.concatenate(
            [t.behavior_values for t in trajectories]
        ),
    }
    if all(support_presence):
        payload["deployment_supports"] = np.concatenate(
            [np.asarray(t.deployment_supports, dtype=bool) for t in trajectories]
        )
    np.savez_compressed(path, **payload)


def _load_rollouts(path: str | Path) -> list[TeacherPPOTrajectory]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name]) for name in data.files}
    lengths = np.asarray(arrays["episode_lengths"], dtype=np.int64)
    trajectories = []
    offset = 0
    for index, length in enumerate(lengths):
        end = offset + int(length)
        trajectories.append(
            TeacherPPOTrajectory(
                observations=arrays["observations"][offset:end],
                legal_masks=np.asarray(
                    arrays["legal_masks"][offset:end], dtype=bool
                ),
                actions=np.asarray(
                    arrays["actions"][offset:end], dtype=np.int64
                ),
                behavior_log_probs=np.asarray(
                    arrays["behavior_log_probs"][offset:end], dtype=np.float32
                ),
                behavior_values=np.asarray(
                    arrays["behavior_values"][offset:end], dtype=np.float32
                ),
                outcome=float(arrays["outcome"][index]),
                model_player=int(arrays["model_player"][index]),
                length=int(arrays["game_length"][index]),
                combats=int(arrays["combats"][index]),
                group_id=int(arrays["group_id"][index]),
                deployment_supports=(
                    np.asarray(arrays["deployment_supports"][offset:end], dtype=bool)
                    if "deployment_supports" in arrays
                    else None
                ),
            )
        )
        offset = end
    if offset != len(arrays["actions"]):
        raise ValueError("grouped rollout episode lengths do not cover all actions")
    return trajectories


def main() -> None:
    parser = argparse.ArgumentParser(description="Grouped teacher GRPO")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--teacher", default=DEFAULT_TEACHER)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--rollout-dataset", default=None)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--rollout-groups", type=int, default=32)
    parser.add_argument("--replicas-per-group", type=int, default=4)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--grpo-epochs", type=int, default=1)
    parser.add_argument("--sequential-minibatch-updates", action="store_true")
    parser.add_argument(
        "--advantage-mode",
        choices=("group_outcome", "group_value"),
        default="group_outcome",
    )
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw")
    parser.add_argument("--learning-rate", type=float, default=1.0e-7)
    parser.add_argument("--clip-epsilon", type=float, default=0.1)
    parser.add_argument("--entropy-coefficient", type=float, default=0.0)
    parser.add_argument("--anchor-kl-coefficient", type=float, default=1.0)
    parser.add_argument("--target-behavior-kl", type=float, default=0.01)
    parser.add_argument("--max-deployment-support-change", type=float, default=0.02)
    parser.add_argument("--trust-region-backtracks", type=int, default=6)
    parser.add_argument("--backtrack-factor", type=float, default=0.5)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--eagerness-alpha", type=float, default=2.0)
    parser.add_argument(
        "--policy-mode",
        choices=(
            "discrete",
            "anchored_budgeted",
            "budgeted",
            "thresholded",
            "continuous",
        ),
        default="discrete",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=900)
    args = parser.parse_args()
    if (
        args.updates <= 0
        or args.rollout_groups <= 0
        or args.replicas_per_group < 2
        or args.workers <= 0
    ):
        raise ValueError("updates/groups/workers must be positive and replicas >= 2")
    if args.learning_rate <= 0.0 or args.grpo_epochs <= 0:
        raise ValueError("learning rate and GRPO epochs must be positive")
    if not 0.0 <= args.max_deployment_support_change <= 1.0:
        raise ValueError("max deployment support change must be in [0, 1]")
    if args.trust_region_backtracks < 0 or not 0.0 < args.backtrack_factor < 1.0:
        raise ValueError("backtracks must be non-negative and factor must be in (0, 1)")
    if args.rollout_dataset and args.updates != 1:
        raise ValueError("rollout replay currently requires exactly one update")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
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
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            learner.network.parameters(), lr=args.learning_rate, weight_decay=1.0e-5
        )
    else:
        optimizer = torch.optim.SGD(
            learner.network.parameters(), lr=args.learning_rate, weight_decay=1.0e-5
        )
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "format": "rnad-v4-grouped-teacher-grpo-v1",
        "config": str(Path(args.config).resolve()),
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()),
        "teacher": args.teacher,
        "rollout_dataset": (
            str(Path(args.rollout_dataset).resolve())
            if args.rollout_dataset
            else None
        ),
        "network": network_kwargs,
        "updates": args.updates,
        "rollout_groups": args.rollout_groups,
        "replicas_per_group": args.replicas_per_group,
        "rollout_games_per_update": args.rollout_groups * args.replicas_per_group,
        "workers": args.workers,
        "grpo_epochs": args.grpo_epochs,
        "advantage_mode": args.advantage_mode,
        "single_optimizer_step": not args.sequential_minibatch_updates,
        "minibatch_size": args.minibatch_size,
        "optimizer": args.optimizer,
        "learning_rate": args.learning_rate,
        "clip_epsilon": args.clip_epsilon,
        "entropy_coefficient": args.entropy_coefficient,
        "anchor_kl_coefficient": args.anchor_kl_coefficient,
        "target_behavior_kl": args.target_behavior_kl,
        "max_deployment_support_change": args.max_deployment_support_change,
        "trust_region_backtracks": args.trust_region_backtracks,
        "backtrack_factor": args.backtrack_factor,
        "gradient_clip": args.gradient_clip,
        "seed": args.seed,
        "deployment_threshold": threshold,
        "deployment_bins": bins,
        "policy_mode": args.policy_mode,
        "rnad_hyperparameters": asdict(learner.hyperparameters),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True), encoding="utf-8"
    )

    with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file:
        for update in range(1, args.updates + 1):
            _sync_networks(learner)
            if args.rollout_dataset:
                trajectories = _load_rollouts(args.rollout_dataset)
            else:
                behavior_checkpoint = output_dir / f"behavior_{update:04d}.pt"
                learner.save(behavior_checkpoint)
                worker_count = min(args.workers, args.rollout_groups)
                chunks = [
                    list(range(index, args.rollout_groups, worker_count))
                    for index in range(worker_count)
                ]
                trajectories = []
                with ProcessPoolExecutor(max_workers=worker_count) as executor:
                    futures = [
                        executor.submit(
                            collect_grouped_teacher_chunk,
                            config_dict["game"],
                            str(behavior_checkpoint.resolve()),
                            args.teacher,
                            chunk,
                            replicas_per_group=args.replicas_per_group,
                            base_seed=args.seed * 1_000_000 + update * 100_000,
                            worker_index=worker_index,
                            eagerness_alpha=args.eagerness_alpha,
                            deployment_threshold=threshold,
                            deployment_bins=bins,
                            deployment_mode=args.policy_mode,
                            support_checkpoint=(
                                str(Path(args.init_checkpoint).resolve())
                                if args.policy_mode == "anchored_budgeted"
                                else None
                            ),
                        )
                        for worker_index, chunk in enumerate(chunks)
                    ]
                    for future in as_completed(futures):
                        trajectories.extend(future.result())
                trajectories.sort(
                    key=lambda trajectory: (trajectory.group_id, trajectory.length)
                )
                _save_rollouts(
                    output_dir / f"rollouts_{update:04d}.npz", trajectories
                )
            behavior_state = copy.deepcopy(learner.network.state_dict())
            optimizer_state = copy.deepcopy(optimizer.state_dict())
            stats = train_grouped_teacher_grpo(
                learner.network,
                anchor,
                optimizer,
                trajectories,
                cfg=cfg,
                device=args.device,
                epochs=args.grpo_epochs,
                minibatch_size=args.minibatch_size,
                clip_epsilon=args.clip_epsilon,
                entropy_coefficient=args.entropy_coefficient,
                anchor_kl_coefficient=args.anchor_kl_coefficient,
                target_behavior_kl=args.target_behavior_kl,
                gradient_clip=args.gradient_clip,
                deployment_threshold=threshold,
                deployment_bins=bins,
                seed=args.seed * 1_000_000 + update,
                deployment_mode=args.policy_mode,
                single_optimizer_step=not args.sequential_minibatch_updates,
                advantage_mode=args.advantage_mode,
            )
            proposed_state = copy.deepcopy(learner.network.state_dict())

            def within_trust_region() -> bool:
                return bool(
                    stats["mixed_outcome_groups"] > 0.0
                    and stats["deployment_support_change"]
                    <= args.max_deployment_support_change
                    and (
                        args.target_behavior_kl <= 0.0
                        or stats["behavior_kl"] <= args.target_behavior_kl
                    )
                )

            accepted = within_trust_region()
            line_search_scale = 1.0
            line_search_backtracks = 0
            if not accepted and stats["mixed_outcome_groups"] > 0.0:
                for backtrack in range(1, args.trust_region_backtracks + 1):
                    line_search_scale = args.backtrack_factor**backtrack
                    learner.network.load_state_dict(
                        _interpolate_network_state(
                            behavior_state, proposed_state, line_search_scale
                        )
                    )
                    stats.update(
                        evaluate_grouped_teacher_policy_shift(
                            learner.network,
                            anchor,
                            trajectories,
                            cfg=cfg,
                            device=args.device,
                            minibatch_size=args.minibatch_size,
                            clip_epsilon=args.clip_epsilon,
                            deployment_threshold=threshold,
                            deployment_bins=bins,
                            deployment_mode=args.policy_mode,
                        )
                    )
                    line_search_backtracks = backtrack
                    accepted = within_trust_region()
                    if accepted:
                        break
            stats["line_search_scale"] = float(line_search_scale)
            stats["line_search_backtracks"] = float(line_search_backtracks)
            record = {"update": update, "accepted_update": accepted, **stats}
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            _sync_networks(learner)
            destination = output_dir / (
                f"update_{update:04d}.pt" if accepted else f"rejected_update_{update:04d}.pt"
            )
            learner.save(destination)
            if not accepted:
                learner.network.load_state_dict(behavior_state)
                optimizer.load_state_dict(optimizer_state)
                _sync_networks(learner)
    learner.save(output_dir / "latest.pt")


if __name__ == "__main__":
    main()
