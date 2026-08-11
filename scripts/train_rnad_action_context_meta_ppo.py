"""Train an on-policy binary controller over student/recovered candidates."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.game.config import game_config_from_dict
from junqi.train.action_context_ppo import (
    ActionContextMetaController,
    collect_meta_controller_chunk,
    save_meta_controller_checkpoint,
    train_meta_controller_ppo,
)


DEFAULT_OPPONENT = (
    "recovered_belief_search:depth=1,top_k=4,samples=3,"
    "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,tt_size=50000"
)


def _save_rollouts(path: Path, trajectories) -> None:
    nonempty = [trajectory for trajectory in trajectories if trajectory.length > 0]
    if not nonempty:
        raise ValueError("cannot save empty meta-controller rollouts")
    np.savez_compressed(
        path,
        features=np.concatenate([t.features for t in nonempty]),
        student_actions=np.concatenate([t.student_actions for t in nonempty]),
        teacher_actions=np.concatenate([t.teacher_actions for t in nonempty]),
        context=np.concatenate([t.context for t in nonempty]),
        treatments=np.concatenate([t.treatments for t in nonempty]),
        behavior_teacher_probabilities=np.concatenate(
            [t.behavior_teacher_probabilities for t in nonempty]
        ),
        behavior_values=np.concatenate([t.behavior_values for t in nonempty]),
        episode_lengths=np.asarray([t.length for t in trajectories], dtype=np.int32),
        outcomes=np.asarray([t.outcome for t in trajectories], dtype=np.float32),
        game_ids=np.asarray([t.game_id for t in trajectories], dtype=np.int64),
        model_players=np.asarray(
            [t.model_player for t in trajectories], dtype=np.int8
        ),
        env_steps=np.asarray([t.env_steps for t in trajectories], dtype=np.int32),
        combats=np.asarray([t.combats for t in trajectories], dtype=np.int32),
        phase_bypasses=np.asarray(
            [t.phase_bypasses for t in trajectories], dtype=np.int32
        ),
        teacher_unavailable=np.asarray(
            [t.teacher_unavailable for t in trajectories], dtype=np.int32
        ),
        same_candidates=np.asarray(
            [t.same_candidates for t in trajectories], dtype=np.int32
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Action-context meta-controller PPO")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--opponent", default=DEFAULT_OPPONENT)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--games-per-update", type=int, default=256)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--clip-epsilon", type=float, default=0.1)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--target-behavior-kl", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--initial-teacher-probability", type=float, default=0.1)
    parser.add_argument("--minimum-timestep", type=int, default=5)
    parser.add_argument("--timestep-scale", type=float, default=75.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=970)
    args = parser.parse_args()
    if args.updates <= 0 or args.games_per_update < 100 or args.workers <= 0:
        raise ValueError("updates/workers must be positive and each update needs 100 games")
    if args.ppo_epochs <= 0 or args.minibatch_size <= 0:
        raise ValueError("PPO epochs and minibatch size must be positive")
    if args.minimum_timestep < 0:
        raise ValueError("minimum timestep must be non-negative")
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    backbone_metadata = torch.load(
        args.backbone_checkpoint, map_location="cpu", weights_only=False
    )
    backbone_kwargs = backbone_metadata["network_kwargs"]
    input_channels = int(
        backbone_kwargs.get("hidden_channels", backbone_kwargs.get("channels"))
    )
    network_kwargs = {
        "input_channels": input_channels,
        "hidden_channels": args.hidden_channels,
        "blocks": args.blocks,
        "initial_teacher_probability": args.initial_teacher_probability,
    }
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    controller = ActionContextMetaController(cfg, **network_kwargs).to(device)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    metadata = {
        "format": "rnad-v4-action-context-meta-ppo-v1",
        "status": "on_policy_training",
        "config": str(Path(args.config).resolve()),
        "backbone_checkpoint": str(Path(args.backbone_checkpoint).resolve()),
        "opponent": args.opponent,
        "network_kwargs": network_kwargs,
        "minimum_timestep": args.minimum_timestep,
        "timestep_scale": args.timestep_scale,
        "deployment_threshold": threshold,
        "deployment_bins": bins,
        "eagerness_alpha": eagerness_alpha,
        "seed": args.seed,
        "update": 0,
    }
    run_config = {
        **metadata,
        "updates": args.updates,
        "games_per_update": args.games_per_update,
        "workers": args.workers,
        "ppo_epochs": args.ppo_epochs,
        "minibatch_size": args.minibatch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "clip_epsilon": args.clip_epsilon,
        "value_coefficient": args.value_coefficient,
        "entropy_coefficient": args.entropy_coefficient,
        "target_behavior_kl": args.target_behavior_kl,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "gradient_clip": args.gradient_clip,
    }
    (output / "run_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True), encoding="utf-8"
    )
    metrics_path = output / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for update in range(1, args.updates + 1):
            behavior_metadata = {**metadata, "update": update - 1}
            behavior_checkpoint = output / f"behavior_{update:04d}.pt"
            save_meta_controller_checkpoint(
                behavior_checkpoint, behavior_metadata, controller
            )
            workers = min(args.workers, args.games_per_update)
            chunks = [
                list(range(index, args.games_per_update, workers))
                for index in range(workers)
            ]
            trajectories = []
            base_seed = args.seed * 1_000_000 + update * 100_000
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(
                        collect_meta_controller_chunk,
                        config_dict["game"],
                        str(Path(args.backbone_checkpoint).resolve()),
                        str(behavior_checkpoint.resolve()),
                        args.opponent,
                        chunk,
                        base_seed=base_seed,
                        worker_index=worker_index,
                        threshold=threshold,
                        bins=bins,
                        eagerness_alpha=eagerness_alpha,
                    )
                    for worker_index, chunk in enumerate(chunks)
                ]
                for future in as_completed(futures):
                    trajectories.extend(future.result())
            trajectories.sort(key=lambda trajectory: trajectory.game_id)
            _save_rollouts(output / f"rollouts_{update:04d}.npz", trajectories)
            outcomes = np.asarray([t.outcome for t in trajectories])
            rollout_record = {
                "games": len(trajectories),
                "wins": int(np.sum(outcomes > 0.0)),
                "losses": int(np.sum(outcomes < 0.0)),
                "draws": int(np.sum(outcomes == 0.0)),
                "win_rate": float(np.mean(outcomes > 0.0)),
                "rows": int(sum(t.length for t in trajectories)),
                "teacher_treatments": int(
                    sum(int(t.treatments.sum()) for t in trajectories)
                ),
                "teacher_treatment_rate": float(
                    sum(int(t.treatments.sum()) for t in trajectories)
                    / max(sum(t.length for t in trajectories), 1)
                ),
                "phase_bypasses": int(sum(t.phase_bypasses for t in trajectories)),
                "teacher_unavailable": int(
                    sum(t.teacher_unavailable for t in trajectories)
                ),
                "same_candidates": int(
                    sum(t.same_candidates for t in trajectories)
                ),
            }
            stats = train_meta_controller_ppo(
                controller,
                trajectories,
                device=device,
                epochs=args.ppo_epochs,
                minibatch_size=args.minibatch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                clip_epsilon=args.clip_epsilon,
                value_coefficient=args.value_coefficient,
                entropy_coefficient=args.entropy_coefficient,
                target_behavior_kl=args.target_behavior_kl,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                gradient_clip=args.gradient_clip,
                seed=args.seed * 10_000 + update,
            )
            record = {"update": update, "rollout": rollout_record, **stats}
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            update_metadata = {
                **metadata,
                "status": "on_policy_trained",
                "update": update,
                "training_record": record,
            }
            save_meta_controller_checkpoint(
                output / f"update_{update:04d}.pt", update_metadata, controller
            )
    latest_metadata = {
        **metadata,
        "status": "on_policy_trained",
        "update": args.updates,
    }
    save_meta_controller_checkpoint(output / "latest.pt", latest_metadata, controller)


if __name__ == "__main__":
    main()
