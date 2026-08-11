"""Run sequence-level R-NaD updates from qualified residual-gate games."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from junqi.agents.residual_gate import ResidualGateAgent, load_residual_gate_checkpoint
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_gate_rollouts import collect_residual_gate_episode
from junqi.train.rnad_learner import RNADHyperparameters, RNADLearner, load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent


DEFAULT_TEACHER = (
    "recovered_belief_search:depth=1,top_k=4,samples=3,"
    "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,tt_size=50000"
)


def _collect_chunk(
    cfg_dict,
    active_checkpoint,
    gate_checkpoint,
    teacher_name,
    game_indices,
    *,
    seed,
    threshold,
    bins,
    eagerness_alpha,
):
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(active_checkpoint, cfg, device="cpu")
    gate, metadata = load_residual_gate_checkpoint(gate_checkpoint, device="cpu")
    if Path(metadata["active_checkpoint"]).resolve() != Path(active_checkpoint).resolve():
        raise ValueError("residual gate was trained against another checkpoint")
    teacher = make_sb3_opponent(teacher_name, seed=seed + 17)
    agent = ResidualGateAgent(
        network,
        cfg,
        teacher,
        gate,
        threshold=threshold,
        bins=bins,
        eagerness_alpha=eagerness_alpha,
        seed=seed + 23,
    )
    return [
        collect_residual_gate_episode(
            JunqiEnv(cfg), agent, seed=600_000_000 + seed + game_index
        )
        for game_index in game_indices
    ]


def _save_rollouts(path: Path, trajectories) -> None:
    lengths = np.asarray([trajectory.length for trajectory in trajectories], dtype=np.int32)
    arrays = {}
    for key in (
        "observations",
        "legal_masks",
        "actions",
        "actors",
        "behavior_action_prob",
        "behavior_source_prob",
        "behavior_destination_prob",
        "rewards",
        "combats",
        "behavior_entropy",
        "behavior_max_probability",
    ):
        arrays[key] = np.concatenate(
            [getattr(trajectory, key) for trajectory in trajectories], axis=0
        )
    np.savez_compressed(path, episode_lengths=lengths, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD from residual-gate rollouts")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--active-checkpoint", required=True)
    parser.add_argument("--gate-checkpoint", required=True)
    parser.add_argument("--teacher", default=DEFAULT_TEACHER)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--games-per-update", type=int, default=32)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=880)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.updates <= 0 or args.games_per_update <= 0 or args.workers <= 0:
        raise ValueError("updates, games, and workers must be positive")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    checkpoint = torch.load(
        args.active_checkpoint, map_location="cpu", weights_only=False
    )
    hyperparameters = RNADHyperparameters(**checkpoint["hyperparameters"])
    learner = RNADLearner(
        cfg,
        **dict(checkpoint["network_kwargs"]),
        hyperparameters=hyperparameters,
        device=args.device,
    )
    learner.load_training_state(args.active_checkpoint)
    if args.learning_rate is not None:
        if args.learning_rate <= 0.0:
            raise ValueError("learning rate must be positive")
        learner.hyperparameters = replace(
            learner.hyperparameters, learning_rate=float(args.learning_rate)
        )
        for parameter_group in learner.optimizer.param_groups:
            parameter_group["lr"] = float(args.learning_rate)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "format": "rnad-v4-gate-rollout-v1",
        "config": str(Path(args.config).resolve()),
        "active_checkpoint": str(Path(args.active_checkpoint).resolve()),
        "gate_checkpoint": str(Path(args.gate_checkpoint).resolve()),
        "teacher": args.teacher,
        "updates": args.updates,
        "games_per_update": args.games_per_update,
        "workers": args.workers,
        "seed": args.seed,
        "hyperparameters": asdict(learner.hyperparameters),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True), encoding="utf-8"
    )

    metrics_path = output_dir / "metrics.jsonl"
    started = time.perf_counter()
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for update in range(1, args.updates + 1):
            worker_count = min(args.workers, args.games_per_update)
            chunks = [
                list(range(index, args.games_per_update, worker_count))
                for index in range(worker_count)
            ]
            trajectories = []
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                futures = [
                    executor.submit(
                        _collect_chunk,
                        config_dict["game"],
                        str(Path(args.active_checkpoint).resolve()),
                        str(Path(args.gate_checkpoint).resolve()),
                        args.teacher,
                        chunk,
                        seed=args.seed + update * 1_000_000 + worker_index * 10_000,
                        threshold=threshold,
                        bins=bins,
                        eagerness_alpha=eagerness_alpha,
                    )
                    for worker_index, chunk in enumerate(chunks)
                ]
                for future in as_completed(futures):
                    trajectories.extend(future.result())
            _save_rollouts(output_dir / f"rollouts_{update:04d}.npz", trajectories)
            stats = learner.train_batch(trajectories)
            record = {
                "update": update,
                "elapsed_seconds": time.perf_counter() - started,
                "games": len(trajectories),
                "wins_p0": int(
                    sum(trajectory.rewards[-1, 0] > 0 for trajectory in trajectories)
                ),
                "wins_p1": int(
                    sum(trajectory.rewards[-1, 1] > 0 for trajectory in trajectories)
                ),
                "draws": int(
                    sum(not np.any(trajectory.rewards) for trajectory in trajectories)
                ),
                **stats,
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            learner.save(output_dir / f"update_{update:04d}.pt")
    learner.save(output_dir / "latest.pt")


if __name__ == "__main__":
    main()
