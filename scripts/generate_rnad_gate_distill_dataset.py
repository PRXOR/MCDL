"""Generate standalone-policy distillation data from residual-gate trajectories."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.residual_gate import ResidualGateAgent, load_residual_gate_checkpoint
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent


DEFAULT_TEACHER = (
    "recovered_belief_search:depth=1,top_k=4,samples=3,"
    "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,tt_size=50000"
)


def _generate_chunk(
    cfg_dict,
    active_checkpoint,
    gate_checkpoint,
    teacher_name,
    games,
    *,
    seed,
    game_offset,
    fallback_keep_probability,
    threshold,
    bins,
    eagerness_alpha,
):
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(active_checkpoint, cfg, device="cpu")
    gate, metadata = load_residual_gate_checkpoint(gate_checkpoint, device="cpu")
    if str(Path(metadata["active_checkpoint"]).resolve()) != str(
        Path(active_checkpoint).resolve()
    ):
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
    rng = np.random.default_rng(seed)
    env = JunqiEnv(cfg)
    records = {
        "obs": [],
        "action_mask": [],
        "player": [],
        "game_id": [],
        "move_id": [],
        "winner": [],
        "action": [],
        "teacher_action": [],
        "student_action": [],
        "gate_override": [],
        "gate_mean": [],
        "gate_uncertainty": [],
        "gate_positive_fraction": [],
        "sample_weight": [],
        "behavior_top_actions": [],
        "behavior_top_probabilities": [],
        "sampling_probability": [],
    }
    total_overrides = 0
    total_fallbacks = 0
    for local_game in range(games):
        game_start = len(records["action"])
        env.reset(seed=400_000 + seed * 100_000 + local_game)
        while not env.done:
            player = env.current_player
            info = agent.analyze(env, player)
            override = bool(
                info.decision is not None and info.decision.use_teacher
            )
            if override:
                assert info.teacher_action is not None
                action = int(info.teacher_action)
                total_overrides += 1
            else:
                action = int(
                    rng.choice(cfg.num_actions, p=info.deployed_distribution)
                )
                total_fallbacks += 1
            keep = override or rng.random() < fallback_keep_probability
            if keep:
                decision = info.decision
                behavior = np.zeros(cfg.num_actions, dtype=np.float32)
                if override:
                    behavior[action] = 1.0
                else:
                    behavior[:] = info.deployed_distribution
                support = np.flatnonzero(behavior > 0.0)
                if len(support) > bins:
                    raise RuntimeError("deployment support exceeds probability bins")
                top_actions = np.full(bins, -1, dtype=np.int64)
                top_probabilities = np.zeros(bins, dtype=np.float32)
                top_actions[: len(support)] = support
                top_probabilities[: len(support)] = behavior[support]
                records["obs"].append(env.observe(player).astype(np.float32))
                records["action_mask"].append(
                    env.legal_mask(player).astype(np.float32)
                )
                records["player"].append(player)
                records["game_id"].append(3_000_000 + game_offset + local_game)
                records["move_id"].append(env.move_count)
                records["action"].append(action)
                records["teacher_action"].append(
                    -1 if info.teacher_action is None else info.teacher_action
                )
                records["student_action"].append(info.student_action)
                records["gate_override"].append(override)
                records["gate_mean"].append(
                    0.0 if decision is None else decision.mean_advantage
                )
                records["gate_uncertainty"].append(
                    0.0 if decision is None else decision.uncertainty
                )
                records["gate_positive_fraction"].append(
                    0.0 if decision is None else decision.positive_fraction
                )
                records["sample_weight"].append(
                    1.0
                    if not override
                    else float(
                        np.clip(
                            decision.mean_advantage
                            / max(decision.uncertainty, 0.05),
                            0.25,
                            2.0,
                        )
                    )
                )
                records["behavior_top_actions"].append(top_actions)
                records["behavior_top_probabilities"].append(top_probabilities)
                records["sampling_probability"].append(
                    1.0 if override else fallback_keep_probability
                )
            env.step(action)
        winner = -1 if env.winner is None else int(env.winner)
        records["winner"].extend(
            [winner] * (len(records["action"]) - game_start)
        )
    arrays = {
        "obs": np.asarray(records["obs"], dtype=np.float32).reshape(
            -1, env.obs_size
        ),
        "action_mask": np.asarray(
            records["action_mask"], dtype=np.float32
        ).reshape(-1, cfg.num_actions),
        "player": np.asarray(records["player"], dtype=np.int8),
        "game_id": np.asarray(records["game_id"], dtype=np.int32),
        "move_id": np.asarray(records["move_id"], dtype=np.int32),
        "winner": np.asarray(records["winner"], dtype=np.int8),
        "action": np.asarray(records["action"], dtype=np.int64),
        "teacher_action": np.asarray(records["teacher_action"], dtype=np.int64),
        "student_action": np.asarray(records["student_action"], dtype=np.int64),
        "gate_override": np.asarray(records["gate_override"], dtype=bool),
        "gate_mean": np.asarray(records["gate_mean"], dtype=np.float32),
        "gate_uncertainty": np.asarray(
            records["gate_uncertainty"], dtype=np.float32
        ),
        "gate_positive_fraction": np.asarray(
            records["gate_positive_fraction"], dtype=np.float32
        ),
        "sample_weight": np.asarray(records["sample_weight"], dtype=np.float32),
        "behavior_top_actions": np.asarray(
            records["behavior_top_actions"], dtype=np.int64
        ).reshape(-1, bins),
        "behavior_top_probabilities": np.asarray(
            records["behavior_top_probabilities"], dtype=np.float32
        ).reshape(-1, bins),
        "sampling_probability": np.asarray(
            records["sampling_probability"], dtype=np.float32
        ),
        "total_overrides": np.asarray([total_overrides], dtype=np.int32),
        "total_fallbacks": np.asarray([total_fallbacks], dtype=np.int32),
    }
    return arrays


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate gate distillation data")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--active-checkpoint", required=True)
    parser.add_argument("--gate-checkpoint", required=True)
    parser.add_argument("--teacher", default=DEFAULT_TEACHER)
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--fallback-keep-probability", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=870)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games <= 0 or args.workers <= 0:
        raise ValueError("games and workers must be positive")
    if not 0.0 <= args.fallback_keep_probability <= 1.0:
        raise ValueError("fallback keep probability must be in [0, 1]")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    worker_count = min(args.workers, args.games)
    games_per_worker = [
        (args.games + index) // worker_count for index in range(worker_count)
    ]
    chunks = []
    offset = 0
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = []
        for worker_index, games in enumerate(games_per_worker):
            futures.append(
                executor.submit(
                    _generate_chunk,
                    config_dict["game"],
                    str(Path(args.active_checkpoint).resolve()),
                    str(Path(args.gate_checkpoint).resolve()),
                    args.teacher,
                    games,
                    seed=args.seed + worker_index * 10_000,
                    game_offset=offset,
                    fallback_keep_probability=args.fallback_keep_probability,
                    threshold=threshold,
                    bins=bins,
                    eagerness_alpha=eagerness_alpha,
                )
            )
            offset += games
        for future in as_completed(futures):
            chunks.append(future.result())
    scalar_keys = {"total_overrides", "total_fallbacks"}
    data = {
        key: (
            np.asarray(
                [sum(int(chunk[key][0]) for chunk in chunks)], dtype=np.int32
            )
            if key in scalar_keys
            else np.concatenate([chunk[key] for chunk in chunks], axis=0)
        )
        for key in chunks[0]
    }
    rows = len(data["action"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **data,
        leaky=np.zeros(rows, dtype=bool),
        active_checkpoint=np.asarray(str(Path(args.active_checkpoint).resolve())),
        gate_checkpoint=np.asarray(str(Path(args.gate_checkpoint).resolve())),
        teacher=np.asarray(args.teacher),
        fallback_keep_probability=np.asarray(
            args.fallback_keep_probability, dtype=np.float32
        ),
    )
    overrides = int(data["gate_override"].sum())
    print(
        f"saved={output} rows={rows} recorded_overrides={overrides} "
        f"recorded_fallbacks={rows-overrides} "
        f"trajectory_overrides={int(data['total_overrides'][0])} "
        f"trajectory_fallbacks={int(data['total_fallbacks'][0])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
