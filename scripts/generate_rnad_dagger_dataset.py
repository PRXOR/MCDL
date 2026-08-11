"""Generate belief-consistent search labels on states visited by an R-NaD policy."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.deployment_policy import (
    eagerness_ratio,
    prepare_deployment_distribution,
    repetition_filtered_mask,
)
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent


def _generate_chunk(
    cfg_dict: dict,
    checkpoint: str,
    teacher_name: str,
    games: int,
    seed: int,
    game_offset: int,
    top_k: int,
    threshold: float,
    bins: int,
    eagerness_alpha: float,
    target_mode: str,
    uniform_sample_weight: bool,
) -> dict[str, np.ndarray]:
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(checkpoint, cfg, device="cpu")
    provider = RNaDProbabilityProvider(network, cfg, device="cpu")
    teacher = make_sb3_opponent(teacher_name, seed=seed + 19)
    rng = np.random.default_rng(seed)
    env = JunqiEnv(cfg)
    records: dict[str, list] = {
        "obs": [],
        "action_mask": [],
        "action": [],
        "topk_actions": [],
        "topk_scores": [],
        "player": [],
        "game_id": [],
        "move_id": [],
        "winner": [],
        "label_agreement": [],
        "label_margin": [],
        "label_samples": [],
        "sample_weight": [],
    }
    skipped = 0
    for local_game in range(games):
        game_start = len(records["action"])
        env.reset(seed=seed * 100_000 + local_game)
        while not env.done:
            player = env.current_player
            ranked = teacher.rank_actions(env, player, limit=top_k)
            info = teacher.last_consensus_info
            if ranked:
                records["obs"].append(env.observe(player).astype(np.float32))
                records["action_mask"].append(
                    env.legal_mask(player).astype(np.float32)
                )
                records["action"].append(int(ranked[0][1]))
                top_actions = np.full(top_k, -1, dtype=np.int64)
                top_scores = np.full(top_k, -np.inf, dtype=np.float32)
                if target_mode == "vote":
                    votes = list(getattr(teacher, "last_action_votes", []))
                    if not votes:
                        raise RuntimeError(
                            "vote targets require a belief-search teacher with action votes"
                        )
                    if len(votes) > top_k:
                        raise RuntimeError(
                            "top-k must cover every distinct belief-search vote"
                        )
                    for index, (action, count) in enumerate(votes):
                        if count <= 0:
                            raise RuntimeError("belief-search vote counts must be positive")
                        top_actions[index] = int(action)
                        top_scores[index] = float(np.log(count))
                else:
                    for index, (_score, action) in enumerate(ranked[:top_k]):
                        top_actions[index] = int(action)
                        top_scores[index] = -float(index)
                records["topk_actions"].append(top_actions)
                records["topk_scores"].append(top_scores)
                records["player"].append(player)
                records["game_id"].append(1_000_000 + game_offset + local_game)
                records["move_id"].append(env.move_count)
                records["label_agreement"].append(float(info["agreement"]))
                records["label_margin"].append(float(info["margin"]))
                records["label_samples"].append(int(info["samples"]))
                confidence_weight = float(
                    max(
                        0.0,
                        min(
                            1.0,
                            float(info["agreement"])
                            * max(
                                float(info["margin"]),
                                1.0 / max(int(info["samples"]), 1),
                            ),
                        ),
                    )
                )
                records["sample_weight"].append(
                    1.0 if uniform_sample_weight else confidence_weight
                )
            else:
                skipped += 1

            mask = repetition_filtered_mask(env, player)
            no_combat_limit = env.cfg.max_no_combat_moves or env.cfg.max_moves
            eagerness = eagerness_ratio(
                env._no_combat_count / float(max(no_combat_limit, 1)),
                eagerness_alpha,
            )
            raw = provider(
                env.observe(player), mask, player=player, eagerness=eagerness
            )
            probabilities = prepare_deployment_distribution(
                raw, mask, threshold=threshold, bins=bins
            )
            env.step(int(rng.choice(cfg.num_actions, p=probabilities)))
        winner = -1 if env.winner is None else int(env.winner)
        records["winner"].extend(
            [winner] * (len(records["action"]) - game_start)
        )

    return {
        "obs": np.asarray(records["obs"], dtype=np.float32),
        "action_mask": np.asarray(records["action_mask"], dtype=np.float32),
        "action": np.asarray(records["action"], dtype=np.int64),
        "topk_actions": np.asarray(records["topk_actions"], dtype=np.int64),
        "topk_scores": np.asarray(records["topk_scores"], dtype=np.float32),
        "player": np.asarray(records["player"], dtype=np.int8),
        "game_id": np.asarray(records["game_id"], dtype=np.int32),
        "move_id": np.asarray(records["move_id"], dtype=np.int32),
        "winner": np.asarray(records["winner"], dtype=np.int8),
        "label_agreement": np.asarray(records["label_agreement"], dtype=np.float32),
        "label_margin": np.asarray(records["label_margin"], dtype=np.float32),
        "label_samples": np.asarray(records["label_samples"], dtype=np.int16),
        "sample_weight": np.asarray(records["sample_weight"], dtype=np.float32),
        "skipped_unranked": np.asarray([skipped], dtype=np.int32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD on-policy search labeling")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument(
        "--target-mode",
        choices=("rank", "vote"),
        default="rank",
        help="Use fixed search ranks or the belief determinization vote distribution",
    )
    parser.add_argument(
        "--uniform-sample-weight",
        action="store_true",
        help="Do not downweight uncertain rows when uncertainty is in a soft target",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games <= 0 or args.workers <= 0 or args.top_k <= 0:
        raise ValueError("games, workers, and top-k must be positive")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    worker_count = min(args.workers, args.games)
    games_per_worker = [(args.games + index) // worker_count for index in range(worker_count)]
    chunks = []
    futures = []
    offset = 0
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        for worker_index, games in enumerate(games_per_worker):
            futures.append(
                executor.submit(
                    _generate_chunk,
                    config_dict["game"],
                    str(Path(args.checkpoint).resolve()),
                    args.teacher,
                    games,
                    args.seed + worker_index * 10_000,
                    offset,
                    args.top_k,
                    threshold,
                    bins,
                    eagerness_alpha,
                    args.target_mode,
                    args.uniform_sample_weight,
                )
            )
            offset += games
        for future in as_completed(futures):
            chunks.append(future.result())
    keys = [key for key in chunks[0] if key != "skipped_unranked"]
    data = {
        key: np.concatenate([chunk[key] for chunk in chunks], axis=0)
        for key in keys
    }
    skipped = sum(int(chunk["skipped_unranked"][0]) for chunk in chunks)
    rows = len(data["action"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **data,
        leaky=np.zeros(rows, dtype=bool),
        skipped_unranked=np.asarray([skipped], dtype=np.int32),
        config_path=np.asarray(args.config),
        teacher_checkpoint=np.asarray(args.teacher),
        opponent=np.asarray(str(Path(args.checkpoint).resolve())),
        target_mode=np.asarray(args.target_mode),
        uniform_sample_weight=np.asarray(args.uniform_sample_weight),
    )
    print(
        f"saved={output} samples={rows} skipped_unranked={skipped} "
        f"mean_sample_weight={float(data['sample_weight'].mean()) if rows else 0.0:.3f} "
        f"games={args.games} workers={worker_count} target_mode={args.target_mode} "
        f"uniform_sample_weight={args.uniform_sample_weight} teacher={args.teacher}",
        flush=True,
    )


if __name__ == "__main__":
    main()
