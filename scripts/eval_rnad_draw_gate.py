"""Evaluate an R-NaD checkpoint under the mandatory deployment mirror gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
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


def evaluate_seed(
    *,
    name: str,
    checkpoint: str,
    cfg,
    provider,
    seed: int,
    games: int,
    threshold: float,
    bins: int,
    eagerness_alpha: float,
) -> dict:
    envs = [JunqiEnv(cfg) for _ in range(games)]
    rngs = [
        {
            0: np.random.default_rng((100_000 + seed * 10_000 + index) * 2),
            1: np.random.default_rng((100_000 + seed * 10_000 + index) * 2 + 1),
        }
        for index in range(games)
    ]
    p0_wins = p1_wins = draws = combats = total_steps = 0
    for game_index, game_env in enumerate(envs):
        game_seed = 100_000 + seed * 10_000 + game_index
        game_env.reset(seed=game_seed)

    active = list(range(games))
    while active:
        observations = np.stack(
            [envs[index].observe(envs[index].current_player) for index in active]
        )
        players = np.asarray(
            [envs[index].current_player for index in active], dtype=np.int64
        )
        filtered_masks = np.stack(
            [
                repetition_filtered_mask(envs[index], envs[index].current_player)
                for index in active
            ]
        )
        eagerness = np.asarray(
            [
                eagerness_ratio(
                    envs[index]._no_combat_count
                    / float(
                        max(
                            envs[index].cfg.max_no_combat_moves
                            or envs[index].cfg.max_moves,
                            1,
                        )
                    ),
                    eagerness_alpha,
                )
                for index in active
            ],
            dtype=np.float32,
        )
        raw_probabilities = provider.batch(
            observations,
            filtered_masks,
            players=players,
            eagerness=eagerness,
        )
        finished: set[int] = set()
        for row, game_index in enumerate(active):
            game_env = envs[game_index]
            player = int(players[row])
            probabilities = prepare_deployment_distribution(
                raw_probabilities[row],
                filtered_masks[row],
                threshold=threshold,
                bins=bins,
            )
            action = int(rngs[game_index][player].choice(cfg.num_actions, p=probabilities))
            if not filtered_masks[row, action]:
                raise RuntimeError(
                    f"illegal deployment action: seed={seed} game={game_index} "
                    f"player={player} action={action}"
                )
            game_env.step(action)
            total_steps += 1
            combats += int(
                game_env.last_move is not None and game_env.last_move.combat is not None
            )
            if game_env.done:
                finished.add(game_index)
        active = [index for index in active if index not in finished]

    for game_env in envs:
        if game_env.winner == 0:
            p0_wins += 1
        elif game_env.winner == 1:
            p1_wins += 1
        else:
            draws += 1
    return {
        "name": name,
        "checkpoint": str(Path(checkpoint).resolve()),
        "opponent": name,
        "mode": "deployment_mirror_selfplay",
        "seed": seed,
        "games": games,
        "win_p0": p0_wins,
        "win_p1": p1_wins,
        "draw": draws,
        "draw_rate": draws / games,
        "mean_episode_length": total_steps / games,
        "combat_rate": combats / max(total_steps, 1),
        "illegal_action_fallbacks": 0,
        "probability_threshold": threshold,
        "probability_bins": bins,
        "eagerness_alpha": eagerness_alpha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD v4 deployment mirror gate")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--bins", type=int, default=None)
    parser.add_argument("--eagerness-alpha", type=float, default=None)
    args = parser.parse_args()
    if args.games < 100:
        raise ValueError("promotion evaluation requires at least 100 games per seed")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment = config_dict.get("deployment", {})
    threshold = float(
        args.threshold
        if args.threshold is not None
        else deployment.get("probability_threshold", 0.03)
    )
    bins = int(
        args.bins if args.bins is not None else deployment.get("probability_bins", 32)
    )
    eagerness_alpha = float(
        args.eagerness_alpha
        if args.eagerness_alpha is not None
        else deployment.get("eagerness_alpha", 2.0)
    )
    network = load_rnad_network_checkpoint(
        args.checkpoint, cfg, device=args.device
    )
    provider = RNaDProbabilityProvider(network, cfg, device=args.device)
    rows = [
        evaluate_seed(
            name=args.name,
            checkpoint=args.checkpoint,
            cfg=cfg,
            provider=provider,
            seed=seed,
            games=args.games,
            threshold=threshold,
            bins=bins,
            eagerness_alpha=eagerness_alpha,
        )
        for seed in args.seeds
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    for row in rows:
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
