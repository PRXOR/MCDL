"""Parallel draw-gate evaluation for scripted/search agents."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import yaml

from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.sb3_env import make_sb3_opponent


def _evaluate_chunk(
    cfg_dict: dict,
    agent_name: str,
    opponent_name: str,
    seed: int,
    game_indices: list[int],
    worker_index: int,
) -> dict[str, int]:
    cfg = game_config_from_dict(cfg_dict)
    agent = make_sb3_opponent(
        agent_name, seed=seed * 100_000 + worker_index * 2 + 1
    )
    opponent = make_sb3_opponent(
        opponent_name, seed=seed * 100_000 + worker_index * 2 + 2
    )
    env = JunqiEnv(cfg)
    totals = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "p0_wins": 0,
        "p1_wins": 0,
        "steps": 0,
        "combats": 0,
    }
    for game_index in game_indices:
        env.reset(seed=100_000 + seed * 10_000 + game_index)
        agent_player = game_index % 2
        players = (
            {0: agent, 1: opponent}
            if agent_player == 0
            else {0: opponent, 1: agent}
        )
        while not env.done:
            player = env.current_player
            action = int(players[player].act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError(
                    f"illegal action: seed={seed} game={game_index} "
                    f"player={player} action={action}"
                )
            env.step(action)
            totals["steps"] += 1
            totals["combats"] += int(
                env.last_move is not None and env.last_move.combat is not None
            )
        if env.winner is None:
            totals["draws"] += 1
        elif env.winner == agent_player:
            totals["wins"] += 1
        else:
            totals["losses"] += 1
        if env.winner == 0:
            totals["p0_wins"] += 1
        elif env.winner == 1:
            totals["p1_wins"] += 1
    return totals


def evaluate_seed(
    *,
    cfg_dict: dict,
    agent_name: str,
    opponent_name: str,
    seed: int,
    games: int,
    workers: int,
) -> dict:
    chunks = [list(range(index, games, workers)) for index in range(workers)]
    chunks = [chunk for chunk in chunks if chunk]
    totals = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "p0_wins": 0,
        "p1_wins": 0,
        "steps": 0,
        "combats": 0,
    }
    with ProcessPoolExecutor(max_workers=len(chunks)) as executor:
        futures = [
            executor.submit(
                _evaluate_chunk,
                cfg_dict,
                agent_name,
                opponent_name,
                seed,
                chunk,
                worker_index,
            )
            for worker_index, chunk in enumerate(chunks)
        ]
        for future in as_completed(futures):
            result = future.result()
            for key in totals:
                totals[key] += result[key]
    return {
        "mode": "parallel_scripted_alternating",
        "agent": agent_name,
        "opponent": opponent_name,
        "seed": seed,
        "games": games,
        **totals,
        "draw_rate": totals["draws"] / games,
        "mean_episode_length": totals["steps"] / games,
        "combat_rate": totals["combats"] / max(totals["steps"], 1),
        "illegal_action_fallbacks": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel scripted-agent draw gate")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--agent", required=True)
    parser.add_argument("--opponent", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games < 100:
        raise ValueError("draw-gate evaluation requires at least 100 games per seed")
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    opponent_name = args.opponent or args.agent
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    game_dict = config_dict.get("game", {})
    rows = [
        evaluate_seed(
            cfg_dict=game_dict,
            agent_name=args.agent,
            opponent_name=opponent_name,
            seed=seed,
            games=args.games,
            workers=min(args.workers, args.games),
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
