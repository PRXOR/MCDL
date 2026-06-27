"""Generate fog-observation imitation data from full-info oracle play.

The oracle is allowed to see the full board, but saved observations are always
normal fog-of-war observations for the acting player.  Each sample also records
a conservative leakage flag so downstream BC can down-weight actions that attack
unrevealed enemy pieces.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.agents.random_agent import RandomAgent
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv


def make_agent(name: str, seed: int):
    if name == "oracle":
        return OracleExpertAgent(seed=seed)
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "heuristic":
        return HeuristicAgent(seed=seed)
    raise ValueError(f"unknown agent: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 oracle teacher 离线数据")
    parser.add_argument("--config", default="configs/junqi_full.yaml")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--opponent", choices=["random", "heuristic", "oracle"], default="heuristic")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=0, help="0 表示不限制")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/oracle_dataset/oracle_dataset.npz")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    cfg = game_config_from_dict(cfg_dict.get("game", {}))

    env = JunqiEnv(cfg)
    oracle = OracleExpertAgent(seed=args.seed)
    opponent = make_agent(args.opponent, args.seed + 17)

    obs_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    actions: list[int] = []
    topk_actions: list[np.ndarray] = []
    topk_scores: list[np.ndarray] = []
    leaky: list[bool] = []
    players: list[int] = []
    game_ids: list[int] = []
    move_ids: list[int] = []
    winners: list[int] = []

    max_samples = args.max_samples if args.max_samples > 0 else None
    for game in range(args.games):
        env.reset(seed=args.seed * 100_000 + game)
        agents = {0: oracle, 1: opponent} if game % 2 == 0 else {0: opponent, 1: oracle}
        while not env.done:
            player = env.current_player
            legal = env.legal_actions(player)
            if not legal:
                env.done = True
                env.winner = 1 - player
                break

            acting = agents[player]
            if acting is oracle and (max_samples is None or len(actions) < max_samples):
                top = oracle.top_actions(env, player, k=args.top_k)
                best_action = int(top[0][1])
                action_row = np.full(args.top_k, -1, dtype=np.int64)
                score_row = np.full(args.top_k, -np.inf, dtype=np.float32)
                for i, (score, action) in enumerate(top):
                    action_row[i] = int(action)
                    score_row[i] = float(score)

                obs_rows.append(env.observe(player).astype(np.float32))
                mask_rows.append(env.legal_mask(player).astype(np.float32))
                actions.append(best_action)
                topk_actions.append(action_row)
                topk_scores.append(score_row)
                leaky.append(oracle.is_leaky_action(env, player, best_action))
                players.append(player)
                game_ids.append(game)
                move_ids.append(env.move_count)

            action = acting.act(env, player)
            env.step(action)

        winner = -1 if env.winner is None else int(env.winner)
        while len(winners) < len(actions):
            winners.append(winner)
        if max_samples is not None and len(actions) >= max_samples:
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        obs=np.asarray(obs_rows, dtype=np.float32),
        action_mask=np.asarray(mask_rows, dtype=np.float32),
        action=np.asarray(actions, dtype=np.int64),
        topk_actions=np.asarray(topk_actions, dtype=np.int64),
        topk_scores=np.asarray(topk_scores, dtype=np.float32),
        leaky=np.asarray(leaky, dtype=bool),
        player=np.asarray(players, dtype=np.int8),
        game_id=np.asarray(game_ids, dtype=np.int32),
        move_id=np.asarray(move_ids, dtype=np.int32),
        winner=np.asarray(winners, dtype=np.int8),
        config_path=np.asarray(args.config),
        opponent=np.asarray(args.opponent),
    )
    leak_rate = float(np.mean(leaky)) if leaky else 0.0
    print(
        f"saved={out} samples={len(actions)} games={args.games} "
        f"opponent={args.opponent} leak_rate={leak_rate:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
