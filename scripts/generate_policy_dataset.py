"""Generate fog-observation imitation data from a learned RLlib policy.

Unlike oracle datasets, labels here come from a normal fog-of-war policy.  This
is intended for distilling a strong MLP checkpoint into another architecture
(for example Transformer) without using full-info oracle labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.agents.random_agent import RandomAgent
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rllib_mask import make_action_mask_model_obs, register_action_mask_model
from junqi.train.sb3_env import make_sb3_opponent
from scripts.eval_rllib_policy import RLlibAgentAdapter, make_env_creator


def make_opponent(name: str, seed: int):
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "heuristic":
        return HeuristicAgent(seed=seed)
    if name == "oracle":
        return OracleExpertAgent(seed=seed)
    if name == "oracle_mix":
        return make_sb3_opponent("oracle_mix", seed=seed)
    raise ValueError(f"unknown opponent: {name}")


def teacher_topk(algo, obs: np.ndarray, mask: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    policy = algo.get_policy()
    model = policy.model
    device = policy.device
    with torch.no_grad():
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(mask[None, :], dtype=torch.float32, device=device)
        model_obs = make_action_mask_model_obs(model, obs_t, mask_t)
        logits, _ = model({"obs": model_obs}, [], None)
        logits = logits[0].detach().cpu().numpy().astype(np.float32)
    legal = np.flatnonzero(mask > 0.0)
    if len(legal) == 0:
        return np.full(k, -1, dtype=np.int64), np.full(k, -np.inf, dtype=np.float32)
    order = legal[np.argsort(logits[legal])[::-1]][:k]
    actions = np.full(k, -1, dtype=np.int64)
    scores = np.full(k, -np.inf, dtype=np.float32)
    actions[: len(order)] = order.astype(np.int64)
    scores[: len(order)] = logits[order].astype(np.float32)
    return actions, scores


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 learned policy distillation 数据")
    parser.add_argument("--config", default="configs/junqi_full.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--opponent", choices=["random", "heuristic", "oracle", "oracle_mix"], default="oracle_mix")
    parser.add_argument("--max-samples", type=int, default=0, help="0 表示不限制")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--explore", action="store_true", help="sample teacher actions")
    parser.add_argument("--top-k", type=int, default=1, help="store teacher legal top-k logits for soft distillation")
    parser.add_argument("--out", default="runs/policy_dataset/policy_dataset.npz")
    args = parser.parse_args()

    try:
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
        from ray.tune.registry import register_env
    except ImportError as exc:
        raise SystemExit("ray[rllib] is not installed. Run: pip install 'ray[rllib]'") from exc

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    cfg = game_config_from_dict(cfg_dict.get("game", {}))

    register_action_mask_model()
    register_env("junqi_rllib", make_env_creator(cfg, action_mask=True))
    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=1)
    teacher_algo = Algorithm.from_checkpoint(str(Path(args.checkpoint).resolve()))
    try:
        teacher = RLlibAgentAdapter(teacher_algo, explore=args.explore, action_mask=True)
        opponent = make_opponent(args.opponent, args.seed + 17)
        env = JunqiEnv(cfg)

        obs_rows: list[np.ndarray] = []
        mask_rows: list[np.ndarray] = []
        actions: list[int] = []
        topk_actions: list[np.ndarray] = []
        topk_scores: list[np.ndarray] = []
        players: list[int] = []
        game_ids: list[int] = []
        move_ids: list[int] = []
        winners: list[int] = []

        max_samples = args.max_samples if args.max_samples > 0 else None
        for game in range(args.games):
            env.reset(seed=args.seed * 100_000 + game)
            agents = {0: teacher, 1: opponent} if game % 2 == 0 else {0: opponent, 1: teacher}
            reset = getattr(opponent, "reset", None)
            if reset is not None:
                reset()
            while not env.done:
                player = env.current_player
                legal = env.legal_actions(player)
                if not legal:
                    env.done = True
                    env.winner = 1 - player
                    break
                acting = agents[player]
                action = acting.act(env, player)
                if acting is teacher and (max_samples is None or len(actions) < max_samples):
                    obs = env.observe(player).astype(np.float32)
                    mask = env.legal_mask(player).astype(np.float32)
                    top_actions, top_scores = teacher_topk(teacher_algo, obs, mask, args.top_k)
                    obs_rows.append(obs)
                    mask_rows.append(mask)
                    actions.append(int(action))
                    topk_actions.append(top_actions)
                    topk_scores.append(top_scores)
                    players.append(player)
                    game_ids.append(game)
                    move_ids.append(env.move_count)
                env.step(action)

            winner = -1 if env.winner is None else int(env.winner)
            while len(winners) < len(actions):
                winners.append(winner)
            if max_samples is not None and len(actions) >= max_samples:
                break

        n = len(actions)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            obs=np.asarray(obs_rows, dtype=np.float32),
            action_mask=np.asarray(mask_rows, dtype=np.float32),
            action=np.asarray(actions, dtype=np.int64),
            topk_actions=np.asarray(topk_actions, dtype=np.int64),
            topk_scores=np.asarray(topk_scores, dtype=np.float32),
            leaky=np.zeros(n, dtype=bool),
            player=np.asarray(players, dtype=np.int8),
            game_id=np.asarray(game_ids, dtype=np.int32),
            move_id=np.asarray(move_ids, dtype=np.int32),
            winner=np.asarray(winners, dtype=np.int8),
            config_path=np.asarray(args.config),
            teacher_checkpoint=np.asarray(args.checkpoint),
            opponent=np.asarray(args.opponent),
        )
        print(
            f"saved={out} samples={n} games={args.games} opponent={args.opponent} "
            f"teacher_explore={args.explore}",
            flush=True,
        )
    finally:
        teacher_algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
