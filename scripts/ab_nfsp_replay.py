"""NFSP replay 数据流 A/B 实验。

比较：
    A: rl_only_br_transitions=False  旧行为，DQN replay 收所有 transition
    B: rl_only_br_transitions=True   新行为，DQN replay 只收 BR transition

每个 checkpoint 同时评估 average policy 的 greedy 与 stochastic 两种用法。

示例：
    python -u scripts/ab_nfsp_replay.py --episodes 5000 --seeds 0 1 2 --eval-every 500
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.nfsp import AveragePolicyAgent, BestResponsePolicyAgent, NFSPAgent
from junqi.agents.random_agent import RandomAgent
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.evaluate import EvalResult, evaluate
from junqi.train.selfplay import run_selfplay_episode
from junqi.train.train import resolve_device, set_seed


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def result_record(
    *,
    condition: str,
    seed: int,
    episode: int,
    mode: str,
    opponent: str,
    result: EvalResult,
    elapsed: float,
    agent: NFSPAgent,
) -> dict:
    rec = asdict(result)
    rec.update(
        {
            "condition": condition,
            "seed": seed,
            "episode": episode,
            "mode": mode,
            "opponent": opponent,
            "win_rate": result.win_rate,
            "score": result.score,
            "elapsed_s": elapsed,
            "rl_buffer": len(agent.rl.buffer),
            "sl_buffer": len(agent.sl_buffer),
            "rl_steps": agent.rl.learn_steps,
            "sl_steps": agent.sl_learn_steps,
            "epsilon": agent.rl.epsilon(),
        }
    )
    return rec


def evaluate_modes(
    *,
    agent: NFSPAgent,
    game_cfg,
    seed: int,
    episode: int,
    condition: str,
    eval_games: int,
    elapsed: float,
) -> list[dict]:
    rand = RandomAgent(seed=seed + 10_001)
    heur = HeuristicAgent(seed=seed + 10_002)
    records: list[dict] = []
    for mode, avg_agent in (
        ("br", BestResponsePolicyAgent(agent)),
        ("greedy", AveragePolicyAgent(agent, stochastic=False)),
        ("stochastic", AveragePolicyAgent(agent, stochastic=True)),
    ):
        for opp_name, opp in (("random", rand), ("heuristic", heur)):
            res = evaluate(
                avg_agent,
                opp,
                game_cfg,
                games=eval_games,
                base_seed=1_000_000 + seed * 100_000 + episode,
            )
            records.append(
                result_record(
                    condition=condition,
                    seed=seed,
                    episode=episode,
                    mode=mode,
                    opponent=opp_name,
                    result=res,
                    elapsed=elapsed,
                    agent=agent,
                )
            )
    return records


def run_condition(
    *,
    cfg_dict: dict,
    condition: str,
    rl_only_br: bool,
    seed: int,
    episodes: int,
    eval_every: int,
    eval_games: int,
    device: str,
    out_path: Path,
    max_moves: int | None,
) -> None:
    set_seed(seed)
    game_dict = dict(cfg_dict.get("game", {}))
    if max_moves is not None:
        game_dict["max_moves"] = max_moves
    game_cfg = game_config_from_dict(game_dict)

    net_cfg = dict(cfg_dict.get("network", {}))
    nfsp_cfg = dict(cfg_dict.get("nfsp", {}))
    nfsp_cfg["rl_only_br_transitions"] = rl_only_br

    agent = NFSPAgent(game_cfg, net_cfg, nfsp_cfg, device=device, seed=seed)
    env = JunqiEnv(game_cfg)
    t0 = time.time()

    print(
        f"[{condition} seed={seed}] start episodes={episodes} eval_every={eval_every} "
        f"eval_games={eval_games} device={device} max_moves={game_cfg.max_moves}",
        flush=True,
    )

    with out_path.open("a", encoding="utf-8") as f:
        for rec in evaluate_modes(
            agent=agent,
            game_cfg=game_cfg,
            seed=seed,
            episode=0,
            condition=condition,
            eval_games=eval_games,
            elapsed=0.0,
        ):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()

        for ep in range(1, episodes + 1):
            run_selfplay_episode(env, agent, seed=seed * 1_000_003 + ep)
            if ep % eval_every != 0:
                continue

            elapsed = time.time() - t0
            records = evaluate_modes(
                agent=agent,
                game_cfg=game_cfg,
                seed=seed,
                episode=ep,
                condition=condition,
                eval_games=eval_games,
                elapsed=elapsed,
            )
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

            compact = "; ".join(
                f"{r['mode']}/{r['opponent']} wr={r['win_rate']:.3f} sc={r['score']:.3f}"
                for r in records
            )
            print(
                f"[{condition} seed={seed} ep={ep}] t={elapsed:.0f}s "
                f"rl_buf={len(agent.rl.buffer)} sl_buf={len(agent.sl_buffer)} "
                f"rl_steps={agent.rl.learn_steps} sl_steps={agent.sl_learn_steps} | {compact}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="NFSP replay 数据流 A/B 实验")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-games", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="runs/ab_nfsp_replay/results.jsonl")
    parser.add_argument("--max-moves", type=int, default=None)
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=["all", "br_only"],
        default=["all", "br_only"],
    )
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    device = resolve_device(args.device)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 追加写入，先写一条元信息，便于多个实验合并。
    meta = {
        "type": "meta",
        "config": args.config,
        "episodes": args.episodes,
        "eval_every": args.eval_every,
        "eval_games": args.eval_games,
        "seeds": args.seeds,
        "device": device,
        "conditions": args.conditions,
        "max_moves": args.max_moves,
    }
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    for condition in args.conditions:
        rl_only_br = condition == "br_only"
        for seed in args.seeds:
            run_condition(
                cfg_dict=cfg_dict,
                condition=condition,
                rl_only_br=rl_only_br,
                seed=seed,
                episodes=args.episodes,
                eval_every=args.eval_every,
                eval_games=args.eval_games,
                device=device,
                out_path=out_path,
                max_moves=args.max_moves,
            )


if __name__ == "__main__":
    main()
