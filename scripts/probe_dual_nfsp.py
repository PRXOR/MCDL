"""比较共享单 NFSPAgent 与双 NFSPAgent 自博弈。

shared: 一个 NFSPAgent 同时执双方（当前主路径）。
dual  : agent0 只执玩家0，agent1 只执玩家1（更贴近 player-wise dynamics）。

输出 JSONL，可复用 `scripts/summarize_ab.py` 汇总。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.nfsp import AveragePolicyAgent, DualAveragePolicyAgent, NFSPAgent
from junqi.agents.random_agent import RandomAgent
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.evaluate import EvalResult, evaluate
from junqi.train.selfplay import run_dual_selfplay_episode, run_selfplay_episode
from junqi.train.train import resolve_device, set_seed


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_record(
    *,
    condition: str,
    seed: int,
    episode: int,
    mode: str,
    opponent: str,
    result: EvalResult,
    elapsed: float,
    stats: dict,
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
        }
    )
    rec.update(stats)
    return rec


def eval_agent(
    *,
    avg_greedy,
    avg_stochastic,
    game_cfg,
    condition: str,
    seed: int,
    episode: int,
    eval_games: int,
    elapsed: float,
    stats: dict,
) -> list[dict]:
    rand = RandomAgent(seed=seed + 21_001)
    heur = HeuristicAgent(seed=seed + 21_002)
    out: list[dict] = []
    for mode, agent in (("greedy", avg_greedy), ("stochastic", avg_stochastic)):
        for opponent, opp in (("random", rand), ("heuristic", heur)):
            res = evaluate(
                agent,
                opp,
                game_cfg,
                games=eval_games,
                base_seed=2_000_000 + seed * 100_000 + episode,
            )
            out.append(
                make_record(
                    condition=condition,
                    seed=seed,
                    episode=episode,
                    mode=mode,
                    opponent=opponent,
                    result=res,
                    elapsed=elapsed,
                    stats=stats,
                )
            )
    return out


def run_shared(
    *,
    cfg_dict: dict,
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
    agent = NFSPAgent(game_cfg, net_cfg, nfsp_cfg, device=device, seed=seed)
    env = JunqiEnv(game_cfg)
    t0 = time.time()
    print(f"[shared seed={seed}] start episodes={episodes} device={device}", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for ep in range(1, episodes + 1):
            run_selfplay_episode(env, agent, seed=seed * 1_000_003 + ep)
            if ep % eval_every != 0:
                continue
            elapsed = time.time() - t0
            stats = {
                "rl_buffer": len(agent.rl.buffer),
                "sl_buffer": len(agent.sl_buffer),
                "rl_steps": agent.rl.learn_steps,
                "sl_steps": agent.sl_learn_steps,
            }
            records = eval_agent(
                avg_greedy=AveragePolicyAgent(agent, stochastic=False),
                avg_stochastic=AveragePolicyAgent(agent, stochastic=True),
                game_cfg=game_cfg,
                condition="shared",
                seed=seed,
                episode=ep,
                eval_games=eval_games,
                elapsed=elapsed,
                stats=stats,
            )
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print_summary("shared", seed, ep, elapsed, stats, records)


def run_dual(
    *,
    cfg_dict: dict,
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
    agent0 = NFSPAgent(game_cfg, net_cfg, nfsp_cfg, device=device, seed=seed * 2 + 1)
    agent1 = NFSPAgent(game_cfg, net_cfg, nfsp_cfg, device=device, seed=seed * 2 + 2)
    agents = {0: agent0, 1: agent1}
    env = JunqiEnv(game_cfg)
    t0 = time.time()
    print(f"[dual seed={seed}] start episodes={episodes} device={device}", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for ep in range(1, episodes + 1):
            run_dual_selfplay_episode(env, agents, seed=seed * 1_000_003 + ep)
            if ep % eval_every != 0:
                continue
            elapsed = time.time() - t0
            stats = {
                "rl_buffer": len(agent0.rl.buffer) + len(agent1.rl.buffer),
                "sl_buffer": len(agent0.sl_buffer) + len(agent1.sl_buffer),
                "rl_steps": agent0.rl.learn_steps + agent1.rl.learn_steps,
                "sl_steps": agent0.sl_learn_steps + agent1.sl_learn_steps,
            }
            records = eval_agent(
                avg_greedy=DualAveragePolicyAgent(agent0, agent1, stochastic=False),
                avg_stochastic=DualAveragePolicyAgent(agent0, agent1, stochastic=True),
                game_cfg=game_cfg,
                condition="dual",
                seed=seed,
                episode=ep,
                eval_games=eval_games,
                elapsed=elapsed,
                stats=stats,
            )
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print_summary("dual", seed, ep, elapsed, stats, records)


def print_summary(condition: str, seed: int, ep: int, elapsed: float, stats: dict, records: list[dict]) -> None:
    compact = "; ".join(
        f"{r['mode']}/{r['opponent']} wr={r['win_rate']:.3f} sc={r['score']:.3f}"
        for r in records
    )
    print(
        f"[{condition} seed={seed} ep={ep}] t={elapsed:.0f}s "
        f"rl_buf={stats['rl_buffer']} sl_buf={stats['sl_buffer']} "
        f"rl_steps={stats['rl_steps']} sl_steps={stats['sl_steps']} | {compact}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="shared vs dual NFSP probe")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="runs/dual_nfsp/probe.jsonl")
    parser.add_argument("--max-moves", type=int, default=None)
    parser.add_argument(
        "--conditions", nargs="+", choices=["shared", "dual"], default=["shared", "dual"]
    )
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    device = resolve_device(args.device)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = vars(args) | {"type": "meta", "device": device}
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    runners = {"shared": run_shared, "dual": run_dual}
    for condition in args.conditions:
        for seed in args.seeds:
            runners[condition](
                cfg_dict=cfg_dict,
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
