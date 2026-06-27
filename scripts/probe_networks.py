"""比较 MLP 与 CNN 网络主干的 NFSP 训练表现。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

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


def record(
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
        }
    )
    return rec


def eval_modes(agent: NFSPAgent, game_cfg, condition: str, seed: int, ep: int, games: int, elapsed: float) -> list[dict]:
    rand = RandomAgent(seed=seed + 31_001)
    heur = HeuristicAgent(seed=seed + 31_002)
    out: list[dict] = []
    for mode, avg in (
        ("br", BestResponsePolicyAgent(agent)),
        ("greedy", AveragePolicyAgent(agent, stochastic=False)),
        ("stochastic", AveragePolicyAgent(agent, stochastic=True)),
    ):
        for opp_name, opp in (("random", rand), ("heuristic", heur)):
            res = evaluate(
                avg,
                opp,
                game_cfg,
                games=games,
                base_seed=3_000_000 + seed * 100_000 + ep,
            )
            out.append(
                record(
                    condition=condition,
                    seed=seed,
                    episode=ep,
                    mode=mode,
                    opponent=opp_name,
                    result=res,
                    elapsed=elapsed,
                    agent=agent,
                )
            )
    return out


def run_condition(
    *,
    cfg_dict: dict,
    net_type: str,
    canonical_view: bool,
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
    net_cfg["type"] = net_type
    nfsp_cfg = dict(cfg_dict.get("nfsp", {}))
    nfsp_cfg["canonical_view"] = canonical_view
    agent = NFSPAgent(game_cfg, net_cfg, nfsp_cfg, device=device, seed=seed)
    env = JunqiEnv(game_cfg)
    t0 = time.time()
    condition = f"{net_type}_{'canon' if canonical_view else 'raw'}"
    print(f"[{condition} seed={seed}] start episodes={episodes} device={device}", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for ep in range(1, episodes + 1):
            run_selfplay_episode(env, agent, seed=seed * 1_000_003 + ep)
            if ep % eval_every != 0:
                continue
            elapsed = time.time() - t0
            records = eval_modes(agent, game_cfg, condition, seed, ep, eval_games, elapsed)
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
    parser = argparse.ArgumentParser(description="MLP vs CNN NFSP probe")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="runs/network_probe/results.jsonl")
    parser.add_argument("--max-moves", type=int, default=None)
    parser.add_argument("--networks", nargs="+", choices=["mlp", "cnn"], default=["mlp", "cnn"])
    parser.add_argument(
        "--canonical-views",
        nargs="+",
        choices=["off", "on"],
        default=["off"],
        help="是否启用玩家1观测/动作朝向归一化",
    )
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    device = resolve_device(args.device)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = vars(args) | {"type": "meta", "device": device}
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    for net_type in args.networks:
        for canonical_view in args.canonical_views:
            for seed in args.seeds:
                run_condition(
                    cfg_dict=cfg_dict,
                    net_type=net_type,
                    canonical_view=canonical_view == "on",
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
