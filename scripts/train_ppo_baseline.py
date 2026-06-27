"""轻量 PPO 自博弈 baseline。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.nfsp import NFSPAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.agents.ppo import PPOAgent, PPOGreedyAgent, PPOStochasticAgent, copy_nfsp_policy_to_ppo
from junqi.agents.random_agent import RandomAgent
from junqi.agents.base import Agent
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.evaluate import evaluate
from junqi.train.selfplay import terminal_reward
from junqi.train.train import resolve_device, set_seed


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_episode(
    env: JunqiEnv,
    agent: PPOAgent,
    *,
    seed: int,
    gae_lambda: float = 0.95,
) -> dict[str, np.ndarray]:
    env.reset(seed=seed)
    agent.reset_memory()
    pending: dict[int, tuple[np.ndarray, np.ndarray, int, float, float] | None] = {0: None, 1: None}
    accum: dict[int, float] = {0: 0.0, 1: 0.0}
    per_player: dict[int, list[dict]] = {0: [], 1: []}
    stuck_loser: int | None = None

    while not env.done:
        p = env.current_player
        if not env.legal_actions(p):
            stuck_loser = p
            break
        obs = env.observe(p)
        mask = env.legal_mask(p)
        action, logp, value = agent.act_with_info(env, p, stochastic=True)

        prev = pending[p]
        if prev is not None:
            o0, m0, a0, lp0, v0 = prev
            per_player[p].append({
                "obs": o0,
                "mask": m0,
                "action": a0,
                "old_logp": lp0,
                "value": v0,
                "next_value": value,
                "reward": accum[p],
                "done": False,
            })
        accum[p] = 0.0
        pending[p] = (obs, mask, action, logp, value)

        _, _, _, info = env.step(action)
        s0, s1 = info.get("shaping", (0.0, 0.0))
        accum[0] += s0
        accum[1] += s1

    winner = 1 - stuck_loser if stuck_loser is not None else env.winner
    for p in (0, 1):
        prev = pending[p]
        if prev is None:
            continue
        o0, m0, a0, lp0, v0 = prev
        per_player[p].append({
            "obs": o0,
            "mask": m0,
            "action": a0,
            "old_logp": lp0,
            "value": v0,
            "next_value": 0.0,
            "reward": terminal_reward(winner, p) + accum[p],
            "done": True,
        })

    rows: list[dict] = []
    seqs: list[dict[str, np.ndarray]] = []
    for p in (0, 1):
        gae = 0.0
        for row in reversed(per_player[p]):
            nonterminal = 0.0 if row["done"] else 1.0
            delta = float(row["reward"]) + agent.gamma * float(row["next_value"]) * nonterminal - float(row["value"])
            gae = delta + agent.gamma * gae_lambda * nonterminal * gae
            row["advantage"] = gae
            row["return"] = gae + float(row["value"])
            rows.append(row)
        if per_player[p]:
            seqs.append(rows_to_batch(per_player[p]))

    batch = rows_to_batch(rows)
    batch.update({
        "winner": winner,
        "sequences": seqs,
    })
    return batch


def rows_to_batch(rows: list[dict]) -> dict[str, np.ndarray]:
    return {
        "obs": np.asarray([r["obs"] for r in rows], dtype=np.float32),
        "mask": np.asarray([r["mask"] for r in rows], dtype=bool),
        "action": np.asarray([r["action"] for r in rows], dtype=np.int64),
        "old_logp": np.asarray([r["old_logp"] for r in rows], dtype=np.float32),
        "return": np.asarray([r["return"] for r in rows], dtype=np.float32),
        "advantage": np.asarray([r["advantage"] for r in rows], dtype=np.float32),
    }


def collect_episode_vs_opponent(
    env: JunqiEnv,
    agent: PPOAgent,
    opponent: Agent,
    *,
    ppo_player: int,
    seed: int,
    gae_lambda: float = 0.95,
) -> dict[str, np.ndarray]:
    env.reset(seed=seed)
    agent.reset_memory()
    pending: tuple[np.ndarray, np.ndarray, int, float, float] | None = None
    accum = 0.0
    rows: list[dict] = []
    stuck_loser: int | None = None

    while not env.done:
        p = env.current_player
        if not env.legal_actions(p):
            stuck_loser = p
            break
        if p == ppo_player:
            obs = env.observe(p)
            mask = env.legal_mask(p)
            action, logp, value = agent.act_with_info(env, p, stochastic=True)
            if pending is not None:
                o0, m0, a0, lp0, v0 = pending
                rows.append({
                    "obs": o0,
                    "mask": m0,
                    "action": a0,
                    "old_logp": lp0,
                    "value": v0,
                    "next_value": value,
                    "reward": accum,
                    "done": False,
                })
            pending = (obs, mask, action, logp, value)
            accum = 0.0
        else:
            action = opponent.act(env, p)

        _, _, _, info = env.step(action)
        shaping = info.get("shaping", (0.0, 0.0))
        accum += shaping[ppo_player]

    winner = 1 - stuck_loser if stuck_loser is not None else env.winner
    if pending is not None:
        o0, m0, a0, lp0, v0 = pending
        rows.append({
            "obs": o0,
            "mask": m0,
            "action": a0,
            "old_logp": lp0,
            "value": v0,
            "next_value": 0.0,
            "reward": terminal_reward(winner, ppo_player) + accum,
            "done": True,
        })

    gae = 0.0
    for row in reversed(rows):
        nonterminal = 0.0 if row["done"] else 1.0
        delta = float(row["reward"]) + agent.gamma * float(row["next_value"]) * nonterminal - float(row["value"])
        gae = delta + agent.gamma * gae_lambda * nonterminal * gae
        row["advantage"] = gae
        row["return"] = gae + float(row["value"])

    batch = rows_to_batch(rows)
    batch.update({
        "winner": winner,
        "sequences": [rows_to_batch(rows)] if rows else [],
    })
    return batch


def concat_batches(batches: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = ["obs", "mask", "action", "old_logp", "return", "advantage"]
    out = {k: np.concatenate([b[k] for b in batches], axis=0) for k in keys}
    out["sequences"] = [seq for b in batches for seq in b.get("sequences", [])]
    return out


def maybe_init_from_nfsp(agent: PPOAgent, cfg_dict: dict, checkpoint: str, device: str) -> None:
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    nfsp = NFSPAgent(game_cfg, cfg_dict.get("network", {}), cfg_dict.get("nfsp", {}), device=device)
    sd = torch.load(checkpoint, map_location=device)
    nfsp.load_state_dict(sd)
    copy_nfsp_policy_to_ppo(nfsp.policy, agent.net)


def load_matching_weights(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> list[str]:
    current = model.state_dict()
    matched = {k: v for k, v in state_dict.items() if k in current and current[k].shape == v.shape}
    current.update(matched)
    model.load_state_dict(current)
    return sorted(matched)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练轻量 PPO baseline")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument(
        "--variant-configs",
        nargs="*",
        default=[],
        help="额外 rollout 棋局配置；需与主 config 棋盘尺寸/动作空间一致",
    )
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--rollout-episodes", type=int, default=20)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--init-nfsp-checkpoint", default=None)
    parser.add_argument("--init-policy-value-checkpoint", default=None)
    parser.add_argument("--init-ppo-checkpoint", default=None)
    parser.add_argument(
        "--opponents",
        nargs="+",
        choices=["self", "heuristic", "random"],
        default=["self"],
        help="rollout 中轮换的训练对手；self 表示 PPO 自博弈",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=200)
    parser.add_argument("--out-dir", default="runs/ppo_baseline")
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    net_cfg = cfg_dict.get("network", {})
    rollout_cfgs = [game_cfg]
    for path in args.variant_configs:
        variant_dict = load_config(path)
        variant_cfg = game_config_from_dict(variant_dict.get("game", {}))
        if variant_cfg.height != game_cfg.height or variant_cfg.width != game_cfg.width:
            raise ValueError(f"variant config {path} 与主 config 棋盘尺寸不一致")
        rollout_cfgs.append(variant_cfg)
    device = resolve_device(args.device)
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    agent = PPOAgent(
        game_cfg,
        net_cfg,
        lr=args.lr,
        gamma=args.gamma,
        clip_eps=args.clip_eps,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        device=device,
        seed=args.seed,
    )
    if args.init_nfsp_checkpoint:
        maybe_init_from_nfsp(agent, cfg_dict, args.init_nfsp_checkpoint, device)
        print(f"[初始化] PPO policy <- NFSP average {args.init_nfsp_checkpoint}", flush=True)
    if args.init_policy_value_checkpoint:
        sd = torch.load(args.init_policy_value_checkpoint, map_location=device)
        if agent.is_recurrent:
            matched = load_matching_weights(agent.net, sd["model"])
            print(
                f"[初始化] recurrent PPO 部分加载 policy/value <- {args.init_policy_value_checkpoint} "
                f"matched={len(matched)}",
                flush=True,
            )
        else:
            agent.net.load_state_dict(sd["model"])
            print(f"[初始化] PPO policy/value <- {args.init_policy_value_checkpoint}", flush=True)
    if args.init_ppo_checkpoint:
        sd = torch.load(args.init_ppo_checkpoint, map_location=device)
        agent.load_state_dict(sd["agent"])
        print(f"[初始化] PPO checkpoint <- {args.init_ppo_checkpoint}", flush=True)

    rollout_envs = [JunqiEnv(c) for c in rollout_cfgs]
    env = rollout_envs[0]
    greedy = PPOGreedyAgent(agent)
    stochastic = PPOStochasticAgent(agent)
    heur = HeuristicAgent(seed=args.seed + 12)
    oracle = OracleExpertAgent(seed=args.seed + 13)
    train_opponents: dict[str, Agent] = {
        "random": RandomAgent(seed=args.seed + 101),
        "heuristic": HeuristicAgent(seed=args.seed + 102),
    }
    history: list[dict] = []
    t0 = time.time()
    rollout_rng = np.random.default_rng(args.seed + 777)
    print(
        f"[配置] episodes={args.episodes} rollout={args.rollout_episodes} "
        f"variants={len(rollout_envs)} device={device} out={out_dir}",
        flush=True,
    )

    ep = 0
    while ep < args.episodes:
        batches = []
        winners = {0: 0, 1: 0, None: 0}
        for _ in range(min(args.rollout_episodes, args.episodes - ep)):
            ep += 1
            rollout_env = rollout_envs[int(rollout_rng.integers(0, len(rollout_envs)))]
            opponent_name = args.opponents[int(rollout_rng.integers(0, len(args.opponents)))]
            if opponent_name == "self":
                b = collect_episode(
                    rollout_env,
                    agent,
                    seed=args.seed * 1_000_003 + ep,
                    gae_lambda=args.gae_lambda,
                )
            else:
                b = collect_episode_vs_opponent(
                    rollout_env,
                    agent,
                    train_opponents[opponent_name],
                    ppo_player=ep % 2,
                    seed=args.seed * 1_000_003 + ep,
                    gae_lambda=args.gae_lambda,
                )
            batches.append(b)
            winners[b["winner"]] += 1
        batch = concat_batches(batches)
        stats = agent.update(
            batch["obs"],
            batch["mask"],
            batch["action"],
            batch["old_logp"],
            batch["return"],
            batch["advantage"],
            epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            seed=args.seed * 10_000 + ep,
            sequences=batch.get("sequences"),
        )
        print(
            f"[{ep}/{args.episodes}] samples={len(batch['obs'])} "
            f"P0胜={winners[0]} P1胜={winners[1]} 和={winners[None]} "
            f"policy={stats['policy_loss']:.4f} value={stats['value_loss']:.4f} entropy={stats['entropy']:.3f}",
            flush=True,
        )

        if ep % args.checkpoint_every == 0 or ep >= args.episodes:
            ckpt = out_dir / f"ppo_ep{ep}.pt"
            torch.save({"agent": agent.state_dict(), "config": cfg_dict}, ckpt)
            torch.save({"agent": agent.state_dict(), "config": cfg_dict}, out_dir / "ppo_latest.pt")
            print(f"  [存档] {ckpt}", flush=True)

        if ep % args.eval_every == 0 or ep >= args.episodes:
            gr_heur = evaluate(greedy, heur, game_cfg, games=args.eval_games, base_seed=30_000 + ep)
            gr_oracle = evaluate(greedy, oracle, game_cfg, games=args.eval_games, base_seed=40_000 + ep)
            st_heur = evaluate(stochastic, heur, game_cfg, games=args.eval_games, base_seed=50_000 + ep)
            st_oracle = evaluate(stochastic, oracle, game_cfg, games=args.eval_games, base_seed=60_000 + ep)
            print(f"  [评估@{ep}] Greedy vs Heuristic: {gr_heur}", flush=True)
            print(f"  [评估@{ep}] Greedy vs Oracle: {gr_oracle}", flush=True)
            print(f"  [评估@{ep}] Stoch vs Heuristic: {st_heur}", flush=True)
            print(f"  [评估@{ep}] Stoch vs Oracle: {st_oracle}", flush=True)
            history.append({
                "episode": ep,
                "greedy_vs_heuristic_score": gr_heur.score,
                "greedy_vs_oracle_score": gr_oracle.score,
                "stochastic_vs_heuristic_score": st_heur.score,
                "stochastic_vs_oracle_score": st_oracle.score,
            })
            with open(out_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"[完成] 用时 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
