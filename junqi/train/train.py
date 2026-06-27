"""训练入口：按 config 组装 NFSP 自博弈，训练、评估、存档。

用法:
    python -m junqi.train.train --config configs/minimal.yaml
    python -m junqi.train.train --config configs/minimal.yaml --episodes 5000 --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ..agents.nfsp import AveragePolicyAgent, BestResponsePolicyAgent, NFSPAgent
from ..agents.heuristic_agent import HeuristicAgent
from ..agents.oracle_expert import OracleExpertAgent
from ..game.config import game_config_from_dict
from ..game.env import JunqiEnv
from .evaluate import evaluate
from .selfplay import run_selfplay_episode


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(pref: str) -> str:
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pref


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_agent(cfg_dict: dict, device: str, seed: int) -> tuple[NFSPAgent, JunqiEnv]:
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    net_cfg = cfg_dict.get("network", {})
    nfsp_cfg = cfg_dict.get("nfsp", {})
    env = JunqiEnv(game_cfg)
    agent = NFSPAgent(game_cfg, net_cfg, nfsp_cfg, device=device, seed=seed)
    return agent, env


def main() -> None:
    parser = argparse.ArgumentParser(description="NFSP 训练极简军棋")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument("--episodes", type=int, default=None, help="覆盖 config 的对局数")
    parser.add_argument("--device", default=None, help="auto|cpu|cuda，覆盖 config")
    parser.add_argument("--out-dir", default=None, help="覆盖 config 的输出目录")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--init-checkpoint", default=None, help="加载 NFSP 预训练/恢复 checkpoint")
    parser.add_argument("--init-average-only", action="store_true", help="只从 init checkpoint 加载 average policy 与 SL reservoir，不加载 RL/Q 网络")
    parser.add_argument("--sl-freeze-steps", type=int, default=None, help="覆盖 nfsp.sl_freeze_steps")
    parser.add_argument("--sl-lr", type=float, default=None, help="覆盖 nfsp.sl_lr")
    parser.add_argument("--rl-lr", type=float, default=None, help="覆盖 nfsp.rl_lr")
    parser.add_argument("--epsilon-start", type=float, default=None, help="覆盖 nfsp.epsilon_start")
    parser.add_argument("--epsilon-end", type=float, default=None, help="覆盖 nfsp.epsilon_end")
    parser.add_argument("--n-step-return", type=int, default=None, help="覆盖 nfsp.n_step_return")
    parser.add_argument("--dueling-dqn", action="store_true", help="启用 DQN dueling Q head")
    parser.add_argument("--expert-reg-weight", type=float, default=None, help="SL 更新时保持初始 expert policy 的 KL 正则权重")
    parser.add_argument("--expert-reg-steps", type=int, default=None, help="expert policy 正则持续的环境 step 数；<=0 表示全程")
    parser.add_argument("--expert-reg-temperature", type=float, default=None, help="expert policy KL 正则温度")
    parser.add_argument("--expert-sl-fraction", type=float, default=None, help="SL batch 中强制抽取 expert reservoir 样本的比例")
    parser.add_argument("--mark-existing-sl-as-expert", action="store_true", help="加载 checkpoint 后把已有 SL reservoir 标记为 expert 数据")
    parser.add_argument("--save-buffers", action="store_true", help="checkpoint 中包含 SL reservoir，便于完整恢复训练")
    parser.add_argument("--eval-every", type=int, default=None, help="覆盖评估间隔")
    parser.add_argument("--eval-games", type=int, default=None, help="覆盖每次评估局数")
    parser.add_argument("--checkpoint-every", type=int, default=None, help="覆盖存档间隔")
    parser.add_argument("--log-every", type=int, default=None, help="覆盖日志间隔")
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    if args.sl_freeze_steps is not None:
        cfg_dict.setdefault("nfsp", {})["sl_freeze_steps"] = args.sl_freeze_steps
    if args.sl_lr is not None:
        cfg_dict.setdefault("nfsp", {})["sl_lr"] = args.sl_lr
    if args.rl_lr is not None:
        cfg_dict.setdefault("nfsp", {})["rl_lr"] = args.rl_lr
    if args.epsilon_start is not None:
        cfg_dict.setdefault("nfsp", {})["epsilon_start"] = args.epsilon_start
    if args.epsilon_end is not None:
        cfg_dict.setdefault("nfsp", {})["epsilon_end"] = args.epsilon_end
    if args.n_step_return is not None:
        cfg_dict.setdefault("nfsp", {})["n_step_return"] = args.n_step_return
    if args.dueling_dqn:
        cfg_dict.setdefault("nfsp", {})["dueling_dqn"] = True
    if args.expert_reg_weight is not None:
        cfg_dict.setdefault("nfsp", {})["expert_reg_weight"] = args.expert_reg_weight
    if args.expert_reg_steps is not None:
        cfg_dict.setdefault("nfsp", {})["expert_reg_steps"] = args.expert_reg_steps
    if args.expert_reg_temperature is not None:
        cfg_dict.setdefault("nfsp", {})["expert_reg_temperature"] = args.expert_reg_temperature
    if args.expert_sl_fraction is not None:
        cfg_dict.setdefault("nfsp", {})["expert_sl_fraction"] = args.expert_sl_fraction
    train_cfg = cfg_dict.get("train", {})

    episodes = args.episodes if args.episodes is not None else int(train_cfg.get("episodes", 20000))
    device = resolve_device(args.device or train_cfg.get("device", "auto"))
    out_dir = Path(args.out_dir or train_cfg.get("out_dir", "runs/minimal"))
    seed = args.seed if args.seed is not None else int(train_cfg.get("seed", 0))
    log_every = args.log_every if args.log_every is not None else int(train_cfg.get("log_every", 200))
    eval_every = args.eval_every if args.eval_every is not None else int(train_cfg.get("eval_every", 2000))
    eval_games = args.eval_games if args.eval_games is not None else int(train_cfg.get("eval_games", 200))
    ckpt_every = args.checkpoint_every if args.checkpoint_every is not None else int(train_cfg.get("checkpoint_every", 2000))

    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[配置] episodes={episodes} device={device} out_dir={out_dir} seed={seed}")

    agent, env = build_agent(cfg_dict, device, seed)
    if args.init_checkpoint:
        sd = torch.load(args.init_checkpoint, map_location=device)
        if args.init_average_only:
            agent.policy.load_state_dict(sd["policy"])
            agent.sl_learn_steps = sd.get("sl_learn_steps", 0)
            agent._step_counter = sd.get("step_counter", agent._step_counter)
            if "sl_buffer" in sd:
                agent.sl_buffer.load_state_dict(sd["sl_buffer"])
            print(f"[初始化] average policy / SL buffer <- {args.init_checkpoint}")
        else:
            agent.load_state_dict(sd)
            print(f"[初始化] NFSP checkpoint <- {args.init_checkpoint}")
    if args.mark_existing_sl_as_expert:
        agent.sl_buffer.mark_existing_as_expert()
        print(f"[专家样本] 标记已有 SL reservoir 为 expert: {agent.sl_buffer.expert_size}")
    if agent.expert_reg_weight > 0.0 and agent.expert_policy is None:
        agent.set_expert_policy_anchor_from_current()
        print(
            f"[专家保持] KL weight={agent.expert_reg_weight:.3f} "
            f"steps={agent.expert_reg_steps} temp={agent.expert_reg_temperature:.2f}"
        )
    game_cfg = env.cfg
    print(
        f"[环境] 棋盘 {game_cfg.height}x{game_cfg.width} 每方 {game_cfg.pieces_per_player} 子 "
        f"obs_dim={env.obs_size} actions={env.num_actions}"
    )
    print(
        f"[NFSP] eta={agent.eta:.3f} rl_only_br_transitions={agent.rl_only_br_transitions} "
        f"n_step={agent.n_step_return} expert_reg={agent.expert_reg_weight:.3f} "
        f"expert_sl_fraction={agent.expert_sl_fraction:.2f}"
    )

    heur_opp = HeuristicAgent(seed=seed + 2)
    oracle_opp = OracleExpertAgent(seed=seed + 3)
    br_agent = BestResponsePolicyAgent(agent)
    avg_greedy = AveragePolicyAgent(agent, stochastic=False)
    avg_stochastic = AveragePolicyAgent(agent, stochastic=True)

    history: list[dict] = []
    win_counts = {0: 0, 1: 0, None: 0}
    t0 = time.time()

    for ep in range(1, episodes + 1):
        winner = run_selfplay_episode(env, agent, seed=seed * 1_000_003 + ep)
        win_counts[winner] += 1

        if ep % log_every == 0:
            dt = time.time() - t0
            eps_per_s = ep / dt if dt > 0 else 0.0
            print(
                f"[{ep}/{episodes}] eps/s={eps_per_s:.1f} "
                f"P0胜={win_counts[0]} P1胜={win_counts[1]} 和={win_counts[None]} "
                f"eps_rl={agent.rl.epsilon():.3f} "
                f"rl_buf={len(agent.rl.buffer)} sl_buf={len(agent.sl_buffer)}"
            )

        if ep % eval_every == 0:
            br_heur = evaluate(br_agent, heur_opp, game_cfg, games=eval_games, base_seed=30000 + ep)
            br_oracle = evaluate(br_agent, oracle_opp, game_cfg, games=eval_games, base_seed=40000 + ep)
            gr_heur = evaluate(avg_greedy, heur_opp, game_cfg, games=eval_games, base_seed=50000 + ep)
            gr_oracle = evaluate(avg_greedy, oracle_opp, game_cfg, games=eval_games, base_seed=60000 + ep)
            st_heur = evaluate(avg_stochastic, heur_opp, game_cfg, games=eval_games, base_seed=70000 + ep)
            st_oracle = evaluate(avg_stochastic, oracle_opp, game_cfg, games=eval_games, base_seed=80000 + ep)
            print(f"  [评估@{ep}] BR vs Heuristic: {br_heur}")
            print(f"  [评估@{ep}] BR vs Oracle: {br_oracle}")
            print(f"  [评估@{ep}] GreedyAvg vs Heuristic: {gr_heur}")
            print(f"  [评估@{ep}] GreedyAvg vs Oracle: {gr_oracle}")
            print(f"  [评估@{ep}] StochAvg vs Heuristic: {st_heur}")
            print(f"  [评估@{ep}] StochAvg vs Oracle: {st_oracle}")
            history.append({
                "episode": ep,
                "br_vs_heuristic_winrate": br_heur.win_rate,
                "br_vs_heuristic_score": br_heur.score,
                "br_vs_oracle_winrate": br_oracle.win_rate,
                "br_vs_oracle_score": br_oracle.score,
                "greedy_vs_heuristic_winrate": gr_heur.win_rate,
                "greedy_vs_heuristic_score": gr_heur.score,
                "greedy_vs_oracle_winrate": gr_oracle.win_rate,
                "greedy_vs_oracle_score": gr_oracle.score,
                "stochastic_vs_heuristic_winrate": st_heur.win_rate,
                "stochastic_vs_heuristic_score": st_heur.score,
                "stochastic_vs_oracle_winrate": st_oracle.win_rate,
                "stochastic_vs_oracle_score": st_oracle.score,
            })
            with open(out_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, ensure_ascii=False, indent=2)

        if ep % ckpt_every == 0:
            ckpt_path = out_dir / f"nfsp_ep{ep}.pt"
            torch.save(agent.state_dict(include_buffers=args.save_buffers), ckpt_path)
            torch.save(agent.state_dict(include_buffers=args.save_buffers), out_dir / "nfsp_latest.pt")
            print(f"  [存档] {ckpt_path}")

    # 收尾存档
    torch.save(agent.state_dict(include_buffers=args.save_buffers), out_dir / "nfsp_latest.pt")
    print(f"[完成] 用时 {time.time() - t0:.1f}s，最终模型 -> {out_dir / 'nfsp_latest.pt'}")


if __name__ == "__main__":
    main()
