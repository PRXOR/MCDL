"""训练 NN 启发式函数（policy-value net）。

默认用 HeuristicAgent vs RandomAgent 生成 teacher 数据：policy head 模仿 teacher 动作，
value head 拟合最终胜负。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import trange

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.random_agent import RandomAgent
from junqi.agents.value_network import build_policy_value_net
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def play_teacher_game(
    cfg, seed: int, *, opponent: str = "heuristic"
) -> tuple[list[np.ndarray], list[int], list[int], int | None]:
    env = JunqiEnv(cfg)
    env.reset(seed=seed)
    if opponent == "random":
        agents = {0: HeuristicAgent(seed=seed + 1), 1: RandomAgent(seed=seed + 2)}
    else:
        agents = {0: HeuristicAgent(seed=seed + 1), 1: HeuristicAgent(seed=seed + 2)}
    obs_list: list[np.ndarray] = []
    actions: list[int] = []
    players: list[int] = []
    while not env.done:
        p = env.current_player
        if not env.legal_actions(p):
            env.done = True
            env.winner = 1 - p
            break
        obs = env.observe(p)
        action = agents[p].act(env, p)
        obs_list.append(obs)
        actions.append(action)
        players.append(p)
        env.step(action)
    return obs_list, actions, players, env.winner


def make_dataset(
    cfg, games: int, seed: int, *, opponent: str = "heuristic"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs_all: list[np.ndarray] = []
    act_all: list[int] = []
    val_all: list[float] = []
    for g in trange(games, desc="collect"):
        obs, actions, players, winner = play_teacher_game(cfg, seed + g, opponent=opponent)
        for o, a, p in zip(obs, actions, players):
            if winner is None:
                v = 0.0
            else:
                v = 1.0 if winner == p else -1.0
            obs_all.append(o)
            act_all.append(a)
            val_all.append(v)
    return (
        np.asarray(obs_all, dtype=np.float32),
        np.asarray(act_all, dtype=np.int64),
        np.asarray(val_all, dtype=np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="训练专家搜索用 policy-value 网络")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/expert_value/policy_value.pt")
    parser.add_argument(
        "--opponent",
        choices=["heuristic", "random"],
        default="heuristic",
        help="teacher 数据中的对手；默认 heuristic 表示双方都由启发式专家产生动作标签",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg_dict = load_config(args.config)
    cfg = game_config_from_dict(cfg_dict.get("game", {}))
    net_cfg = cfg_dict.get("network", {})
    obs, actions, values = make_dataset(
        cfg, args.games, args.seed * 100_000, opponent=args.opponent
    )
    print(f"dataset obs={obs.shape} actions={actions.shape} values={values.shape}")

    device = torch.device(args.device)
    model = build_policy_value_net(cfg, net_cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n = len(obs)
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(n)
        total = pol_total = val_total = 0.0
        for start in range(0, n, args.batch_size):
            idx = order[start : start + args.batch_size]
            o = torch.as_tensor(obs[idx], device=device)
            a = torch.as_tensor(actions[idx], device=device)
            v = torch.as_tensor(values[idx], device=device)
            logits, pred_v = model(o)
            policy_loss = F.cross_entropy(logits, a)
            value_loss = F.mse_loss(pred_v, v)
            loss = policy_loss + value_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            bs = len(idx)
            total += float(loss.item()) * bs
            pol_total += float(policy_loss.item()) * bs
            val_total += float(value_loss.item()) * bs
        print(
            f"epoch={epoch} loss={total/n:.4f} policy={pol_total/n:.4f} value={val_total/n:.4f}",
            flush=True,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg_dict}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
