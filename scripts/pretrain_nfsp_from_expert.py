"""用 NN 启发式专家生成数据，监督预训练 NFSP 的 average policy。

流程：
    1. 加载 `ExpertSearchAgent` checkpoint。
    2. 让 expert 自对弈或对 baseline 对弈，收集 (obs, action)。
    3. 用交叉熵训练 NFSPAgent.policy。
    4. 保存完整 NFSP state_dict，后续可用 `train.py --init-checkpoint` 接着自博弈。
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

from junqi.agents.expert_search import ExpertSearchAgent
from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.nfsp import AveragePolicyAgent, NFSPAgent
from junqi.agents.random_agent import RandomAgent
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.evaluate import evaluate
from junqi.train.train import resolve_device, set_seed


def copy_expert_policy_to_nfsp(expert: ExpertSearchAgent, agent: NFSPAgent) -> None:
    """把 PolicyValueNet 的 policy 路径直接拷贝到 NFSP policy CNN。

    这比只用数据蒸馏更接近 teacher policy，要求两边网络结构使用相同 CNN trunk/head。
    """
    if not hasattr(agent.policy, "conv") or not hasattr(agent.policy, "head"):
        raise ValueError("copy_expert_policy 需要 NFSP policy 使用 CNN 网络")
    agent.policy.conv.load_state_dict(expert.net.trunk.state_dict())
    # PolicyValueNet.head 是 ConvNet.head 去掉最终动作 linear 的前缀。
    for src, dst in zip(expert.net.head, agent.policy.head):
        if hasattr(src, "state_dict") and src.state_dict():
            dst.load_state_dict(src.state_dict())
    agent.policy.head[-1].load_state_dict(expert.net.policy.state_dict())


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_game(
    cfg,
    expert: ExpertSearchAgent,
    *,
    opponent: str,
    seed: int,
    expert_player: int = 0,
) -> tuple[list[np.ndarray], list[int]]:
    env = JunqiEnv(cfg)
    env.reset(seed=seed)
    if opponent == "expert":
        agents = {0: expert, 1: expert}
        record_players = {0, 1}
    elif opponent == "heuristic":
        agents = {
            expert_player: expert,
            1 - expert_player: HeuristicAgent(seed=seed + 1),
        }
        record_players = {expert_player}
    elif opponent == "random":
        agents = {
            expert_player: expert,
            1 - expert_player: RandomAgent(seed=seed + 1),
        }
        record_players = {expert_player}
    else:
        raise ValueError(f"unknown opponent: {opponent}")

    obs_list: list[np.ndarray] = []
    actions: list[int] = []
    while not env.done:
        p = env.current_player
        if not env.legal_actions(p):
            break
        if p in record_players:
            obs_list.append(env.observe(p))
        action = agents[p].act(env, p)
        if p in record_players:
            actions.append(action)
        env.step(action)
    return obs_list, actions


def collect_dataset(
    cfg,
    expert: ExpertSearchAgent,
    *,
    games: int,
    opponents: list[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    obs_all: list[np.ndarray] = []
    act_all: list[int] = []
    total = games * len(opponents)
    with trange(total, desc="collect expert") as pbar:
        for opp_i, opponent in enumerate(opponents):
            for g in range(games):
                expert_player = g % 2
                obs, actions = collect_game(
                    cfg,
                    expert,
                    opponent=opponent,
                    seed=seed + opp_i * 1_000_000 + g,
                    expert_player=expert_player,
                )
                obs_all.extend(obs)
                act_all.extend(actions)
                pbar.update(1)
    return np.asarray(obs_all, dtype=np.float32), np.asarray(act_all, dtype=np.int64)


def pretrain_policy(
    agent: NFSPAgent,
    obs: np.ndarray,
    actions: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> None:
    opt = torch.optim.Adam(agent.policy.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = len(obs)
    device = agent.device
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        total = correct = 0
        loss_sum = 0.0
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            o = torch.as_tensor(obs[idx], device=device)
            a = torch.as_tensor(actions[idx], device=device)
            logits = agent.policy(o)
            loss = F.cross_entropy(logits, a)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), 10.0)
            opt.step()
            with torch.no_grad():
                pred = logits.argmax(dim=1)
                correct += int((pred == a).sum().item())
            total += len(idx)
            loss_sum += float(loss.item()) * len(idx)
        print(
            f"epoch={epoch} loss={loss_sum / max(total, 1):.4f} acc={correct / max(total, 1):.3f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="用专家数据预训练 NFSP average policy")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument("--expert-checkpoint", required=True)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument(
        "--opponents",
        nargs="+",
        choices=["expert", "heuristic", "random"],
        default=["expert", "heuristic", "random"],
        help="每种 opponent 各采集 --games 局；非 expert 对手时 expert 交替执先/后手",
    )
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--prior-weight", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--copy-expert-policy", action="store_true", help="直接把 expert policy 网络权重拷贝到 NFSP policy")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/minimal/nfsp_expert_pretrained.pt")
    parser.add_argument("--eval-games", type=int, default=100)
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    net_cfg = cfg_dict.get("network", {})
    nfsp_cfg = cfg_dict.get("nfsp", {})
    device = resolve_device(args.device)
    set_seed(args.seed)

    expert = ExpertSearchAgent.from_checkpoint(
        game_cfg,
        args.expert_checkpoint,
        depth=args.depth,
        top_k=args.top_k,
        prior_weight=args.prior_weight,
        device=device,
    )
    obs, actions = collect_dataset(
        game_cfg,
        expert,
        games=args.games,
        opponents=args.opponents,
        seed=args.seed * 100_000,
    )
    print(f"dataset obs={obs.shape} actions={actions.shape}")

    agent = NFSPAgent(game_cfg, net_cfg, nfsp_cfg, device=device, seed=args.seed)
    if args.copy_expert_policy:
        copy_expert_policy_to_nfsp(expert, agent)
        print("copied expert policy weights into NFSP average policy")
    pretrain_policy(
        agent,
        obs,
        actions,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    rng = np.random.default_rng(args.seed + 999)
    for o, a in zip(obs, actions):
        agent.sl_buffer.add(o, int(a), rng)
    agent.sl_buffer.mark_existing_as_expert()
    print(f"seeded sl_buffer size={len(agent.sl_buffer)} seen={agent.sl_buffer.total_seen}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agent.state_dict(include_buffers=True), out)
    print(f"saved {out}")

    avg = AveragePolicyAgent(agent, stochastic=True)
    print("pretrained stochastic vs random   ", evaluate(avg, RandomAgent(seed=11), game_cfg, games=args.eval_games))
    print("pretrained stochastic vs heuristic", evaluate(avg, HeuristicAgent(seed=12), game_cfg, games=args.eval_games))


if __name__ == "__main__":
    main()
