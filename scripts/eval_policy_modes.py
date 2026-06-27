"""比较 NFSP 平均策略的 greedy 与 stochastic 评估结果。

用法：
    python -u scripts/eval_policy_modes.py --checkpoint runs/minimal/nfsp_latest.pt --games 1000

如果不传 checkpoint，则评估随机初始化的平均策略，仅用于 sanity check。
"""

from __future__ import annotations

import argparse
import sys

import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.nfsp import AveragePolicyAgent, BestResponsePolicyAgent, NFSPAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.game.config import game_config_from_dict
from junqi.train.evaluate import evaluate
from junqi.train.train import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="评估 NFSP 平均策略 greedy/stochastic 模式")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)

    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    net_cfg = cfg_dict.get("network", {})
    nfsp_cfg = dict(cfg_dict.get("nfsp", {}))
    device = resolve_device(args.device)

    sd = None
    if args.checkpoint:
        sd = torch.load(args.checkpoint, map_location=device)
        rl_sd = sd.get("rl", {})
        if rl_sd.get("dueling_dqn", False):
            nfsp_cfg["dueling_dqn"] = True
        if rl_sd.get("double_dqn", False):
            nfsp_cfg["double_dqn"] = True

    agent = NFSPAgent(game_cfg, net_cfg, nfsp_cfg, device=device, seed=args.seed)
    if sd is not None:
        agent.load_state_dict(sd)
        print(f"checkpoint={args.checkpoint}", flush=True)
    else:
        print("checkpoint=<random init>", flush=True)
    print(f"device={device} games={args.games}", flush=True)

    opponents = {
        "heuristic": HeuristicAgent(seed=args.seed + 12),
        "oracle": OracleExpertAgent(seed=args.seed + 13),
    }
    modes = {
        "br": BestResponsePolicyAgent(agent),
        "greedy": AveragePolicyAgent(agent, stochastic=False),
        "stochastic": AveragePolicyAgent(agent, stochastic=True),
    }

    for mode_name, avg_agent in modes.items():
        for opp_name, opp in opponents.items():
            res = evaluate(
                avg_agent,
                opp,
                game_cfg,
                games=args.games,
                base_seed=100_000 + args.seed * 10_000,
            )
            print(f"{mode_name:10s} vs_{opp_name:9s} {res}", flush=True)


if __name__ == "__main__":
    main()
