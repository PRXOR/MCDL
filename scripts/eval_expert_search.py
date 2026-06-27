"""评估 NN 启发式搜索专家。"""

from __future__ import annotations

import argparse
import sys

import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.expert_search import ExpertSearchAgent
from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.game.config import game_config_from_dict
from junqi.train.evaluate import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="评估 ExpertSearchAgent")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--prior-weight", type=float, default=0.5)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--opponents",
        nargs="+",
        choices=["heuristic", "oracle"],
        default=["heuristic", "oracle"],
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    cfg = game_config_from_dict(cfg_dict.get("game", {}))

    if args.checkpoint:
        expert = ExpertSearchAgent.from_checkpoint(
            cfg,
            args.checkpoint,
            depth=args.depth,
            top_k=args.top_k,
            prior_weight=args.prior_weight,
            device=args.device,
        )
        print(f"checkpoint={args.checkpoint}")
    else:
        expert = ExpertSearchAgent(
            cfg, depth=args.depth, top_k=args.top_k,
            prior_weight=args.prior_weight, device=args.device
        )
        print("checkpoint=<random init>")

    if "heuristic" in args.opponents:
        heur = HeuristicAgent(seed=12)
        print("expert vs heuristic", evaluate(expert, heur, cfg, games=args.games, base_seed=20_000))
    if "oracle" in args.opponents:
        oracle = OracleExpertAgent(seed=13)
        print("expert vs oracle   ", evaluate(expert, oracle, cfg, games=args.games, base_seed=30_000))


if __name__ == "__main__":
    main()
