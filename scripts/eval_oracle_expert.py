"""评估完全明棋 OracleExpertAgent。

Oracle 使用上帝视角，只用于 teacher / benchmark，不代表最终迷雾策略。
"""

from __future__ import annotations

import argparse
import sys

import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.agents.random_agent import RandomAgent
from junqi.game.config import game_config_from_dict
from junqi.train.evaluate import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="评估完全明棋 oracle expert")
    parser.add_argument("--config", default="configs/junqi_full.yaml")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))

    oracle = OracleExpertAgent(seed=args.seed)
    opponents = {
        "random": RandomAgent(seed=args.seed + 11),
        "heuristic": HeuristicAgent(seed=args.seed + 12),
    }
    print(f"agent=oracle_full_info config={args.config} games={args.games}", flush=True)
    for name, opponent in opponents.items():
        result = evaluate(
            oracle,
            opponent,
            game_cfg,
            games=args.games,
            base_seed=200_000 + args.seed * 10_000,
        )
        print(f"oracle vs_{name:9s} {result}", flush=True)


if __name__ == "__main__":
    main()
