"""Evaluate a Stable-Baselines3 PPO checkpoint with the project evaluator."""

from __future__ import annotations

import argparse
import sys

import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.game.config import game_config_from_dict
from junqi.train.evaluate import evaluate
from junqi.train.sb3_env import SB3AgentAdapter
from junqi.train.train import resolve_device


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SB3 PPO Junqi policy")
    parser.add_argument("--config", default="configs/ladder7.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stochastic", action="store_true", help="sample actions instead of deterministic SB3 predict")
    args = parser.parse_args()

    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise SystemExit("stable-baselines3 is not installed. Run: pip install stable-baselines3") from exc

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    device = resolve_device(args.device)
    model = PPO.load(args.checkpoint, device=device)
    policy = SB3AgentAdapter(model, deterministic=not args.stochastic)
    opponents = {
        "heuristic": HeuristicAgent(seed=args.seed + 12),
        "oracle": OracleExpertAgent(seed=args.seed + 13),
    }
    mode = "stochastic" if args.stochastic else "deterministic"
    print(f"checkpoint={args.checkpoint}", flush=True)
    print(f"device={device} games={args.games} mode={mode}", flush=True)
    for name, opp in opponents.items():
        res = evaluate(policy, opp, game_cfg, games=args.games, base_seed=100_000 + args.seed * 10_000)
        print(f"sb3_{mode:13s} vs_{name:9s} {res}", flush=True)


if __name__ == "__main__":
    main()
