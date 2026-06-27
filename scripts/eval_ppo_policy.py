"""评估 PPO checkpoint 的 greedy / stochastic policy。"""

from __future__ import annotations

import argparse
import sys

import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.agents.ppo import PPOAgent, PPOAnnealedStochasticAgent, PPOGreedyAgent, PPOStochasticAgent
from junqi.game.config import game_config_from_dict
from junqi.train.evaluate import evaluate
from junqi.train.train import resolve_device


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="评估 PPO policy")
    parser.add_argument("--config", default="configs/minimal.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0, help="stochastic policy sampling temperature")
    parser.add_argument("--temperature-start", type=float, default=None, help="annealed stochastic start temperature")
    parser.add_argument("--temperature-end", type=float, default=None, help="annealed stochastic end temperature")
    parser.add_argument("--temperature-power", type=float, default=1.0, help="annealing curve power")
    parser.add_argument("--modes", nargs="+", default=["greedy", "stochastic"], choices=["greedy", "stochastic"])
    parser.add_argument("--opponents", nargs="+", default=["heuristic", "oracle"], choices=["heuristic", "oracle"])
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    device = resolve_device(args.device)
    agent = PPOAgent(game_cfg, cfg_dict.get("network", {}), device=device, seed=args.seed)
    sd = torch.load(args.checkpoint, map_location=device)
    agent.load_state_dict(sd["agent"])
    print(f"checkpoint={args.checkpoint}", flush=True)
    annealed = args.temperature_start is not None or args.temperature_end is not None
    temperature_start = args.temperature if args.temperature_start is None else args.temperature_start
    temperature_end = args.temperature if args.temperature_end is None else args.temperature_end
    if annealed:
        stochastic = PPOAnnealedStochasticAgent(
            agent,
            start=temperature_start,
            end=temperature_end,
            power=args.temperature_power,
        )
        stochastic_label = f"annealed({temperature_start:g}->{temperature_end:g},p={args.temperature_power:g})"
    else:
        stochastic = PPOStochasticAgent(agent, temperature=args.temperature)
        stochastic_label = f"stochastic(t={args.temperature:g})"
    print(
        f"device={device} games={args.games} temperature={args.temperature} "
        f"temperature_start={temperature_start} temperature_end={temperature_end} "
        f"temperature_power={args.temperature_power}",
        flush=True,
    )

    all_modes = {
        "greedy": PPOGreedyAgent(agent),
        "stochastic": stochastic,
    }
    mode_labels = {"greedy": "greedy", "stochastic": stochastic_label}
    all_opponents = {
        "heuristic": HeuristicAgent(seed=args.seed + 12),
        "oracle": OracleExpertAgent(seed=args.seed + 13),
    }
    for mode_name in args.modes:
        policy = all_modes[mode_name]
        for opp_name in args.opponents:
            opp = all_opponents[opp_name]
            res = evaluate(
                policy,
                opp,
                game_cfg,
                games=args.games,
                base_seed=100_000 + args.seed * 10_000,
            )
            print(f"{mode_labels[mode_name]:24s} vs_{opp_name:9s} {res}", flush=True)


if __name__ == "__main__":
    main()
