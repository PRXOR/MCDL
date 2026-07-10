"""Evaluate a Ray/RLlib PPO checkpoint with the project evaluator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.agents.base import Agent
from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.evaluate import evaluate
from junqi.train.rllib_mask import JunqiRLlibMaskedEnv, register_action_mask_model
from junqi.train.sb3_env import JunqiSB3Env
from junqi.train.train import resolve_device


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class RLlibAgentAdapter(Agent):
    def __init__(self, algo, *, explore: bool = False, action_mask: bool = False, rng: np.random.Generator | None = None) -> None:
        self.algo = algo
        self.explore = bool(explore)
        self.action_mask = bool(action_mask)
        self._rng = rng or np.random.default_rng()
        model = algo.get_policy().model if self.action_mask else None
        self.privileged_critic_size = int(getattr(model, "privileged_critic_size", 0))

    def act(self, env: JunqiEnv, player: int) -> int:
        raw_obs = env.observe(player).astype(np.float32)
        if self.action_mask:
            obs = {
                "obs": raw_obs,
                "action_mask": env.legal_mask(player).astype(np.float32),
            }
            if self.privileged_critic_size > 0:
                obs["critic_obs"] = np.zeros(self.privileged_critic_size, dtype=np.float32)
        else:
            obs = raw_obs
        try:
            action = self.algo.compute_single_action(obs, explore=self.explore)
        except TypeError:
            action = self.algo.compute_single_action(obs)
        if isinstance(action, tuple):
            action = action[0]
        legal = env.legal_actions(player)
        if not legal:
            return 0
        action = int(action)
        if action in legal:
            return action
        return int(self._rng.choice(legal))


def make_env_creator(game_cfg, *, action_mask: bool = False):
    def _creator(env_config=None):
        env_config = env_config or {}
        env_cls = JunqiRLlibMaskedEnv if action_mask else JunqiSB3Env
        env_kwargs = {
            "opponent_name": env_config.get("opponent", "heuristic"),
            "seed": int(env_config.get("seed", 0)),
            "alternate_player": bool(env_config.get("alternate_player", True)),
        }
        if action_mask:
            env_kwargs.update({
                "privileged_critic": bool(env_config.get("privileged_critic", False)),
                "privileged_critic_normalizer": float(
                    env_config.get("privileged_critic_normalizer", 3000.0)
                ),
            })
        return env_cls(game_cfg, **env_kwargs)

    return _creator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RLlib PPO Junqi policy")
    parser.add_argument("--config", default="configs/ladder7.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--action-mask", action="store_true", help="checkpoint uses the RLlib action-mask model")
    args = parser.parse_args()

    try:
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
        from ray.tune.registry import register_env
    except ImportError as exc:
        raise SystemExit("ray[rllib] is not installed. Run: pip install 'ray[rllib]'") from exc

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    device = resolve_device(args.device)
    if args.action_mask:
        register_action_mask_model()
    register_env("junqi_rllib", make_env_creator(game_cfg, action_mask=args.action_mask))
    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=1)
    checkpoint = str(Path(args.checkpoint).resolve())
    algo = Algorithm.from_checkpoint(checkpoint)
    try:
        policy = RLlibAgentAdapter(algo, explore=args.explore, action_mask=args.action_mask)
        opponents = {
            "heuristic": HeuristicAgent(seed=args.seed + 12),
            "oracle": OracleExpertAgent(seed=args.seed + 13),
        }
        mode = "explore" if args.explore else "deterministic"
        print(f"checkpoint={checkpoint}", flush=True)
        print(f"device={device} games={args.games} mode={mode} action_mask={args.action_mask}", flush=True)
        for name, opp in opponents.items():
            res = evaluate(policy, opp, game_cfg, games=args.games, base_seed=100_000 + args.seed * 10_000)
            print(f"rllib_{mode:13s} vs_{name:9s} {res}", flush=True)
    finally:
        algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
