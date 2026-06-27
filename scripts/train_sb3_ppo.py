"""Train a Stable-Baselines3 PPO baseline on JunqiSB3Env."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.sb3_env import JunqiSB3Env
from junqi.train.train import resolve_device, set_seed


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SB3 PPO Junqi baseline")
    parser.add_argument("--config", default="configs/ladder7.yaml")
    parser.add_argument("--total-timesteps", type=int, default=10000)
    parser.add_argument("--opponent", choices=["heuristic", "random", "mixed"], default="heuristic")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--ent-coef", type=float, default=0.003)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="runs/sb3_ppo_ladder7")
    args = parser.parse_args()

    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise SystemExit("stable-baselines3 is not installed. Run: pip install stable-baselines3") from exc

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    device = resolve_device(args.device)
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = JunqiSB3Env(game_cfg, opponent_name=args.opponent, seed=args.seed, alternate_player=True)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        seed=args.seed,
        device=device,
        verbose=1,
    )
    print(
        f"[config] timesteps={args.total_timesteps} opponent={args.opponent} device={device} out={out_dir}",
        flush=True,
    )
    model.learn(total_timesteps=args.total_timesteps, progress_bar=False)
    model.save(out_dir / "sb3_ppo.zip")
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_dict, f, allow_unicode=True)
    print(f"[saved] {out_dir / 'sb3_ppo.zip'}", flush=True)


if __name__ == "__main__":
    main()
