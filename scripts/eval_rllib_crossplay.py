"""Pairwise cross-play for RLlib Junqi checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.evaluate import evaluate
from junqi.train.rllib_mask import register_action_mask_model
from scripts.eval_rllib_policy import RLlibAgentAdapter, make_env_creator


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pairwise RLlib checkpoint cross-play")
    parser.add_argument("--config", default="configs/junqi_full.yaml")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--action-mask", action="store_true")
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--out", default="runs/eval_league/crossplay.jsonl")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    if args.names is not None and len(args.names) != len(args.checkpoints):
        raise SystemExit("--names length must match --checkpoints length")
    names = args.names or [Path(path).name for path in args.checkpoints]

    try:
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
        from ray.tune.registry import register_env
    except ImportError as exc:
        raise SystemExit("ray[rllib] is not installed. Run: pip install 'ray[rllib]'") from exc

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    if args.action_mask:
        register_action_mask_model()
    register_env("junqi_rllib", make_env_creator(game_cfg, action_mask=args.action_mask))
    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.append:
        out_path.unlink()

    rows: list[dict] = []
    algos = []
    try:
        for checkpoint in args.checkpoints:
            algos.append(Algorithm.from_checkpoint(str(Path(checkpoint).resolve())))
        agents = [
            RLlibAgentAdapter(algo, explore=args.explore, action_mask=args.action_mask)
            for algo in algos
        ]
        for i, (name_a, agent_a) in enumerate(zip(names, agents)):
            for j, (name_b, agent_b) in enumerate(zip(names, agents)):
                if i == j:
                    continue
                for seed in args.seeds:
                    result = evaluate(
                        agent_a,
                        agent_b,
                        game_cfg,
                        games=args.games,
                        base_seed=50_000 + seed * 10_000 + i * 1_000 + j * 100,
                    )
                    row = {
                        "name": name_a,
                        "opponent": name_b,
                        "checkpoint": args.checkpoints[i],
                        "opponent_checkpoint": args.checkpoints[j],
                        "seed": seed,
                        "games": args.games,
                        "score": result.score,
                        "win": result.wins,
                        "loss": result.losses,
                        "draw": result.draws,
                    }
                    rows.append(row)
                    with open(out_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(
                        f"{name_a:24s} vs {name_b:24s} seed={seed:<4d} "
                        f"score={result.score:.3f}",
                        flush=True,
                    )
    finally:
        for algo in algos:
            algo.stop()
        ray.shutdown()

    print("\nsummary", flush=True)
    for name in names:
        group = [row for row in rows if row["name"] == name]
        if not group:
            continue
        scores = np.asarray([row["score"] for row in group], dtype=np.float64)
        print(
            f"{name:24s} cross_mean={scores.mean():.3f} cross_std={scores.std(ddof=0):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
