"""Evaluate multiple RLlib checkpoints across multiple seeds.

Default metric is the current project metric:

    combined = 0.5 * vs_heuristic_score + 0.5 * vs_oracle_score
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.game.config import game_config_from_dict
from junqi.train.evaluate import evaluate
from junqi.train.rllib_mask import register_action_mask_model
from scripts.eval_rllib_policy import RLlibAgentAdapter, make_env_creator


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="RLlib checkpoint league evaluation")
    parser.add_argument("--config", default="configs/junqi_full.yaml")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--action-mask", action="store_true")
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--out", default="runs/eval_league/results.jsonl")
    parser.add_argument("--append", action="store_true", help="Append to --out instead of overwriting it")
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
    try:
        for name, checkpoint in zip(names, args.checkpoints):
            algo = Algorithm.from_checkpoint(str(Path(checkpoint).resolve()))
            try:
                policy = RLlibAgentAdapter(algo, explore=args.explore, action_mask=args.action_mask)
                for seed in args.seeds:
                    heur = HeuristicAgent(seed=seed + 12)
                    oracle = OracleExpertAgent(seed=seed + 13)
                    vs_heur = evaluate(policy, heur, game_cfg, games=args.games, base_seed=30_000 + seed * 10_000)
                    vs_oracle = evaluate(policy, oracle, game_cfg, games=args.games, base_seed=40_000 + seed * 10_000)
                    row = {
                        "name": name,
                        "checkpoint": checkpoint,
                        "seed": seed,
                        "games": args.games,
                        "vs_heuristic_score": vs_heur.score,
                        "vs_heuristic_win": vs_heur.wins,
                        "vs_heuristic_loss": vs_heur.losses,
                        "vs_heuristic_draw": vs_heur.draws,
                        "vs_oracle_score": vs_oracle.score,
                        "vs_oracle_win": vs_oracle.wins,
                        "vs_oracle_loss": vs_oracle.losses,
                        "vs_oracle_draw": vs_oracle.draws,
                        "combined_score": 0.5 * (vs_heur.score + vs_oracle.score),
                    }
                    rows.append(row)
                    print(
                        f"{name:24s} seed={seed:<4d} "
                        f"heur={vs_heur.score:.3f} oracle={vs_oracle.score:.3f} "
                        f"combined={row['combined_score']:.3f}",
                        flush=True,
                    )
                    with open(out_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
            finally:
                algo.stop()
    finally:
        ray.shutdown()

    print("\nsummary", flush=True)
    for name in names:
        group = [row for row in rows if row["name"] == name]
        heur_scores = np.asarray([row["vs_heuristic_score"] for row in group], dtype=np.float64)
        oracle_scores = np.asarray([row["vs_oracle_score"] for row in group], dtype=np.float64)
        combined = np.asarray([row["combined_score"] for row in group], dtype=np.float64)
        print(
            f"{name:24s} "
            f"heur_mean={heur_scores.mean():.3f} "
            f"oracle_mean={oracle_scores.mean():.3f} "
            f"combined_mean={combined.mean():.3f} "
            f"combined_std={combined.std(ddof=0):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
