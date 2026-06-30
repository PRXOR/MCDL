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
from junqi.train.sb3_env import make_sb3_opponent
from scripts.eval_rllib_policy import RLlibAgentAdapter, make_env_creator


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_anchor(name: str, seed: int):
    if name == "heuristic":
        return HeuristicAgent(seed=seed + 12)
    if name == "oracle":
        return OracleExpertAgent(seed=seed + 13)
    return make_sb3_opponent(name, seed=seed + 100)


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
    parser.add_argument("--anchors", nargs="+", default=["heuristic", "oracle"], help="primary scripted anchors to evaluate against")
    parser.add_argument("--hard-anchors", nargs="*", default=[], help="hard benchmark anchors reported separately from combined_score")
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
                    row = {
                        "name": name,
                        "checkpoint": checkpoint,
                        "seed": seed,
                        "games": args.games,
                    }
                    anchor_scores: list[float] = []
                    for anchor_i, anchor_name in enumerate(args.anchors):
                        opponent = make_anchor(anchor_name, seed)
                        result = evaluate(
                            policy,
                            opponent,
                            game_cfg,
                            games=args.games,
                            base_seed=(30_000 + anchor_i * 10_000) + seed * 10_000,
                        )
                        key = f"vs_{anchor_name}"
                        row[f"{key}_score"] = result.score
                        row[f"{key}_win"] = result.wins
                        row[f"{key}_loss"] = result.losses
                        row[f"{key}_draw"] = result.draws
                        anchor_scores.append(result.score)
                    hard_scores: list[float] = []
                    for hard_i, anchor_name in enumerate(args.hard_anchors):
                        opponent = make_anchor(anchor_name, seed)
                        result = evaluate(
                            policy,
                            opponent,
                            game_cfg,
                            games=args.games,
                            base_seed=(80_000 + hard_i * 10_000) + seed * 10_000,
                        )
                        key = f"vs_{anchor_name}"
                        row[f"{key}_score"] = result.score
                        row[f"{key}_win"] = result.wins
                        row[f"{key}_loss"] = result.losses
                        row[f"{key}_draw"] = result.draws
                        hard_scores.append(result.score)
                    if "vs_heuristic_score" in row and "vs_oracle_score" in row:
                        row["combined_score"] = 0.5 * (row["vs_heuristic_score"] + row["vs_oracle_score"])
                    else:
                        row["combined_score"] = float(np.mean(anchor_scores)) if anchor_scores else 0.0
                    if hard_scores:
                        row["hard_score"] = float(np.mean(hard_scores))
                    rows.append(row)
                    primary_text = " ".join(
                        f"{anchor}={row[f'vs_{anchor}_score']:.3f}"
                        for anchor in args.anchors
                    )
                    hard_text = " ".join(
                        f"{anchor}={row[f'vs_{anchor}_score']:.3f}"
                        for anchor in args.hard_anchors
                    )
                    hard_suffix = f" hard=[{hard_text}]" if hard_text else ""
                    print(
                        f"{name:24s} seed={seed:<4d} {primary_text} combined={row['combined_score']:.3f}{hard_suffix}",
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
        combined = np.asarray([row["combined_score"] for row in group], dtype=np.float64)
        anchor_parts = []
        for anchor in args.anchors:
            key = f"vs_{anchor}_score"
            scores = np.asarray([row[key] for row in group], dtype=np.float64)
            anchor_parts.append(f"{anchor}_mean={scores.mean():.3f}")
        hard_parts = []
        for anchor in args.hard_anchors:
            key = f"vs_{anchor}_score"
            scores = np.asarray([row[key] for row in group], dtype=np.float64)
            hard_parts.append(f"{anchor}_mean={scores.mean():.3f}")
        hard_summary = ""
        if hard_parts:
            hard_scores = np.asarray([row["hard_score"] for row in group], dtype=np.float64)
            hard_summary = " hard=[" + " ".join(hard_parts) + f" hard_mean={hard_scores.mean():.3f}]"
        print(
            f"{name:24s} "
            + " ".join(anchor_parts)
            + " "
            f"combined_mean={combined.mean():.3f} "
            f"combined_std={combined.std(ddof=0):.3f}"
            + hard_summary,
            flush=True,
        )


if __name__ == "__main__":
    main()
