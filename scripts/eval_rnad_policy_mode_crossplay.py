"""Direct cross-play between two runtime modes of one R-NaD checkpoint."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from math import sqrt
from pathlib import Path

import torch
import yaml

from junqi.agents.deployment_policy import DeploymentPolicyAgent
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint


def _wilson(successes: float, trials: int, z: float = 1.96) -> tuple[float, float]:
    probability = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = (probability + z2 / (2.0 * trials)) / denominator
    radius = z * sqrt(
        probability * (1.0 - probability) / trials
        + z2 / (4.0 * trials * trials)
    ) / denominator
    return center - radius, center + radius


def _chunk(
    cfg_dict,
    checkpoint,
    mode_a,
    mode_b,
    seed,
    game_indices,
    worker_index,
    threshold,
    bins,
    eagerness_alpha,
):
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(checkpoint, cfg, device="cpu")
    provider = RNaDProbabilityProvider(network, cfg, device="cpu")
    agent_a = DeploymentPolicyAgent(
        provider,
        threshold=threshold,
        bins=bins,
        policy_mode=mode_a,
        eagerness_alpha=eagerness_alpha,
        seed=seed * 1_000_003 + worker_index * 31 + 7,
    )
    agent_b = DeploymentPolicyAgent(
        provider,
        threshold=threshold,
        bins=bins,
        policy_mode=mode_b,
        eagerness_alpha=eagerness_alpha,
        seed=seed * 1_000_003 + worker_index * 31 + 17,
    )
    env = JunqiEnv(cfg)
    totals = {"mode_a_wins": 0, "mode_b_wins": 0, "draws": 0, "steps": 0}
    for game_index in game_indices:
        env.reset(seed=900_000 + seed * 10_000 + game_index)
        a_player = game_index % 2
        while not env.done:
            player = env.current_player
            agent = agent_a if player == a_player else agent_b
            action = int(agent.act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError("policy-mode cross-play produced an illegal action")
            env.step(action)
            totals["steps"] += 1
        if env.winner is None:
            totals["draws"] += 1
        elif env.winner == a_player:
            totals["mode_a_wins"] += 1
        else:
            totals["mode_b_wins"] += 1
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD policy-mode cross-play")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--mode-a",
        choices=("discrete", "budgeted", "thresholded", "continuous"),
        required=True,
    )
    parser.add_argument(
        "--mode-b",
        choices=("discrete", "budgeted", "thresholded", "continuous"),
        required=True,
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games < 100 or args.workers <= 0:
        raise ValueError("policy-mode cross-play requires >=100 games per seed")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    checkpoint = str(Path(args.checkpoint).resolve())
    worker_count = min(args.workers, args.games)
    rows = []
    for seed in args.seeds:
        chunks = [
            list(range(index, args.games, worker_count))
            for index in range(worker_count)
        ]
        totals = {"mode_a_wins": 0, "mode_b_wins": 0, "draws": 0, "steps": 0}
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _chunk,
                    config_dict["game"],
                    checkpoint,
                    args.mode_a,
                    args.mode_b,
                    seed,
                    chunk,
                    worker_index,
                    threshold,
                    bins,
                    eagerness_alpha,
                )
                for worker_index, chunk in enumerate(chunks)
            ]
            for future in as_completed(futures):
                result = future.result()
                for key in totals:
                    totals[key] += result[key]
        lower, upper = _wilson(
            totals["mode_a_wins"] + 0.5 * totals["draws"], args.games
        )
        rows.append(
            {
                "mode": "rnad_policy_mode_crossplay_alternating",
                "checkpoint": checkpoint,
                "mode_a": args.mode_a,
                "mode_b": args.mode_b,
                "seed": seed,
                "games": args.games,
                **totals,
                "mode_a_score": (
                    totals["mode_a_wins"] + 0.5 * totals["draws"]
                )
                / args.games,
                "score_wilson95_lower": lower,
                "score_wilson95_upper": upper,
                "draw_rate": totals["draws"] / args.games,
                "mean_episode_length": totals["steps"] / args.games,
                "illegal_action_fallbacks": 0,
            }
        )
    games = sum(row["games"] for row in rows)
    a_wins = sum(row["mode_a_wins"] for row in rows)
    b_wins = sum(row["mode_b_wins"] for row in rows)
    draws = sum(row["draws"] for row in rows)
    lower, upper = _wilson(a_wins + 0.5 * draws, games)
    summary = {
        "mode": "rnad_policy_mode_crossplay_summary",
        "checkpoint": checkpoint,
        "mode_a": args.mode_a,
        "mode_b": args.mode_b,
        "seeds": args.seeds,
        "games": games,
        "mode_a_wins": a_wins,
        "mode_b_wins": b_wins,
        "draws": draws,
        "mode_a_score": (a_wins + 0.5 * draws) / games,
        "score_wilson95_lower": lower,
        "score_wilson95_upper": upper,
        "statistically_above_mode_b": bool(lower > 0.5),
        "illegal_action_fallbacks": 0,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in [*rows, summary]),
        encoding="utf-8",
    )
    for row in [*rows, summary]:
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
