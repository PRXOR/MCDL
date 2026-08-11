"""Alternating cross-play between two frozen R-NaD checkpoints."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from math import sqrt
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.deployment_policy import DeploymentPolicyAgent
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import (
    load_rnad_deployment_probability_provider,
    load_rnad_network_checkpoint,
)


def _wilson(successes: float, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials <= 0:
        raise ValueError("Wilson interval requires positive trials")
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
    cfg_dict: dict,
    checkpoint_a: str,
    checkpoint_b: str,
    mode_a: str,
    mode_b: str,
    seed: int,
    game_indices: list[int],
    worker_index: int,
    threshold: float,
    bins: int,
    eagerness_alpha: float,
) -> dict[str, int]:
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network_a = (
        None
        if mode_a == "anchored_budgeted"
        else load_rnad_network_checkpoint(checkpoint_a, cfg, device="cpu")
    )
    network_b = (
        None
        if mode_b == "anchored_budgeted"
        else load_rnad_network_checkpoint(checkpoint_b, cfg, device="cpu")
    )
    provider_a = (
        load_rnad_deployment_probability_provider(
            checkpoint_a,
            cfg,
            device="cpu",
            eagerness_alpha=eagerness_alpha,
        )
        if mode_a == "anchored_budgeted"
        else RNaDProbabilityProvider(network_a, cfg, device="cpu")
    )
    provider_b = (
        load_rnad_deployment_probability_provider(
            checkpoint_b,
            cfg,
            device="cpu",
            eagerness_alpha=eagerness_alpha,
        )
        if mode_b == "anchored_budgeted"
        else RNaDProbabilityProvider(network_b, cfg, device="cpu")
    )
    agent_a = DeploymentPolicyAgent(
        provider_a,
        threshold=threshold,
        bins=bins,
        policy_mode="continuous" if mode_a == "anchored_budgeted" else mode_a,
        eagerness_alpha=eagerness_alpha,
        seed=seed * 1_000_003 + worker_index * 101 + 7,
    )
    agent_b = DeploymentPolicyAgent(
        provider_b,
        threshold=threshold,
        bins=bins,
        policy_mode="continuous" if mode_b == "anchored_budgeted" else mode_b,
        eagerness_alpha=eagerness_alpha,
        seed=seed * 1_000_003 + worker_index * 101 + 17,
    )
    env = JunqiEnv(cfg)
    totals = {
        "a_wins": 0,
        "b_wins": 0,
        "draws": 0,
        "steps": 0,
        "combats": 0,
    }
    for game_index in game_indices:
        env.reset(seed=700_000_000 + seed * 100_000 + game_index)
        a_player = game_index % 2
        while not env.done:
            player = env.current_player
            agent = agent_a if player == a_player else agent_b
            action = int(agent.act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError(
                    f"illegal checkpoint action seed={seed} game={game_index} "
                    f"player={player} action={action}"
                )
            env.step(action)
            totals["steps"] += 1
            totals["combats"] += int(
                env.last_move is not None and env.last_move.combat is not None
            )
        if env.winner is None:
            totals["draws"] += 1
        elif env.winner == a_player:
            totals["a_wins"] += 1
        else:
            totals["b_wins"] += 1
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD checkpoint cross-play")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint-a", required=True)
    parser.add_argument("--checkpoint-b", required=True)
    parser.add_argument("--name-a", default="candidate_a")
    parser.add_argument("--name-b", default="candidate_b")
    parser.add_argument(
        "--mode-a",
        choices=(
            "continuous",
            "thresholded",
            "budgeted",
            "discrete",
            "anchored_budgeted",
        ),
        default="budgeted",
    )
    parser.add_argument(
        "--mode-b",
        choices=(
            "continuous",
            "thresholded",
            "budgeted",
            "discrete",
            "anchored_budgeted",
        ),
        default="budgeted",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games < 100:
        raise ValueError("checkpoint cross-play requires at least 100 games per seed")
    if args.workers <= 0:
        raise ValueError("checkpoint cross-play workers must be positive")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    checkpoint_a = str(Path(args.checkpoint_a).resolve())
    checkpoint_b = str(Path(args.checkpoint_b).resolve())
    worker_count = min(args.workers, args.games)
    rows = []
    aggregate = {"a_wins": 0, "b_wins": 0, "draws": 0, "steps": 0, "combats": 0}
    for seed in args.seeds:
        chunks = [
            list(range(index, args.games, worker_count))
            for index in range(worker_count)
        ]
        totals = {key: 0 for key in aggregate}
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _chunk,
                    config_dict["game"],
                    checkpoint_a,
                    checkpoint_b,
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
                    totals[key] += int(result[key])
        for key in aggregate:
            aggregate[key] += totals[key]
        lower, upper = _wilson(
            totals["a_wins"] + 0.5 * totals["draws"], args.games
        )
        row = {
            "seed": seed,
            "games": args.games,
            **totals,
            "a_score": (totals["a_wins"] + 0.5 * totals["draws"]) / args.games,
            "draw_rate": totals["draws"] / args.games,
            "score_wilson95_low": lower,
            "score_wilson95_high": upper,
            "mean_episode_length": totals["steps"] / args.games,
            "combat_rate": totals["combats"] / max(totals["steps"], 1),
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    total_games = args.games * len(args.seeds)
    lower, upper = _wilson(
        aggregate["a_wins"] + 0.5 * aggregate["draws"], total_games
    )
    report = {
        "format": "rnad-checkpoint-crossplay-v1",
        "checkpoint_a": checkpoint_a,
        "checkpoint_b": checkpoint_b,
        "name_a": args.name_a,
        "name_b": args.name_b,
        "mode_a": args.mode_a,
        "mode_b": args.mode_b,
        "games_per_seed": args.games,
        "seeds": args.seeds,
        "rows": rows,
        "aggregate": {
            "games": total_games,
            **aggregate,
            "a_score": (
                aggregate["a_wins"] + 0.5 * aggregate["draws"]
            )
            / total_games,
            "draw_rate": aggregate["draws"] / total_games,
            "score_wilson95_low": lower,
            "score_wilson95_high": upper,
            "mean_episode_length": aggregate["steps"] / total_games,
            "combat_rate": aggregate["combats"] / max(aggregate["steps"], 1),
            "illegal_action_fallbacks": 0,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report["aggregate"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
