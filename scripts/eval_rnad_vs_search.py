"""Parallel strength evaluation of an R-NaD checkpoint against scripted search."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.deployment_policy import (
    eagerness_ratio,
    prepare_anchored_budgeted_distribution,
    prepare_policy_distribution,
    repetition_filtered_mask,
)
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent


def _evaluate_chunk(
    cfg_dict: dict,
    checkpoint: str,
    opponent_name: str,
    seed: int,
    game_indices: list[int],
    worker_index: int,
    threshold: float,
    bins: int,
    eagerness_alpha: float,
    policy_mode: str,
    support_checkpoint: str | None,
) -> dict[str, int]:
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(checkpoint, cfg, device="cpu")
    provider = RNaDProbabilityProvider(network, cfg, device="cpu")
    support_provider = None
    if policy_mode == "anchored_budgeted":
        if support_checkpoint is None:
            raise ValueError("anchored budgeted evaluation requires a support checkpoint")
        support_network = load_rnad_network_checkpoint(
            support_checkpoint, cfg, device="cpu"
        )
        support_provider = RNaDProbabilityProvider(
            support_network, cfg, device="cpu"
        )
    opponent = make_sb3_opponent(
        opponent_name, seed=seed * 100_000 + worker_index + 7
    )
    rng = np.random.default_rng(seed * 1_000_000 + worker_index)
    env = JunqiEnv(cfg)
    totals = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "steps": 0,
        "combats": 0,
    }
    for game_index in game_indices:
        env.reset(seed=200_000 + seed * 10_000 + game_index)
        model_player = game_index % 2
        while not env.done:
            player = env.current_player
            if player == model_player:
                mask = repetition_filtered_mask(env, player)
                no_combat_limit = env.cfg.max_no_combat_moves or env.cfg.max_moves
                eagerness = eagerness_ratio(
                    env._no_combat_count / float(max(no_combat_limit, 1)),
                    eagerness_alpha,
                )
                raw = provider(
                    env.observe(player),
                    mask,
                    player=player,
                    eagerness=eagerness,
                )
                if policy_mode == "anchored_budgeted":
                    assert support_provider is not None
                    support_raw = support_provider(
                        env.observe(player),
                        mask,
                        player=player,
                        eagerness=eagerness,
                    )
                    probabilities = prepare_anchored_budgeted_distribution(
                        raw,
                        support_raw,
                        mask,
                        threshold=threshold,
                        bins=bins,
                    )
                else:
                    probabilities = prepare_policy_distribution(
                        raw,
                        mask,
                        mode=policy_mode,
                        threshold=threshold,
                        bins=bins,
                    )
                action = int(rng.choice(cfg.num_actions, p=probabilities))
            else:
                action = int(opponent.act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError(
                    f"illegal action: seed={seed} game={game_index} "
                    f"player={player} action={action}"
                )
            env.step(action)
            totals["steps"] += 1
            totals["combats"] += int(
                env.last_move is not None and env.last_move.combat is not None
            )
        if env.winner is None:
            totals["draws"] += 1
        elif env.winner == model_player:
            totals["wins"] += 1
        else:
            totals["losses"] += 1
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD versus search evaluation")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--bins", type=int, default=None)
    parser.add_argument(
        "--policy-mode",
        choices=(
            "discrete",
            "anchored_budgeted",
            "budgeted",
            "thresholded",
            "continuous",
        ),
        default="discrete",
    )
    parser.add_argument("--support-checkpoint", default=None)
    parser.add_argument("--eagerness-alpha", type=float, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games < 100:
        raise ValueError("strength evaluation requires at least 100 games per seed")
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if args.policy_mode == "anchored_budgeted" and args.support_checkpoint is None:
        raise ValueError("anchored budgeted mode requires --support-checkpoint")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(
        args.threshold
        if args.threshold is not None
        else deployment.get("probability_threshold", 0.03)
    )
    bins = int(
        args.bins if args.bins is not None else deployment.get("probability_bins", 16)
    )
    eagerness_alpha = float(
        args.eagerness_alpha
        if args.eagerness_alpha is not None
        else deployment.get("eagerness_alpha", 2.0)
    )
    rows = []
    worker_count = min(args.workers, args.games)
    for seed in args.seeds:
        chunks = [list(range(index, args.games, worker_count)) for index in range(worker_count)]
        totals = {"wins": 0, "losses": 0, "draws": 0, "steps": 0, "combats": 0}
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _evaluate_chunk,
                    config_dict["game"],
                    str(Path(args.checkpoint).resolve()),
                    args.opponent,
                    seed,
                    chunk,
                    worker_index,
                    threshold,
                    bins,
                    eagerness_alpha,
                    args.policy_mode,
                    (
                        str(Path(args.support_checkpoint).resolve())
                        if args.support_checkpoint is not None
                        else None
                    ),
                )
                for worker_index, chunk in enumerate(chunks)
            ]
            for future in as_completed(futures):
                result = future.result()
                for key in totals:
                    totals[key] += result[key]
        rows.append(
            {
                "mode": "rnad_deployment_vs_scripted_alternating",
                "name": args.name,
                "checkpoint": str(Path(args.checkpoint).resolve()),
                "opponent": args.opponent,
                "seed": seed,
                "games": args.games,
                **totals,
                "win_rate": totals["wins"] / args.games,
                "score": (totals["wins"] + 0.5 * totals["draws"]) / args.games,
                "draw_rate": totals["draws"] / args.games,
                "mean_episode_length": totals["steps"] / args.games,
                "combat_rate": totals["combats"] / max(totals["steps"], 1),
                "illegal_action_fallbacks": 0,
                "probability_threshold": threshold,
                "probability_bins": bins,
                "policy_mode": args.policy_mode,
                "support_checkpoint": (
                    str(Path(args.support_checkpoint).resolve())
                    if args.support_checkpoint is not None
                    else None
                ),
                "eagerness_alpha": eagerness_alpha,
            }
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    for row in rows:
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
