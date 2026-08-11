"""Evaluate policy-guided recovered belief search against a fixed search agent."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import torch
import yaml

from junqi.agents.belief_search import PolicyGuidedRecoveredBeliefSearchAgent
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
    *,
    depth: int,
    top_k: int,
    samples: int,
    prior_top_k: int,
    prior_bonus: float,
    min_agreement: float,
    min_margin: float,
) -> dict[str, int]:
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(checkpoint, cfg, device="cpu")
    provider = RNaDProbabilityProvider(network, cfg, device="cpu")
    hybrid = PolicyGuidedRecoveredBeliefSearchAgent(
        provider,
        depth=depth,
        top_k=top_k,
        samples=samples,
        prior_top_k=prior_top_k,
        prior_bonus=prior_bonus,
        min_agreement=min_agreement,
        min_margin=min_margin,
        time_limit_ms=0,
        tt_size=50_000,
        seed=seed * 100_000 + worker_index + 3,
    )
    opponent = make_sb3_opponent(
        opponent_name, seed=seed * 100_000 + worker_index + 7
    )
    env = JunqiEnv(cfg)
    totals = {"wins": 0, "losses": 0, "draws": 0, "steps": 0, "combats": 0}
    for game_index in game_indices:
        env.reset(seed=200_000 + seed * 10_000 + game_index)
        model_player = game_index % 2
        while not env.done:
            player = env.current_player
            agent = hybrid if player == model_player else opponent
            action = int(agent.act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError(
                    f"illegal hybrid action: seed={seed} game={game_index} "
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
    parser = argparse.ArgumentParser(description="R-NaD hybrid search evaluation")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--prior-top-k", type=int, default=2)
    parser.add_argument("--prior-bonus", type=float, default=5_000.0)
    parser.add_argument("--min-agreement", type=float, default=0.67)
    parser.add_argument("--min-margin", type=float, default=0.34)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games < 100:
        raise ValueError("hybrid strength evaluation requires at least 100 games per seed")
    if args.workers <= 0:
        raise ValueError("workers must be positive")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    worker_count = min(args.workers, args.games)
    rows = []
    for seed in args.seeds:
        chunks = [
            list(range(index, args.games, worker_count))
            for index in range(worker_count)
        ]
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
                    depth=args.depth,
                    top_k=args.top_k,
                    samples=args.samples,
                    prior_top_k=args.prior_top_k,
                    prior_bonus=args.prior_bonus,
                    min_agreement=args.min_agreement,
                    min_margin=args.min_margin,
                )
                for worker_index, chunk in enumerate(chunks)
            ]
            for future in as_completed(futures):
                result = future.result()
                for key in totals:
                    totals[key] += result[key]
        row = {
            "mode": "policy_guided_recovered_belief_search_vs_scripted_alternating",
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
            "depth": args.depth,
            "top_k": args.top_k,
            "samples": args.samples,
            "prior_top_k": args.prior_top_k,
            "prior_bonus": args.prior_bonus,
            "min_agreement": args.min_agreement,
            "min_margin": args.min_margin,
            "illegal_action_fallbacks": 0,
        }
        rows.append(row)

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
