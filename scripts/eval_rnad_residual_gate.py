"""Evaluate a fail-closed residual gate against corrected recovered search."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import torch
import yaml

from junqi.agents.residual_gate import ResidualGateAgent, load_residual_gate_checkpoint
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent


DEFAULT_TEACHER = (
    "recovered_belief_search:depth=1,top_k=4,samples=3,"
    "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,tt_size=50000"
)


def _evaluate_chunk(
    cfg_dict,
    active_checkpoint,
    gate_checkpoint,
    opponent_name,
    seed,
    game_indices,
    worker_index,
    threshold,
    bins,
    eagerness_alpha,
    decision_margin,
    max_uncertainty,
    min_positive_fraction,
):
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(active_checkpoint, cfg, device="cpu")
    gate, gate_metadata = load_residual_gate_checkpoint(
        gate_checkpoint, device="cpu"
    )
    gate.decision_margin = float(decision_margin)
    gate.max_uncertainty = float(max_uncertainty)
    gate.min_positive_fraction = float(min_positive_fraction)
    expected_active = str(Path(active_checkpoint).resolve())
    if str(Path(gate_metadata["active_checkpoint"]).resolve()) != expected_active:
        raise ValueError("residual gate was trained against a different active checkpoint")
    gate_teacher = make_sb3_opponent(
        opponent_name, seed=seed * 100_000 + worker_index + 3
    )
    opponent = make_sb3_opponent(
        opponent_name, seed=seed * 100_000 + worker_index + 7
    )
    agent = ResidualGateAgent(
        network,
        cfg,
        gate_teacher,
        gate,
        threshold=threshold,
        bins=bins,
        eagerness_alpha=eagerness_alpha,
        seed=seed * 1_000_000 + worker_index,
    )
    env = JunqiEnv(cfg)
    totals = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "steps": 0,
        "combats": 0,
        "teacher_overrides": 0,
        "gate_fallbacks": 0,
    }
    for game_index in game_indices:
        env.reset(seed=200_000 + seed * 10_000 + game_index)
        model_player = game_index % 2
        while not env.done:
            player = env.current_player
            if player == model_player:
                action = int(agent.act(env, player))
            else:
                action = int(opponent.act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError(
                    f"illegal residual-gate action: seed={seed} game={game_index} "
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
    totals["teacher_overrides"] = agent.teacher_overrides
    totals["gate_fallbacks"] = agent.fallbacks
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD residual gate evaluation")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--active-checkpoint", required=True)
    parser.add_argument("--gate-checkpoint", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--opponent", default=DEFAULT_TEACHER)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--decision-margin", type=float, default=None)
    parser.add_argument("--max-uncertainty", type=float, default=None)
    parser.add_argument("--min-positive-fraction", type=float, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games < 100:
        raise ValueError("residual gate strength evaluation requires at least 100 games")
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    _gate, gate_metadata = load_residual_gate_checkpoint(
        args.gate_checkpoint, device="cpu"
    )
    decision_margin = float(
        gate_metadata["decision_margin"]
        if args.decision_margin is None
        else args.decision_margin
    )
    max_uncertainty = float(
        gate_metadata["max_uncertainty"]
        if args.max_uncertainty is None
        else args.max_uncertainty
    )
    min_positive_fraction = float(
        gate_metadata["min_positive_fraction"]
        if args.min_positive_fraction is None
        else args.min_positive_fraction
    )
    rows = []
    worker_count = min(args.workers, args.games)
    for seed in args.seeds:
        chunks = [
            list(range(index, args.games, worker_count))
            for index in range(worker_count)
        ]
        totals = {
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "steps": 0,
            "combats": 0,
            "teacher_overrides": 0,
            "gate_fallbacks": 0,
        }
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _evaluate_chunk,
                    config_dict["game"],
                    str(Path(args.active_checkpoint).resolve()),
                    str(Path(args.gate_checkpoint).resolve()),
                    args.opponent,
                    seed,
                    chunk,
                    worker_index,
                    threshold,
                    bins,
                    eagerness_alpha,
                    decision_margin,
                    max_uncertainty,
                    min_positive_fraction,
                )
                for worker_index, chunk in enumerate(chunks)
            ]
            for future in as_completed(futures):
                result = future.result()
                for key in totals:
                    totals[key] += result[key]
        model_steps = totals["teacher_overrides"] + totals["gate_fallbacks"]
        row = {
            "mode": "rnad_residual_gate_vs_scripted_alternating",
            "name": args.name,
            "active_checkpoint": str(Path(args.active_checkpoint).resolve()),
            "gate_checkpoint": str(Path(args.gate_checkpoint).resolve()),
            "opponent": args.opponent,
            "seed": seed,
            "games": args.games,
            **totals,
            "win_rate": totals["wins"] / args.games,
            "score": (totals["wins"] + 0.5 * totals["draws"]) / args.games,
            "draw_rate": totals["draws"] / args.games,
            "mean_episode_length": totals["steps"] / args.games,
            "combat_rate": totals["combats"] / max(totals["steps"], 1),
            "override_rate": totals["teacher_overrides"] / max(model_steps, 1),
            "illegal_action_fallbacks": 0,
            "probability_threshold": threshold,
            "probability_bins": bins,
            "eagerness_alpha": eagerness_alpha,
            "decision_margin": decision_margin,
            "max_uncertainty": max_uncertainty,
            "min_positive_fraction": min_positive_fraction,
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
