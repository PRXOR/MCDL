"""Evaluate the independently confirmed action-context recovered gate."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import torch
import yaml

from junqi.agents.action_context_q_gate import (
    ActionContextRecoveredGateAgent,
    load_action_context_q_gate_checkpoint,
)
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent


DEFAULT_OPPONENT = (
    "recovered_belief_search:depth=1,top_k=4,samples=3,"
    "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,tt_size=50000"
)


def _chunk(
    cfg_dict,
    backbone_checkpoint,
    gate_checkpoint,
    opponent_name,
    seed,
    game_indices,
    worker_index,
    threshold,
    bins,
    eagerness_alpha,
):
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(backbone_checkpoint, cfg, device="cpu")
    gate, metadata = load_action_context_q_gate_checkpoint(
        gate_checkpoint, cfg, device="cpu"
    )
    if str(Path(metadata["backbone_checkpoint"]).resolve()) != str(
        Path(backbone_checkpoint).resolve()
    ):
        raise ValueError("action-context Q gate belongs to a different backbone")
    teacher = make_sb3_opponent(
        opponent_name, seed=seed * 100_000 + worker_index + 3
    )
    opponent = make_sb3_opponent(
        opponent_name, seed=seed * 100_000 + worker_index + 7
    )
    agent = ActionContextRecoveredGateAgent(
        network,
        cfg,
        teacher,
        gate,
        threshold=threshold,
        bins=bins,
        eagerness_alpha=eagerness_alpha,
        seed=seed * 1_000_000 + worker_index,
    )
    env = JunqiEnv(cfg)
    totals = {"wins": 0, "losses": 0, "draws": 0, "steps": 0, "combats": 0}
    for game_index in game_indices:
        env.reset(seed=200_000 + seed * 10_000 + game_index)
        model_player = game_index % 2
        while not env.done:
            player = env.current_player
            action = (
                int(agent.act(env, player))
                if player == model_player
                else int(opponent.act(env, player))
            )
            if action not in env.legal_actions(player):
                raise RuntimeError("action-context Q gate produced an illegal action")
            env.step(action)
            totals["steps"] += 1
            totals["combats"] += int(
                env.last_move is not None and env.last_move.combat is not None
            )
        totals["draws"] += int(env.winner is None)
        totals["wins"] += int(env.winner == model_player)
        totals["losses"] += int(env.winner is not None and env.winner != model_player)
    return {
        **totals,
        "decisions": agent.decisions,
        "phase_bypasses": agent.phase_bypasses,
        "teacher_unavailable": agent.teacher_unavailable,
        "same_candidates": agent.same_candidates,
        "gate_eligible": agent.gate_eligible,
        "gate_selected": agent.gate_selected,
        "teacher_overrides": agent.teacher_overrides,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Action-context Q gate evaluation")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--gate-checkpoint", required=True)
    parser.add_argument("--opponent", default=DEFAULT_OPPONENT)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games < 100:
        raise ValueError("action-context Q evaluation requires at least 100 games per seed")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    workers = min(args.workers, args.games)
    rows = []
    for seed in args.seeds:
        chunks = [list(range(index, args.games, workers)) for index in range(workers)]
        totals = {
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "steps": 0,
            "combats": 0,
            "decisions": 0,
            "phase_bypasses": 0,
            "teacher_unavailable": 0,
            "same_candidates": 0,
            "gate_eligible": 0,
            "gate_selected": 0,
            "teacher_overrides": 0,
        }
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _chunk,
                    config_dict["game"],
                    str(Path(args.backbone_checkpoint).resolve()),
                    str(Path(args.gate_checkpoint).resolve()),
                    args.opponent,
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
        row = {
            "mode": "action_context_q_gate_vs_recovered",
            "name": args.name,
            "seed": seed,
            "games": args.games,
            **totals,
            "win_rate": totals["wins"] / args.games,
            "draw_rate": totals["draws"] / args.games,
            "gate_eligibility_rate": totals["gate_eligible"]
            / max(totals["decisions"], 1),
            "gate_selection_rate": totals["gate_selected"]
            / max(totals["decisions"], 1),
            "conditional_gate_selection_rate": totals["gate_selected"]
            / max(totals["gate_eligible"], 1),
            "override_rate": totals["teacher_overrides"]
            / max(totals["decisions"], 1),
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
