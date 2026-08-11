"""Promotion draw gate for residual-gated R-NaD self-play."""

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


def _mirror_chunk(
    cfg_dict,
    active_checkpoint,
    gate_checkpoint,
    teacher_name,
    seed,
    game_indices,
    worker_index,
    threshold,
    bins,
    eagerness_alpha,
):
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(active_checkpoint, cfg, device="cpu")
    gate, metadata = load_residual_gate_checkpoint(gate_checkpoint, device="cpu")
    if str(Path(metadata["active_checkpoint"]).resolve()) != str(
        Path(active_checkpoint).resolve()
    ):
        raise ValueError("residual gate was trained against another checkpoint")
    agents = []
    for player in (0, 1):
        teacher = make_sb3_opponent(
            teacher_name,
            seed=seed * 100_000 + worker_index * 17 + player * 7 + 3,
        )
        agents.append(
            ResidualGateAgent(
                network,
                cfg,
                teacher,
                gate,
                threshold=threshold,
                bins=bins,
                eagerness_alpha=eagerness_alpha,
                seed=seed * 1_000_000 + worker_index * 17 + player,
            )
        )
    env = JunqiEnv(cfg)
    totals = {
        "player0_wins": 0,
        "player1_wins": 0,
        "draws": 0,
        "steps": 0,
        "combats": 0,
        "teacher_overrides": 0,
        "gate_fallbacks": 0,
    }
    for game_index in game_indices:
        env.reset(seed=300_000 + seed * 10_000 + game_index)
        while not env.done:
            player = env.current_player
            action = int(agents[player].act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError(
                    f"illegal residual mirror action: seed={seed} "
                    f"game={game_index} player={player} action={action}"
                )
            env.step(action)
            totals["steps"] += 1
            totals["combats"] += int(
                env.last_move is not None and env.last_move.combat is not None
            )
        if env.winner is None:
            totals["draws"] += 1
        elif env.winner == 0:
            totals["player0_wins"] += 1
        else:
            totals["player1_wins"] += 1
    totals["teacher_overrides"] = sum(
        agent.teacher_overrides for agent in agents
    )
    totals["gate_fallbacks"] = sum(agent.fallbacks for agent in agents)
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Residual gate mirror draw gate")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--active-checkpoint", required=True)
    parser.add_argument("--gate-checkpoint", required=True)
    parser.add_argument("--teacher", default=DEFAULT_TEACHER)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games < 100 or args.workers <= 0:
        raise ValueError("mirror draw gate requires >=100 games and positive workers")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    worker_count = min(args.workers, args.games)
    rows = []
    for seed in args.seeds:
        chunks = [
            list(range(index, args.games, worker_count))
            for index in range(worker_count)
        ]
        totals = {
            "player0_wins": 0,
            "player1_wins": 0,
            "draws": 0,
            "steps": 0,
            "combats": 0,
            "teacher_overrides": 0,
            "gate_fallbacks": 0,
        }
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _mirror_chunk,
                    config_dict["game"],
                    str(Path(args.active_checkpoint).resolve()),
                    str(Path(args.gate_checkpoint).resolve()),
                    args.teacher,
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
        gate_steps = totals["teacher_overrides"] + totals["gate_fallbacks"]
        rows.append(
            {
                "mode": "rnad_residual_gate_mirror",
                "active_checkpoint": str(Path(args.active_checkpoint).resolve()),
                "gate_checkpoint": str(Path(args.gate_checkpoint).resolve()),
                "teacher": args.teacher,
                "seed": seed,
                "games": args.games,
                **totals,
                "draw_rate": totals["draws"] / args.games,
                "mean_episode_length": totals["steps"] / args.games,
                "combat_rate": totals["combats"] / max(totals["steps"], 1),
                "override_rate": totals["teacher_overrides"] / max(gate_steps, 1),
                "illegal_action_fallbacks": 0,
                "probability_threshold": threshold,
                "probability_bins": bins,
                "eagerness_alpha": eagerness_alpha,
            }
        )
    aggregate_draws = sum(row["draws"] for row in rows)
    aggregate_games = sum(row["games"] for row in rows)
    passed = bool(
        all(row["draw_rate"] < 0.30 for row in rows)
        and aggregate_draws / aggregate_games < 0.30
    )
    summary = {
        "mode": "rnad_residual_gate_mirror_summary",
        "seeds": args.seeds,
        "games": aggregate_games,
        "draws": aggregate_draws,
        "draw_rate": aggregate_draws / aggregate_games,
        "passed": passed,
        "illegal_action_fallbacks": 0,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(
            json.dumps(row, sort_keys=True) + "\n"
            for row in [*rows, summary]
        ),
        encoding="utf-8",
    )
    for row in [*rows, summary]:
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
