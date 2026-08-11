"""Direct cross-play between a residual gate and its frozen backbone."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from math import sqrt
from pathlib import Path

import torch
import yaml

from junqi.agents.deployment_policy import DeploymentPolicyAgent
from junqi.agents.residual_gate import ResidualGateAgent, load_residual_gate_checkpoint
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent


DEFAULT_TEACHER = (
    "recovered_belief_search:depth=1,top_k=4,samples=3,"
    "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,tt_size=50000"
)


def wilson_interval(successes: float, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials <= 0 or not 0.0 <= successes <= trials or z <= 0.0:
        raise ValueError("invalid Wilson interval arguments")
    probability = float(successes) / float(trials)
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = (probability + z2 / (2.0 * trials)) / denominator
    radius = z * sqrt(
        probability * (1.0 - probability) / trials
        + z2 / (4.0 * trials * trials)
    ) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def _crossplay_chunk(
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
    if Path(metadata["active_checkpoint"]).resolve() != Path(active_checkpoint).resolve():
        raise ValueError("residual gate was trained against another backbone")
    gate_agent = ResidualGateAgent(
        network,
        cfg,
        make_sb3_opponent(
            teacher_name, seed=seed * 100_000 + worker_index * 31 + 7
        ),
        gate,
        threshold=threshold,
        bins=bins,
        eagerness_alpha=eagerness_alpha,
        seed=seed * 1_000_000 + worker_index * 31 + 11,
    )
    backbone_agent = DeploymentPolicyAgent(
        gate_agent.provider,
        threshold=threshold,
        bins=bins,
        eagerness_alpha=eagerness_alpha,
        seed=seed * 1_000_000 + worker_index * 31 + 13,
    )
    env = JunqiEnv(cfg)
    totals = {
        "gate_wins": 0,
        "backbone_wins": 0,
        "draws": 0,
        "steps": 0,
        "combats": 0,
    }
    for game_index in game_indices:
        env.reset(seed=700_000 + seed * 10_000 + game_index)
        gate_player = game_index % 2
        while not env.done:
            player = env.current_player
            agent = gate_agent if player == gate_player else backbone_agent
            action = int(agent.act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError(
                    f"illegal cross-play action: seed={seed} game={game_index} "
                    f"player={player} action={action}"
                )
            env.step(action)
            totals["steps"] += 1
            totals["combats"] += int(
                env.last_move is not None and env.last_move.combat is not None
            )
        if env.winner is None:
            totals["draws"] += 1
        elif env.winner == gate_player:
            totals["gate_wins"] += 1
        else:
            totals["backbone_wins"] += 1
    totals["teacher_overrides"] = gate_agent.teacher_overrides
    totals["gate_fallbacks"] = gate_agent.fallbacks
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Residual gate versus backbone")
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
        raise ValueError("cross-play requires >=100 games per seed and positive workers")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    rows = []
    worker_count = min(args.workers, args.games)
    for seed in args.seeds:
        chunks = [
            list(range(index, args.games, worker_count))
            for index in range(worker_count)
        ]
        totals = {
            "gate_wins": 0,
            "backbone_wins": 0,
            "draws": 0,
            "steps": 0,
            "combats": 0,
            "teacher_overrides": 0,
            "gate_fallbacks": 0,
        }
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _crossplay_chunk,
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
        lower, upper = wilson_interval(
            totals["gate_wins"] + 0.5 * totals["draws"], args.games
        )
        gate_steps = totals["teacher_overrides"] + totals["gate_fallbacks"]
        rows.append(
            {
                "mode": "residual_gate_vs_frozen_backbone_alternating",
                "active_checkpoint": str(Path(args.active_checkpoint).resolve()),
                "gate_checkpoint": str(Path(args.gate_checkpoint).resolve()),
                "teacher": args.teacher,
                "seed": seed,
                "games": args.games,
                **totals,
                "score": (
                    totals["gate_wins"] + 0.5 * totals["draws"]
                ) / args.games,
                "score_wilson95_lower": lower,
                "score_wilson95_upper": upper,
                "draw_rate": totals["draws"] / args.games,
                "mean_episode_length": totals["steps"] / args.games,
                "combat_rate": totals["combats"] / max(totals["steps"], 1),
                "override_rate": totals["teacher_overrides"] / max(gate_steps, 1),
                "illegal_action_fallbacks": 0,
            }
        )
    games = sum(row["games"] for row in rows)
    gate_wins = sum(row["gate_wins"] for row in rows)
    backbone_wins = sum(row["backbone_wins"] for row in rows)
    draws = sum(row["draws"] for row in rows)
    lower, upper = wilson_interval(gate_wins + 0.5 * draws, games)
    summary = {
        "mode": "residual_gate_vs_frozen_backbone_summary",
        "seeds": args.seeds,
        "games": games,
        "gate_wins": gate_wins,
        "backbone_wins": backbone_wins,
        "draws": draws,
        "score": (gate_wins + 0.5 * draws) / games,
        "score_wilson95_lower": lower,
        "score_wilson95_upper": upper,
        "statistically_above_backbone": bool(lower > 0.5),
        "illegal_action_fallbacks": 0,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(
            json.dumps(row, sort_keys=True) + "\n" for row in [*rows, summary]
        ),
        encoding="utf-8",
    )
    for row in [*rows, summary]:
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
