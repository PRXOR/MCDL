"""Measure first-update regret noise on repeated public-belief solves."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.belief_search import RecoveredBeliefSearchAgent
from junqi.agents.public_belief_search import (
    PublicBeliefCFRResolverAgent,
    RecoveredBeliefLeafEvaluator,
)
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.cfr_advantage import cfr_advantage_loss
from junqi.train.sb3_env import make_sb3_opponent


class _FixedRootRanker:
    def __init__(self, actions: tuple[int, ...]) -> None:
        self.actions = actions

    def rank_actions(self, env, player: int, *, limit: int | None = None):
        legal = set(env.legal_actions(player))
        if any(action not in legal for action in self.actions):
            raise RuntimeError("fixed repeatability support became illegal")
        actions = self.actions if limit is None else self.actions[:limit]
        return [
            (float(len(actions) - index), action)
            for index, action in enumerate(actions)
        ]


def _root_support(env, player: int, *, top_k: int, samples: int, seed: int):
    proposal = RecoveredBeliefSearchAgent(
        depth=1,
        top_k=top_k,
        samples=samples,
        min_agreement=0.0,
        min_margin=-1.0,
        time_limit_ms=0,
        tt_size=50_000,
        seed=seed,
    )
    ranked = proposal.rank_actions(env, player, limit=top_k)
    if not ranked:
        ranked = proposal._last_unfiltered_ranked[:top_k]
    legal = set(env.legal_actions(player))
    actions = tuple(
        dict.fromkeys(
            int(action)
            for _score, action in ranked
            if int(action) in legal
        )
    )
    if not actions:
        actions = tuple(env.legal_actions(player)[:top_k])
    if not actions:
        raise RuntimeError("repeatability state has no legal root support")
    return actions


def _capture_states(
    cfg,
    opponent_name: str,
    *,
    games: int,
    states_per_game: int,
    stride: int,
    seed: int,
):
    states = []
    for game_index in range(games):
        env = JunqiEnv(cfg)
        env.reset(seed=300_000 + seed * 100 + game_index)
        trajectory = make_sb3_opponent(
            opponent_name, seed=seed * 10_000 + game_index
        )
        captured = 0
        next_move = 0
        while not env.done:
            if captured < states_per_game and env.move_count >= next_move:
                states.append(
                    {
                        "game": game_index,
                        "move": int(env.move_count),
                        "player": int(env.current_player),
                        "env": env.clone(),
                    }
                )
                captured += 1
                next_move += stride
            player = env.current_player
            action = int(trajectory.act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError("trajectory agent returned an illegal action")
            env.step(action)
    return states


def _comparison_metrics(
    comparisons, *, width: int, regret_policy_blend: float = 1.0
) -> dict[str, float | int]:
    if not comparisons:
        raise ValueError("repeatability metrics need comparisons")
    rows = len(comparisons)
    scores = np.zeros((rows, width), dtype=np.float32)
    targets = np.full((rows, width), np.nan, dtype=np.float32)
    mask = np.zeros((rows, width), dtype=bool)
    for row, (prediction, target) in enumerate(comparisons):
        if prediction.shape != target.shape or len(prediction) > width:
            raise ValueError("repeatability comparison shapes are inconsistent")
        size = len(prediction)
        scores[row, :size] = prediction
        targets[row, :size] = target
        mask[row, :size] = True
    _loss, statistics = cfr_advantage_loss(
        torch.as_tensor(scores),
        torch.as_tensor(targets),
        torch.as_tensor(mask),
        torch.ones(rows),
        pairwise_coefficient=1.0,
        center_regression=False,
        regret_policy_blend=regret_policy_blend,
        preupdate_cumulative_regrets=torch.zeros_like(torch.as_tensor(scores)),
    )
    keys = (
        "pair_accuracy",
        "balanced_sign_accuracy",
        "positive_sign_accuracy",
        "negative_sign_accuracy",
        "regret_update_kl",
        "no_update_regret_kl",
        "top1_accuracy",
        "eligible_row_rate",
    )
    return {
        "comparisons": rows,
        **{key: float(statistics[key]) for key in keys},
    }


def _calibrated_comparison_metrics(comparisons, *, width: int) -> dict[str, object]:
    calibration = []
    best = None
    for blend in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        metrics = _comparison_metrics(
            comparisons, width=width, regret_policy_blend=blend
        )
        record = {"blend": blend, **metrics}
        calibration.append(record)
        if best is None or record["regret_update_kl"] < best["regret_update_kl"]:
            best = record
    assert best is not None
    return {"best": best, "calibration": calibration}


def _repeatability_metrics(state_deltas, *, width: int) -> dict[str, object]:
    repeats = state_deltas[0].shape[0]
    leave_one_out = []
    for deltas in state_deltas:
        for index in range(repeats):
            expected = np.delete(deltas, index, axis=0).mean(axis=0)
            leave_one_out.append((expected, deltas[index]))

    by_average_count = {}
    average_count = 1
    while 2 * average_count <= repeats:
        comparisons = []
        for deltas in state_deltas:
            for start in range(0, repeats - 2 * average_count + 1, 2 * average_count):
                left = deltas[start : start + average_count].mean(axis=0)
                right = deltas[
                    start + average_count : start + 2 * average_count
                ].mean(axis=0)
                comparisons.extend(((left, right), (right, left)))
        by_average_count[str(average_count)] = _calibrated_comparison_metrics(
            comparisons, width=width
        )
        average_count *= 2
    return {
        "single_sample_vs_leave_one_out_mean": _calibrated_comparison_metrics(
            leave_one_out, width=width
        ),
        "independent_group_agreement": by_average_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronous regret repeatability")
    parser.add_argument(
        "--config", default="configs/junqi_full_belief_v4_rnad.yaml"
    )
    parser.add_argument(
        "--opponent",
        default=(
            "recovered_belief_search:depth=1,top_k=4,samples=3,"
            "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,tt_size=50000"
        ),
    )
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--states-per-game", type=int, default=4)
    parser.add_argument("--state-stride", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2450)
    parser.add_argument("--rollout-horizon", type=int, default=2)
    parser.add_argument("--root-samples", type=int, default=3)
    parser.add_argument("--root-top-k", type=int, default=4)
    parser.add_argument("--action-top-k", type=int, default=3)
    parser.add_argument("--candidate-samples", type=int, default=3)
    parser.add_argument("--leaf-samples", type=int, default=3)
    parser.add_argument("--leaf-normalization-scale", type=float, default=3000.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    dimensions = (
        args.games,
        args.states_per_game,
        args.state_stride,
        args.repeats,
        args.rollout_horizon,
        args.root_samples,
        args.root_top_k,
        args.action_top_k,
        args.candidate_samples,
        args.leaf_samples,
    )
    if min(dimensions) <= 0 or args.leaf_normalization_scale <= 0.0:
        raise ValueError("repeatability dimensions must be positive")
    if args.repeats < 2 or args.repeats & (args.repeats - 1):
        raise ValueError("repeatability repeats must be a power of two")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    states = _capture_states(
        cfg,
        args.opponent,
        games=args.games,
        states_per_game=args.states_per_game,
        stride=args.state_stride,
        seed=args.seed,
    )
    state_deltas = []
    state_records = []
    for state_index, state in enumerate(states):
        env = state["env"]
        player = int(state["player"])
        support = _root_support(
            env,
            player,
            top_k=args.root_top_k,
            samples=args.candidate_samples,
            seed=args.seed * 1000 + state_index,
        )
        fixed_ranker = _FixedRootRanker(support)
        deltas = []
        for repeat in range(args.repeats):
            repeat_seed = args.seed * 1_000_000 + state_index * 1000 + repeat
            leaf = RecoveredBeliefLeafEvaluator(
                samples=args.leaf_samples,
                normalization_scale=args.leaf_normalization_scale,
                seed=repeat_seed + 701,
            )
            resolver = PublicBeliefCFRResolverAgent(
                leaf,
                rollout_horizon=args.rollout_horizon,
                root_samples=args.root_samples,
                root_top_k=args.root_top_k,
                action_top_k=args.action_top_k,
                candidate_samples=args.candidate_samples,
                search_depth=1,
                search_top_k=args.root_top_k,
                cfr_iterations=1,
                root_candidate_ranker=fixed_ranker,
                collect_synchronous_regrets=True,
                seed=repeat_seed + 1,
            )
            resolver.rank_actions(env, player)
            root_samples = [
                sample
                for sample in resolver.last_synchronous_regret_samples
                if sample.information_state.is_root
            ]
            if len(root_samples) != 1:
                raise RuntimeError("repeatability solve did not emit one root update")
            sample = root_samples[0]
            if sample.information_state.actions != support:
                raise RuntimeError("repeatability root support changed across solves")
            deltas.append(sample.regrets.astype(np.float64))
        state_deltas.append(np.stack(deltas))
        state_records.append(
            {
                "game": int(state["game"]),
                "move": int(state["move"]),
                "player": player,
                "actions": list(support),
                "mean_regret_l2": float(
                    np.linalg.norm(np.stack(deltas).mean(axis=0))
                ),
                "mean_action_std": float(np.stack(deltas).std(axis=0).mean()),
            }
        )
        print(f"progress={state_index + 1}/{len(states)}", flush=True)

    report = {
        "format": "synchronous-root-regret-repeatability-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(args.config).resolve()),
        "opponent": args.opponent,
        "seed": args.seed,
        "games": args.games,
        "states": len(states),
        "states_per_game": args.states_per_game,
        "state_stride": args.state_stride,
        "repeats": args.repeats,
        "root_samples_per_repeat": args.root_samples,
        "parameters": {
            "rollout_horizon": args.rollout_horizon,
            "root_top_k": args.root_top_k,
            "action_top_k": args.action_top_k,
            "candidate_samples": args.candidate_samples,
            "leaf_samples": args.leaf_samples,
            "leaf_normalization_scale": args.leaf_normalization_scale,
        },
        "metrics": _repeatability_metrics(
            state_deltas, width=args.root_top_k
        ),
        "regret_deltas": [values.tolist() for values in state_deltas],
        "state_records": state_records,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["metrics"], indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
