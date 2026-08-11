"""Evaluate a benchmark-independent public-belief resolver against its base."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.deployment_policy import (
    DeploymentPolicyAgent,
    ExploratoryPolicyRanker,
    eagerness_ratio,
)
from junqi.agents.public_belief_search import PublicBeliefCFRResolverAgent
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.spatial_value_leaf import load_value_leaf_model


class _LeafEvaluator:
    def __init__(self, network, cfg, *, eagerness_alpha: float) -> None:
        self.network = network.eval()
        self.cfg = cfg
        self.eagerness_alpha = float(eagerness_alpha)

    @torch.no_grad()
    def __call__(self, envs, root_player: int) -> np.ndarray:
        observations = []
        signs = []
        progress_plane = encoding.no_combat_progress_plane(cfg)
        for env in envs:
            actor = env.current_player
            observation = env.observe(actor).copy()
            no_combat_limit = env.cfg.max_no_combat_moves or env.cfg.max_moves
            ratio = env._no_combat_count / float(max(no_combat_limit, 1))
            observation.reshape(encoding.obs_shape(env.cfg))[progress_plane] = (
                eagerness_ratio(ratio, self.eagerness_alpha)
            )
            observations.append(
                encoding.canonicalize_observation(observation, env.cfg, actor)
            )
            signs.append(1.0 if actor == root_player else -1.0)
        values = torch.tanh(
            self.network(torch.as_tensor(np.asarray(observations)))
        ).cpu().numpy()
        return values * np.asarray(signs, dtype=np.float32)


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
    cfg_dict: dict,
    leaf_checkpoint: str,
    base_checkpoint: str,
    seed: int,
    game_indices: list[int],
    worker_index: int,
    *,
    policy_mode: str,
    threshold: float,
    bins: int,
    eagerness_alpha: float,
    exploratory_slots: int,
    rollout_horizon: int,
    root_samples: int,
    root_top_k: int,
    action_top_k: int,
    cfr_iterations: int,
) -> dict[str, float | int]:
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    leaf_network = load_value_leaf_model(leaf_checkpoint, cfg, device="cpu")
    base_network = load_rnad_network_checkpoint(
        base_checkpoint, cfg, device="cpu"
    )
    leaf = _LeafEvaluator(
        leaf_network, cfg, eagerness_alpha=eagerness_alpha
    )
    base_provider = RNaDProbabilityProvider(base_network, cfg, device="cpu")
    proposal_policy = DeploymentPolicyAgent(
        base_provider,
        threshold=threshold,
        bins=bins,
        policy_mode="continuous",
        eagerness_alpha=eagerness_alpha,
        seed=seed * 1_000_003 + worker_index * 101 + 3,
    )
    ranker = ExploratoryPolicyRanker(
        proposal_policy,
        exploratory_slots=exploratory_slots,
        seed=seed * 1_000_003 + worker_index * 101 + 5,
    )
    resolver = PublicBeliefCFRResolverAgent(
        leaf,
        rollout_horizon=rollout_horizon,
        root_samples=root_samples,
        root_top_k=root_top_k,
        action_top_k=action_top_k,
        candidate_samples=1,
        search_depth=1,
        search_top_k=max(root_top_k, action_top_k),
        cfr_iterations=cfr_iterations,
        candidate_ranker=ranker,
        candidate_ranker_at_root=True,
        seed=seed * 1_000_003 + worker_index * 101 + 7,
    )
    opponent = DeploymentPolicyAgent(
        base_provider,
        threshold=threshold,
        bins=bins,
        policy_mode=policy_mode,
        eagerness_alpha=eagerness_alpha,
        seed=seed * 1_000_003 + worker_index * 101 + 11,
    )
    env = JunqiEnv(cfg)
    totals: dict[str, float | int] = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "steps": 0,
        "combats": 0,
        "resolver_calls": 0,
        "information_sets": 0,
        "leaf_nodes": 0,
    }
    for game_index in game_indices:
        env.reset(seed=800_000_000 + seed * 100_000 + game_index)
        resolver_player = game_index % 2
        while not env.done:
            player = env.current_player
            if player == resolver_player:
                action = int(resolver.act(env, player))
                totals["resolver_calls"] += 1
                totals["information_sets"] += int(
                    resolver.last_search_info["information_sets"]
                )
                totals["leaf_nodes"] += int(resolver.last_search_info["leaf_nodes"])
            else:
                action = int(opponent.act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError("self-play resolver produced an illegal action")
            env.step(action)
            totals["steps"] += 1
            totals["combats"] += int(
                env.last_move is not None and env.last_move.combat is not None
            )
        if env.winner is None:
            totals["draws"] += 1
        elif env.winner == resolver_player:
            totals["wins"] += 1
        else:
            totals["losses"] += 1
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-play public-belief resolver screen")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--leaf-checkpoint", required=True)
    parser.add_argument("--base-checkpoint", default=None)
    parser.add_argument(
        "--policy-mode",
        choices=("continuous", "thresholded", "budgeted", "discrete"),
        default="budgeted",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--exploratory-slots", type=int, default=1)
    parser.add_argument("--rollout-horizon", type=int, default=2)
    parser.add_argument("--root-samples", type=int, default=3)
    parser.add_argument("--root-top-k", type=int, default=4)
    parser.add_argument("--action-top-k", type=int, default=3)
    parser.add_argument("--cfr-iterations", type=int, default=64)
    parser.add_argument("--min-score", type=float, default=0.55)
    parser.add_argument("--max-draw-rate", type=float, default=0.30)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games < 100 or args.workers <= 0:
        raise ValueError("resolver screen requires at least 100 games per seed")
    if min(
        args.rollout_horizon,
        args.root_samples,
        args.root_top_k,
        args.action_top_k,
        args.cfr_iterations,
    ) <= 0 or args.exploratory_slots < 0:
        raise ValueError("resolver dimensions are invalid")
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    leaf_checkpoint = str(Path(args.leaf_checkpoint).resolve())
    payload = torch.load(leaf_checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") not in {
        "rnad-v4-value-leaf-v1",
        "rnad-v4-spatial-value-leaf-v1",
    }:
        raise ValueError("resolver requires a value-leaf checkpoint")
    if payload.get("status") != "independent_accepted":
        raise ValueError("resolver leaf has not passed the independent gate")
    base_checkpoint = str(
        Path(args.base_checkpoint or payload["base_checkpoint"]).resolve()
    )
    worker_count = min(args.workers, args.games)
    rows = []
    aggregate = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "steps": 0,
        "combats": 0,
        "resolver_calls": 0,
        "information_sets": 0,
        "leaf_nodes": 0,
    }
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
                    leaf_checkpoint,
                    base_checkpoint,
                    seed,
                    chunk,
                    worker_index,
                    policy_mode=args.policy_mode,
                    threshold=threshold,
                    bins=bins,
                    eagerness_alpha=eagerness_alpha,
                    exploratory_slots=args.exploratory_slots,
                    rollout_horizon=args.rollout_horizon,
                    root_samples=args.root_samples,
                    root_top_k=args.root_top_k,
                    action_top_k=args.action_top_k,
                    cfr_iterations=args.cfr_iterations,
                )
                for worker_index, chunk in enumerate(chunks)
            ]
            for future in as_completed(futures):
                result = future.result()
                for key in totals:
                    totals[key] += int(result[key])
        for key in aggregate:
            aggregate[key] += totals[key]
        score = (totals["wins"] + 0.5 * totals["draws"]) / args.games
        lower, upper = _wilson(
            totals["wins"] + 0.5 * totals["draws"], args.games
        )
        row = {
            "seed": seed,
            "games": args.games,
            **totals,
            "score": score,
            "draw_rate": totals["draws"] / args.games,
            "score_wilson95_low": lower,
            "score_wilson95_high": upper,
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    total_games = args.games * len(args.seeds)
    score = (aggregate["wins"] + 0.5 * aggregate["draws"]) / total_games
    draw_rate = aggregate["draws"] / total_games
    lower, upper = _wilson(
        aggregate["wins"] + 0.5 * aggregate["draws"], total_games
    )
    passed = bool(
        score >= args.min_score
        and draw_rate < args.max_draw_rate
        and all(row["score"] >= args.min_score for row in rows)
        and all(row["draw_rate"] < args.max_draw_rate for row in rows)
    )
    report = {
        "format": "selfplay-public-belief-resolver-screen-v1",
        "status": "online_improvement_screen_passed" if passed else "rejected_online",
        "leaf_checkpoint": leaf_checkpoint,
        "base_checkpoint": base_checkpoint,
        "policy_mode": args.policy_mode,
        "rows": rows,
        "aggregate": {
            "games": total_games,
            **aggregate,
            "score": score,
            "draw_rate": draw_rate,
            "score_wilson95_low": lower,
            "score_wilson95_high": upper,
            "illegal_action_fallbacks": 0,
        },
        "gates": {
            "min_score_each_seed": args.min_score,
            "max_draw_rate_each_seed": args.max_draw_rate,
            "minimum_games_per_seed": 100,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report["aggregate"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
