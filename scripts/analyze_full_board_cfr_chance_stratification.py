"""Compare sampled and enumerated chance roots for full-board CFR regrets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.agents.deployment_policy import DeploymentPolicyAgent
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.spatial_value_leaf import load_value_leaf_model
from scripts.analyze_full_board_cfr_action_baseline import (
    _ValueEvaluator,
    _make_resolver,
    _root_samples,
)


def _root_variance(agent, *, repeats: int) -> dict[str, float | int]:
    records = _root_samples(agent)
    iterations = sorted({key[0] for key in records})
    variances = []
    for iteration in iterations:
        rows = [records[(iteration, repeat)] for repeat in range(repeats)]
        matrix = np.stack([row.regrets for row in rows])
        variances.extend(np.var(matrix, axis=0, ddof=1).tolist())
    return {
        "variance": float(np.mean(variances)),
        "coordinates": len(variances),
        "samples": len(records),
    }


def _bootstrap(reports, *, samples: int, seed: int):
    sampled = np.asarray([report["sampled_variance"] for report in reports])
    stratified = np.asarray([report["stratified_variance"] for report in reports])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(reports), size=(samples, len(reports)))
    ratios = stratified[draws].mean(axis=1) / np.maximum(
        sampled[draws].mean(axis=1), 1.0e-12
    )
    return {
        "roots": len(reports),
        "bootstrap_samples": samples,
        "variance_ratio": float(
            stratified.mean() / max(sampled.mean(), 1.0e-12)
        ),
        "variance_ratio_ci90_low": float(np.quantile(ratios, 0.05)),
        "variance_ratio_ci90_high": float(np.quantile(ratios, 0.95)),
        "probability_reduction": float(np.mean(ratios < 1.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CFR chance-root stratification")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--root-move", type=int, default=16)
    parser.add_argument("--rollout-horizon", type=int, default=3)
    parser.add_argument("--root-samples", type=int, default=3)
    parser.add_argument("--root-top-k", type=int, default=4)
    parser.add_argument("--action-top-k", type=int, default=3)
    parser.add_argument("--cfr-iterations", type=int, default=16)
    parser.add_argument("--external-repeats", type=int, default=32)
    parser.add_argument("--bootstrap-samples", type=int, default=5_000)
    parser.add_argument("--max-variance-ratio", type=float, default=0.60)
    parser.add_argument("--max-ci-high", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=6590)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(
        args.games,
        args.root_samples,
        args.cfr_iterations,
        args.external_repeats,
        args.bootstrap_samples,
    ) <= 0 or args.external_repeats < 2:
        raise ValueError("diagnostic dimensions are invalid")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    checkpoint = Path(args.checkpoint).resolve()
    policy_network = load_rnad_network_checkpoint(checkpoint, cfg, device=args.device)
    value_network = load_value_leaf_model(checkpoint, cfg, device=args.device)
    provider = RNaDProbabilityProvider(policy_network, cfg, device=args.device)
    leaf = _ValueEvaluator(
        value_network,
        cfg,
        eagerness_alpha=eagerness_alpha,
        device=args.device,
    )

    reports = []
    skipped = 0
    for game in range(args.games):
        env = JunqiEnv(cfg)
        env.reset(seed=args.seed * 100_000 + game)
        behavior = DeploymentPolicyAgent(
            provider,
            threshold=threshold,
            bins=bins,
            policy_mode="budgeted",
            eagerness_alpha=eagerness_alpha,
            seed=args.seed * 1_000_003 + game,
        )
        while not env.done and env.move_count < args.root_move:
            env.step(behavior.act(env, env.current_player))
        if env.done:
            skipped += 1
            continue
        resolver_seed = args.seed * 1_000_003 + game * 10_007
        common = dict(
            leaf=leaf,
            provider=provider,
            use_baseline=False,
            seed=resolver_seed,
            threshold=threshold,
            bins=bins,
            eagerness_alpha=eagerness_alpha,
            rollout_horizon=args.rollout_horizon,
            root_samples=args.root_samples,
            root_top_k=args.root_top_k,
            action_top_k=args.action_top_k,
            cfr_iterations=args.cfr_iterations,
            external_repeats=args.external_repeats,
        )
        sampled = _make_resolver(**common, enumerate_chance=False)
        stratified = _make_resolver(**common, enumerate_chance=True)
        sampled.rank_actions(env, env.current_player)
        stratified.rank_actions(env, env.current_player)
        if sampled.last_root_strategy.keys() != stratified.last_root_strategy.keys():
            raise RuntimeError("chance mode changed root support")
        if any(
            not np.isclose(sampled.last_root_strategy[action], probability)
            for action, probability in stratified.last_root_strategy.items()
        ):
            raise RuntimeError("chance mode changed exact CFR strategy")
        sampled_stats = _root_variance(sampled, repeats=args.external_repeats)
        stratified_stats = _root_variance(stratified, repeats=args.external_repeats)
        report = {
            "game": game,
            "move_count": env.move_count,
            "sampled_variance": sampled_stats["variance"],
            "stratified_variance": stratified_stats["variance"],
            "variance_ratio": float(
                stratified_stats["variance"]
                / max(sampled_stats["variance"], 1.0e-12)
            ),
            "coordinates": sampled_stats["coordinates"],
            "samples_per_mode": sampled_stats["samples"],
            "information_sets": sampled.last_search_info["information_sets"],
        }
        reports.append(report)
        print(json.dumps(report, sort_keys=True), flush=True)

    bootstrap = _bootstrap(
        reports, samples=args.bootstrap_samples, seed=args.seed + 1
    )
    accepted = bool(
        len(reports) >= 10
        and bootstrap["variance_ratio"] <= args.max_variance_ratio
        and bootstrap["variance_ratio_ci90_high"] < args.max_ci_high
    )
    result = {
        "format": "full-board-cfr-chance-stratification-v1",
        "status": "accepted_algorithm_component" if accepted else "rejected",
        "checkpoint": str(checkpoint),
        "roots_requested": args.games,
        "roots_analyzed": len(reports),
        "roots_skipped_terminal": skipped,
        "settings": {
            "root_move": args.root_move,
            "rollout_horizon": args.rollout_horizon,
            "root_samples": args.root_samples,
            "root_top_k": args.root_top_k,
            "action_top_k": args.action_top_k,
            "cfr_iterations": args.cfr_iterations,
            "external_repeats": args.external_repeats,
        },
        "bootstrap": bootstrap,
        "root_reports": reports,
        "gates": {
            "minimum_roots": 10,
            "max_variance_ratio": args.max_variance_ratio,
            "max_variance_ratio_ci90_high": args.max_ci_high,
        },
        "seed": args.seed,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
