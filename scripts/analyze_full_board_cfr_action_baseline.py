"""Matched-random-number variance gate for full-board sampled-CFR baselines."""

from __future__ import annotations

import argparse
import json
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


class _ValueEvaluator:
    def __init__(self, network, cfg, *, eagerness_alpha: float, device: str) -> None:
        self.network = network.eval()
        self.cfg = cfg
        self.eagerness_alpha = float(eagerness_alpha)
        self.device = torch.device(device)

    @torch.no_grad()
    def __call__(self, envs, root_player: int) -> np.ndarray:
        observations = []
        signs = []
        progress_plane = encoding.no_combat_progress_plane(cfg)
        for env in envs:
            actor = env.current_player
            observation = env.observe(actor).copy()
            limit = env.cfg.max_no_combat_moves or env.cfg.max_moves
            ratio = env._no_combat_count / float(max(limit, 1))
            observation.reshape(encoding.obs_shape(env.cfg))[progress_plane] = (
                eagerness_ratio(ratio, self.eagerness_alpha)
            )
            observations.append(
                encoding.canonicalize_observation(observation, env.cfg, actor)
            )
            signs.append(1.0 if actor == root_player else -1.0)
        tensor = torch.as_tensor(
            np.asarray(observations), dtype=torch.float32, device=self.device
        )
        values = torch.tanh(self.network(tensor)).cpu().numpy()
        return values * np.asarray(signs, dtype=np.float32)


def _make_resolver(
    leaf,
    provider,
    *,
    use_baseline: bool,
    seed: int,
    threshold: float,
    bins: int,
    eagerness_alpha: float,
    rollout_horizon: int,
    root_samples: int,
    root_top_k: int,
    action_top_k: int,
    cfr_iterations: int,
    external_repeats: int,
    enumerate_chance: bool = False,
):
    proposal = DeploymentPolicyAgent(
        provider,
        threshold=threshold,
        bins=bins,
        policy_mode="continuous",
        eagerness_alpha=eagerness_alpha,
        seed=seed + 1,
    )
    ranker = ExploratoryPolicyRanker(
        proposal, exploratory_slots=1, seed=seed + 2
    )
    return PublicBeliefCFRResolverAgent(
        leaf,
        action_baseline_batch_fn=leaf if use_baseline else None,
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
        collect_external_regrets=True,
        external_sampling_repeats=external_repeats,
        external_enumerate_chance=enumerate_chance,
        seed=seed + 3,
    )


def _root_samples(agent):
    records = [
        record
        for record in agent.last_external_regret_samples
        if record.information_state.is_root and record.traverser == 0
    ]
    return {
        (record.iteration, record.external_sample_index): record
        for record in records
    }


def _paired_root_variance(zero_agent, baseline_agent, *, repeats: int):
    zero = _root_samples(zero_agent)
    baseline = _root_samples(baseline_agent)
    if zero.keys() != baseline.keys():
        raise RuntimeError("zero/baseline external samples are not matched")
    iterations = sorted({key[0] for key in zero})
    zero_variances = []
    baseline_variances = []
    mean_differences = []
    for iteration in iterations:
        zero_records = [zero[(iteration, repeat)] for repeat in range(repeats)]
        baseline_records = [
            baseline[(iteration, repeat)] for repeat in range(repeats)
        ]
        first_zero = zero_records[0]
        first_baseline = baseline_records[0]
        if first_zero.information_state.actions != first_baseline.information_state.actions:
            raise RuntimeError("zero/baseline root actions differ")
        for left, right in zip(zero_records, baseline_records, strict=True):
            if (
                left.information_state.information_set
                != right.information_state.information_set
                or not np.array_equal(left.strategy, right.strategy)
                or left.chance_sampling_reach != right.chance_sampling_reach
            ):
                raise RuntimeError("zero/baseline CFR solve or random path differs")
        zero_matrix = np.stack([record.regrets for record in zero_records])
        baseline_matrix = np.stack([record.regrets for record in baseline_records])
        zero_variances.extend(np.var(zero_matrix, axis=0, ddof=1).tolist())
        baseline_variances.extend(
            np.var(baseline_matrix, axis=0, ddof=1).tolist()
        )
        mean_differences.extend(
            np.abs(zero_matrix.mean(axis=0) - baseline_matrix.mean(axis=0)).tolist()
        )
    return {
        "zero_variance": float(np.mean(zero_variances)),
        "baseline_variance": float(np.mean(baseline_variances)),
        "variance_ratio": float(
            np.mean(baseline_variances) / max(np.mean(zero_variances), 1.0e-12)
        ),
        "mean_absolute_estimator_mean_difference": float(
            np.mean(mean_differences)
        ),
        "coordinates": len(zero_variances),
        "matched_samples": len(zero),
    }


def _bootstrap_root_ratio(root_reports, *, samples: int, seed: int):
    zero = np.asarray([report["zero_variance"] for report in root_reports])
    baseline = np.asarray([report["baseline_variance"] for report in root_reports])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(root_reports), size=(samples, len(root_reports)))
    ratios = baseline[draws].mean(axis=1) / np.maximum(
        zero[draws].mean(axis=1), 1.0e-12
    )
    return {
        "roots": len(root_reports),
        "bootstrap_samples": samples,
        "variance_ratio": float(baseline.mean() / max(zero.mean(), 1.0e-12)),
        "variance_ratio_ci90_low": float(np.quantile(ratios, 0.05)),
        "variance_ratio_ci90_high": float(np.quantile(ratios, 0.95)),
        "probability_reduction": float(np.mean(ratios < 1.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-board CFR baseline variance")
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
    parser.add_argument("--max-variance-ratio", type=float, default=0.75)
    parser.add_argument("--max-ci-high", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=6570)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(
        args.games,
        args.rollout_horizon,
        args.root_samples,
        args.root_top_k,
        args.action_top_k,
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

    root_reports = []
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
        zero = _make_resolver(
            leaf,
            provider,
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
        baseline = _make_resolver(
            leaf,
            provider,
            use_baseline=True,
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
        zero.rank_actions(env, env.current_player)
        baseline.rank_actions(env, env.current_player)
        if zero.last_root_strategy.keys() != baseline.last_root_strategy.keys():
            raise RuntimeError("baseline changed exact root action support")
        if any(
            not np.isclose(zero.last_root_strategy[action], probability)
            for action, probability in baseline.last_root_strategy.items()
        ):
            raise RuntimeError("baseline changed exact CFR strategy")
        root_report = _paired_root_variance(
            zero, baseline, repeats=args.external_repeats
        )
        root_report.update(
            {
                "game": game,
                "move_count": env.move_count,
                "root_actions": len(zero.last_root_strategy),
                "information_sets": zero.last_search_info["information_sets"],
                "baseline_nodes": baseline.last_search_info[
                    "action_baseline_nodes"
                ],
            }
        )
        root_reports.append(root_report)
        print(json.dumps(root_report, sort_keys=True), flush=True)

    if len(root_reports) < 2:
        raise RuntimeError("too few reachable roots for variance analysis")
    bootstrap = _bootstrap_root_ratio(
        root_reports, samples=args.bootstrap_samples, seed=args.seed + 1
    )
    accepted = bool(
        len(root_reports) >= 10
        and bootstrap["variance_ratio"] <= args.max_variance_ratio
        and bootstrap["variance_ratio_ci90_high"] < args.max_ci_high
    )
    report = {
        "format": "full-board-cfr-action-baseline-variance-v1",
        "status": "accepted_algorithm_component" if accepted else "rejected",
        "checkpoint": str(checkpoint),
        "roots_requested": args.games,
        "roots_analyzed": len(root_reports),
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
        "mean_absolute_estimator_mean_difference": float(
            np.mean(
                [
                    root["mean_absolute_estimator_mean_difference"]
                    for root in root_reports
                ]
            )
        ),
        "root_reports": root_reports,
        "gates": {
            "minimum_roots": 10,
            "max_variance_ratio": args.max_variance_ratio,
            "max_variance_ratio_ci90_high": args.max_ci_high,
        },
        "seed": args.seed,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
