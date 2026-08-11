"""Train a versioned full-board belief R-NaD research line."""

from __future__ import annotations

import argparse
from itertools import product
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.deployment_policy import (
    PolicyModeProbabilityProvider,
    UniformMixtureProbabilityProvider,
)
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.game.reduced_benchmark import (
    REDUCED_ACTION_MODES,
    enumerate_reduced_layouts,
    make_reduced_initial_env,
    reduced_benchmark_mask_for_mode,
)
from junqi.train.rnad_learner import (
    RNADHyperparameters,
    RNADLearner,
    load_rnad_deployment_probability_provider,
    load_rnad_network_checkpoint,
    rnad_stage_format,
)
from junqi.train.rnad_selfplay import (
    collect_population_batch,
    collect_synchronous_batch,
    select_decisive_suffix_starts,
    select_outcome_stratified_batch,
    select_population_balanced_batch,
)


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _trajectory_outcome(trajectory) -> str:
    terminal = trajectory.rewards[-1]
    if terminal[0] > 0.0:
        return "p0"
    if terminal[1] > 0.0:
        return "p1"
    return "draw"


def _candidate_outcome(trajectory) -> str:
    if trajectory.candidate_player is None:
        return "draw"
    reward = float(trajectory.rewards[-1, trajectory.candidate_player])
    if reward > 0.0:
        return "win"
    if reward < 0.0:
        return "loss"
    return "draw"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train full-board belief R-NaD")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--out-dir", default="runs/rnad_v4")
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--episodes-per-update", type=int, default=None)
    parser.add_argument("--collection-episodes", type=int, default=None)
    parser.add_argument("--collection-exploration", type=float, default=None)
    parser.add_argument("--decisive-episodes-per-update", type=int, default=None)
    parser.add_argument("--suffix-episodes-per-update", type=int, default=None)
    parser.add_argument("--suffix-horizon", type=int, default=None)
    parser.add_argument("--inner-updates-per-outer", type=int, default=None)
    parser.add_argument("--reference-transition-updates", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--blocks-per-level", type=int, default=None)
    parser.add_argument("--policy-embedding", type=int, default=None)
    parser.add_argument(
        "--torso-type", choices=("pyramid", "transformer"), default=None
    )
    parser.add_argument("--transformer-layers", type=int, default=None)
    parser.add_argument("--transformer-heads", type=int, default=None)
    parser.add_argument("--transformer-ff-multiplier", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--target-tau", type=float, default=None)
    parser.add_argument("--value-coefficient", type=float, default=None)
    parser.add_argument("--neurd-clip", type=float, default=None)
    parser.add_argument("--max-moves", type=int, default=None, help="Smoke-test override")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument(
        "--opponent-checkpoint",
        action="append",
        default=[],
        help="Frozen population checkpoint; repeat once per opponent",
    )
    parser.add_argument(
        "--opponent-mode",
        action="append",
        choices=(
            "continuous",
            "thresholded",
            "budgeted",
            "discrete",
            "anchored_budgeted",
        ),
        default=[],
    )
    parser.add_argument(
        "--opponent-name",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--deployment-mode",
        choices=("continuous", "anchored_budgeted"),
        default=None,
    )
    parser.add_argument("--advance-reference-on-resume", action="store_true")
    parser.add_argument(
        "--initial-state-mode",
        choices=("random", "reduced_exact"),
        default="random",
        help="Initial-state distribution used by complete-game collection",
    )
    parser.add_argument(
        "--reduced-action-mode",
        choices=REDUCED_ACTION_MODES,
        default=None,
        help="Public action abstraction for reduced_exact collection",
    )
    args = parser.parse_args()
    if args.resume_checkpoint and args.init_checkpoint:
        raise ValueError("resume-checkpoint and init-checkpoint are mutually exclusive")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    game_cfg = game_config_from_dict(config_dict["game"])
    if args.max_moves is not None:
        game_cfg = replace(game_cfg, max_moves=args.max_moves)
    rnad_cfg = config_dict.get("rnad", {})
    deployment_cfg = config_dict.get("deployment", {})
    reduced_cfg = config_dict.get("reduced_benchmark", {})
    reduced_action_mode = args.reduced_action_mode or reduced_cfg.get(
        "action_mode", "forced_contact"
    )
    if reduced_action_mode not in REDUCED_ACTION_MODES:
        raise ValueError(f"unknown reduced action mode: {reduced_action_mode}")
    deployment_mode = args.deployment_mode or rnad_cfg.get(
        "deployment_mode", "continuous"
    )
    deployment_threshold = float(
        deployment_cfg.get("probability_threshold", 0.03)
    )
    deployment_bins = int(deployment_cfg.get("probability_bins", 16))
    eagerness_alpha = float(deployment_cfg.get("eagerness_alpha", 2.0))
    episodes_per_update = int(
        args.episodes_per_update or rnad_cfg.get("episodes_per_update", 4)
    )
    collection_episodes = int(
        args.collection_episodes
        or rnad_cfg.get("collection_episodes", episodes_per_update)
    )
    collection_exploration = float(
        args.collection_exploration
        if args.collection_exploration is not None
        else rnad_cfg.get("collection_exploration", 0.0)
    )
    if not 0.0 <= collection_exploration < 1.0:
        raise ValueError("collection exploration must be in [0, 1)")
    decisive_episodes = int(
        args.decisive_episodes_per_update
        if args.decisive_episodes_per_update is not None
        else rnad_cfg.get("decisive_episodes_per_update", 0)
    )
    suffix_episodes = int(
        args.suffix_episodes_per_update
        if args.suffix_episodes_per_update is not None
        else rnad_cfg.get("suffix_episodes_per_update", 0)
    )
    suffix_horizon = int(
        args.suffix_horizon
        if args.suffix_horizon is not None
        else rnad_cfg.get("suffix_horizon", 64)
    )
    if collection_episodes < episodes_per_update:
        raise ValueError("collection episodes cannot be smaller than learner batch")
    if suffix_episodes < 0:
        raise ValueError("suffix episodes cannot be negative")
    if suffix_episodes > 0 and suffix_horizon <= 0:
        raise ValueError("suffix horizon must be positive")
    population_enabled = bool(args.opponent_checkpoint)
    if population_enabled and collection_exploration > 0.0:
        raise ValueError("population collection does not support exploration mixing")
    if args.initial_state_mode == "reduced_exact" and population_enabled:
        raise ValueError("reduced exact starts do not support population collection")
    if args.opponent_mode and len(args.opponent_mode) != len(
        args.opponent_checkpoint
    ):
        raise ValueError("opponent-mode count must match opponent-checkpoint count")
    if args.opponent_name and len(args.opponent_name) != len(
        args.opponent_checkpoint
    ):
        raise ValueError("opponent-name count must match opponent-checkpoint count")
    opponent_modes = args.opponent_mode or [
        "budgeted" for _checkpoint in args.opponent_checkpoint
    ]
    opponent_names = args.opponent_name or [
        f"opponent_{index}"
        for index in range(len(args.opponent_checkpoint))
    ]
    if population_enabled:
        population_strata = 2 * len(args.opponent_checkpoint)
        if collection_episodes % population_strata != 0:
            raise ValueError(
                "population collection episodes must be divisible by opponent-seat strata"
            )
        if episodes_per_update % population_strata != 0:
            raise ValueError(
                "population learner episodes must be divisible by opponent-seat strata"
            )
        if suffix_episodes:
            raise ValueError("population training does not yet support suffix episodes")
        if decisive_episodes:
            raise ValueError(
                "population training uses balanced strata instead of decisive subsampling"
            )
    inner_updates = int(
        args.inner_updates_per_outer or rnad_cfg.get("inner_updates_per_outer", 10_000)
    )
    transition_updates = int(
        args.reference_transition_updates
        or rnad_cfg.get("reference_transition_updates", inner_updates // 2)
    )
    channels = int(args.channels or rnad_cfg.get("channels", 128))
    blocks = int(args.blocks_per_level or rnad_cfg.get("blocks_per_level", 2))
    embedding = int(args.policy_embedding or rnad_cfg.get("policy_embedding", 64))
    torso_type = args.torso_type or rnad_cfg.get("torso_type")
    transformer_layers = int(
        args.transformer_layers or rnad_cfg.get("transformer_layers", 4)
    )
    transformer_heads = int(
        args.transformer_heads or rnad_cfg.get("transformer_heads", 8)
    )
    transformer_ff_multiplier = int(
        args.transformer_ff_multiplier
        or rnad_cfg.get("transformer_ff_multiplier", 4)
    )
    device = _resolve_device(args.device)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    hyperparameters = RNADHyperparameters(
        eta=float(rnad_cfg.get("eta", 0.2)),
        learning_rate=float(
            args.learning_rate
            if args.learning_rate is not None
            else rnad_cfg.get("learning_rate", 5.0e-5)
        ),
        target_tau=float(
            args.target_tau
            if args.target_tau is not None
            else rnad_cfg.get("target_tau", 0.001)
        ),
        value_coefficient=float(
            args.value_coefficient
            if args.value_coefficient is not None
            else rnad_cfg.get("value_coefficient", 1.0)
        ),
        neurd_beta=float(rnad_cfg.get("neurd_beta", 2.0)),
        neurd_clip=float(
            args.neurd_clip
            if args.neurd_clip is not None
            else rnad_cfg.get("neurd_clip", 10_000.0)
        ),
        gradient_clip=float(rnad_cfg.get("gradient_clip", 10_000.0)),
        rho_bar=float(rnad_cfg.get("rho_bar", 1.0)),
        c_bar=float(rnad_cfg.get("c_bar", 1.0)),
    )
    learner = RNADLearner(
        game_cfg,
        channels=channels,
        blocks_per_level=blocks,
        policy_embedding=embedding,
        torso_type=torso_type,
        transformer_layers=transformer_layers,
        transformer_heads=transformer_heads,
        transformer_ff_multiplier=transformer_ff_multiplier,
        hyperparameters=hyperparameters,
        deployment_mode=deployment_mode,
        deployment_threshold=deployment_threshold,
        deployment_bins=deployment_bins,
        device=device,
    )
    if args.resume_checkpoint:
        learner.load_training_state(args.resume_checkpoint)
    if args.init_checkpoint:
        checkpoint = torch.load(
            args.init_checkpoint, map_location=device, weights_only=False
        )
        if checkpoint.get("format") != rnad_stage_format(game_cfg):
            raise ValueError("init checkpoint observation schema does not match config")
        if int(checkpoint.get("belief_version", game_cfg.belief_version)) != game_cfg.belief_version:
            raise ValueError("init checkpoint belief version does not match config")
        if dict(checkpoint.get("network_kwargs", {})) != learner.network_kwargs:
            raise ValueError("init checkpoint network architecture does not match learner")
        for network in (
            learner.network,
            learner.target_network,
            learner.reference_network,
            learner.previous_reference_network,
        ):
            network.load_state_dict(checkpoint["network"])
    if args.advance_reference_on_resume:
        if not args.resume_checkpoint:
            raise ValueError("--advance-reference-on-resume requires --resume-checkpoint")
        learner.advance_reference_policy()
    opponent_providers = []
    for checkpoint_path, mode in zip(
        args.opponent_checkpoint, opponent_modes, strict=True
    ):
        if mode == "anchored_budgeted":
            provider = load_rnad_deployment_probability_provider(
                checkpoint_path,
                game_cfg,
                device=device,
                eagerness_alpha=eagerness_alpha,
            )
        else:
            network = load_rnad_network_checkpoint(
                checkpoint_path, game_cfg, device=device
            )
            provider = PolicyModeProbabilityProvider(
                RNaDProbabilityProvider(network, game_cfg, device=device),
                mode=mode,
                threshold=deployment_threshold,
                bins=deployment_bins,
                eagerness_alpha=eagerness_alpha,
            )
        opponent_providers.append(provider)
    env = JunqiEnv(game_cfg)
    reduced_layout_pairs = None
    reduced_legal_mask_fn = None
    if args.initial_state_mode == "reduced_exact":
        reduced_layout_pairs = list(
            product(
                enumerate_reduced_layouts(game_cfg, 0),
                enumerate_reduced_layouts(game_cfg, 1),
            )
        )
        reduced_legal_mask_fn = reduced_benchmark_mask_for_mode(
            reduced_action_mode
        )
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_record = {
        "format": f"rnad-v{game_cfg.belief_version}-run",
        "created_unix": time.time(),
        "config_path": str(Path(args.config).resolve()),
        "seed": args.seed,
        "device": device,
        "updates": args.updates,
        "resume_checkpoint": (
            str(Path(args.resume_checkpoint).resolve())
            if args.resume_checkpoint
            else None
        ),
        "init_checkpoint": (
            str(Path(args.init_checkpoint).resolve())
            if args.init_checkpoint
            else None
        ),
        "starting_update": learner.update_count,
        "advanced_reference_on_resume": args.advance_reference_on_resume,
        "initial_state_mode": args.initial_state_mode,
        "reduced_action_mode": (
            reduced_action_mode if reduced_layout_pairs is not None else None
        ),
        "initial_state_support": (
            len(reduced_layout_pairs) if reduced_layout_pairs is not None else None
        ),
        "episodes_per_update": episodes_per_update,
        "collection_episodes": collection_episodes,
        "collection_exploration": collection_exploration,
        "decisive_episodes_per_update": decisive_episodes,
        "suffix_episodes_per_update": suffix_episodes,
        "suffix_horizon": suffix_horizon,
        "inner_updates_per_outer": inner_updates,
        "reference_transition_updates": transition_updates,
        "network": {
            "channels": channels,
            "blocks_per_level": blocks,
            "policy_embedding": embedding,
            "torso_type": torso_type or "pyramid",
            "transformer_layers": transformer_layers,
            "transformer_heads": transformer_heads,
            "transformer_ff_multiplier": transformer_ff_multiplier,
            "parameters": sum(parameter.numel() for parameter in learner.network.parameters()),
        },
        "hyperparameters": asdict(hyperparameters),
        "deployment": {
            "mode": deployment_mode,
            "probability_threshold": deployment_threshold,
            "probability_bins": deployment_bins,
            "eagerness_alpha": eagerness_alpha,
        },
        "population": [
            {
                "name": name,
                "checkpoint": str(Path(checkpoint).resolve()),
                "mode": mode,
                "sampling": "uniform_per_opponent_and_candidate_seat",
            }
            for name, checkpoint, mode in zip(
                opponent_names,
                args.opponent_checkpoint,
                opponent_modes,
                strict=True,
            )
        ],
        "game": {
            "height": game_cfg.height,
            "width": game_cfg.width,
            "max_moves": game_cfg.max_moves,
            "max_no_combat_moves": game_cfg.max_no_combat_moves,
            "belief_version": game_cfg.belief_version,
            "shaping": game_cfg.shaping,
            "draw_penalty": game_cfg.draw_penalty,
        },
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_record, indent=2, sort_keys=True), encoding="utf-8"
    )
    if args.initial_state_mode == "reduced_exact" and learner.update_count == 0:
        learner.save(output_dir / "initial.pt")
    metrics_path = output_dir / "metrics.jsonl"
    started = time.perf_counter()
    with metrics_path.open("a", encoding="utf-8") as metrics_file:
        for update in range(learner.update_count, args.updates):
            within_outer = update % inner_updates
            if learner.outer_iteration > 0:
                learner.set_reference_alpha(
                    min(1.0, float(within_outer + 1) / float(max(transition_updates, 1)))
                )
            provider = learner.deployment_probability_provider(
                eagerness_alpha=eagerness_alpha
            )
            collection_provider = (
                UniformMixtureProbabilityProvider(
                    provider, collection_exploration
                )
                if collection_exploration > 0.0
                else provider
            )
            collection_seed = (
                args.seed * 1_000_000 + update * collection_episodes
            )
            if population_enabled:
                repeats = collection_episodes // (2 * len(opponent_providers))
                assignments = [
                    (opponent, player)
                    for _repeat in range(repeats)
                    for opponent in range(len(opponent_providers))
                    for player in (0, 1)
                ]
                np.random.default_rng(collection_seed).shuffle(assignments)
                opponent_indices = [assignment[0] for assignment in assignments]
                candidate_players = [assignment[1] for assignment in assignments]
                collected_trajectories = collect_population_batch(
                    env,
                    collection_provider,
                    opponent_providers,
                    opponent_indices=opponent_indices,
                    candidate_players=candidate_players,
                    base_seed=collection_seed,
                )
            else:
                initial_envs = None
                if reduced_layout_pairs is not None:
                    layout_rng = np.random.default_rng(collection_seed)
                    layout_indices = layout_rng.integers(
                        0, len(reduced_layout_pairs), size=collection_episodes
                    )
                    initial_envs = [
                        make_reduced_initial_env(
                            game_cfg, *reduced_layout_pairs[int(index)]
                        )
                        for index in layout_indices
                    ]
                collected_trajectories = collect_synchronous_batch(
                    env,
                    collection_provider,
                    episodes=collection_episodes,
                    base_seed=collection_seed,
                    initial_envs=initial_envs,
                    capture_snapshots=suffix_episodes > 0,
                    legal_mask_fn=reduced_legal_mask_fn,
                )
            collected_outcomes = [
                _trajectory_outcome(trajectory)
                for trajectory in collected_trajectories
            ]
            suffix_starts = (
                select_decisive_suffix_starts(
                    collected_trajectories,
                    horizon=suffix_horizon,
                    count=suffix_episodes,
                    seed=args.seed * 1_000_000 + update,
                )
                if not population_enabled
                else []
            )
            suffix_trajectories = (
                collect_synchronous_batch(
                    env,
                    collection_provider,
                    episodes=len(suffix_starts),
                    base_seed=500_000_000 + args.seed * 1_000_000 + update * max(suffix_episodes, 1),
                    initial_envs=suffix_starts,
                    legal_mask_fn=reduced_legal_mask_fn,
                )
                if suffix_starts
                else []
            )
            suffix_outcomes = [
                _trajectory_outcome(trajectory)
                for trajectory in suffix_trajectories
            ]
            training_candidates = [
                replace(trajectory, snapshots=None)
                for trajectory in collected_trajectories
            ] + suffix_trajectories
            if population_enabled:
                trajectories = select_population_balanced_batch(
                    training_candidates,
                    batch_size=episodes_per_update,
                    opponent_count=len(opponent_providers),
                    seed=args.seed * 1_000_000 + update,
                )
            else:
                trajectories = select_outcome_stratified_batch(
                    training_candidates,
                    batch_size=episodes_per_update,
                    decisive_quota=decisive_episodes,
                    seed=args.seed * 1_000_000 + update,
                )
            stats = learner.train_batch(trajectories)
            outcomes = [_trajectory_outcome(trajectory) for trajectory in trajectories]
            population_results = []
            for opponent_index, opponent_name in enumerate(opponent_names):
                opponent_games = [
                    trajectory
                    for trajectory in trajectories
                    if trajectory.opponent_index == opponent_index
                ]
                candidate_outcomes = [
                    _candidate_outcome(trajectory) for trajectory in opponent_games
                ]
                population_results.append(
                    {
                        "name": opponent_name,
                        "games": len(opponent_games),
                        "candidate_wins": candidate_outcomes.count("win"),
                        "candidate_losses": candidate_outcomes.count("loss"),
                        "draws": candidate_outcomes.count("draw"),
                    }
                )
            record = {
                "update": update + 1,
                "outer_iteration": learner.outer_iteration,
                "elapsed_seconds": time.perf_counter() - started,
                "mean_episode_length": float(
                    np.mean([trajectory.length for trajectory in trajectories])
                ),
                "p0_wins": outcomes.count("p0"),
                "p1_wins": outcomes.count("p1"),
                "draws": outcomes.count("draw"),
                "collection_games": collection_episodes,
                "collection_draws": collected_outcomes.count("draw"),
                "collection_draw_rate": (
                    collected_outcomes.count("draw") / collection_episodes
                ),
                "suffix_games": len(suffix_trajectories),
                "suffix_horizon": suffix_horizon,
                "suffix_mean_episode_length": (
                    float(np.mean([trajectory.length for trajectory in suffix_trajectories]))
                    if suffix_trajectories
                    else 0.0
                ),
                "suffix_draws": suffix_outcomes.count("draw"),
                "suffix_draw_rate": (
                    suffix_outcomes.count("draw") / len(suffix_outcomes)
                    if suffix_outcomes
                    else None
                ),
                "population_results": population_results,
                **stats,
            }
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()
            print(json.dumps(record, sort_keys=True), flush=True)

            if (update + 1) % inner_updates == 0:
                learner.advance_reference_policy()
                learner.save(output_dir / f"outer_{learner.outer_iteration:04d}.pt")
            if args.checkpoint_every > 0 and (update + 1) % args.checkpoint_every == 0:
                learner.save(output_dir / f"update_{update + 1:07d}.pt")

    learner.save(output_dir / "latest.pt")


if __name__ == "__main__":
    main()
