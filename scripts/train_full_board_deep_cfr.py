"""Alternating online Deep CFR on depth-limited full-board public-belief trees."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.base import Agent
from junqi.agents.deployment_policy import DeploymentPolicyAgent
from junqi.agents.public_belief_search import (
    PublicBeliefCFRResolverAgent,
    RecoveredBeliefLeafEvaluator,
)
from junqi.agents.rnad_network import RNaDPolicyValueNet, RNaDProbabilityProvider
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.deep_cfr_reservoir import DeepCFRReplay, deep_cfr_loss_weights
from junqi.train.full_board_deep_cfr import (
    DeepCFRRegretPrior,
    evaluate_advantage_network,
    fit_advantage_network,
    fit_average_strategy_network,
    save_deep_cfr_replay,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint


class ExploratoryPolicyRanker(Agent):
    """Keep top policy proposals plus uniform legal support exploration."""

    def __init__(
        self,
        policy: DeploymentPolicyAgent,
        *,
        exploration_actions: int,
        seed: int,
    ) -> None:
        if exploration_actions < 0:
            raise ValueError("proposal exploration count cannot be negative")
        self.policy = policy
        self.exploration_actions = int(exploration_actions)
        self._rng = np.random.default_rng(seed)

    def rank_actions(
        self, env: JunqiEnv, player: int, *, limit: int | None = None
    ) -> list[tuple[float, int]]:
        legal = np.flatnonzero(env.legal_mask(player))
        if len(legal) == 0:
            return []
        count = len(legal) if limit is None else min(max(int(limit), 1), len(legal))
        probabilities = self.policy.distribution(env, player)
        ordered = [
            int(action)
            for action in np.argsort(-probabilities, kind="stable")
            if probabilities[action] >= 0.0 and action in set(legal.tolist())
        ]
        explore = min(self.exploration_actions, max(count - 1, 0))
        exploit = ordered[: count - explore]
        remaining = np.asarray(
            [action for action in legal if int(action) not in set(exploit)],
            dtype=np.int64,
        )
        if explore and len(remaining):
            sampled = self._rng.choice(
                remaining, size=min(explore, len(remaining)), replace=False
            ).tolist()
        else:
            sampled = []
        selected = list(dict.fromkeys(exploit + [int(action) for action in sampled]))
        if len(selected) < count:
            selected.extend(
                int(action)
                for action in ordered
                if int(action) not in set(selected)
            )
        selected = selected[:count]
        return [
            (float(probabilities[action]), int(action)) for action in selected
        ]

    def act(self, env: JunqiEnv, player: int) -> int:
        return self.policy.act(env, player)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _new_network(
    cfg,
    network_kwargs: dict[str, int | str],
    device: torch.device,
    seed: int,
) -> RNaDPolicyValueNet:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return RNaDPolicyValueNet(cfg, **network_kwargs).to(device)


def _validation_game_ids(
    game_ids: list[int], *, fraction: float, seed: int
) -> set[int]:
    if fraction <= 0.0:
        return set()
    if len(game_ids) < 2:
        raise RuntimeError("game-disjoint validation needs at least two games")
    scored = {
        int(game): int(
            np.random.SeedSequence([seed, int(game)]).generate_state(1)[0]
        )
        / float(2**32)
        for game in game_ids
    }
    selected = {game for game, score in scored.items() if score < fraction}
    if not selected:
        selected.add(min(scored, key=scored.get))
    if len(selected) == len(scored):
        selected.remove(max(scored, key=scored.get))
    return selected


def _zero_advantage_mse(samples, target_scale: float) -> float:
    rows = tuple(samples)
    weights = deep_cfr_loss_weights(
        rows, chance_enumerated=True
    ).astype(np.float64)
    values = np.asarray(
        [
            np.mean(np.square(sample.regrets / float(target_scale)))
            for sample in rows
        ],
        dtype=np.float64,
    )
    return float(np.dot(weights, values) / weights.sum())


def _deployment_agent(
    network,
    cfg,
    *,
    device: torch.device,
    threshold: float,
    bins: int,
    eagerness_alpha: float,
    seed: int,
) -> DeploymentPolicyAgent:
    provider = RNaDProbabilityProvider(network, cfg, device=str(device))
    return DeploymentPolicyAgent(
        provider,
        threshold=threshold,
        bins=bins,
        policy_mode="budgeted",
        eagerness_alpha=eagerness_alpha,
        seed=seed,
    )


def _save_network(
    network: RNaDPolicyValueNet,
    path: Path,
    *,
    network_kwargs: dict[str, int | str],
    source: str,
    iteration: int,
    player: int | None = None,
) -> None:
    payload = {
        "format": (
            "rnad-v4-policy-distill-v1"
            if player is None
            else "full-board-deep-cfr-advantage-v1"
        ),
        "network_kwargs": network_kwargs,
        "network": {
            key: value.detach().cpu() for key, value in network.state_dict().items()
        },
        "source": source,
        "global_iteration": iteration,
    }
    if player is not None:
        payload["player"] = player
    torch.save(payload, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Online depth-limited full-board external-sampling Deep CFR"
    )
    parser.add_argument(
        "--config", default="configs/junqi_full_belief_v4_rnad.yaml"
    )
    parser.add_argument("--bootstrap-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--games-per-iteration", type=int, default=8)
    parser.add_argument("--solve-stride", type=int, default=4)
    parser.add_argument("--max-solves-per-game", type=int, default=32)
    parser.add_argument("--rollout-horizon", type=int, default=2)
    parser.add_argument("--root-samples", type=int, default=3)
    parser.add_argument("--root-top-k", type=int, default=4)
    parser.add_argument("--action-top-k", type=int, default=3)
    parser.add_argument("--external-traversals", type=int, default=8)
    parser.add_argument("--leaf-samples", type=int, default=3)
    parser.add_argument("--leaf-normalization-scale", type=float, default=3000.0)
    parser.add_argument("--exploration-actions", type=int, default=1)
    parser.add_argument("--advantage-capacity", type=int, default=100_000)
    parser.add_argument("--strategy-capacity", type=int, default=200_000)
    parser.add_argument("--advantage-steps", type=int, default=500)
    parser.add_argument("--policy-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--gradient-clip", type=float, default=100.0)
    parser.add_argument("--validation-fraction", type=float, default=0.0)
    parser.add_argument("--validation-every", type=int, default=100)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--aggregate-root-repeats", action="store_true")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks-per-level", type=int, default=2)
    parser.add_argument("--policy-embedding", type=int, default=32)
    parser.add_argument(
        "--torso-type", choices=("pyramid", "transformer"), default="pyramid"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    positive = (
        args.iterations,
        args.games_per_iteration,
        args.solve_stride,
        args.max_solves_per_game,
        args.rollout_horizon,
        args.root_samples,
        args.root_top_k,
        args.action_top_k,
        args.external_traversals,
        args.leaf_samples,
        args.advantage_capacity,
        args.strategy_capacity,
        args.advantage_steps,
        args.policy_steps,
        args.batch_size,
        args.channels,
        args.blocks_per_level,
        args.policy_embedding,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("full-board Deep CFR dimensions must be positive")
    if args.exploration_actions < 0:
        raise ValueError("exploration actions cannot be negative")
    if (
        args.learning_rate <= 0.0
        or args.gradient_clip <= 0.0
        or args.weight_decay < 0.0
    ):
        raise ValueError("full-board Deep CFR optimizer settings must be positive")
    if not 0.0 <= args.validation_fraction < 1.0:
        raise ValueError("validation fraction must be in [0, 1)")
    if args.validation_fraction > 0.0 and args.validation_every <= 0:
        raise ValueError("game validation requires a positive interval")
    if args.early_stopping_patience < 0:
        raise ValueError("early-stopping patience cannot be negative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    _seed_everything(args.seed)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
    device = torch.device(args.device)
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    deployment = config.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    network_kwargs: dict[str, int | str] = {
        "channels": args.channels,
        "blocks_per_level": args.blocks_per_level,
        "policy_embedding": args.policy_embedding,
        "torso_type": args.torso_type,
    }
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.jsonl"
    progress_path.write_text("", encoding="utf-8")
    started = time.perf_counter()
    seed_sequence = np.random.SeedSequence(args.seed)
    collection_seed, fit_seed = seed_sequence.spawn(2)
    collection_rng = np.random.default_rng(collection_seed)
    fit_rng = np.random.default_rng(fit_seed)

    bootstrap = load_rnad_network_checkpoint(
        args.bootstrap_checkpoint, cfg, device=str(device)
    )
    behavior = _deployment_agent(
        bootstrap,
        cfg,
        device=device,
        threshold=threshold,
        bins=bins,
        eagerness_alpha=eagerness_alpha,
        seed=args.seed + 101,
    )
    replay = DeepCFRReplay(
        advantage_capacity=args.advantage_capacity,
        strategy_capacity=args.strategy_capacity,
        seed=args.seed + 201,
    )
    advantage_networks: dict[int, RNaDPolicyValueNet] = {}
    policy_network = None
    history = []
    game_serial = 0

    for iteration in range(1, args.iterations + 1):
        proposal = ExploratoryPolicyRanker(
            behavior,
            exploration_actions=args.exploration_actions,
            seed=args.seed + iteration * 10_003,
        )
        prior = (
            DeepCFRRegretPrior(
                advantage_networks, cfg, batch_size=args.batch_size
            )
            if advantage_networks
            else None
        )
        leaf = RecoveredBeliefLeafEvaluator(
            samples=args.leaf_samples,
            normalization_scale=args.leaf_normalization_scale,
            seed=args.seed + iteration * 20_003,
        )
        resolver = PublicBeliefCFRResolverAgent(
            leaf,
            rollout_horizon=args.rollout_horizon,
            root_samples=args.root_samples,
            root_top_k=args.root_top_k,
            action_top_k=args.action_top_k,
            candidate_samples=1,
            search_depth=1,
            search_top_k=max(args.root_top_k, args.action_top_k),
            cfr_iterations=1,
            candidate_ranker=proposal,
            candidate_ranker_at_root=True,
            information_regret_prior_batch_fn=prior,
            collect_external_regrets=True,
            external_sampling_repeats=args.external_traversals,
            external_enumerate_chance=True,
            seed=args.seed + iteration * 30_007,
        )
        collection = {
            "games": args.games_per_iteration,
            "wins_player0": 0,
            "wins_player1": 0,
            "draws": 0,
            "moves": 0,
            "combats": 0,
            "solves": 0,
            "advantage_samples": 0,
            "advantage_traversals": 0,
            "strategy_samples": 0,
            "illegal_actions": 0,
        }
        for _game in range(args.games_per_iteration):
            env = JunqiEnv(cfg)
            source_game_id = game_serial
            env.reset(seed=1_000_000 + args.seed * 10_000 + source_game_id)
            game_serial += 1
            offset = int(collection_rng.integers(0, args.solve_stride))
            game_solves = 0
            while not env.done:
                player = env.current_player
                if (
                    game_solves < args.max_solves_per_game
                    and env.move_count % args.solve_stride == offset
                ):
                    resolver.rank_actions(env, player)
                    added = replay.ingest_resolver(
                        resolver,
                        iteration=iteration,
                        source_game_id=source_game_id,
                        source_state_id=source_game_id * 1000 + env.move_count,
                        aggregate_root_repeats=args.aggregate_root_repeats,
                    )
                    collection["advantage_samples"] += added["advantage"]
                    collection["advantage_traversals"] += added[
                        "advantage_traversals"
                    ]
                    collection["strategy_samples"] += added["strategy"]
                    collection["solves"] += 1
                    game_solves += 1
                action = int(behavior.act(env, player))
                if action not in env.legal_actions(player):
                    collection["illegal_actions"] += 1
                    raise RuntimeError("Deep CFR behavior produced an illegal action")
                env.step(action)
                collection["moves"] += 1
                collection["combats"] += int(
                    env.last_move is not None and env.last_move.combat is not None
                )
            if env.winner is None:
                collection["draws"] += 1
            else:
                collection[f"wins_player{env.winner}"] += 1

        all_game_ids = sorted(
            {
                sample.source_game_id
                for player in (0, 1)
                for memory in (replay.advantage[player], replay.strategy[player])
                for sample in memory.snapshot()
                if sample.source_game_id >= 0
            }
        )
        validation_games: set[int] = set()
        if args.validation_fraction > 0.0:
            validation_games = _validation_game_ids(
                all_game_ids,
                fraction=args.validation_fraction,
                seed=args.seed + 7001,
            )

        advantage_networks = {}
        advantage_fit = {}
        for player in (0, 1):
            all_samples = replay.advantage[player].snapshot()
            samples = tuple(
                sample
                for sample in all_samples
                if sample.source_game_id not in validation_games
            )
            validation_samples = tuple(
                sample
                for sample in all_samples
                if sample.source_game_id in validation_games
            )
            if not samples or (validation_games and not validation_samples):
                raise RuntimeError(f"Deep CFR player {player} advantage memory is empty")
            network = _new_network(
                cfg,
                network_kwargs,
                device,
                args.seed + iteration * 1009 + player,
            )
            fit_result = fit_advantage_network(
                network,
                samples,
                cfg,
                chance_enumerated=True,
                steps=args.advantage_steps,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                gradient_clip=args.gradient_clip,
                rng=fit_rng,
                validation_samples=validation_samples,
                evaluation_interval=args.validation_every,
                patience=args.early_stopping_patience,
                weight_decay=args.weight_decay,
            )
            if validation_samples:
                root_validation = tuple(
                    sample
                    for sample in validation_samples
                    if sample.player_role == 0
                )
                if root_validation:
                    root_metrics = evaluate_advantage_network(
                        network,
                        root_validation,
                        cfg,
                        chance_enumerated=True,
                        target_scale=float(fit_result["target_scale"]),
                        batch_size=max(args.batch_size, 256),
                    )
                    root_zero_mse = _zero_advantage_mse(
                        root_validation, float(fit_result["target_scale"])
                    )
                    fit_result.update(
                        {
                            f"validation_root_{key}": value
                            for key, value in root_metrics.items()
                        }
                    )
                    fit_result["validation_root_zero_mse"] = root_zero_mse
                    fit_result["validation_root_mse_ratio"] = (
                        float(root_metrics["weighted_mse"]) / root_zero_mse
                    )
                else:
                    fit_result.update(
                        {
                            "validation_root_rows": 0,
                            "validation_root_pair_accuracy": None,
                            "validation_root_balanced_sign_accuracy": None,
                            "validation_root_weighted_mse": None,
                            "validation_root_zero_mse": None,
                            "validation_root_mse_ratio": None,
                        }
                    )
            advantage_fit[str(player)] = fit_result
            advantage_networks[player] = network.eval()

        all_strategy_samples = tuple(
            sample
            for player in (0, 1)
            for sample in replay.strategy[player].snapshot()
        )
        strategy_samples = tuple(
            sample
            for sample in all_strategy_samples
            if sample.source_game_id not in validation_games
        )
        validation_strategy_samples = tuple(
            sample
            for sample in all_strategy_samples
            if sample.source_game_id in validation_games
        )
        if not strategy_samples:
            raise RuntimeError("Deep CFR average-strategy memory is empty")
        if validation_games and not validation_strategy_samples:
            raise RuntimeError("Deep CFR average-strategy validation memory is empty")
        policy_network = _new_network(
            cfg,
            network_kwargs,
            device,
            args.seed + iteration * 2003,
        )
        strategy_fit = fit_average_strategy_network(
            policy_network,
            strategy_samples,
            cfg,
            chance_enumerated=True,
            steps=args.policy_steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            gradient_clip=args.gradient_clip,
            rng=fit_rng,
            validation_samples=validation_strategy_samples,
            evaluation_interval=args.validation_every,
            patience=args.early_stopping_patience,
            weight_decay=args.weight_decay,
        )
        policy_network.eval()
        behavior = _deployment_agent(
            policy_network,
            cfg,
            device=device,
            threshold=threshold,
            bins=bins,
            eagerness_alpha=eagerness_alpha,
            seed=args.seed + iteration * 3001,
        )

        iteration_dir = output_dir / f"iteration_{iteration:03d}"
        iteration_dir.mkdir(parents=True, exist_ok=True)
        for player, network in advantage_networks.items():
            _save_network(
                network,
                iteration_dir / f"advantage_player{player}.pt",
                network_kwargs=network_kwargs,
                source="online chance-stratified full-board Deep CFR advantage replay",
                iteration=iteration,
                player=player,
            )
        _save_network(
            policy_network,
            iteration_dir / "average_policy.pt",
            network_kwargs=network_kwargs,
            source="online chance-stratified full-board Deep CFR strategy replay",
            iteration=iteration,
        )
        save_deep_cfr_replay(replay, output_dir / "replay_latest.pt")
        entry = {
            "iteration": iteration,
            "collection": collection,
            "draw_rate": collection["draws"] / collection["games"],
            "replay": replay.statistics(),
            "advantage_fit": advantage_fit,
            "strategy_fit": strategy_fit,
            "validation_games": sorted(validation_games),
            "prior": {
                "enabled": prior is not None,
                "calls": 0 if prior is None else prior.calls,
                "rows": 0 if prior is None else prior.rows,
                "uniform_rows": 0 if prior is None else prior.uniform_rows,
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(entry)
        line = json.dumps(entry, sort_keys=True)
        print(line, flush=True)
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        (output_dir / "report.json").write_text(
            json.dumps(
                {
                    "format": "full-board-online-deep-cfr-v1",
                    "status": "TRAINING",
                    "config": str(Path(args.config).resolve()),
                    "bootstrap_checkpoint": str(
                        Path(args.bootstrap_checkpoint).resolve()
                    ),
                    "seed": args.seed,
                    "network_kwargs": network_kwargs,
                    "parameters_per_network": sum(
                        parameter.numel() for parameter in policy_network.parameters()
                    ),
                    "history": history,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    assert policy_network is not None
    report_path = output_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.update(
        {
            "status": "COMPLETED_RESEARCH_NOT_PROMOTED",
            "iterations": args.iterations,
            "games_per_iteration": args.games_per_iteration,
            "chance_mode": "enumerated_probability_weighted",
            "advantage_networks": "separate_by_absolute_player_reinitialized_each_iteration",
            "average_strategy": "linear_global_iteration_weighted_visit_memory",
            "candidate_support": "average_policy_top_actions_plus_uniform_legal_exploration",
            "leaf_contract": "recovered_belief_static_value_only_no_action_labels",
            "game_disjoint_validation_fraction": args.validation_fraction,
            "aggregate_root_repeats": bool(args.aggregate_root_repeats),
            "elapsed_seconds": time.perf_counter() - started,
            "final_policy_checkpoint": str(
                (output_dir / f"iteration_{args.iterations:03d}" / "average_policy.pt").resolve()
            ),
            "replay_checkpoint": str((output_dir / "replay_latest.pt").resolve()),
        }
    )
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "phase": "final",
                "status": report["status"],
                "final_policy_checkpoint": report["final_policy_checkpoint"],
                "replay": replay.statistics(),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
