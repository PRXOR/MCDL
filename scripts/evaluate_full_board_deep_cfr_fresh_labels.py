"""Frozen fresh-state label audit for a full-board online Deep CFR run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.public_belief_search import (
    PublicBeliefCFRResolverAgent,
    RecoveredBeliefLeafEvaluator,
)
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.deep_cfr_reservoir import (
    advantage_sample_from_record,
    deep_cfr_loss_weights,
)
from junqi.train.full_board_deep_cfr import (
    DeepCFRRegretPrior,
    evaluate_advantage_network,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from scripts.train_full_board_deep_cfr import (
    ExploratoryPolicyRanker,
    _deployment_agent,
)


def _load_advantage(path: Path, cfg, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format") != "full-board-deep-cfr-advantage-v1":
        raise ValueError(f"unsupported Deep CFR advantage checkpoint: {path}")
    from junqi.agents.rnad_network import RNaDPolicyValueNet

    network = RNaDPolicyValueNet(cfg, **checkpoint["network_kwargs"]).to(device)
    network.load_state_dict(checkpoint["network"])
    return network.eval(), checkpoint


def _zero_mse(samples, target_scale: float) -> float:
    weights = deep_cfr_loss_weights(
        samples, chance_enumerated=True
    ).astype(np.float64)
    row_mse = np.asarray(
        [
            np.mean(np.square(sample.regrets / float(target_scale)))
            for sample in samples
        ],
        dtype=np.float64,
    )
    return float(np.dot(weights, row_mse) / weights.sum())


def _regret_matching(values: np.ndarray) -> np.ndarray:
    positive = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    total = float(positive.sum())
    return (
        positive / total
        if total > 1.0e-12
        else np.full(len(positive), 1.0 / len(positive))
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit frozen full-board Deep CFR advantages on fresh states"
    )
    parser.add_argument(
        "--config", default="configs/junqi_full_belief_v4_rnad.yaml"
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--solve-stride", type=int, default=8)
    parser.add_argument("--max-solves-per-game", type=int, default=12)
    parser.add_argument("--rollout-horizon", type=int, default=2)
    parser.add_argument("--root-samples", type=int, default=3)
    parser.add_argument("--root-top-k", type=int, default=4)
    parser.add_argument("--action-top-k", type=int, default=3)
    parser.add_argument("--external-traversals", type=int, default=8)
    parser.add_argument("--leaf-samples", type=int, default=3)
    parser.add_argument("--leaf-normalization-scale", type=float, default=3000.0)
    parser.add_argument("--exploration-actions", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    positive = (
        args.iteration,
        args.games,
        args.solve_stride,
        args.max_solves_per_game,
        args.rollout_horizon,
        args.root_samples,
        args.root_top_k,
        args.action_top_k,
        args.external_traversals,
        args.leaf_samples,
        args.batch_size,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("fresh-label audit dimensions must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cfg = game_config_from_dict(config["game"])
    deployment = config.get("deployment", {})
    run_dir = Path(args.run_dir)
    iteration_dir = run_dir / f"iteration_{args.iteration:03d}"
    policy = load_rnad_network_checkpoint(
        iteration_dir / "average_policy.pt", cfg, device=str(device)
    )
    networks = {}
    metadata = {}
    for player in (0, 1):
        networks[player], metadata[player] = _load_advantage(
            iteration_dir / f"advantage_player{player}.pt", cfg, device
        )
    training_report = json.loads(
        (run_dir / "report.json").read_text(encoding="utf-8")
    )
    training_iteration = next(
        entry
        for entry in training_report["history"]
        if int(entry["iteration"]) == args.iteration
    )
    target_scales = {
        player: float(training_iteration["advantage_fit"][str(player)]["target_scale"])
        for player in (0, 1)
    }
    behavior = _deployment_agent(
        policy,
        cfg,
        device=device,
        threshold=float(deployment.get("probability_threshold", 0.03)),
        bins=int(deployment.get("probability_bins", 16)),
        eagerness_alpha=float(deployment.get("eagerness_alpha", 2.0)),
        seed=args.seed + 101,
    )
    proposal = ExploratoryPolicyRanker(
        behavior,
        exploration_actions=args.exploration_actions,
        seed=args.seed + 201,
    )
    prior = DeepCFRRegretPrior(networks, cfg, batch_size=args.batch_size)
    leaf = RecoveredBeliefLeafEvaluator(
        samples=args.leaf_samples,
        normalization_scale=args.leaf_normalization_scale,
        seed=args.seed + 301,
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
        seed=args.seed + 401,
    )
    rng = np.random.default_rng(args.seed + 501)
    samples = {0: [], 1: []}
    root_update_kls = []
    outcomes = {"player0": 0, "player1": 0, "draw": 0}
    moves = solves = illegal = 0
    for game in range(args.games):
        env = JunqiEnv(cfg)
        env.reset(seed=2_000_000 + args.seed * 10_000 + game)
        offset = int(rng.integers(0, args.solve_stride))
        game_solves = 0
        while not env.done:
            player = env.current_player
            if (
                game_solves < args.max_solves_per_game
                and env.move_count % args.solve_stride == offset
            ):
                resolver.rank_actions(env, player)
                for record in resolver.last_external_regret_samples:
                    sample = advantage_sample_from_record(
                        record, iteration=args.iteration + 1
                    )
                    samples[sample.player].append(sample)
                    if record.information_state.is_root:
                        updated = _regret_matching(
                            record.cumulative_regrets + record.regrets
                        )
                        current = np.asarray(record.strategy, dtype=np.float64)
                        root_update_kls.append(
                            float(
                                np.sum(
                                    updated
                                    * (
                                        np.log(np.maximum(updated, 1.0e-12))
                                        - np.log(np.maximum(current, 1.0e-12))
                                    )
                                )
                            )
                        )
                game_solves += 1
                solves += 1
            action = int(behavior.act(env, player))
            if action not in env.legal_actions(player):
                illegal += 1
                raise RuntimeError("fresh-label behavior produced an illegal action")
            env.step(action)
            moves += 1
        outcomes[
            "draw" if env.winner is None else f"player{env.winner}"
        ] += 1

    player_results = {}
    gates = []
    for player in (0, 1):
        root_samples = tuple(
            sample
            for sample in samples[player]
            if sample.player_role == 0
        )
        if not root_samples:
            raise RuntimeError(f"fresh-label player {player} root sample set is empty")
        metrics = evaluate_advantage_network(
            networks[player],
            root_samples,
            cfg,
            chance_enumerated=True,
            target_scale=target_scales[player],
            batch_size=args.batch_size,
        )
        zero_mse = _zero_mse(root_samples, target_scales[player])
        metrics["zero_mse"] = zero_mse
        metrics["mse_ratio"] = float(metrics["weighted_mse"]) / zero_mse
        player_results[str(player)] = {
            "root": metrics,
            "all_rows": len(samples[player]),
        }
        gates.append(
            len(root_samples) >= 200
            and float(metrics["pair_accuracy"]) >= 0.55
            and float(metrics["balanced_sign_accuracy"]) >= 0.55
            and float(metrics["mse_ratio"]) < 1.0
        )
    result = {
        "format": "full-board-deep-cfr-fresh-label-audit-v1",
        "status": "ACCEPTED_FRESH_LABELS" if all(gates) and illegal == 0 else "REJECTED_FRESH_LABELS",
        "run_dir": str(run_dir.resolve()),
        "iteration": args.iteration,
        "seed": args.seed,
        "games": args.games,
        "moves": moves,
        "solves": solves,
        "outcomes_diagnostic_only": outcomes,
        "illegal_actions": illegal,
        "prior": {
            "calls": prior.calls,
            "rows": prior.rows,
            "uniform_rows": prior.uniform_rows,
        },
        "players": player_results,
        "mean_root_update_kl": float(np.mean(root_update_kls)),
        "gameplay_evaluation_performed": False,
        "gates": {
            "minimum_root_rows_per_player": 200,
            "minimum_pair_accuracy": 0.55,
            "minimum_balanced_sign_accuracy": 0.55,
            "maximum_mse_ratio": 1.0,
            "per_player_pass": gates,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
