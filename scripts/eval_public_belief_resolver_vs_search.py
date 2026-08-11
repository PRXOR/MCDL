"""Evaluate public-belief re-solving against the fixed recovered benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.cfr_advantage import (
    CFRAdvantagePrior,
    RecoveredPoolCFRAdvantagePrior,
    load_cfr_advantage_ranker,
    load_cfr_context_root_regret_prior,
)
from junqi.agents.deployment_policy import eagerness_ratio
from junqi.agents.public_belief_search import (
    PublicBeliefCFRResolverAgent,
    PublicBeliefResolverAgent,
    RecoveredBeliefLeafEvaluator,
)
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent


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
            planes = observation.reshape(encoding.obs_shape(env.cfg))
            planes[progress_plane] = eagerness_ratio(
                ratio, self.eagerness_alpha
            )
            observations.append(
                encoding.canonicalize_observation(observation, env.cfg, actor)
            )
            signs.append(1.0 if actor == root_player else -1.0)
        output = self.network(torch.as_tensor(np.asarray(observations)))
        values = torch.tanh(output.value).cpu().numpy()
        return values * np.asarray(signs, dtype=np.float32)


def _evaluate_chunk(
    cfg_dict: dict,
    checkpoint: str | None,
    leaf_mode: str,
    resolver_mode: str,
    candidate_prior_checkpoint: str | None,
    candidate_prior_backbone: str | None,
    candidate_prior_scope: str,
    root_candidate_prior_checkpoint: str | None,
    candidate_prior_pool_multiplier: int,
    candidate_prior_learned_slots: int,
    root_regret_prior_checkpoint: str | None,
    root_regret_prior_backbone: str | None,
    opponent_name: str,
    seed: int,
    game_indices: list[int],
    worker_index: int,
    *,
    rollout_horizon: int,
    root_samples: int,
    candidate_top_k: int,
    action_top_k: int,
    candidate_samples: int,
    search_depth: int,
    search_top_k: int,
    cfr_iterations: int,
    eagerness_alpha: float,
    leaf_samples: int,
    leaf_normalization_scale: float,
) -> dict[str, float | int]:
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    if leaf_mode == "network":
        if checkpoint is None:
            raise ValueError("network leaf mode requires a checkpoint")
        network = load_rnad_network_checkpoint(checkpoint, cfg, device="cpu")
        leaf_evaluator = _LeafEvaluator(
            network, cfg, eagerness_alpha=eagerness_alpha
        )
    elif leaf_mode == "recovered_heuristic":
        leaf_evaluator = RecoveredBeliefLeafEvaluator(
            samples=leaf_samples,
            normalization_scale=leaf_normalization_scale,
            seed=seed * 100_000 + worker_index * 2 + 701,
        )
    else:
        raise ValueError(f"unsupported leaf mode: {leaf_mode}")
    candidate_ranker = None
    root_candidate_ranker = None
    root_regret_prior = None
    if (
        candidate_prior_checkpoint is not None
        or root_candidate_prior_checkpoint is not None
    ):
        if candidate_prior_backbone is None:
            raise ValueError("CFR candidate prior requires a backbone checkpoint")
        advantage_backbone = load_rnad_network_checkpoint(
            candidate_prior_backbone, cfg, device="cpu"
        )

        def make_candidate_ranker(
            path: str, expected_role: str, seed_offset: int
        ):
            advantage_ranker, advantage_metadata = load_cfr_advantage_ranker(
                path, cfg, device="cpu"
            )
            role = advantage_metadata.get("information_role", "all")
            if role not in ("all", expected_role):
                raise ValueError(
                    f"CFR {expected_role} prior has incompatible role {role}"
                )
            prior = CFRAdvantagePrior(
                advantage_backbone,
                advantage_ranker,
                cfg,
                eagerness_alpha=float(
                    advantage_metadata.get("eagerness_alpha", eagerness_alpha)
                ),
            )
            if candidate_prior_pool_multiplier <= 1:
                return prior
            return RecoveredPoolCFRAdvantagePrior(
                prior,
                pool_multiplier=candidate_prior_pool_multiplier,
                search_depth=search_depth,
                search_top_k=search_top_k * candidate_prior_pool_multiplier,
                candidate_samples=candidate_samples,
                learned_slots=(
                    None
                    if candidate_prior_learned_slots < 0
                    else candidate_prior_learned_slots
                ),
                seed=seed * 100_000 + worker_index * 2 + seed_offset,
            )

        if candidate_prior_checkpoint is not None:
            candidate_ranker = make_candidate_ranker(
                candidate_prior_checkpoint, "opponent", 811
            )
        if root_candidate_prior_checkpoint is not None:
            root_candidate_ranker = make_candidate_ranker(
                root_candidate_prior_checkpoint, "root", 813
            )
    if root_regret_prior_checkpoint is not None:
        regret_metadata = torch.load(
            root_regret_prior_checkpoint, map_location="cpu", weights_only=False
        )
        regret_backbone_path = (
            root_regret_prior_backbone
            if root_regret_prior_backbone is not None
            else regret_metadata.get("backbone_checkpoint")
        )
        if regret_backbone_path is None:
            raise ValueError("CFR root regret prior has no backbone checkpoint")
        regret_backbone = load_rnad_network_checkpoint(
            regret_backbone_path, cfg, device="cpu"
        )
        root_regret_prior, _regret_metadata = (
            load_cfr_context_root_regret_prior(
                root_regret_prior_checkpoint,
                regret_backbone,
                cfg,
                eagerness_alpha=eagerness_alpha,
                device="cpu",
            )
        )
    resolver_seed = seed * 100_000 + worker_index * 2 + 1
    if resolver_mode == "rollout":
        resolver = PublicBeliefResolverAgent(
            leaf_evaluator,
            rollout_horizon=rollout_horizon,
            root_samples=root_samples,
            candidate_top_k=candidate_top_k,
            candidate_samples=candidate_samples,
            search_depth=search_depth,
            search_top_k=search_top_k,
            seed=resolver_seed,
        )
    elif resolver_mode == "cfr":
        resolver = PublicBeliefCFRResolverAgent(
            leaf_evaluator,
            rollout_horizon=rollout_horizon,
            root_samples=root_samples,
            root_top_k=candidate_top_k,
            action_top_k=action_top_k,
            candidate_samples=candidate_samples,
            search_depth=search_depth,
            search_top_k=search_top_k,
            cfr_iterations=cfr_iterations,
            candidate_ranker=candidate_ranker,
            candidate_ranker_at_root=(candidate_prior_scope == "all"),
            root_candidate_ranker=root_candidate_ranker,
            root_regret_prior=root_regret_prior,
            seed=resolver_seed,
        )
    else:
        raise ValueError(f"unsupported resolver mode: {resolver_mode}")
    opponent = make_sb3_opponent(
        opponent_name, seed=seed * 100_000 + worker_index * 2 + 2
    )
    env = JunqiEnv(cfg)
    totals: dict[str, float | int] = {
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "steps": 0,
        "combats": 0,
        "resolver_calls": 0,
        "candidate_sum": 0,
        "terminal_leaves": 0,
        "agreement_sum": 0.0,
        "information_set_sum": 0,
        "decision_node_sum": 0,
        "merged_node_sum": 0,
        "leaf_node_sum": 0,
        "root_entropy_sum": 0.0,
        "positive_regret_sum": 0.0,
        "root_prior_mass_sum": 0.0,
        "root_prior_final_kl_sum": 0.0,
    }
    for game_index in game_indices:
        env.reset(seed=200_000 + seed * 10_000 + game_index)
        resolver_player = game_index % 2
        while not env.done:
            player = env.current_player
            if player == resolver_player:
                action = int(resolver.act(env, player))
                info = resolver.last_search_info
                totals["resolver_calls"] += 1
                totals["candidate_sum"] += int(info["candidates"])
                totals["terminal_leaves"] += int(info["terminal_leaves"])
                totals["agreement_sum"] += float(info.get("agreement", 0.0))
                totals["information_set_sum"] += int(
                    info.get("information_sets", 0)
                )
                totals["decision_node_sum"] += int(
                    info.get("decision_nodes", 0)
                )
                totals["merged_node_sum"] += int(info.get("merged_nodes", 0))
                totals["leaf_node_sum"] += int(info.get("leaf_nodes", 0))
                totals["root_entropy_sum"] += float(info.get("root_entropy", 0.0))
                totals["positive_regret_sum"] += float(
                    info.get("mean_positive_regret", 0.0)
                )
                totals["root_prior_mass_sum"] += float(
                    info.get("root_prior_mass", 0.0)
                )
                totals["root_prior_final_kl_sum"] += float(
                    info.get("root_prior_final_kl", 0.0)
                )
            else:
                action = int(opponent.act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError(
                    f"illegal action: seed={seed} game={game_index} "
                    f"player={player} action={action}"
                )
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
    totals["completed_games"] = len(game_indices)
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Public-belief resolver evaluation")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--leaf-mode",
        choices=("network", "recovered_heuristic"),
        default="network",
    )
    parser.add_argument(
        "--resolver-mode", choices=("rollout", "cfr"), default="rollout"
    )
    parser.add_argument("--leaf-samples", type=int, default=3)
    parser.add_argument("--leaf-normalization-scale", type=float, default=3000.0)
    parser.add_argument("--name", required=True)
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rollout-horizon", type=int, default=4)
    parser.add_argument("--root-samples", type=int, default=3)
    parser.add_argument("--candidate-top-k", type=int, default=4)
    parser.add_argument("--action-top-k", type=int, default=3)
    parser.add_argument("--candidate-samples", type=int, default=3)
    parser.add_argument("--search-depth", type=int, default=1)
    parser.add_argument("--search-top-k", type=int, default=4)
    parser.add_argument("--cfr-iterations", type=int, default=64)
    parser.add_argument("--candidate-prior-checkpoint", default=None)
    parser.add_argument("--candidate-prior-backbone", default=None)
    parser.add_argument(
        "--candidate-prior-scope", choices=("all", "nonroot"), default="all"
    )
    parser.add_argument("--root-candidate-prior-checkpoint", default=None)
    parser.add_argument("--candidate-prior-pool-multiplier", type=int, default=1)
    parser.add_argument("--candidate-prior-learned-slots", type=int, default=-1)
    parser.add_argument("--root-regret-prior-checkpoint", default=None)
    parser.add_argument("--root-regret-prior-backbone", default=None)
    parser.add_argument("--eagerness-alpha", type=float, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.games < 100:
        raise ValueError("resolver strength evaluation requires at least 100 games per seed")
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if args.leaf_mode == "network" and args.checkpoint is None:
        raise ValueError("network leaf mode requires --checkpoint")
    if args.leaf_samples <= 0 or args.leaf_normalization_scale <= 0.0:
        raise ValueError("leaf heuristic settings must be positive")
    if args.action_top_k <= 0 or args.cfr_iterations <= 0:
        raise ValueError("CFR action width and iterations must be positive")
    if args.root_regret_prior_checkpoint is not None and args.resolver_mode != "cfr":
        raise ValueError("root regret prior requires CFR resolver mode")
    if (
        args.root_regret_prior_backbone is not None
        and args.root_regret_prior_checkpoint is None
    ):
        raise ValueError("root regret backbone requires a prior checkpoint")
    any_candidate_prior = (
        args.candidate_prior_checkpoint is not None
        or args.root_candidate_prior_checkpoint is not None
    )
    if any_candidate_prior != (args.candidate_prior_backbone is not None):
        raise ValueError("candidate prior checkpoint and backbone must be set together")
    if args.candidate_prior_pool_multiplier <= 0:
        raise ValueError("candidate prior pool multiplier must be positive")
    if args.candidate_prior_learned_slots < -1:
        raise ValueError("candidate prior learned slots must be -1 or non-negative")
    if args.candidate_prior_learned_slots > min(
        args.candidate_top_k, args.action_top_k
    ):
        raise ValueError("candidate prior learned slots exceed the CFR width")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    eagerness_alpha = float(
        args.eagerness_alpha
        if args.eagerness_alpha is not None
        else config_dict.get("deployment", {}).get("eagerness_alpha", 1.0)
    )
    worker_count = min(args.workers, args.games)
    rows = []
    for seed in args.seeds:
        chunks = [
            list(range(index, args.games, worker_count))
            for index in range(worker_count)
        ]
        totals: dict[str, float | int] = {
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "steps": 0,
            "combats": 0,
            "resolver_calls": 0,
            "candidate_sum": 0,
            "terminal_leaves": 0,
            "agreement_sum": 0.0,
            "information_set_sum": 0,
            "decision_node_sum": 0,
            "merged_node_sum": 0,
            "leaf_node_sum": 0,
            "root_entropy_sum": 0.0,
            "positive_regret_sum": 0.0,
            "root_prior_mass_sum": 0.0,
            "root_prior_final_kl_sum": 0.0,
        }
        completed_games = 0
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _evaluate_chunk,
                    config_dict["game"],
                    (
                        str(Path(args.checkpoint).resolve())
                        if args.checkpoint is not None
                        else None
                    ),
                    args.leaf_mode,
                    args.resolver_mode,
                    (
                        str(Path(args.candidate_prior_checkpoint).resolve())
                        if args.candidate_prior_checkpoint is not None
                        else None
                    ),
                    (
                        str(Path(args.candidate_prior_backbone).resolve())
                        if args.candidate_prior_backbone is not None
                        else None
                    ),
                    args.candidate_prior_scope,
                    (
                        str(Path(args.root_candidate_prior_checkpoint).resolve())
                        if args.root_candidate_prior_checkpoint is not None
                        else None
                    ),
                    args.candidate_prior_pool_multiplier,
                    args.candidate_prior_learned_slots,
                    (
                        str(Path(args.root_regret_prior_checkpoint).resolve())
                        if args.root_regret_prior_checkpoint is not None
                        else None
                    ),
                    (
                        str(Path(args.root_regret_prior_backbone).resolve())
                        if args.root_regret_prior_backbone is not None
                        else None
                    ),
                    args.opponent,
                    seed,
                    chunk,
                    worker_index,
                    rollout_horizon=args.rollout_horizon,
                    root_samples=args.root_samples,
                    candidate_top_k=args.candidate_top_k,
                    action_top_k=args.action_top_k,
                    candidate_samples=args.candidate_samples,
                    search_depth=args.search_depth,
                    search_top_k=args.search_top_k,
                    cfr_iterations=args.cfr_iterations,
                    eagerness_alpha=eagerness_alpha,
                    leaf_samples=args.leaf_samples,
                    leaf_normalization_scale=args.leaf_normalization_scale,
                )
                for worker_index, chunk in enumerate(chunks)
            ]
            for future in as_completed(futures):
                result = future.result()
                for key in totals:
                    totals[key] += result[key]
                completed_games += int(result["completed_games"])
                print(
                    json.dumps(
                        {
                            "event": "evaluation_progress",
                            "seed": seed,
                            "completed_games": completed_games,
                            "games": args.games,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
        calls = max(int(totals["resolver_calls"]), 1)
        rows.append(
            {
                "mode": f"public_belief_{args.resolver_mode}_resolver_vs_scripted_alternating",
                "name": args.name,
                "checkpoint": (
                    str(Path(args.checkpoint).resolve())
                    if args.checkpoint is not None
                    else None
                ),
                "leaf_mode": args.leaf_mode,
                "leaf_samples": args.leaf_samples,
                "leaf_normalization_scale": args.leaf_normalization_scale,
                "opponent": args.opponent,
                "seed": seed,
                "games": args.games,
                **totals,
                "win_rate": int(totals["wins"]) / args.games,
                "score": (
                    int(totals["wins"]) + 0.5 * int(totals["draws"])
                )
                / args.games,
                "draw_rate": int(totals["draws"]) / args.games,
                "mean_episode_length": int(totals["steps"]) / args.games,
                "combat_rate": int(totals["combats"])
                / max(int(totals["steps"]), 1),
                "mean_candidates": int(totals["candidate_sum"]) / calls,
                "mean_root_agreement": float(totals["agreement_sum"]) / calls,
                "mean_information_sets": int(totals["information_set_sum"])
                / calls,
                "mean_decision_nodes": int(totals["decision_node_sum"]) / calls,
                "mean_merged_nodes": int(totals["merged_node_sum"]) / calls,
                "mean_leaf_nodes": int(totals["leaf_node_sum"]) / calls,
                "mean_root_entropy": float(totals["root_entropy_sum"]) / calls,
                "mean_positive_regret": float(totals["positive_regret_sum"])
                / calls,
                "mean_root_prior_mass": float(totals["root_prior_mass_sum"])
                / calls,
                "mean_root_prior_final_kl": float(
                    totals["root_prior_final_kl_sum"]
                )
                / calls,
                "rollout_horizon": args.rollout_horizon,
                "root_samples": args.root_samples,
                "candidate_top_k": args.candidate_top_k,
                "action_top_k": args.action_top_k,
                "candidate_samples": args.candidate_samples,
                "search_depth": args.search_depth,
                "search_top_k": args.search_top_k,
                "cfr_iterations": args.cfr_iterations,
                "candidate_prior_checkpoint": (
                    str(Path(args.candidate_prior_checkpoint).resolve())
                    if args.candidate_prior_checkpoint is not None
                    else None
                ),
                "candidate_prior_backbone": (
                    str(Path(args.candidate_prior_backbone).resolve())
                    if args.candidate_prior_backbone is not None
                    else None
                ),
                "candidate_prior_scope": args.candidate_prior_scope,
                "root_candidate_prior_checkpoint": (
                    str(Path(args.root_candidate_prior_checkpoint).resolve())
                    if args.root_candidate_prior_checkpoint is not None
                    else None
                ),
                "candidate_prior_pool_multiplier": (
                    args.candidate_prior_pool_multiplier
                ),
                "candidate_prior_learned_slots": (
                    args.candidate_prior_learned_slots
                ),
                "root_regret_prior_checkpoint": (
                    str(Path(args.root_regret_prior_checkpoint).resolve())
                    if args.root_regret_prior_checkpoint is not None
                    else None
                ),
                "root_regret_prior_backbone": (
                    str(Path(args.root_regret_prior_backbone).resolve())
                    if args.root_regret_prior_backbone is not None
                    else None
                ),
                "eagerness_alpha": eagerness_alpha,
                "illegal_action_fallbacks": 0,
            }
        )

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
