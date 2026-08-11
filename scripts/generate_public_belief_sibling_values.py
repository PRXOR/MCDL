"""Generate runtime-aligned sibling leaf preferences for public-belief search."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.belief_search import RecoveredBeliefSearchAgent
from junqi.agents.deployment_policy import DeploymentPolicyAgent
from junqi.agents.public_belief_search import (
    PublicBeliefBranch,
    PublicBeliefResolverAgent,
)
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent


def _unused_leaf_value(envs, root_player):
    del envs, root_player
    raise RuntimeError("branch generation must not call the leaf evaluator")


def _continue_with_agents(
    env: JunqiEnv,
    *,
    root_player: int,
    agents: dict[int, object],
    tiebreak_scale: float,
) -> tuple[float, float, int]:
    start = env.move_count
    maximum_length = max(env.cfg.max_moves - start, 1)
    while not env.done:
        actor = env.current_player
        legal = env.legal_actions(actor)
        if not legal:
            env.done = True
            env.winner = 1 - actor
            break
        action = int(agents[actor].act(env, actor))
        if action not in legal:
            raise RuntimeError("sibling continuation produced an illegal action")
        env.step(action)
    length = env.move_count - start
    if env.winner is None:
        outcome = 0.0
        utility = 0.0
    else:
        outcome = 1.0 if env.winner == root_player else -1.0
        remaining = 1.0 - min(length / maximum_length, 1.0)
        utility = outcome * (1.0 + tiebreak_scale * remaining)
        utility /= 1.0 + tiebreak_scale
    return outcome, utility, length


def _continue_with_recovered_beliefs(
    env: JunqiEnv,
    *,
    root_player: int,
    agent_name: str,
    seed: int,
    tiebreak_scale: float,
) -> tuple[float, float, int]:
    agents = {
        0: make_sb3_opponent(agent_name, seed=seed + 11),
        1: make_sb3_opponent(agent_name, seed=seed + 23),
    }
    return _continue_with_agents(
        env,
        root_player=root_player,
        agents=agents,
        tiebreak_scale=tiebreak_scale,
    )


def _policy_candidate_actions(
    agent: DeploymentPolicyAgent,
    env: JunqiEnv,
    player: int,
    *,
    top_k: int,
    exploration_candidates: int,
    rng: np.random.Generator,
) -> list[int]:
    """Mix policy-ranked proposals with uniformly sampled legal tail actions."""
    legal = [int(action) for action in env.legal_actions(player)]
    if not legal:
        return []
    limit = min(int(top_k), len(legal))
    exploration = min(max(int(exploration_candidates), 0), max(limit - 1, 0))
    exploitation = limit - exploration
    ranked = [action for _score, action in agent.rank_actions(env, player)]
    selected = list(dict.fromkeys(ranked[:exploitation]))
    remaining = [action for action in legal if action not in selected]
    if exploration and remaining:
        sampled = rng.choice(
            remaining, size=min(exploration, len(remaining)), replace=False
        )
        selected.extend(int(action) for action in np.asarray(sampled).reshape(-1))
    if len(selected) < limit:
        selected.extend(
            action for action in ranked if action not in selected
        )
    return selected[:limit]


def _sample_policy_candidate_branches(
    env: JunqiEnv,
    player: int,
    *,
    candidate_agent: DeploymentPolicyAgent,
    root_samples: int,
    candidate_top_k: int,
    exploration_candidates: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[PublicBeliefBranch]]:
    """Apply policy/exploration proposals to shared count-consistent truths."""
    candidates = _policy_candidate_actions(
        candidate_agent,
        env,
        player,
        top_k=candidate_top_k,
        exploration_candidates=exploration_candidates,
        rng=rng,
    )
    branches: list[PublicBeliefBranch] = []
    for sample_index in range(root_samples):
        root_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        sampler = RecoveredBeliefSearchAgent(
            depth=1,
            top_k=1,
            samples=1,
            min_agreement=0.0,
            min_margin=-1.0,
            time_limit_ms=0,
            tt_size=0,
            seed=root_seed,
        )
        truth = sampler.sample_information_state(env, player)
        for candidate_index, action in enumerate(candidates):
            branch = truth.clone()
            branch.step(action)
            branches.append(
                PublicBeliefBranch(
                    sample_index=sample_index,
                    candidate_index=candidate_index,
                    action=action,
                    env=branch,
                )
            )
    return candidates, branches


def _collect_chunk(
    *,
    cfg_dict: dict,
    agent_name: str | None,
    checkpoint: str | None,
    policy_mode: str,
    probability_threshold: float,
    probability_bins: int,
    eagerness_alpha: float,
    exploration_candidates: int,
    continuation_repeats: int,
    games: int,
    game_offset: int,
    seed: int,
    roots_per_game: int,
    root_start: int,
    root_stride: int,
    rollout_horizon: int,
    root_samples: int,
    candidate_top_k: int,
    candidate_samples: int,
    search_depth: int,
    search_top_k: int,
    tiebreak_scale: float,
) -> dict[str, np.ndarray | int]:
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    if (agent_name is None) == (checkpoint is None):
        raise ValueError("exactly one sibling continuation source is required")
    provider = None
    candidate_agent = None
    resolver = None
    if checkpoint is not None:
        network = load_rnad_network_checkpoint(checkpoint, cfg, device="cpu")
        provider = RNaDProbabilityProvider(network, cfg, device="cpu")
        candidate_agent = DeploymentPolicyAgent(
            provider,
            threshold=probability_threshold,
            bins=probability_bins,
            policy_mode="continuous",
            eagerness_alpha=eagerness_alpha,
            seed=seed + 307,
        )
    else:
        assert agent_name is not None
        resolver = PublicBeliefResolverAgent(
            _unused_leaf_value,
            rollout_horizon=rollout_horizon,
            root_samples=root_samples,
            candidate_top_k=candidate_top_k,
            candidate_samples=candidate_samples,
            search_depth=search_depth,
            search_top_k=search_top_k,
            seed=seed + 307,
        )

    def make_policy_agents(agent_seed: int) -> dict[int, object]:
        if provider is None:
            assert agent_name is not None
            return {
                0: make_sb3_opponent(agent_name, seed=agent_seed + 11),
                1: make_sb3_opponent(agent_name, seed=agent_seed + 23),
            }
        return {
            0: DeploymentPolicyAgent(
                provider,
                threshold=probability_threshold,
                bins=probability_bins,
                policy_mode=policy_mode,
                eagerness_alpha=eagerness_alpha,
                seed=agent_seed + 11,
            ),
            1: DeploymentPolicyAgent(
                provider,
                threshold=probability_threshold,
                bins=probability_bins,
                policy_mode=policy_mode,
                eagerness_alpha=eagerness_alpha,
                seed=agent_seed + 23,
            ),
        }

    env = JunqiEnv(cfg)
    records: dict[str, list] = {
        "obs": [],
        "root_obs": [],
        "root_legal_mask": [],
        "leaf_player": [],
        "root_player": [],
        "root_sign": [],
        "target_utility": [],
        "target_outcome": [],
        "group_id": [],
        "root_id": [],
        "game_id": [],
        "root_move_id": [],
        "belief_sample": [],
        "candidate_index": [],
        "candidate_action": [],
        "continuation_length": [],
        "continuation_repeat": [],
    }
    roots_collected = 0
    terminal_leaves = 0
    for local_game in range(games):
        game_id = game_offset + local_game
        env.reset(seed=seed * 100_000 + local_game)
        behavior = make_policy_agents(seed + game_id * 1_009 + 101)
        game_roots = 0
        while not env.done:
            player = env.current_player
            target_move = root_start + game_roots * root_stride
            if game_roots < roots_per_game and env.move_count >= target_move:
                if candidate_agent is not None:
                    _candidates, branches = _sample_policy_candidate_branches(
                        env,
                        player,
                        candidate_agent=candidate_agent,
                        root_samples=root_samples,
                        candidate_top_k=candidate_top_k,
                        exploration_candidates=exploration_candidates,
                        rng=np.random.default_rng(
                            seed * 1_000_003 + game_id * 10_007 + env.move_count
                        ),
                    )
                else:
                    assert resolver is not None
                    _candidates, branches = resolver.sample_candidate_branches(
                        env, player
                    )
                root_index = game_id * roots_per_game + game_roots
                root_observation = env.observe(player).astype(np.float32)
                root_legal_mask = env.legal_mask(player)
                roots_collected += 1
                game_roots += 1
                for sampled in branches:
                    leaf = sampled.env
                    if leaf.done:
                        terminal_leaves += 1
                    leaf_player = leaf.current_player
                    for repeat in range(continuation_repeats):
                        continuation_seed = (
                            seed * 1_000_003
                            + root_index * 10_007
                            + sampled.sample_index * 101
                            + repeat * 1_000_033
                        )
                        continuation_agents = make_policy_agents(continuation_seed)
                        outcome, utility, length = _continue_with_agents(
                            leaf.clone(),
                            root_player=player,
                            agents=continuation_agents,
                            tiebreak_scale=tiebreak_scale,
                        )
                        records["obs"].append(
                            leaf.observe(leaf_player).astype(np.float32)
                        )
                        records["root_obs"].append(root_observation)
                        records["root_legal_mask"].append(root_legal_mask)
                        records["leaf_player"].append(leaf_player)
                        records["root_player"].append(player)
                        records["root_sign"].append(
                            1.0 if leaf_player == player else -1.0
                        )
                        records["target_utility"].append(utility)
                        records["target_outcome"].append(outcome)
                        records["group_id"].append(
                            (
                                root_index * root_samples
                                + sampled.sample_index
                            )
                            * continuation_repeats
                            + repeat
                        )
                        records["root_id"].append(root_index)
                        records["game_id"].append(game_id)
                        records["root_move_id"].append(env.move_count)
                        records["belief_sample"].append(sampled.sample_index)
                        records["candidate_index"].append(sampled.candidate_index)
                        records["candidate_action"].append(sampled.action)
                        records["continuation_length"].append(length)
                        records["continuation_repeat"].append(repeat)

            legal = env.legal_actions(player)
            if not legal:
                env.done = True
                env.winner = 1 - player
                break
            action = int(behavior[player].act(env, player))
            if action not in legal:
                raise RuntimeError("behavior search produced an illegal action")
            env.step(action)

    rows = len(records["leaf_player"])
    observation_size = int(np.prod(encoding.obs_shape(cfg)))
    return {
        "obs": (
            np.asarray(records["obs"], dtype=np.float32)
            if rows
            else np.zeros((0, observation_size), dtype=np.float32)
        ),
        "root_obs": (
            np.asarray(records["root_obs"], dtype=np.float32)
            if rows
            else np.zeros((0, observation_size), dtype=np.float32)
        ),
        "root_legal_mask": (
            np.asarray(records["root_legal_mask"], dtype=bool)
            if rows
            else np.zeros((0, cfg.num_actions), dtype=bool)
        ),
        "leaf_player": np.asarray(records["leaf_player"], dtype=np.int8),
        "root_player": np.asarray(records["root_player"], dtype=np.int8),
        "root_sign": np.asarray(records["root_sign"], dtype=np.float32),
        "target_utility": np.asarray(records["target_utility"], dtype=np.float32),
        "target_outcome": np.asarray(records["target_outcome"], dtype=np.float32),
        "group_id": np.asarray(records["group_id"], dtype=np.int64),
        "root_id": np.asarray(records["root_id"], dtype=np.int64),
        "game_id": np.asarray(records["game_id"], dtype=np.int32),
        "root_move_id": np.asarray(records["root_move_id"], dtype=np.int32),
        "belief_sample": np.asarray(records["belief_sample"], dtype=np.int16),
        "candidate_index": np.asarray(records["candidate_index"], dtype=np.int16),
        "candidate_action": np.asarray(records["candidate_action"], dtype=np.int64),
        "continuation_length": np.asarray(
            records["continuation_length"], dtype=np.int32
        ),
        "continuation_repeat": np.asarray(
            records["continuation_repeat"], dtype=np.int16
        ),
        "roots_collected": roots_collected,
        "terminal_leaves": terminal_leaves,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Public-belief sibling values")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--agent")
    source.add_argument("--checkpoint")
    parser.add_argument(
        "--policy-mode",
        choices=("continuous", "thresholded", "budgeted", "discrete"),
        default="budgeted",
    )
    parser.add_argument(
        "--exploration-candidates",
        type=int,
        default=1,
        help="uniform legal tail proposals added beside policy-ranked actions",
    )
    parser.add_argument("--continuation-repeats", type=int, default=1)
    parser.add_argument(
        "--retain-all-groups",
        action="store_true",
        help="retain all rollout groups for public-root action-return aggregation",
    )
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--roots-per-game", type=int, default=2)
    parser.add_argument("--root-start", type=int, default=16)
    parser.add_argument("--root-stride", type=int, default=24)
    parser.add_argument("--rollout-horizon", type=int, default=None)
    parser.add_argument("--root-samples", type=int, default=3)
    parser.add_argument("--candidate-top-k", type=int, default=4)
    parser.add_argument("--candidate-samples", type=int, default=3)
    parser.add_argument("--search-depth", type=int, default=1)
    parser.add_argument("--search-top-k", type=int, default=4)
    parser.add_argument("--tiebreak-scale", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rollout_horizon = int(
        args.rollout_horizon
        if args.rollout_horizon is not None
        else (1 if args.checkpoint is not None else 4)
    )
    tiebreak_scale = float(
        args.tiebreak_scale
        if args.tiebreak_scale is not None
        else (0.0 if args.checkpoint is not None else 0.05)
    )
    if min(
        args.games,
        args.workers,
        args.roots_per_game,
        args.root_stride,
        rollout_horizon,
        args.root_samples,
        args.candidate_top_k,
        args.candidate_samples,
        args.search_depth,
        args.search_top_k,
        args.continuation_repeats,
    ) <= 0:
        raise ValueError("generation dimensions must be positive")
    if args.root_start < 0 or not 0.0 <= tiebreak_scale < 0.5:
        raise ValueError("root start or tiebreak scale is invalid")
    if args.exploration_candidates < 0:
        raise ValueError("exploration candidates cannot be negative")
    if args.retain_all_groups and args.checkpoint is None:
        raise ValueError("all-group action returns require checkpoint self-play")
    if args.checkpoint is not None and rollout_horizon != 1:
        raise ValueError(
            "checkpoint self-evaluation requires rollout-horizon=1 so no "
            "scripted search enters the target"
        )

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    probability_threshold = float(deployment.get("probability_threshold", 0.03))
    probability_bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    checkpoint = (
        str(Path(args.checkpoint).resolve())
        if args.checkpoint is not None
        else None
    )
    worker_count = min(args.workers, args.games)
    quotient, remainder = divmod(args.games, worker_count)
    games_per_worker = [
        quotient + int(index < remainder) for index in range(worker_count)
    ]
    chunks = []
    futures = []
    offset = 0
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        for worker_index, games in enumerate(games_per_worker):
            futures.append(
                executor.submit(
                    _collect_chunk,
                    cfg_dict=config_dict["game"],
                    agent_name=args.agent,
                    checkpoint=checkpoint,
                    policy_mode=args.policy_mode,
                    probability_threshold=probability_threshold,
                    probability_bins=probability_bins,
                    eagerness_alpha=eagerness_alpha,
                    exploration_candidates=args.exploration_candidates,
                    continuation_repeats=args.continuation_repeats,
                    games=games,
                    game_offset=offset,
                    seed=args.seed + worker_index * 10_000,
                    roots_per_game=args.roots_per_game,
                    root_start=args.root_start,
                    root_stride=args.root_stride,
                    rollout_horizon=rollout_horizon,
                    root_samples=args.root_samples,
                    candidate_top_k=args.candidate_top_k,
                    candidate_samples=args.candidate_samples,
                    search_depth=args.search_depth,
                    search_top_k=args.search_top_k,
                    tiebreak_scale=tiebreak_scale,
                )
            )
            offset += games
        for future in as_completed(futures):
            chunks.append(future.result())

    array_keys = [
        "obs",
        "root_obs",
        "root_legal_mask",
        "leaf_player",
        "root_player",
        "root_sign",
        "target_utility",
        "target_outcome",
        "group_id",
        "root_id",
        "game_id",
        "root_move_id",
        "belief_sample",
        "candidate_index",
        "candidate_action",
        "continuation_length",
        "continuation_repeat",
    ]
    data = {
        key: np.concatenate([np.asarray(chunk[key]) for chunk in chunks], axis=0)
        for key in array_keys
    }
    raw_rows = len(data["group_id"])
    raw_groups = int(len(np.unique(data["group_id"])))
    raw_outcomes = np.asarray(data["target_outcome"], dtype=np.float32)
    retained = np.zeros(raw_rows, dtype=bool)
    decisive_groups = 0
    for group_id in np.unique(data["group_id"]):
        selected = data["group_id"] == group_id
        if selected.sum() >= 2 and np.ptp(data["target_utility"][selected]) > 1.0e-3:
            retained |= selected
            decisive_groups += 1
    selection = np.ones(raw_rows, dtype=bool) if args.retain_all_groups else retained
    for key in data:
        data[key] = data[key][selection]
    rows = len(data["group_id"])
    retained_groups = int(len(np.unique(data["group_id"])))
    roots = sum(int(chunk["roots_collected"]) for chunk in chunks)
    terminal = sum(int(chunk["terminal_leaves"]) for chunk in chunks)
    requested_roots = int(args.games * args.roots_per_game)
    decisive_group_rate = (
        float(decisive_groups / raw_groups) if raw_groups else 0.0
    )
    root_collection_rate = (
        float(roots / requested_roots) if requested_roots else 0.0
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **data,
        leaky=np.zeros(rows, dtype=bool),
        config_path=np.asarray(args.config),
        target_schema=np.asarray(
            (
                "terminal_selfplay_public_belief_action_return_v1"
                if args.retain_all_groups
                else "terminal_selfplay_policy_evaluation_v2"
            )
            if checkpoint is not None
            else "scripted_terminal_continuation_v1"
        ),
        continuation_agent=np.asarray(
            args.agent if args.agent is not None else "rnad_checkpoint"
        ),
        continuation_checkpoint=np.asarray(checkpoint or ""),
        continuation_policy_mode=np.asarray(
            args.policy_mode if checkpoint is not None else "scripted"
        ),
        continuation_repeats=np.asarray(args.continuation_repeats, dtype=np.int16),
        proposal_source=np.asarray(
            "policy_topk_plus_uniform_tail"
            if checkpoint is not None
            else "recovered_belief_search"
        ),
        exploration_candidates=np.asarray(
            args.exploration_candidates if checkpoint is not None else 0,
            dtype=np.int16,
        ),
        terminal_tiebreak_scale=np.asarray(tiebreak_scale, dtype=np.float32),
        rollout_horizon=np.asarray(rollout_horizon, dtype=np.int32),
        root_samples=np.asarray(args.root_samples, dtype=np.int32),
        candidate_top_k=np.asarray(args.candidate_top_k, dtype=np.int32),
        candidate_samples=np.asarray(args.candidate_samples, dtype=np.int32),
        seed=np.asarray(args.seed, dtype=np.int64),
        selection_contract=np.asarray(
            "all_groups_public_root_v1"
            if args.retain_all_groups
            else "decisive_groups_only_v1"
        ),
        generated_games=np.asarray(args.games, dtype=np.int32),
        requested_roots=np.asarray(requested_roots, dtype=np.int32),
        roots_collected=np.asarray(roots, dtype=np.int32),
        root_collection_rate=np.asarray(root_collection_rate, dtype=np.float64),
        raw_rows=np.asarray(raw_rows, dtype=np.int64),
        raw_groups=np.asarray(raw_groups, dtype=np.int64),
        decisive_groups=np.asarray(decisive_groups, dtype=np.int64),
        retained_groups=np.asarray(retained_groups, dtype=np.int64),
        decisive_group_rate=np.asarray(decisive_group_rate, dtype=np.float64),
        terminal_leaves=np.asarray(terminal, dtype=np.int64),
        raw_wins=np.asarray(np.sum(raw_outcomes > 0.0), dtype=np.int64),
        raw_losses=np.asarray(np.sum(raw_outcomes < 0.0), dtype=np.int64),
        raw_draws=np.asarray(np.sum(raw_outcomes == 0.0), dtype=np.int64),
        raw_draw_rate=np.asarray(
            float(np.mean(raw_outcomes == 0.0)) if raw_rows else 0.0,
            dtype=np.float64,
        ),
    )
    print(
        f"saved={output} rows={rows} retained_groups={retained_groups} "
        f"decisive_groups={decisive_groups} "
        f"decisive_group_rate={decisive_group_rate:.4f} roots={roots} "
        f"root_collection_rate={root_collection_rate:.4f} "
        f"terminal_leaves={terminal} games={args.games} "
        f"workers={worker_count} target={'selfplay' if checkpoint else 'scripted'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
