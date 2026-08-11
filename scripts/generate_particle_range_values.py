"""Generate count-consistent truth particles with exact self-play outcomes."""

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

from junqi.agents.belief_search import RecoveredBeliefSearchAgent
from junqi.agents.deployment_policy import DeploymentPolicyAgent
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.game.pieces import ALL_PIECES
from junqi.train.particle_range_dataset import (
    PARTICLE_RANGE_SCHEMA,
    audit_particle_range_dataset,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint


def _continue_with_policy(
    env: JunqiEnv,
    *,
    root_player: int,
    agents: dict[int, DeploymentPolicyAgent],
) -> tuple[float, int]:
    start = env.move_count
    while not env.done:
        actor = env.current_player
        legal = env.legal_actions(actor)
        if not legal:
            env.done = True
            env.winner = 1 - actor
            break
        action = int(agents[actor].act(env, actor))
        if action not in legal:
            raise RuntimeError("particle continuation produced an illegal action")
        env.step(action)
    if env.winner is None:
        outcome = 0.0
    else:
        outcome = 1.0 if env.winner == root_player else -1.0
    return outcome, env.move_count - start


def _collect_chunk(
    *,
    cfg_dict: dict,
    checkpoint: str,
    policy_mode: str,
    probability_threshold: float,
    probability_bins: int,
    eagerness_alpha: float,
    games: int,
    game_offset: int,
    seed: int,
    roots_per_game: int,
    root_start: int,
    root_stride: int,
    particles_per_root: int,
    continuation_repeats: int,
) -> dict[str, np.ndarray | int]:
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(checkpoint, cfg, device="cpu")
    provider = RNaDProbabilityProvider(network, cfg, device="cpu")

    def make_agents(agent_seed: int) -> dict[int, DeploymentPolicyAgent]:
        return {
            player: DeploymentPolicyAgent(
                provider,
                threshold=probability_threshold,
                bins=probability_bins,
                policy_mode=policy_mode,
                eagerness_alpha=eagerness_alpha,
                seed=agent_seed + player * 37,
            )
            for player in (0, 1)
        }

    records: dict[str, list] = {
        "public_obs": [],
        "truth_owner": [],
        "truth_piece": [],
        "opponent_dead_counts": [],
        "particle_outcomes": [],
        "continuation_lengths": [],
        "particle_targets": [],
        "particle_target_std": [],
        "particle_weights": [],
        "root_player": [],
        "root_id": [],
        "game_id": [],
        "root_move_id": [],
    }
    env = JunqiEnv(cfg)
    roots_collected = 0
    for local_game in range(games):
        game_id = game_offset + local_game
        env.reset(seed=seed * 100_000 + game_id)
        behavior = make_agents(seed * 1_000_003 + game_id * 10_007 + 101)
        game_roots = 0
        while not env.done:
            player = env.current_player
            target_move = root_start + game_roots * root_stride
            if game_roots < roots_per_game and env.move_count >= target_move:
                root_id = game_id * roots_per_game + game_roots
                raw_observation = env.observe(player).astype(np.float32)
                canonical_observation = encoding.canonicalize_observation(
                    raw_observation, cfg, player
                ).astype(np.float32, copy=False)
                sampler = RecoveredBeliefSearchAgent(
                    depth=1,
                    top_k=1,
                    samples=1,
                    min_agreement=0.0,
                    min_margin=-1.0,
                    time_limit_ms=0,
                    tt_size=0,
                    seed=seed * 10_000_019 + root_id * 1_009 + 211,
                )
                owners = np.empty(
                    (particles_per_root, cfg.height, cfg.width), dtype=np.int8
                )
                pieces = np.empty_like(owners)
                dead_counts = np.zeros(
                    (particles_per_root, len(ALL_PIECES)), dtype=np.int16
                )
                outcomes = np.empty(
                    (particles_per_root, continuation_repeats), dtype=np.int8
                )
                lengths = np.empty_like(outcomes, dtype=np.int16)
                for particle in range(particles_per_root):
                    truth, hidden_dead = sampler.sample_information_state_with_dead(
                        env, player
                    )
                    if truth.board is None:
                        raise RuntimeError("particle sampler returned no board")
                    if not np.array_equal(truth.observe(player), raw_observation):
                        raise RuntimeError(
                            "sampled truth changed the root public observation"
                        )
                    owners[particle] = truth.board.owner
                    pieces[particle] = truth.board.piece
                    for dead_piece in hidden_dead:
                        dead_counts[particle, ALL_PIECES.index(dead_piece)] += 1
                    for repeat in range(continuation_repeats):
                        continuation_seed = (
                            seed * 1_000_000_007
                            + root_id * 100_003
                            + particle * 1_009
                            + repeat * 37
                        )
                        outcome, length = _continue_with_policy(
                            truth.clone(),
                            root_player=player,
                            agents=make_agents(continuation_seed),
                        )
                        outcomes[particle, repeat] = int(outcome)
                        lengths[particle, repeat] = int(length)

                records["public_obs"].append(canonical_observation)
                records["truth_owner"].append(owners)
                records["truth_piece"].append(pieces)
                records["opponent_dead_counts"].append(dead_counts)
                records["particle_outcomes"].append(outcomes)
                records["continuation_lengths"].append(lengths)
                records["particle_targets"].append(outcomes.mean(axis=1))
                records["particle_target_std"].append(outcomes.std(axis=1))
                records["particle_weights"].append(
                    np.full(particles_per_root, 1.0 / particles_per_root)
                )
                records["root_player"].append(player)
                records["root_id"].append(root_id)
                records["game_id"].append(game_id)
                records["root_move_id"].append(env.move_count)
                roots_collected += 1
                game_roots += 1

            legal = env.legal_actions(player)
            if not legal:
                env.done = True
                env.winner = 1 - player
                break
            action = int(behavior[player].act(env, player))
            if action not in legal:
                raise RuntimeError("particle root behavior produced an illegal action")
            env.step(action)

    rows = len(records["root_id"])
    obs_size = encoding.obs_size(cfg)
    return {
        "public_obs": np.asarray(records["public_obs"], dtype=np.float32).reshape(
            rows, obs_size
        ),
        "truth_owner": np.asarray(records["truth_owner"], dtype=np.int8).reshape(
            rows, particles_per_root, cfg.height, cfg.width
        ),
        "truth_piece": np.asarray(records["truth_piece"], dtype=np.int8).reshape(
            rows, particles_per_root, cfg.height, cfg.width
        ),
        "opponent_dead_counts": np.asarray(
            records["opponent_dead_counts"], dtype=np.int16
        ).reshape(rows, particles_per_root, len(ALL_PIECES)),
        "particle_outcomes": np.asarray(
            records["particle_outcomes"], dtype=np.int8
        ).reshape(rows, particles_per_root, continuation_repeats),
        "continuation_lengths": np.asarray(
            records["continuation_lengths"], dtype=np.int16
        ).reshape(rows, particles_per_root, continuation_repeats),
        "particle_targets": np.asarray(
            records["particle_targets"], dtype=np.float32
        ).reshape(rows, particles_per_root),
        "particle_target_std": np.asarray(
            records["particle_target_std"], dtype=np.float32
        ).reshape(rows, particles_per_root),
        "particle_weights": np.asarray(
            records["particle_weights"], dtype=np.float32
        ).reshape(rows, particles_per_root),
        "root_player": np.asarray(records["root_player"], dtype=np.int8),
        "root_id": np.asarray(records["root_id"], dtype=np.int64),
        "game_id": np.asarray(records["game_id"], dtype=np.int32),
        "root_move_id": np.asarray(records["root_move_id"], dtype=np.int32),
        "roots_collected": roots_collected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Particle-range terminal values")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--policy-mode",
        choices=("continuous", "thresholded", "budgeted", "discrete"),
        default="budgeted",
    )
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--roots-per-game", type=int, default=2)
    parser.add_argument("--root-start", type=int, default=20)
    parser.add_argument("--root-stride", type=int, default=32)
    parser.add_argument("--particles-per-root", type=int, default=4)
    parser.add_argument("--continuation-repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit-output")
    args = parser.parse_args()
    if min(
        args.games,
        args.workers,
        args.roots_per_game,
        args.root_stride,
        args.particles_per_root,
        args.continuation_repeats,
    ) <= 0 or args.root_start < 0:
        raise ValueError("particle-range generation dimensions are invalid")
    if args.particles_per_root < 2:
        raise ValueError("particle-range learning requires at least two particles")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness = float(deployment.get("eagerness_alpha", 2.0))
    checkpoint = str(Path(args.checkpoint).resolve())
    worker_count = min(args.workers, args.games)
    quotient, remainder = divmod(args.games, worker_count)
    games_per_worker = [
        quotient + int(index < remainder) for index in range(worker_count)
    ]
    chunks = []
    offset = 0
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = []
        for games in games_per_worker:
            futures.append(
                executor.submit(
                    _collect_chunk,
                    cfg_dict=config_dict["game"],
                    checkpoint=checkpoint,
                    policy_mode=args.policy_mode,
                    probability_threshold=threshold,
                    probability_bins=bins,
                    eagerness_alpha=eagerness,
                    games=games,
                    game_offset=offset,
                    seed=args.seed,
                    roots_per_game=args.roots_per_game,
                    root_start=args.root_start,
                    root_stride=args.root_stride,
                    particles_per_root=args.particles_per_root,
                    continuation_repeats=args.continuation_repeats,
                )
            )
            offset += games
        for completed, future in enumerate(as_completed(futures), start=1):
            chunk = future.result()
            chunks.append(chunk)
            print(
                f"completed_workers={completed}/{worker_count} "
                f"roots={int(chunk['roots_collected'])}",
                flush=True,
            )

    array_keys = (
        "public_obs",
        "truth_owner",
        "truth_piece",
        "opponent_dead_counts",
        "particle_outcomes",
        "continuation_lengths",
        "particle_targets",
        "particle_target_std",
        "particle_weights",
        "root_player",
        "root_id",
        "game_id",
        "root_move_id",
    )
    data = {
        key: np.concatenate([np.asarray(chunk[key]) for chunk in chunks], axis=0)
        for key in array_keys
    }
    order = np.argsort(data["root_id"])
    for key in data:
        data[key] = data[key][order]
    roots = len(data["root_id"])
    requested_roots = args.games * args.roots_per_game
    outcomes = data["particle_outcomes"]
    metadata = {
        "leaky": np.zeros(roots, dtype=bool),
        "config_path": np.asarray(str(Path(args.config).resolve())),
        "target_schema": np.asarray(PARTICLE_RANGE_SCHEMA),
        "continuation_checkpoint": np.asarray(checkpoint),
        "continuation_policy_mode": np.asarray(args.policy_mode),
        "continuation_repeats": np.asarray(
            args.continuation_repeats, dtype=np.int16
        ),
        "particles_per_root": np.asarray(args.particles_per_root, dtype=np.int16),
        "sampler_contract": np.asarray("recovered_count_consistent_v1"),
        "selection_contract": np.asarray("all_reachable_roots_v1"),
        "observation_orientation": np.asarray("canonical_root_player_v1"),
        "generated_games": np.asarray(args.games, dtype=np.int32),
        "requested_roots": np.asarray(requested_roots, dtype=np.int32),
        "roots_collected": np.asarray(roots, dtype=np.int32),
        "root_collection_rate": np.asarray(
            roots / requested_roots, dtype=np.float64
        ),
        "raw_wins": np.asarray(np.sum(outcomes > 0), dtype=np.int64),
        "raw_losses": np.asarray(np.sum(outcomes < 0), dtype=np.int64),
        "raw_draws": np.asarray(np.sum(outcomes == 0), dtype=np.int64),
        "raw_draw_rate": np.asarray(np.mean(outcomes == 0), dtype=np.float64),
        "seed": np.asarray(args.seed, dtype=np.int64),
    }
    complete = {**data, **metadata}
    audit = audit_particle_range_dataset(complete, cfg)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **complete)
    audit_output = (
        Path(args.audit_output)
        if args.audit_output
        else output.with_suffix(".audit.json")
    )
    audit_output.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"saved={output} audit={audit_output} roots={roots} "
        f"games={audit['games']} particles={args.particles_per_root} "
        f"repeats={args.continuation_repeats} "
        f"draw_rate={audit['draw_rate']:.4f} "
        f"within_root_std={audit['mean_within_root_target_std']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
