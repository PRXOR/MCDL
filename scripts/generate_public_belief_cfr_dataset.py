"""Generate non-leaky policy data from the public-belief CFR resolver."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.agents.public_belief_search import (
    PublicBeliefCFRResolverAgent,
    RecoveredBeliefLeafEvaluator,
)
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.sb3_env import make_sb3_opponent


_CHUNK_METADATA_KEYS = {
    "chunk_games",
    "chunk_wins",
    "chunk_losses",
    "chunk_draws",
    "chunk_steps",
    "chunk_combats",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode_cfr_strategy(
    ranked: list[tuple[float, int]], width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate a CFR strategy and encode its positive support as log scores."""
    if width <= 0 or not ranked:
        raise ValueError("CFR strategy and output width must be non-empty")
    actions = np.asarray([action for _probability, action in ranked], dtype=np.int64)
    probabilities = np.asarray(
        [probability for probability, _action in ranked], dtype=np.float64
    )
    if len(set(actions.tolist())) != len(actions):
        raise ValueError("CFR strategy contains duplicate actions")
    if np.any(probabilities < 0.0) or not np.all(np.isfinite(probabilities)):
        raise ValueError("CFR strategy probabilities must be finite and non-negative")
    total = float(probabilities.sum())
    if total <= 0.0:
        raise ValueError("CFR strategy has zero probability mass")
    probabilities /= total
    positive = probabilities > 0.0
    if int(positive.sum()) > width:
        raise ValueError("CFR output width truncates positive strategy support")
    top_actions = np.full(width, -1, dtype=np.int64)
    top_scores = np.full(width, -np.inf, dtype=np.float32)
    support_actions = actions[positive]
    support_probabilities = probabilities[positive]
    top_actions[: len(support_actions)] = support_actions
    top_scores[: len(support_actions)] = np.log(support_probabilities).astype(
        np.float32
    )
    return actions, probabilities, top_actions, top_scores


def select_external_regret_samples(samples, limit: int, rng) -> list:
    """Take a role-balanced reservoir slice from one CFR solve."""
    if limit <= 0:
        raise ValueError("external regret sample limit must be positive")
    samples = list(samples)
    if len(samples) <= limit:
        return samples
    selected_indices: list[int] = []
    per_role = limit // 2
    for role in (0, 1):
        candidates = np.asarray(
            [index for index, sample in enumerate(samples) if sample.traverser == role],
            dtype=np.int64,
        )
        count = min(per_role, len(candidates))
        if count:
            selected_indices.extend(
                rng.choice(candidates, size=count, replace=False).tolist()
            )
    remaining = limit - len(selected_indices)
    if remaining:
        available = np.asarray(
            [index for index in range(len(samples)) if index not in selected_indices],
            dtype=np.int64,
        )
        selected_indices.extend(
            rng.choice(available, size=remaining, replace=False).tolist()
        )
    return [samples[index] for index in sorted(selected_indices)]


class _FixedRootRanker:
    """Keep the public root support identical across independent label solves."""

    def __init__(self) -> None:
        self.actions: tuple[int, ...] = ()

    def set_actions(self, actions: tuple[int, ...]) -> None:
        if not actions or len(set(actions)) != len(actions):
            raise ValueError("fixed root support must be non-empty and unique")
        self.actions = tuple(int(action) for action in actions)

    def rank_actions(self, env, player: int, *, limit: int | None = None):
        if not self.actions:
            raise RuntimeError("fixed root support was not configured")
        legal = set(env.legal_actions(player))
        if any(action not in legal for action in self.actions):
            raise RuntimeError("fixed root support became illegal")
        actions = self.actions if limit is None else self.actions[:limit]
        return [
            (float(len(actions) - index), action)
            for index, action in enumerate(actions)
        ]


def average_synchronous_root_samples(samples):
    """Average independent root updates and retain their action-wise dispersion."""
    samples = list(samples)
    if not samples:
        raise ValueError("synchronous consensus needs at least one sample")
    first = samples[0]
    if not first.information_state.is_root:
        raise ValueError("synchronous consensus accepts root samples only")
    for sample in samples[1:]:
        if not sample.information_state.is_root:
            raise ValueError("synchronous consensus accepts root samples only")
        if sample.information_state.actions != first.information_state.actions:
            raise ValueError("synchronous consensus root support changed")
        if sample.iteration != first.iteration or sample.traverser != first.traverser:
            raise ValueError("synchronous consensus metadata changed")
        if not np.array_equal(
            sample.information_state.observation,
            first.information_state.observation,
        ) or not np.array_equal(
            sample.information_state.legal_mask,
            first.information_state.legal_mask,
        ):
            raise ValueError("synchronous consensus public state changed")
    regrets = np.stack([sample.regrets for sample in samples]).astype(np.float64)
    cumulative = np.stack(
        [sample.cumulative_regrets for sample in samples]
    ).astype(np.float64)
    strategies = np.stack([sample.strategy for sample in samples]).astype(np.float64)
    averaged = replace(
        first,
        regrets=regrets.mean(axis=0).astype(np.float32),
        cumulative_regrets=cumulative.mean(axis=0).astype(np.float32),
        strategy=strategies.mean(axis=0).astype(np.float32),
    )
    return averaged, regrets.std(axis=0, ddof=0).astype(np.float32)


def _generate_chunk(
    cfg_dict: dict,
    opponent_name: str,
    game_indices: list[int],
    seed: int,
    worker_index: int,
    *,
    rollout_horizon: int,
    root_samples: int,
    root_top_k: int,
    action_top_k: int,
    candidate_samples: int,
    search_depth: int,
    search_top_k: int,
    cfr_iterations: int,
    leaf_samples: int,
    leaf_normalization_scale: float,
    record_scope: str,
    regret_target: str,
    external_samples_per_solve: int,
    external_enumerate_chance: bool,
    synchronous_regret_repeats: int,
) -> dict[str, np.ndarray]:
    cfg = game_config_from_dict(cfg_dict)
    worker_seed = seed * 100_000 + worker_index * 10_000
    leaf_evaluator = RecoveredBeliefLeafEvaluator(
        samples=leaf_samples,
        normalization_scale=leaf_normalization_scale,
        seed=worker_seed + 701,
    )
    resolver = PublicBeliefCFRResolverAgent(
        leaf_evaluator,
        rollout_horizon=rollout_horizon,
        root_samples=root_samples,
        root_top_k=root_top_k,
        action_top_k=action_top_k,
        candidate_samples=candidate_samples,
        search_depth=search_depth,
        search_top_k=search_top_k,
        cfr_iterations=cfr_iterations,
        collect_external_regrets=(regret_target == "external"),
        external_enumerate_chance=external_enumerate_chance,
        collect_synchronous_regrets=(regret_target == "synchronous"),
        seed=worker_seed + 1,
    )
    consensus_resolvers = []
    if regret_target == "synchronous" and synchronous_regret_repeats > 1:
        for repeat_index in range(1, synchronous_regret_repeats):
            repeat_offset = repeat_index * 100_003
            fixed_ranker = _FixedRootRanker()
            repeat_leaf = RecoveredBeliefLeafEvaluator(
                samples=leaf_samples,
                normalization_scale=leaf_normalization_scale,
                seed=worker_seed + 701 + repeat_offset,
            )
            repeat_resolver = PublicBeliefCFRResolverAgent(
                repeat_leaf,
                rollout_horizon=rollout_horizon,
                root_samples=root_samples,
                root_top_k=root_top_k,
                action_top_k=action_top_k,
                candidate_samples=candidate_samples,
                search_depth=search_depth,
                search_top_k=search_top_k,
                cfr_iterations=1,
                root_candidate_ranker=fixed_ranker,
                collect_synchronous_regrets=True,
                seed=worker_seed + 1 + repeat_offset,
            )
            consensus_resolvers.append((fixed_ranker, repeat_resolver))
    opponent = make_sb3_opponent(opponent_name, seed=worker_seed + 2)
    rng = np.random.default_rng(worker_seed + 3)
    env = JunqiEnv(cfg)
    records: dict[str, list] = {
        "obs": [],
        "action_mask": [],
        "action": [],
        "topk_actions": [],
        "topk_scores": [],
        "player": [],
        "game_id": [],
        "move_id": [],
        "winner": [],
        "label_agreement": [],
        "label_margin": [],
        "label_samples": [],
        "sample_weight": [],
        "cfr_information_sets": [],
        "cfr_decision_nodes": [],
        "cfr_merged_nodes": [],
        "cfr_leaf_nodes": [],
        "cfr_root_entropy": [],
        "cfr_mean_positive_regret": [],
        "cfr_actions": [],
        "cfr_action_values": [],
        "cfr_action_advantages": [],
        "cfr_cumulative_regrets": [],
        "cfr_instantaneous_regrets": [],
        "cfr_instantaneous_regret_std": [],
        "cfr_preupdate_cumulative_regrets": [],
        "cfr_root_value": [],
        "cfr_depth": [],
        "cfr_player_role": [],
        "cfr_is_root": [],
        "cfr_occurrences": [],
        "source_move_id": [],
        "cfr_iteration": [],
        "cfr_chance_sampling_reach": [],
        "cfr_opponent_sampling_reach": [],
        "cfr_is_external": [],
        "cfr_external_sample_index": [],
        "cfr_consensus_repeats": [],
    }
    wins = losses = draws = steps = combats = 0
    for game_index in game_indices:
        game_start = len(records["action"])
        env.reset(seed=200_000 + seed * 10_000 + game_index)
        resolver_player = game_index % 2
        while not env.done:
            player = env.current_player
            if player == resolver_player:
                source_move_id = int(env.move_count)
                ranked = resolver.rank_actions(env, player)
                if not ranked:
                    raise RuntimeError("public-belief CFR returned no ranked action")
                actions, probabilities, top_actions, top_scores = (
                    encode_cfr_strategy(ranked, root_top_k)
                )
                action = int(rng.choice(actions, p=probabilities))
                ordered = np.sort(probabilities)[::-1]
                margin = float(
                    ordered[0] - (ordered[1] if len(ordered) > 1 else 0.0)
                )
                info = resolver.last_search_info
                if regret_target == "external":
                    external_samples = resolver.last_external_regret_samples
                    if record_scope == "root":
                        external_samples = [
                            sample
                            for sample in external_samples
                            if sample.information_state.is_root
                        ]
                    selected_samples = select_external_regret_samples(
                        external_samples,
                        external_samples_per_solve,
                        rng,
                    )
                    record_entries = [
                        (sample.information_state, sample, None)
                        for sample in selected_samples
                    ]
                elif regret_target == "synchronous":
                    synchronous_samples = resolver.last_synchronous_regret_samples
                    if record_scope == "root":
                        synchronous_samples = [
                            sample
                            for sample in synchronous_samples
                            if sample.information_state.is_root
                        ]
                    sample_dispersion = None
                    if synchronous_regret_repeats > 1:
                        if len(synchronous_samples) != 1:
                            raise RuntimeError(
                                "synchronous root consensus needs one first solve sample"
                            )
                        first_sample = synchronous_samples[0]
                        support = first_sample.information_state.actions
                        repeated_samples = [first_sample]
                        for fixed_ranker, repeat_resolver in consensus_resolvers:
                            fixed_ranker.set_actions(support)
                            repeat_resolver.rank_actions(env, player)
                            repeat_roots = [
                                sample
                                for sample in repeat_resolver.last_synchronous_regret_samples
                                if sample.information_state.is_root
                            ]
                            if len(repeat_roots) != 1:
                                raise RuntimeError(
                                    "synchronous consensus solve emitted an invalid root sample"
                                )
                            repeated_samples.append(repeat_roots[0])
                        averaged, sample_dispersion = average_synchronous_root_samples(
                            repeated_samples
                        )
                        synchronous_samples = [averaged]
                    record_entries = [
                        (sample.information_state, sample, sample_dispersion)
                        for sample in synchronous_samples
                    ]
                else:
                    information_records = (
                        resolver.last_information_sets
                        if record_scope == "all"
                        else [
                            next(
                                record
                                for record in resolver.last_information_sets
                                if record.is_root
                            )
                        ]
                    )
                    record_entries = [
                        (information_record, None, None)
                        for information_record in information_records
                    ]
                for (
                    information_record,
                    instantaneous_sample,
                    instantaneous_dispersion,
                ) in record_entries:
                    record_strategy = (
                        instantaneous_sample.strategy
                        if instantaneous_sample is not None
                        else information_record.average_strategy
                    )
                    strategy_order = np.argsort(
                        -record_strategy, kind="stable"
                    )
                    record_ranked = [
                        (
                            float(record_strategy[index]),
                            int(information_record.actions[index]),
                        )
                        for index in strategy_order
                    ]
                    (
                        record_actions,
                        record_probabilities,
                        record_top_actions,
                        record_top_scores,
                    ) = encode_cfr_strategy(record_ranked, root_top_k)
                    record_action = (
                        action
                        if information_record.is_root and instantaneous_sample is None
                        else int(rng.choice(record_actions, p=record_probabilities))
                    )
                    record_ordered = np.sort(record_probabilities)[::-1]
                    record_margin = float(
                        record_ordered[0]
                        - (record_ordered[1] if len(record_ordered) > 1 else 0.0)
                    )
                    regret_by_action = dict(
                        zip(
                            information_record.actions,
                            information_record.cumulative_regrets,
                            strict=True,
                        )
                    )
                    cfr_actions = np.full(root_top_k, -1, dtype=np.int64)
                    cfr_action_values = np.full(
                        root_top_k, np.nan, dtype=np.float32
                    )
                    cfr_action_advantages = np.full(
                        root_top_k, np.nan, dtype=np.float32
                    )
                    cfr_cumulative_regrets = np.full(
                        root_top_k, np.nan, dtype=np.float32
                    )
                    cfr_instantaneous_regrets = np.full(
                        root_top_k, np.nan, dtype=np.float32
                    )
                    cfr_instantaneous_regret_std = np.full(
                        root_top_k, np.nan, dtype=np.float32
                    )
                    cfr_preupdate_cumulative_regrets = np.full(
                        root_top_k, np.nan, dtype=np.float32
                    )
                    instantaneous_by_action = (
                        dict(
                            zip(
                                information_record.actions,
                                instantaneous_sample.regrets,
                                strict=True,
                            )
                        )
                        if instantaneous_sample is not None
                        else {}
                    )
                    preupdate_by_action = (
                        dict(
                            zip(
                                information_record.actions,
                                instantaneous_sample.cumulative_regrets,
                                strict=True,
                            )
                        )
                        if instantaneous_sample is not None
                        else {}
                    )
                    dispersion_by_action = (
                        dict(
                            zip(
                                information_record.actions,
                                instantaneous_dispersion,
                                strict=True,
                            )
                        )
                        if instantaneous_dispersion is not None
                        else {}
                    )
                    for index, cfr_action in enumerate(record_actions):
                        cfr_action = int(cfr_action)
                        cfr_actions[index] = cfr_action
                        if instantaneous_sample is None:
                            cfr_cumulative_regrets[index] = regret_by_action[
                                cfr_action
                            ]
                        else:
                            cfr_instantaneous_regrets[index] = (
                                instantaneous_by_action[cfr_action]
                            )
                            cfr_preupdate_cumulative_regrets[index] = (
                                preupdate_by_action[cfr_action]
                            )
                            if instantaneous_dispersion is not None:
                                cfr_instantaneous_regret_std[index] = (
                                    dispersion_by_action[cfr_action]
                                )
                        if information_record.is_root and instantaneous_sample is None:
                            cfr_action_values[index] = (
                                resolver.last_root_action_values[cfr_action]
                            )
                            cfr_action_advantages[index] = (
                                resolver.last_root_advantages[cfr_action]
                            )
                    records["obs"].append(information_record.observation)
                    records["action_mask"].append(information_record.legal_mask)
                    records["action"].append(record_action)
                    records["topk_actions"].append(record_top_actions)
                    records["topk_scores"].append(record_top_scores)
                    records["player"].append(information_record.player)
                    records["game_id"].append(
                        2_000_000 + seed * 1_000 + game_index
                    )
                    records["move_id"].append(information_record.move_count)
                    records["label_agreement"].append(float(record_ordered[0]))
                    records["label_margin"].append(record_margin)
                    records["label_samples"].append(
                        root_samples
                        * (
                            synchronous_regret_repeats
                            if regret_target == "synchronous"
                            else 1
                        )
                    )
                    records["sample_weight"].append(
                        float(instantaneous_sample.iteration)
                        if instantaneous_sample is not None
                        else 1.0
                    )
                    records["cfr_information_sets"].append(
                        int(info["information_sets"])
                    )
                    records["cfr_decision_nodes"].append(
                        int(info["decision_nodes"])
                    )
                    records["cfr_merged_nodes"].append(int(info["merged_nodes"]))
                    records["cfr_leaf_nodes"].append(int(info["leaf_nodes"]))
                    records["cfr_root_entropy"].append(
                        float(info["root_entropy"])
                    )
                    records["cfr_mean_positive_regret"].append(
                        float(info["mean_positive_regret"])
                    )
                    records["cfr_actions"].append(cfr_actions)
                    records["cfr_action_values"].append(cfr_action_values)
                    records["cfr_action_advantages"].append(
                        cfr_action_advantages
                    )
                    records["cfr_cumulative_regrets"].append(
                        cfr_cumulative_regrets
                    )
                    records["cfr_instantaneous_regrets"].append(
                        cfr_instantaneous_regrets
                    )
                    records["cfr_instantaneous_regret_std"].append(
                        cfr_instantaneous_regret_std
                    )
                    records["cfr_preupdate_cumulative_regrets"].append(
                        cfr_preupdate_cumulative_regrets
                    )
                    records["cfr_root_value"].append(
                        float(info["root_value"])
                        if information_record.is_root and instantaneous_sample is None
                        else np.nan
                    )
                    records["cfr_depth"].append(information_record.depth)
                    records["cfr_player_role"].append(
                        information_record.player_role
                    )
                    records["cfr_is_root"].append(information_record.is_root)
                    records["cfr_occurrences"].append(
                        information_record.occurrences
                    )
                    records["source_move_id"].append(source_move_id)
                    records["cfr_iteration"].append(
                        instantaneous_sample.iteration
                        if instantaneous_sample is not None
                        else 0
                    )
                    records["cfr_chance_sampling_reach"].append(
                        instantaneous_sample.chance_sampling_reach
                        if instantaneous_sample is not None
                        else np.nan
                    )
                    records["cfr_opponent_sampling_reach"].append(
                        instantaneous_sample.opponent_sampling_reach
                        if instantaneous_sample is not None
                        else np.nan
                    )
                    records["cfr_is_external"].append(
                        regret_target == "external"
                        and instantaneous_sample is not None
                    )
                    records["cfr_external_sample_index"].append(
                        instantaneous_sample.external_sample_index
                        if regret_target == "external"
                        and instantaneous_sample is not None
                        else -1
                    )
                    records["cfr_consensus_repeats"].append(
                        synchronous_regret_repeats
                        if regret_target == "synchronous"
                        and instantaneous_sample is not None
                        else 0
                    )
            else:
                action = int(opponent.act(env, player))
            if action not in env.legal_actions(player):
                raise RuntimeError(
                    f"illegal action in CFR dataset: game={game_index} "
                    f"player={player} action={action}"
                )
            env.step(action)
            steps += 1
            combats += int(
                env.last_move is not None and env.last_move.combat is not None
            )
        winner = -1 if env.winner is None else int(env.winner)
        records["winner"].extend(
            [winner] * (len(records["action"]) - game_start)
        )
        if env.winner is None:
            draws += 1
        elif env.winner == resolver_player:
            wins += 1
        else:
            losses += 1

    dtypes = {
        "obs": np.float32,
        "action_mask": np.float32,
        "action": np.int64,
        "topk_actions": np.int64,
        "topk_scores": np.float32,
        "player": np.int8,
        "game_id": np.int32,
        "move_id": np.int32,
        "winner": np.int8,
        "label_agreement": np.float32,
        "label_margin": np.float32,
        "label_samples": np.int16,
        "sample_weight": np.float32,
        "cfr_information_sets": np.int16,
        "cfr_decision_nodes": np.int16,
        "cfr_merged_nodes": np.int16,
        "cfr_leaf_nodes": np.int16,
        "cfr_root_entropy": np.float32,
        "cfr_mean_positive_regret": np.float32,
        "cfr_actions": np.int64,
        "cfr_action_values": np.float32,
        "cfr_action_advantages": np.float32,
        "cfr_cumulative_regrets": np.float32,
        "cfr_instantaneous_regrets": np.float32,
        "cfr_instantaneous_regret_std": np.float32,
        "cfr_preupdate_cumulative_regrets": np.float32,
        "cfr_root_value": np.float32,
        "cfr_depth": np.int8,
        "cfr_player_role": np.int8,
        "cfr_is_root": np.bool_,
        "cfr_occurrences": np.int16,
        "source_move_id": np.int32,
        "cfr_iteration": np.int16,
        "cfr_chance_sampling_reach": np.float32,
        "cfr_opponent_sampling_reach": np.float32,
        "cfr_is_external": np.bool_,
        "cfr_external_sample_index": np.int16,
        "cfr_consensus_repeats": np.int16,
    }
    result = {
        key: np.asarray(values, dtype=dtypes[key])
        for key, values in records.items()
    }
    result.update(
        {
            "chunk_games": np.asarray([len(game_indices)], dtype=np.int32),
            "chunk_wins": np.asarray([wins], dtype=np.int32),
            "chunk_losses": np.asarray([losses], dtype=np.int32),
            "chunk_draws": np.asarray([draws], dtype=np.int32),
            "chunk_steps": np.asarray([steps], dtype=np.int32),
            "chunk_combats": np.asarray([combats], dtype=np.int32),
        }
    )
    return result


def _save_chunk_dataset(
    output_path: str,
    result: dict[str, np.ndarray],
    generation: dict[str, object],
) -> dict[str, object]:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    row_data = {
        key: values for key, values in result.items() if key not in _CHUNK_METADATA_KEYS
    }
    totals = {
        key.removeprefix("chunk_"): int(result[key][0])
        for key in _CHUNK_METADATA_KEYS
    }
    rows = len(row_data["action"])
    np.savez_compressed(
        output,
        **row_data,
        leaky=np.zeros(rows, dtype=bool),
        skipped_unranked=np.zeros(1, dtype=np.int32),
        config_path=np.asarray(generation["config_path"]),
        teacher_checkpoint=np.asarray("public_belief_cfr_recovered_heuristic"),
        opponent=np.asarray(generation["opponent"]),
        target_mode=np.asarray(generation["target_mode"]),
        games=np.asarray(totals["games"], dtype=np.int32),
        wins=np.asarray(totals["wins"], dtype=np.int32),
        losses=np.asarray(totals["losses"], dtype=np.int32),
        draws=np.asarray(totals["draws"], dtype=np.int32),
        steps=np.asarray(totals["steps"], dtype=np.int32),
        combats=np.asarray(totals["combats"], dtype=np.int32),
        rollout_horizon=np.asarray(generation["rollout_horizon"], dtype=np.int16),
        root_samples=np.asarray(generation["root_samples"], dtype=np.int16),
        root_top_k=np.asarray(generation["root_top_k"], dtype=np.int16),
        action_top_k=np.asarray(generation["action_top_k"], dtype=np.int16),
        cfr_iterations=np.asarray(generation["cfr_iterations"], dtype=np.int16),
        seed=np.asarray(generation["seed"], dtype=np.int32),
        record_scope=np.asarray(generation["record_scope"]),
        regret_target=np.asarray(generation["regret_target"]),
        external_regret_schema=np.asarray(
            "preupdate_cumulative_v2"
            if generation["regret_target"] == "external"
            else "not_applicable"
        ),
        instantaneous_regret_schema=np.asarray(
            (
                "synchronous_consensus_preupdate_v2"
                if generation["synchronous_regret_repeats"] > 1
                else "synchronous_full_traversal_preupdate_v1"
            )
            if generation["regret_target"] == "synchronous"
            else (
                "external_sampling_preupdate_v2"
                if generation["regret_target"] == "external"
                else "not_applicable"
            )
        ),
        external_samples_per_solve=np.asarray(
            generation["external_samples_per_solve"], dtype=np.int16
        ),
        external_enumerate_chance=np.asarray(
            generation["external_enumerate_chance"], dtype=bool
        ),
        synchronous_regret_repeats=np.asarray(
            generation["synchronous_regret_repeats"], dtype=np.int16
        ),
        shard_index=np.asarray(generation["shard_index"], dtype=np.int16),
        shard_count=np.asarray(generation["shard_count"], dtype=np.int16),
    )
    return {
        "path": str(output.resolve()),
        "rows": rows,
        **totals,
        "root_entropy_sum": float(row_data["cfr_root_entropy"].sum()),
        "positive_regret_sum": float(
            row_data["cfr_mean_positive_regret"].sum()
        ),
        "bytes": output.stat().st_size,
        "sha256": _sha256(output),
    }


def _generate_chunk_to_shard(
    output_path: str,
    generation: dict[str, object],
    cfg_dict: dict,
    opponent_name: str,
    game_indices: list[int],
    seed: int,
    worker_index: int,
    **kwargs,
) -> dict[str, object]:
    result = _generate_chunk(
        cfg_dict,
        opponent_name,
        game_indices,
        seed,
        worker_index,
        **kwargs,
    )
    return _save_chunk_dataset(output_path, result, generation)


def main() -> None:
    parser = argparse.ArgumentParser(description="Public-belief CFR dataset")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rollout-horizon", type=int, default=2)
    parser.add_argument("--root-samples", type=int, default=3)
    parser.add_argument("--root-top-k", type=int, default=4)
    parser.add_argument("--action-top-k", type=int, default=3)
    parser.add_argument("--candidate-samples", type=int, default=3)
    parser.add_argument("--search-depth", type=int, default=1)
    parser.add_argument("--search-top-k", type=int, default=4)
    parser.add_argument("--cfr-iterations", type=int, default=64)
    parser.add_argument("--leaf-samples", type=int, default=3)
    parser.add_argument("--leaf-normalization-scale", type=float, default=3000.0)
    parser.add_argument(
        "--record-scope", choices=("root", "all"), default="root"
    )
    parser.add_argument(
        "--regret-target",
        choices=("cumulative", "external", "synchronous"),
        default="cumulative",
    )
    parser.add_argument("--external-samples-per-solve", type=int, default=32)
    parser.add_argument("--external-enumerate-chance", action="store_true")
    parser.add_argument("--synchronous-regret-repeats", type=int, default=1)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--shard-dir",
        help="Write one NPZ per worker and use --output for the JSON manifest",
    )
    args = parser.parse_args()
    dimensions = (
        args.games,
        args.workers,
        args.rollout_horizon,
        args.root_samples,
        args.root_top_k,
        args.action_top_k,
        args.candidate_samples,
        args.search_depth,
        args.search_top_k,
        args.cfr_iterations,
        args.leaf_samples,
        args.synchronous_regret_repeats,
    )
    if min(dimensions) <= 0 or args.leaf_normalization_scale <= 0.0:
        raise ValueError("dataset and CFR dimensions must be positive")
    if args.action_top_k > args.root_top_k:
        raise ValueError("action top-k cannot exceed the fixed dataset width")
    if args.external_samples_per_solve <= 0:
        raise ValueError("external samples per solve must be positive")
    if args.external_enumerate_chance and args.regret_target != "external":
        raise ValueError(
            "chance enumeration requires --regret-target external"
        )
    if args.synchronous_regret_repeats > 1 and (
        args.regret_target != "synchronous" or args.record_scope != "root"
    ):
        raise ValueError(
            "synchronous regret consensus requires --regret-target synchronous "
            "and --record-scope root"
        )

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    worker_count = min(args.workers, args.games)
    chunks = [
        list(range(index, args.games, worker_count))
        for index in range(worker_count)
    ]
    generation_kwargs = {
        "rollout_horizon": args.rollout_horizon,
        "root_samples": args.root_samples,
        "root_top_k": args.root_top_k,
        "action_top_k": args.action_top_k,
        "candidate_samples": args.candidate_samples,
        "search_depth": args.search_depth,
        "search_top_k": args.search_top_k,
        "cfr_iterations": args.cfr_iterations,
        "leaf_samples": args.leaf_samples,
        "leaf_normalization_scale": args.leaf_normalization_scale,
        "record_scope": args.record_scope,
        "regret_target": args.regret_target,
        "external_samples_per_solve": args.external_samples_per_solve,
        "external_enumerate_chance": args.external_enumerate_chance,
        "synchronous_regret_repeats": args.synchronous_regret_repeats,
    }
    target_mode = (
        "cfr_external_sampling_instantaneous_regret"
        if args.regret_target == "external"
        else (
            "cfr_synchronous_instantaneous_regret"
            if args.regret_target == "synchronous"
            else (
                "cfr_all_information_set_regret"
                if args.record_scope == "all"
                else "cfr_behavior_log_probability"
            )
        )
    )
    if args.shard_dir:
        shard_dir = Path(args.shard_dir).resolve()
        shard_dir.mkdir(parents=True, exist_ok=True)
        shard_paths = [
            shard_dir / f"part-{index:03d}.npz" for index in range(worker_count)
        ]
        existing = [str(path) for path in shard_paths if path.exists()]
        if existing:
            raise ValueError(f"CFR shard outputs already exist: {existing}")
        completed_games = 0
        shard_results = []
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = []
            for worker_index, chunk in enumerate(chunks):
                generation = {
                    "config_path": args.config,
                    "opponent": args.opponent,
                    "target_mode": target_mode,
                    "rollout_horizon": args.rollout_horizon,
                    "root_samples": args.root_samples,
                    "root_top_k": args.root_top_k,
                    "action_top_k": args.action_top_k,
                    "cfr_iterations": args.cfr_iterations,
                    "seed": args.seed,
                    "record_scope": args.record_scope,
                    "regret_target": args.regret_target,
                    "external_samples_per_solve": args.external_samples_per_solve,
                    "external_enumerate_chance": args.external_enumerate_chance,
                    "synchronous_regret_repeats": args.synchronous_regret_repeats,
                    "shard_index": worker_index,
                    "shard_count": worker_count,
                }
                futures.append(
                    executor.submit(
                        _generate_chunk_to_shard,
                        str(shard_paths[worker_index]),
                        generation,
                        config_dict["game"],
                        args.opponent,
                        chunk,
                        args.seed,
                        worker_index,
                        **generation_kwargs,
                    )
                )
            for future in as_completed(futures):
                result = future.result()
                shard_results.append(result)
                completed_games += int(result["games"])
                print(f"progress={completed_games}/{args.games}", flush=True)
        shard_results.sort(key=lambda record: record["path"])
        totals = {
            key: sum(int(record[key]) for record in shard_results)
            for key in ("games", "wins", "losses", "draws", "steps", "combats")
        }
        rows = sum(int(record["rows"]) for record in shard_results)
        manifest_path = Path(args.output).resolve()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "format": "public-belief-cfr-shards-v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "game_disjoint": True,
            "rows": rows,
            **totals,
            "generation": {
                "config_path": str(Path(args.config).resolve()),
                "opponent": args.opponent,
                "games": args.games,
                "workers": worker_count,
                "seed": args.seed,
                **generation_kwargs,
            },
            "shards": [
                {
                    **record,
                    "path": os.path.relpath(record["path"], manifest_path.parent),
                }
                for record in shard_results
            ],
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            f"manifest={manifest_path} rows={rows} games={totals['games']} "
            f"result={totals['wins']}/{totals['losses']}/{totals['draws']}",
            flush=True,
        )
        return

    results = []
    completed_games = 0
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(
                _generate_chunk,
                config_dict["game"],
                args.opponent,
                chunk,
                args.seed,
                worker_index,
                **generation_kwargs,
            )
            for worker_index, chunk in enumerate(chunks)
        ]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            completed_games += int(result["chunk_games"][0])
            print(f"progress={completed_games}/{args.games}", flush=True)

    row_keys = [key for key in results[0] if key not in _CHUNK_METADATA_KEYS]
    data = {
        key: np.concatenate([result[key] for result in results], axis=0)
        for key in row_keys
    }
    totals = {
        key.removeprefix("chunk_"): sum(int(result[key][0]) for result in results)
        for key in _CHUNK_METADATA_KEYS
    }
    rows = len(data["action"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **data,
        leaky=np.zeros(rows, dtype=bool),
        skipped_unranked=np.zeros(1, dtype=np.int32),
        config_path=np.asarray(args.config),
        teacher_checkpoint=np.asarray("public_belief_cfr_recovered_heuristic"),
        opponent=np.asarray(args.opponent),
        target_mode=np.asarray(target_mode),
        games=np.asarray(totals["games"], dtype=np.int32),
        wins=np.asarray(totals["wins"], dtype=np.int32),
        losses=np.asarray(totals["losses"], dtype=np.int32),
        draws=np.asarray(totals["draws"], dtype=np.int32),
        steps=np.asarray(totals["steps"], dtype=np.int32),
        combats=np.asarray(totals["combats"], dtype=np.int32),
        rollout_horizon=np.asarray(args.rollout_horizon, dtype=np.int16),
        root_samples=np.asarray(args.root_samples, dtype=np.int16),
        root_top_k=np.asarray(args.root_top_k, dtype=np.int16),
        action_top_k=np.asarray(args.action_top_k, dtype=np.int16),
        cfr_iterations=np.asarray(args.cfr_iterations, dtype=np.int16),
        seed=np.asarray(args.seed, dtype=np.int32),
        record_scope=np.asarray(args.record_scope),
        regret_target=np.asarray(args.regret_target),
        external_regret_schema=np.asarray(
            "preupdate_cumulative_v2"
            if args.regret_target == "external"
            else "not_applicable"
        ),
        instantaneous_regret_schema=np.asarray(
            (
                "synchronous_consensus_preupdate_v2"
                if args.synchronous_regret_repeats > 1
                else "synchronous_full_traversal_preupdate_v1"
            )
            if args.regret_target == "synchronous"
            else (
                "external_sampling_preupdate_v2"
                if args.regret_target == "external"
                else "not_applicable"
            )
        ),
        external_samples_per_solve=np.asarray(
            args.external_samples_per_solve, dtype=np.int16
        ),
        external_enumerate_chance=np.asarray(
            args.external_enumerate_chance, dtype=bool
        ),
        synchronous_regret_repeats=np.asarray(
            args.synchronous_regret_repeats, dtype=np.int16
        ),
    )
    print(
        f"saved={output} rows={rows} games={totals['games']} "
        f"result={totals['wins']}/{totals['losses']}/{totals['draws']} "
        f"mean_entropy={float(data['cfr_root_entropy'].mean()):.4f} "
        f"mean_regret={float(data['cfr_mean_positive_regret'].mean()):.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
