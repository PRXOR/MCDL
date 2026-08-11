"""Aggregate exact rollouts into public-belief action-value targets."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..game import encoding
from ..game.config import GameConfig
from .sibling_value import audit_terminal_selfplay_action_return_dataset
from .value_leaf import canonicalize_leaf_observations


def aggregate_public_belief_action_returns(
    data: Mapping[str, np.ndarray],
    cfg: GameConfig,
    *,
    eagerness_alpha: float,
) -> dict[str, np.ndarray]:
    """Average hidden-state and continuation randomness at each public root."""
    audit_terminal_selfplay_action_return_dataset(
        data, cfg, eagerness_alpha=eagerness_alpha
    )
    root_ids = np.asarray(data["root_id"], dtype=np.int64)
    candidate_indices = np.asarray(data["candidate_index"], dtype=np.int64)
    root_players = np.asarray(data["root_player"], dtype=np.int64)
    outcomes = np.asarray(data["target_outcome"], dtype=np.float32)
    records: dict[str, list] = {
        "root_observation": [],
        "root_legal_mask": [],
        "root_player": [],
        "root_id": [],
        "game_id": [],
        "root_move_id": [],
        "candidate_index": [],
        "candidate_action": [],
        "mean_return": [],
        "return_std": [],
        "return_se": [],
        "rollout_count": [],
    }
    for root_id in np.unique(root_ids):
        root_rows = np.flatnonzero(root_ids == root_id)
        for candidate_index in np.unique(candidate_indices[root_rows]):
            selected = root_rows[
                candidate_indices[root_rows] == candidate_index
            ]
            first = int(selected[0])
            returns = outcomes[selected].astype(np.float64)
            std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
            records["root_observation"].append(data["root_obs"][first])
            records["root_legal_mask"].append(data["root_legal_mask"][first])
            records["root_player"].append(root_players[first])
            records["root_id"].append(root_id)
            records["game_id"].append(data["game_id"][first])
            records["root_move_id"].append(data["root_move_id"][first])
            records["candidate_index"].append(candidate_index)
            records["candidate_action"].append(data["candidate_action"][first])
            records["mean_return"].append(float(returns.mean()))
            records["return_std"].append(std)
            records["return_se"].append(std / np.sqrt(len(returns)))
            records["rollout_count"].append(len(returns))

    observations = np.asarray(records["root_observation"], dtype=np.float32)
    players = np.asarray(records["root_player"], dtype=np.int64)
    canonical_observations = canonicalize_leaf_observations(
        observations,
        players,
        cfg,
        eagerness_alpha=eagerness_alpha,
    )
    canonical_masks = np.asarray(
        [
            encoding.canonicalize_mask(mask, cfg, int(player))
            for mask, player in zip(
                records["root_legal_mask"], players, strict=True
            )
        ],
        dtype=bool,
    )
    canonical_actions = np.asarray(
        [
            encoding.canonicalize_action(int(action), cfg, int(player))
            for action, player in zip(
                records["candidate_action"], players, strict=True
            )
        ],
        dtype=np.int64,
    )
    return {
        "observations": canonical_observations,
        "legal_masks": canonical_masks,
        "players": players,
        "root_ids": np.asarray(records["root_id"], dtype=np.int64),
        "game_ids": np.asarray(records["game_id"], dtype=np.int64),
        "root_move_ids": np.asarray(records["root_move_id"], dtype=np.int64),
        "candidate_indices": np.asarray(
            records["candidate_index"], dtype=np.int64
        ),
        "actions": canonical_actions,
        "absolute_actions": np.asarray(
            records["candidate_action"], dtype=np.int64
        ),
        "mean_returns": np.asarray(records["mean_return"], dtype=np.float32),
        "return_stds": np.asarray(records["return_std"], dtype=np.float32),
        "return_ses": np.asarray(records["return_se"], dtype=np.float32),
        "rollout_counts": np.asarray(records["rollout_count"], dtype=np.int32),
    }


def split_half_action_return_agreement(
    data: Mapping[str, np.ndarray],
    *,
    minimum_difference: float,
    split_axis: str = "belief",
) -> dict[str, float | int]:
    """Measure ordering reliability across independent belief or rollout halves."""
    if minimum_difference < 0.0:
        raise ValueError("minimum action-return difference cannot be negative")
    if split_axis not in {"belief", "continuation"}:
        raise ValueError("split axis must be belief or continuation")
    pair_agreements = []
    decisive_both = 0
    for _root_id, candidate_ids, returns in _paired_return_matrices(data):
        axis = 1 if split_axis == "belief" else 2
        axis_size = returns.shape[axis]
        halves = np.arange(axis_size) % 2
        if axis_size < 2 or np.all(halves == halves[0]):
            raise ValueError(f"{split_axis} split has an empty half")
        half_means = np.empty((len(candidate_ids), 2), dtype=np.float64)
        for half in (0, 1):
            selected = np.flatnonzero(halves == half)
            half_returns = np.take(returns, selected, axis=axis)
            half_means[:, half] = half_returns.mean(axis=(1, 2))
        for left in range(len(candidate_ids) - 1):
            for right in range(left + 1, len(candidate_ids)):
                left_difference = half_means[left, 0] - half_means[right, 0]
                right_difference = half_means[left, 1] - half_means[right, 1]
                if (
                    abs(left_difference) >= minimum_difference
                    and abs(right_difference) >= minimum_difference
                ):
                    decisive_both += 1
                    pair_agreements.append(
                        float(np.sign(left_difference) == np.sign(right_difference))
                    )
    return {
        "minimum_difference": float(minimum_difference),
        "split_axis": split_axis,
        "decisive_pairs_in_both_halves": decisive_both,
        "pair_direction_agreement": (
            float(np.mean(pair_agreements)) if pair_agreements else 0.0
        ),
    }


def paired_action_return_bootstrap(
    data: Mapping[str, np.ndarray],
    *,
    minimum_difference: float,
    bootstrap_samples: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict[str, float | int]:
    """Audit paired action deltas with a nested belief/continuation bootstrap."""
    if minimum_difference < 0.0:
        raise ValueError("minimum action-return difference cannot be negative")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence level must be in (0, 1)")

    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence_level) / 2.0
    total_pairs = 0
    decisive_pairs = 0
    reliable_pairs = 0
    reliable_decisive_pairs = 0
    bootstrap_standard_errors = []
    confidence_widths = []
    directional_probabilities = []
    coordinate_counts = []
    belief_counts = []
    repeat_counts = []
    for _root_id, candidate_ids, returns in _paired_return_matrices(data):
        belief_count = returns.shape[1]
        repeat_count = returns.shape[2]
        for left in range(len(candidate_ids) - 1):
            for right in range(left + 1, len(candidate_ids)):
                delta = returns[left] - returns[right]
                mean_delta = float(delta.mean())
                belief_draws = rng.integers(
                    0,
                    belief_count,
                    size=(bootstrap_samples, belief_count),
                )
                sampled = delta[belief_draws]
                repeat_draws = rng.integers(
                    0,
                    repeat_count,
                    size=(bootstrap_samples, belief_count, repeat_count),
                )
                bootstrap_means = np.take_along_axis(
                    sampled, repeat_draws, axis=2
                ).mean(axis=(1, 2))
                low, high = np.quantile(bootstrap_means, (alpha, 1.0 - alpha))
                reliable = bool(low > 0.0 or high < 0.0)
                decisive = abs(mean_delta) >= minimum_difference
                total_pairs += 1
                decisive_pairs += int(decisive)
                reliable_pairs += int(reliable)
                reliable_decisive_pairs += int(reliable and decisive)
                bootstrap_standard_errors.append(
                    float(bootstrap_means.std(ddof=1))
                )
                confidence_widths.append(float(high - low))
                directional_probabilities.append(
                    float(
                        max(
                            np.mean(bootstrap_means > 0.0),
                            np.mean(bootstrap_means < 0.0),
                        )
                    )
                )
                coordinate_counts.append(int(delta.size))
                belief_counts.append(belief_count)
                repeat_counts.append(repeat_count)

    return {
        "minimum_difference": float(minimum_difference),
        "bootstrap_samples": int(bootstrap_samples),
        "confidence_level": float(confidence_level),
        "pairs": total_pairs,
        "decisive_pairs": decisive_pairs,
        "reliable_pairs": reliable_pairs,
        "reliable_decisive_pairs": reliable_decisive_pairs,
        "reliable_decisive_rate": (
            reliable_decisive_pairs / decisive_pairs if decisive_pairs else 0.0
        ),
        "mean_bootstrap_se": float(np.mean(bootstrap_standard_errors)),
        "median_bootstrap_se": float(np.median(bootstrap_standard_errors)),
        "mean_confidence_width": float(np.mean(confidence_widths)),
        "mean_directional_probability": float(
            np.mean(directional_probabilities)
        ),
        "minimum_coordinates_per_pair": min(coordinate_counts),
        "maximum_coordinates_per_pair": max(coordinate_counts),
        "minimum_belief_samples": min(belief_counts),
        "minimum_continuation_repeats": min(repeat_counts),
    }


def _paired_return_matrices(
    data: Mapping[str, np.ndarray],
):
    root_ids = np.asarray(data["root_id"], dtype=np.int64)
    candidates = np.asarray(data["candidate_index"], dtype=np.int64)
    samples = np.asarray(data["belief_sample"], dtype=np.int64)
    repeats = np.asarray(data["continuation_repeat"], dtype=np.int64)
    outcomes = np.asarray(data["target_outcome"], dtype=np.float64)
    if not (
        root_ids.shape
        == candidates.shape
        == samples.shape
        == repeats.shape
        == outcomes.shape
    ):
        raise ValueError("paired action-return columns have inconsistent shapes")
    for root_id in np.unique(root_ids):
        rows = np.flatnonzero(root_ids == root_id)
        candidate_ids = np.unique(candidates[rows])
        sample_ids = np.unique(samples[rows])
        repeat_ids = np.unique(repeats[rows])
        candidate_lookup = {
            int(value): index for index, value in enumerate(candidate_ids)
        }
        sample_lookup = {int(value): index for index, value in enumerate(sample_ids)}
        repeat_lookup = {int(value): index for index, value in enumerate(repeat_ids)}
        returns = np.full(
            (len(candidate_ids), len(sample_ids), len(repeat_ids)),
            np.nan,
            dtype=np.float64,
        )
        for row in rows:
            coordinate = (
                candidate_lookup[int(candidates[row])],
                sample_lookup[int(samples[row])],
                repeat_lookup[int(repeats[row])],
            )
            if np.isfinite(returns[coordinate]):
                raise ValueError("paired action-return coordinate is duplicated")
            returns[coordinate] = outcomes[row]
        if not np.all(np.isfinite(returns)):
            raise ValueError("paired action-return grid is incomplete")
        yield int(root_id), candidate_ids, returns
