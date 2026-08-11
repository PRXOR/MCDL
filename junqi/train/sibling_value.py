"""Within-root preference targets for public-belief value leaves."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..game.config import GameConfig
from .value_leaf import canonicalize_leaf_observations


def canonicalize_sibling_value_dataset(
    data: Mapping[str, np.ndarray],
    cfg: GameConfig,
    *,
    eagerness_alpha: float,
) -> dict[str, np.ndarray]:
    required = {
        "obs",
        "leaf_player",
        "root_sign",
        "target_utility",
        "target_outcome",
        "group_id",
        "game_id",
        "candidate_index",
    }
    missing = required.difference(data)
    if missing:
        raise ValueError(f"sibling value dataset is missing arrays: {sorted(missing)}")
    observations = np.asarray(data["obs"], dtype=np.float32)
    rows = len(observations)
    arrays = {
        "leaf_players": np.asarray(data["leaf_player"], dtype=np.int64),
        "root_signs": np.asarray(data["root_sign"], dtype=np.float32),
        "target_utilities": np.asarray(data["target_utility"], dtype=np.float32),
        "target_outcomes": np.asarray(data["target_outcome"], dtype=np.float32),
        "group_ids": np.asarray(data["group_id"], dtype=np.int64),
        "game_ids": np.asarray(data["game_id"], dtype=np.int64),
        "candidate_indices": np.asarray(data["candidate_index"], dtype=np.int64),
    }
    if rows == 0:
        raise ValueError("sibling value dataset must be non-empty")
    for name, values in arrays.items():
        if values.shape != (rows,):
            raise ValueError(f"sibling value {name} shape mismatch")
    if "leaky" in data and np.any(np.asarray(data["leaky"], dtype=bool)):
        raise ValueError("sibling value dataset is marked leaky")
    if not np.all(np.isin(arrays["root_signs"], (-1.0, 1.0))):
        raise ValueError("sibling value root sign must be -1 or 1")
    if not np.all(np.isin(arrays["target_outcomes"], (-1.0, 0.0, 1.0))):
        raise ValueError("sibling value outcome must be -1, 0, or 1")
    if not np.all(np.isfinite(arrays["target_utilities"])):
        raise ValueError("sibling value utilities must be finite")
    if np.any(np.abs(arrays["target_utilities"]) > 1.0 + 1.0e-6):
        raise ValueError("sibling value utilities must be bounded by one")

    for group_id in np.unique(arrays["group_ids"]):
        selected = arrays["group_ids"] == group_id
        if selected.sum() < 2:
            raise ValueError(f"sibling group {int(group_id)} has fewer than two rows")
        if len(np.unique(arrays["game_ids"][selected])) != 1:
            raise ValueError(f"sibling group {int(group_id)} crosses games")
        candidates = arrays["candidate_indices"][selected]
        if len(np.unique(candidates)) != len(candidates):
            raise ValueError(f"sibling group {int(group_id)} repeats a candidate")

    arrays["observations"] = canonicalize_leaf_observations(
        observations,
        arrays["leaf_players"],
        cfg,
        eagerness_alpha=eagerness_alpha,
    )
    return arrays


def audit_terminal_selfplay_sibling_dataset(
    data: Mapping[str, np.ndarray],
    cfg: GameConfig,
    *,
    eagerness_alpha: float,
) -> dict[str, float | int | str]:
    """Validate the benchmark-independent terminal self-play data contract."""
    required = {
        "root_obs",
        "root_legal_mask",
        "root_player",
        "candidate_action",
        "continuation_length",
        "continuation_repeat",
        "target_schema",
        "continuation_checkpoint",
        "continuation_policy_mode",
        "continuation_repeats",
        "proposal_source",
        "exploration_candidates",
        "terminal_tiebreak_scale",
        "rollout_horizon",
        "root_samples",
        "selection_contract",
        "generated_games",
        "requested_roots",
        "roots_collected",
        "root_collection_rate",
        "raw_rows",
        "raw_groups",
        "decisive_groups",
        "decisive_group_rate",
        "terminal_leaves",
        "raw_wins",
        "raw_losses",
        "raw_draws",
        "raw_draw_rate",
    }
    missing = required.difference(data)
    if missing:
        raise ValueError(
            f"terminal self-play sibling dataset is missing arrays: {sorted(missing)}"
        )
    arrays = canonicalize_sibling_value_dataset(
        data, cfg, eagerness_alpha=eagerness_alpha
    )
    rows = len(arrays["observations"])
    observation_size = arrays["observations"].shape[1]
    root_observations = np.asarray(data["root_obs"], dtype=np.float32)
    root_masks = np.asarray(data["root_legal_mask"], dtype=bool)
    root_players = np.asarray(data["root_player"], dtype=np.int64)
    candidate_actions = np.asarray(data["candidate_action"], dtype=np.int64)
    continuation_lengths = np.asarray(data["continuation_length"], dtype=np.int64)
    continuation_repeat = np.asarray(data["continuation_repeat"], dtype=np.int64)
    if root_observations.shape != (rows, observation_size):
        raise ValueError("terminal sibling root observation shape mismatch")
    if root_masks.shape != (rows, cfg.num_actions):
        raise ValueError("terminal sibling root legal-mask shape mismatch")
    for name, values in (
        ("root_player", root_players),
        ("candidate_action", candidate_actions),
        ("continuation_length", continuation_lengths),
        ("continuation_repeat", continuation_repeat),
    ):
        if values.shape != (rows,):
            raise ValueError(f"terminal sibling {name} shape mismatch")
    if not np.all(np.isfinite(root_observations)):
        raise ValueError("terminal sibling root observations are non-finite")
    if not np.all(np.isin(root_players, (0, 1))):
        raise ValueError("terminal sibling root player must be 0 or 1")
    if np.any((candidate_actions < 0) | (candidate_actions >= cfg.num_actions)):
        raise ValueError("terminal sibling candidate action is out of range")
    if not np.all(root_masks[np.arange(rows), candidate_actions]):
        raise ValueError("terminal sibling candidate action is illegal at its root")
    if np.any(continuation_lengths < 0):
        raise ValueError("terminal sibling continuation length is negative")

    def scalar(name: str):
        value = np.asarray(data[name])
        if value.shape != ():
            raise ValueError(f"terminal sibling metadata {name} must be scalar")
        return value.item()

    schema = str(scalar("target_schema"))
    if schema != "terminal_selfplay_policy_evaluation_v2":
        raise ValueError(f"unsupported terminal sibling target schema: {schema}")
    checkpoint = str(scalar("continuation_checkpoint"))
    if not checkpoint:
        raise ValueError("terminal sibling continuation checkpoint is empty")
    policy_mode = str(scalar("continuation_policy_mode"))
    if policy_mode not in {"continuous", "thresholded", "budgeted", "discrete"}:
        raise ValueError("terminal sibling continuation policy mode is invalid")
    if str(scalar("proposal_source")) != "policy_topk_plus_uniform_tail":
        raise ValueError("terminal sibling proposal source is not policy/exploration")
    repeats = int(scalar("continuation_repeats"))
    exploration = int(scalar("exploration_candidates"))
    if repeats <= 0 or exploration < 0:
        raise ValueError("terminal sibling repeat/exploration metadata is invalid")
    if np.any((continuation_repeat < 0) | (continuation_repeat >= repeats)):
        raise ValueError("terminal sibling continuation repeat is out of range")
    if int(scalar("rollout_horizon")) != 1:
        raise ValueError("terminal self-play targets require one root action before rollout")
    tiebreak = float(scalar("terminal_tiebreak_scale"))
    if abs(tiebreak) > 1.0e-8:
        raise ValueError("terminal self-play targets must use the exact game payoff")
    if not np.allclose(
        arrays["target_utilities"], arrays["target_outcomes"], atol=1.0e-7
    ):
        raise ValueError("terminal sibling utility differs from exact terminal outcome")
    expected_signs = np.where(
        arrays["leaf_players"] == root_players, 1.0, -1.0
    )
    if not np.array_equal(arrays["root_signs"], expected_signs):
        raise ValueError("terminal sibling root/leaf perspective sign is inconsistent")

    if str(scalar("selection_contract")) != "decisive_groups_only_v1":
        raise ValueError("terminal sibling selection contract is invalid")
    generated_games = int(scalar("generated_games"))
    requested_roots = int(scalar("requested_roots"))
    roots_collected = int(scalar("roots_collected"))
    root_samples = int(scalar("root_samples"))
    raw_rows = int(scalar("raw_rows"))
    raw_groups = int(scalar("raw_groups"))
    decisive_groups = int(scalar("decisive_groups"))
    terminal_leaves = int(scalar("terminal_leaves"))
    raw_wins = int(scalar("raw_wins"))
    raw_losses = int(scalar("raw_losses"))
    raw_draws = int(scalar("raw_draws"))
    if min(
        generated_games,
        requested_roots,
        roots_collected,
        root_samples,
        raw_rows,
        raw_groups,
        decisive_groups,
    ) <= 0:
        raise ValueError("terminal sibling coverage counts must be positive")
    if roots_collected > requested_roots:
        raise ValueError("terminal sibling collected more roots than requested")
    if raw_rows < rows or raw_groups < decisive_groups:
        raise ValueError("terminal sibling retained coverage exceeds raw coverage")
    if raw_groups != roots_collected * root_samples * repeats:
        raise ValueError("terminal sibling raw group count is inconsistent")
    if raw_wins < 0 or raw_losses < 0 or raw_draws < 0:
        raise ValueError("terminal sibling raw outcome counts are negative")
    if raw_wins + raw_losses + raw_draws != raw_rows:
        raise ValueError("terminal sibling raw outcome counts do not sum to raw rows")
    if terminal_leaves < 0 or terminal_leaves * repeats > raw_rows:
        raise ValueError("terminal sibling terminal-leaf count is inconsistent")
    expected_root_rate = roots_collected / requested_roots
    expected_decisive_rate = decisive_groups / raw_groups
    expected_raw_draw_rate = raw_draws / raw_rows
    for name, actual, expected in (
        ("root_collection_rate", float(scalar("root_collection_rate")), expected_root_rate),
        ("decisive_group_rate", float(scalar("decisive_group_rate")), expected_decisive_rate),
        ("raw_draw_rate", float(scalar("raw_draw_rate")), expected_raw_draw_rate),
    ):
        if not np.isfinite(actual) or not np.isclose(actual, expected, atol=1.0e-12):
            raise ValueError(f"terminal sibling {name} is inconsistent")

    group_sizes = []
    for group_id in np.unique(arrays["group_ids"]):
        selected = np.flatnonzero(arrays["group_ids"] == group_id)
        group_sizes.append(len(selected))
        first = int(selected[0])
        if not np.all(root_players[selected] == root_players[first]):
            raise ValueError("terminal sibling group changes root player")
        if not np.all(root_masks[selected] == root_masks[first]):
            raise ValueError("terminal sibling group changes root legal mask")
        if not np.all(root_observations[selected] == root_observations[first]):
            raise ValueError("terminal sibling group changes root observation")
        if not np.all(continuation_repeat[selected] == continuation_repeat[first]):
            raise ValueError("terminal sibling group mixes continuation repeats")
        if np.ptp(arrays["target_utilities"][selected]) <= 1.0e-3:
            raise ValueError("terminal sibling dataset retained a non-decisive group")

    outcomes = arrays["target_outcomes"]
    if decisive_groups != len(group_sizes):
        raise ValueError("terminal sibling decisive-group count is inconsistent")

    return {
        "format": "terminal-selfplay-sibling-audit-v2",
        "status": "accepted",
        "target_schema": schema,
        "continuation_policy_mode": policy_mode,
        "rows": rows,
        "games": int(len(np.unique(arrays["game_ids"]))),
        "groups": int(len(group_sizes)),
        "mean_candidates_per_group": float(np.mean(group_sizes)),
        "wins": int(np.sum(outcomes > 0.0)),
        "losses": int(np.sum(outcomes < 0.0)),
        "draws": int(np.sum(outcomes == 0.0)),
        "draw_rate": float(np.mean(outcomes == 0.0)),
        "mean_continuation_length": float(np.mean(continuation_lengths)),
        "continuation_repeats": repeats,
        "exploration_candidates": exploration,
        "generated_games": generated_games,
        "requested_roots": requested_roots,
        "roots_collected": roots_collected,
        "root_collection_rate": expected_root_rate,
        "raw_rows": raw_rows,
        "raw_groups": raw_groups,
        "decisive_groups": decisive_groups,
        "decisive_group_rate": expected_decisive_rate,
        "terminal_leaves": terminal_leaves,
        "raw_wins": raw_wins,
        "raw_losses": raw_losses,
        "raw_draws": raw_draws,
        "raw_draw_rate": expected_raw_draw_rate,
    }


def audit_terminal_selfplay_action_return_dataset(
    data: Mapping[str, np.ndarray],
    cfg: GameConfig,
    *,
    eagerness_alpha: float,
) -> dict[str, float | int | str]:
    """Validate complete rollout coverage for public-root action returns."""
    required = {
        "root_obs",
        "root_legal_mask",
        "root_player",
        "candidate_action",
        "continuation_length",
        "continuation_repeat",
        "root_id",
        "root_move_id",
        "belief_sample",
        "target_schema",
        "continuation_checkpoint",
        "continuation_policy_mode",
        "continuation_repeats",
        "proposal_source",
        "exploration_candidates",
        "terminal_tiebreak_scale",
        "rollout_horizon",
        "root_samples",
        "selection_contract",
        "generated_games",
        "requested_roots",
        "roots_collected",
        "root_collection_rate",
        "raw_rows",
        "raw_groups",
        "decisive_groups",
        "retained_groups",
        "decisive_group_rate",
        "terminal_leaves",
        "raw_wins",
        "raw_losses",
        "raw_draws",
        "raw_draw_rate",
    }
    missing = required.difference(data)
    if missing:
        raise ValueError(
            "terminal action-return dataset is missing arrays: "
            f"{sorted(missing)}"
        )
    arrays = canonicalize_sibling_value_dataset(
        data, cfg, eagerness_alpha=eagerness_alpha
    )
    rows = len(arrays["observations"])
    observation_size = arrays["observations"].shape[1]
    root_observations = np.asarray(data["root_obs"], dtype=np.float32)
    root_masks = np.asarray(data["root_legal_mask"], dtype=bool)
    root_players = np.asarray(data["root_player"], dtype=np.int64)
    candidate_actions = np.asarray(data["candidate_action"], dtype=np.int64)
    continuation_lengths = np.asarray(data["continuation_length"], dtype=np.int64)
    continuation_repeat = np.asarray(data["continuation_repeat"], dtype=np.int64)
    root_ids = np.asarray(data["root_id"], dtype=np.int64)
    root_move_ids = np.asarray(data["root_move_id"], dtype=np.int64)
    belief_samples = np.asarray(data["belief_sample"], dtype=np.int64)
    if root_observations.shape != (rows, observation_size):
        raise ValueError("terminal action-return root observation shape mismatch")
    if root_masks.shape != (rows, cfg.num_actions):
        raise ValueError("terminal action-return root legal-mask shape mismatch")
    for name, values in (
        ("root_player", root_players),
        ("candidate_action", candidate_actions),
        ("continuation_length", continuation_lengths),
        ("continuation_repeat", continuation_repeat),
        ("root_id", root_ids),
        ("root_move_id", root_move_ids),
        ("belief_sample", belief_samples),
    ):
        if values.shape != (rows,):
            raise ValueError(f"terminal action-return {name} shape mismatch")
    if not np.all(np.isfinite(root_observations)):
        raise ValueError("terminal action-return root observations are non-finite")
    if not np.all(np.isin(root_players, (0, 1))):
        raise ValueError("terminal action-return root player must be 0 or 1")
    if np.any((candidate_actions < 0) | (candidate_actions >= cfg.num_actions)):
        raise ValueError("terminal action-return candidate action is out of range")
    if not np.all(root_masks[np.arange(rows), candidate_actions]):
        raise ValueError("terminal action-return candidate action is illegal")
    if np.any(continuation_lengths < 0) or np.any(root_move_ids < 0):
        raise ValueError("terminal action-return move length is negative")

    def scalar(name: str):
        value = np.asarray(data[name])
        if value.shape != ():
            raise ValueError(f"terminal action-return metadata {name} must be scalar")
        return value.item()

    schema = str(scalar("target_schema"))
    if schema != "terminal_selfplay_public_belief_action_return_v1":
        raise ValueError(f"unsupported terminal action-return schema: {schema}")
    if str(scalar("selection_contract")) != "all_groups_public_root_v1":
        raise ValueError("terminal action-return selection contract is invalid")
    if str(scalar("proposal_source")) != "policy_topk_plus_uniform_tail":
        raise ValueError("terminal action-return proposal source is invalid")
    checkpoint = str(scalar("continuation_checkpoint"))
    if not checkpoint:
        raise ValueError("terminal action-return continuation checkpoint is empty")
    policy_mode = str(scalar("continuation_policy_mode"))
    if policy_mode not in {"continuous", "thresholded", "budgeted", "discrete"}:
        raise ValueError("terminal action-return policy mode is invalid")
    if int(scalar("rollout_horizon")) != 1:
        raise ValueError("terminal action returns require one root action")
    if abs(float(scalar("terminal_tiebreak_scale"))) > 1.0e-8:
        raise ValueError("terminal action returns must use exact payoff")
    if not np.allclose(
        arrays["target_utilities"], arrays["target_outcomes"], atol=1.0e-7
    ):
        raise ValueError("terminal action-return utility is not exact outcome")
    expected_signs = np.where(
        arrays["leaf_players"] == root_players, 1.0, -1.0
    )
    if not np.array_equal(arrays["root_signs"], expected_signs):
        raise ValueError("terminal action-return perspective sign is inconsistent")

    repeats = int(scalar("continuation_repeats"))
    root_samples = int(scalar("root_samples"))
    generated_games = int(scalar("generated_games"))
    requested_roots = int(scalar("requested_roots"))
    roots_collected = int(scalar("roots_collected"))
    raw_rows = int(scalar("raw_rows"))
    raw_groups = int(scalar("raw_groups"))
    retained_groups = int(scalar("retained_groups"))
    decisive_groups = int(scalar("decisive_groups"))
    terminal_leaves = int(scalar("terminal_leaves"))
    if min(
        repeats,
        root_samples,
        generated_games,
        requested_roots,
        roots_collected,
        raw_rows,
        raw_groups,
        retained_groups,
    ) <= 0:
        raise ValueError("terminal action-return coverage counts must be positive")
    if rows != raw_rows or retained_groups != raw_groups:
        raise ValueError("terminal action-return data did not retain every raw row/group")
    if roots_collected > requested_roots:
        raise ValueError("terminal action-return collected too many roots")
    if raw_groups != roots_collected * root_samples * repeats:
        raise ValueError("terminal action-return raw group count is inconsistent")
    if len(np.unique(root_ids)) != roots_collected:
        raise ValueError("terminal action-return root count is inconsistent")
    if np.any((belief_samples < 0) | (belief_samples >= root_samples)):
        raise ValueError("terminal action-return belief sample is out of range")
    if np.any((continuation_repeat < 0) | (continuation_repeat >= repeats)):
        raise ValueError("terminal action-return repeat is out of range")

    computed_decisive = 0
    for group_id in np.unique(arrays["group_ids"]):
        selected = np.flatnonzero(arrays["group_ids"] == group_id)
        if np.ptp(arrays["target_utilities"][selected]) > 1.0e-3:
            computed_decisive += 1
        if len(np.unique(root_ids[selected])) != 1:
            raise ValueError("terminal action-return group crosses public roots")
        if len(np.unique(belief_samples[selected])) != 1:
            raise ValueError("terminal action-return group crosses belief samples")
        if len(np.unique(continuation_repeat[selected])) != 1:
            raise ValueError("terminal action-return group crosses repeats")

    for root_id in np.unique(root_ids):
        selected = np.flatnonzero(root_ids == root_id)
        first = int(selected[0])
        for values, name in (
            (root_players, "player"),
            (arrays["game_ids"], "game"),
            (root_move_ids, "move"),
        ):
            if len(np.unique(values[selected])) != 1:
                raise ValueError(f"terminal action-return root changes {name}")
        if not np.all(root_observations[selected] == root_observations[first]):
            raise ValueError("terminal action-return root observation changes")
        if not np.all(root_masks[selected] == root_masks[first]):
            raise ValueError("terminal action-return root legal mask changes")
        candidate_indices = arrays["candidate_indices"][selected]
        unique_candidates = np.unique(candidate_indices)
        if not np.array_equal(
            unique_candidates, np.arange(len(unique_candidates), dtype=np.int64)
        ):
            raise ValueError("terminal action-return candidate indices are not dense")
        for candidate_index in unique_candidates:
            candidate_rows = selected[candidate_indices == candidate_index]
            if len(candidate_rows) != root_samples * repeats:
                raise ValueError("terminal action-return candidate coverage is incomplete")
            if len(np.unique(candidate_actions[candidate_rows])) != 1:
                raise ValueError("terminal action-return candidate action changes")
        observed_pairs = np.unique(
            np.stack(
                [belief_samples[selected], continuation_repeat[selected]], axis=1
            ),
            axis=0,
        )
        if len(observed_pairs) != root_samples * repeats:
            raise ValueError("terminal action-return sample/repeat coverage is incomplete")

    outcomes = arrays["target_outcomes"]
    raw_wins = int(scalar("raw_wins"))
    raw_losses = int(scalar("raw_losses"))
    raw_draws = int(scalar("raw_draws"))
    if (raw_wins, raw_losses, raw_draws) != (
        int(np.sum(outcomes > 0.0)),
        int(np.sum(outcomes < 0.0)),
        int(np.sum(outcomes == 0.0)),
    ):
        raise ValueError("terminal action-return raw outcome counts are inconsistent")
    expected_root_rate = roots_collected / requested_roots
    expected_decisive_rate = decisive_groups / raw_groups
    expected_draw_rate = raw_draws / raw_rows
    for name, actual, expected in (
        ("root_collection_rate", float(scalar("root_collection_rate")), expected_root_rate),
        ("decisive_group_rate", float(scalar("decisive_group_rate")), expected_decisive_rate),
        ("raw_draw_rate", float(scalar("raw_draw_rate")), expected_draw_rate),
    ):
        if not np.isfinite(actual) or not np.isclose(actual, expected, atol=1.0e-12):
            raise ValueError(f"terminal action-return {name} is inconsistent")
    if decisive_groups != computed_decisive:
        raise ValueError("terminal action-return decisive-group count is inconsistent")
    if terminal_leaves < 0 or terminal_leaves * repeats > raw_rows:
        raise ValueError("terminal action-return terminal-leaf count is inconsistent")

    return {
        "format": "terminal-selfplay-public-belief-action-return-audit-v1",
        "status": "accepted",
        "target_schema": schema,
        "continuation_policy_mode": policy_mode,
        "rows": rows,
        "generated_games": generated_games,
        "games": int(len(np.unique(arrays["game_ids"]))),
        "requested_roots": requested_roots,
        "roots_collected": roots_collected,
        "root_collection_rate": expected_root_rate,
        "raw_groups": raw_groups,
        "decisive_groups": decisive_groups,
        "decisive_group_rate": expected_decisive_rate,
        "root_samples": root_samples,
        "continuation_repeats": repeats,
        "rollouts_per_action": root_samples * repeats,
        "exploration_candidates": int(scalar("exploration_candidates")),
        "terminal_leaves": terminal_leaves,
        "wins": raw_wins,
        "losses": raw_losses,
        "draws": raw_draws,
        "draw_rate": expected_draw_rate,
        "mean_continuation_length": float(np.mean(continuation_lengths)),
    }


def build_sibling_pairs(
    group_ids: np.ndarray,
    utilities: np.ndarray,
    *,
    minimum_difference: float = 1.0e-3,
) -> dict[str, np.ndarray]:
    """Build decisive preferred/rejected pairs with equal total group mass."""
    if minimum_difference < 0.0:
        raise ValueError("minimum sibling difference cannot be negative")
    group_ids = np.asarray(group_ids, dtype=np.int64)
    utilities = np.asarray(utilities, dtype=np.float64)
    if group_ids.shape != utilities.shape or group_ids.ndim != 1:
        raise ValueError("sibling pair arrays must be matching vectors")
    preferred: list[int] = []
    rejected: list[int] = []
    weights: list[float] = []
    pair_groups: list[int] = []
    for group_id in np.unique(group_ids):
        rows = np.flatnonzero(group_ids == group_id)
        group_pairs: list[tuple[int, int, float]] = []
        for left_offset, left in enumerate(rows[:-1]):
            for right in rows[left_offset + 1 :]:
                difference = float(utilities[left] - utilities[right])
                if abs(difference) + 1.0e-12 < minimum_difference:
                    continue
                if difference > 0.0:
                    group_pairs.append((int(left), int(right), abs(difference)))
                else:
                    group_pairs.append((int(right), int(left), abs(difference)))
        total = sum(pair[2] for pair in group_pairs)
        for better, worse, weight in group_pairs:
            preferred.append(better)
            rejected.append(worse)
            weights.append(weight / total)
            pair_groups.append(int(group_id))
    if not preferred:
        raise ValueError("sibling value dataset contains no decisive pairs")
    weights_array = np.asarray(weights, dtype=np.float32)
    weights_array /= weights_array.mean()
    return {
        "preferred": np.asarray(preferred, dtype=np.int64),
        "rejected": np.asarray(rejected, dtype=np.int64),
        "weights": weights_array,
        "group_ids": np.asarray(pair_groups, dtype=np.int64),
    }


def sibling_pair_metrics(
    predictions: np.ndarray,
    pairs: Mapping[str, np.ndarray],
    pair_indices: np.ndarray,
    *,
    temperature: float,
) -> dict[str, float]:
    if temperature <= 0.0:
        raise ValueError("pair temperature must be positive")
    predictions = np.asarray(predictions, dtype=np.float64)
    pair_indices = np.asarray(pair_indices, dtype=np.int64)
    preferred = np.asarray(pairs["preferred"], dtype=np.int64)[pair_indices]
    rejected = np.asarray(pairs["rejected"], dtype=np.int64)[pair_indices]
    weights = np.asarray(pairs["weights"], dtype=np.float64)[pair_indices]
    margins = predictions[preferred] - predictions[rejected]
    normalizer = float(weights.sum())
    if len(margins) == 0 or normalizer <= 0.0:
        raise ValueError("pair metrics require positive weighted pairs")
    logistic = np.logaddexp(0.0, -margins / temperature)
    return {
        "pair_loss": float(np.sum(weights * logistic) / normalizer),
        "pair_accuracy": float(np.sum(weights * (margins > 0.0)) / normalizer),
        "mean_margin": float(np.sum(weights * margins) / normalizer),
        "pairs": float(len(margins)),
    }


def game_balanced_pair_comparison(
    candidate_predictions: np.ndarray,
    baseline_predictions: np.ndarray,
    pairs: Mapping[str, np.ndarray],
    pair_game_ids: np.ndarray,
    *,
    temperature: float,
    bootstrap_samples: int = 2_000,
    seed: int = 0,
) -> dict[str, float | int]:
    """Compare two rankers with games, rather than pairs, as sampling units."""
    pair_game_ids = np.asarray(pair_game_ids, dtype=np.int64)
    pair_count = len(np.asarray(pairs["preferred"]))
    if pair_game_ids.shape != (pair_count,):
        raise ValueError("pair game ids must contain one id per sibling pair")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    unique_games = np.unique(pair_game_ids)
    if len(unique_games) < 2:
        raise ValueError("game-balanced comparison requires at least two games")
    candidate_accuracy = []
    baseline_accuracy = []
    candidate_loss = []
    baseline_loss = []
    for game_id in unique_games:
        selected = np.flatnonzero(pair_game_ids == game_id)
        candidate = sibling_pair_metrics(
            candidate_predictions,
            pairs,
            selected,
            temperature=temperature,
        )
        baseline = sibling_pair_metrics(
            baseline_predictions,
            pairs,
            selected,
            temperature=temperature,
        )
        candidate_accuracy.append(candidate["pair_accuracy"])
        baseline_accuracy.append(baseline["pair_accuracy"])
        candidate_loss.append(candidate["pair_loss"])
        baseline_loss.append(baseline["pair_loss"])
    candidate_accuracy_array = np.asarray(candidate_accuracy, dtype=np.float64)
    baseline_accuracy_array = np.asarray(baseline_accuracy, dtype=np.float64)
    candidate_loss_array = np.asarray(candidate_loss, dtype=np.float64)
    baseline_loss_array = np.asarray(baseline_loss, dtype=np.float64)
    accuracy_gain = candidate_accuracy_array - baseline_accuracy_array
    loss_gain = baseline_loss_array - candidate_loss_array
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0, len(unique_games), size=(bootstrap_samples, len(unique_games))
    )
    boot_accuracy = accuracy_gain[draws].mean(axis=1)
    boot_loss = loss_gain[draws].mean(axis=1)
    return {
        "games": int(len(unique_games)),
        "candidate_pair_accuracy": float(candidate_accuracy_array.mean()),
        "baseline_pair_accuracy": float(baseline_accuracy_array.mean()),
        "pair_accuracy_gain": float(accuracy_gain.mean()),
        "pair_accuracy_gain_ci90_low": float(np.quantile(boot_accuracy, 0.05)),
        "pair_accuracy_gain_ci90_high": float(np.quantile(boot_accuracy, 0.95)),
        "candidate_pair_loss": float(candidate_loss_array.mean()),
        "baseline_pair_loss": float(baseline_loss_array.mean()),
        "pair_loss_gain": float(loss_gain.mean()),
        "pair_loss_gain_ci90_low": float(np.quantile(boot_loss, 0.05)),
        "pair_loss_gain_ci90_high": float(np.quantile(boot_loss, 0.95)),
        "bootstrap_samples": int(bootstrap_samples),
    }
