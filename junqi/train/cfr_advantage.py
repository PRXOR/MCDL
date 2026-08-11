"""Datasets and losses for amortizing sampled-CFR action advantages."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..game import encoding
from ..game.config import GameConfig


def resolve_cfr_dataset_paths(inputs: list[str] | tuple[str, ...]) -> list[Path]:
    """Expand NPZ files, directories, globs, and CFR shard manifests."""
    resolved: list[Path] = []
    for raw_input in inputs:
        matches = sorted(glob.glob(str(raw_input)))
        candidates = [Path(match) for match in matches] if matches else [Path(raw_input)]
        for candidate in candidates:
            candidate = candidate.expanduser().resolve()
            if candidate.is_dir():
                shard_paths = sorted(candidate.glob("*.npz"))
                if not shard_paths:
                    raise ValueError(f"CFR dataset directory has no NPZ shards: {candidate}")
                resolved.extend(path.resolve() for path in shard_paths)
                continue
            if candidate.suffix.lower() == ".json":
                manifest = json.loads(candidate.read_text(encoding="utf-8"))
                if manifest.get("format") != "public-belief-cfr-shards-v1":
                    raise ValueError(f"unsupported CFR dataset manifest: {candidate}")
                shards = manifest.get("shards")
                if not isinstance(shards, list) or not shards:
                    raise ValueError(f"CFR dataset manifest has no shards: {candidate}")
                for entry in shards:
                    path_value = entry.get("path") if isinstance(entry, dict) else entry
                    if not isinstance(path_value, str) or not path_value:
                        raise ValueError(f"invalid CFR shard entry in {candidate}")
                    shard_path = Path(path_value)
                    if not shard_path.is_absolute():
                        shard_path = candidate.parent / shard_path
                    resolved.append(shard_path.resolve())
                continue
            if candidate.suffix.lower() != ".npz" or not candidate.is_file():
                raise ValueError(f"CFR dataset input does not exist: {candidate}")
            resolved.append(candidate)
    unique = list(dict.fromkeys(resolved))
    missing = [str(path) for path in unique if not path.is_file()]
    if missing:
        raise ValueError(f"CFR dataset shards do not exist: {missing}")
    if not unique:
        raise ValueError("no CFR dataset shards were resolved")
    return unique


def audit_instantaneous_regret_dataset(
    data,
    *,
    residual_tolerance: float = 1.0e-5,
) -> dict[str, object]:
    """Validate one non-leaky instantaneous-regret training shard."""
    if residual_tolerance <= 0.0:
        raise ValueError("external regret residual tolerance must be positive")
    keys = set(data.files if hasattr(data, "files") else data)
    required = {
        "action_mask",
        "game_id",
        "winner",
        "sample_weight",
        "topk_actions",
        "topk_scores",
        "cfr_actions",
        "cfr_cumulative_regrets",
        "cfr_instantaneous_regrets",
        "cfr_iteration",
        "cfr_chance_sampling_reach",
        "cfr_opponent_sampling_reach",
        "cfr_is_external",
        "cfr_player_role",
        "cfr_depth",
        "leaky",
    }
    missing = required.difference(keys)
    if missing:
        raise ValueError(f"external regret dataset is missing {sorted(missing)}")
    regret_target = (
        str(np.asarray(data["regret_target"]).item())
        if "regret_target" in keys
        else "external"
    )
    if regret_target not in {"external", "synchronous"}:
        raise ValueError(f"unexpected instantaneous regret metadata: {regret_target}")
    expected_mode = {
        "external": "cfr_external_sampling_instantaneous_regret",
        "synchronous": "cfr_synchronous_instantaneous_regret",
    }[regret_target]
    if "target_mode" in keys:
        target_mode = str(np.asarray(data["target_mode"]).item())
        if target_mode != expected_mode:
            raise ValueError(f"unexpected instantaneous regret target mode: {target_mode}")
    instantaneous_schema = (
        str(np.asarray(data["instantaneous_regret_schema"]).item())
        if "instantaneous_regret_schema" in keys
        else None
    )
    if regret_target == "synchronous" and instantaneous_schema not in {
        None,
        "synchronous_full_traversal_preupdate_v1",
        "synchronous_consensus_preupdate_v2",
    }:
        raise ValueError("unexpected synchronous regret schema")

    actions = np.asarray(data["cfr_actions"], dtype=np.int64)
    if actions.ndim != 2 or len(actions) == 0:
        raise ValueError("external regret actions must be a non-empty matrix")
    rows, width = actions.shape
    candidate_mask = actions >= 0
    if bool((candidate_mask.sum(axis=1) < 1).any()):
        raise ValueError("every external regret row needs a candidate action")
    for row_actions in actions:
        valid_actions = row_actions[row_actions >= 0]
        if len(np.unique(valid_actions)) != len(valid_actions):
            raise ValueError("external regret row contains duplicate actions")

    legal = np.asarray(data["action_mask"], dtype=bool)
    if legal.ndim != 2 or legal.shape[0] != rows:
        raise ValueError("external regret legal masks have the wrong shape")
    safe_actions = np.where(candidate_mask, actions, 0)
    if bool((safe_actions >= legal.shape[1]).any()):
        raise ValueError("external regret action is outside the action space")
    selected_legal = np.take_along_axis(legal, safe_actions, axis=1)
    if bool((candidate_mask & ~selected_legal).any()):
        raise ValueError("external regret dataset contains an illegal action")

    instantaneous = np.asarray(
        data["cfr_instantaneous_regrets"], dtype=np.float64
    )
    cumulative = np.asarray(data["cfr_cumulative_regrets"], dtype=np.float64)
    if instantaneous.shape != actions.shape or cumulative.shape != actions.shape:
        raise ValueError("external regret targets have the wrong shape")
    if not bool(np.isfinite(instantaneous[candidate_mask]).all()):
        raise ValueError("external regret candidates need finite labels")
    if not bool(np.isnan(instantaneous[~candidate_mask]).all()):
        raise ValueError("external regret padding must be NaN")
    if not bool(np.isnan(cumulative).all()):
        raise ValueError("external regret shards must not mix cumulative targets")

    top_actions = np.asarray(data["topk_actions"], dtype=np.int64)
    top_scores = np.asarray(data["topk_scores"], dtype=np.float64)
    if top_actions.shape != (rows, width) or top_scores.shape != (rows, width):
        raise ValueError("external regret strategy arrays have the wrong shape")
    strategy_support = top_actions >= 0
    if not bool(np.isfinite(top_scores[strategy_support]).all()):
        raise ValueError("external regret strategy support needs finite log scores")
    if not bool(np.isneginf(top_scores[~strategy_support]).all()):
        raise ValueError("external regret strategy padding must be -inf")
    strategy = np.zeros((rows, width), dtype=np.float64)
    for row in range(rows):
        support_actions = top_actions[row, strategy_support[row]]
        if len(np.unique(support_actions)) != len(support_actions):
            raise ValueError("external regret strategy contains duplicate actions")
        for support_column in np.flatnonzero(strategy_support[row]):
            matches = np.flatnonzero(actions[row] == top_actions[row, support_column])
            if len(matches) != 1:
                raise ValueError("external regret strategy action is not a candidate")
            strategy[row, matches[0]] = np.exp(top_scores[row, support_column])
    strategy_totals = strategy.sum(axis=1)
    if not bool(np.allclose(strategy_totals, 1.0, atol=2.0e-6, rtol=2.0e-6)):
        raise ValueError("external regret strategy probabilities do not sum to one")
    finite_instantaneous = np.where(candidate_mask, instantaneous, 0.0)
    residual = np.abs((strategy * finite_instantaneous).sum(axis=1))
    max_residual = float(residual.max())
    if max_residual > residual_tolerance:
        raise ValueError(
            "external regret labels violate the strategy-weighted zero residual: "
            f"{max_residual:.6g}"
        )

    has_preupdate_regrets = "cfr_preupdate_cumulative_regrets" in keys
    preupdate_strategy_residual = None
    current_to_target_update_kl = None
    if has_preupdate_regrets:
        preupdate = np.asarray(
            data["cfr_preupdate_cumulative_regrets"], dtype=np.float64
        )
        if preupdate.shape != actions.shape:
            raise ValueError("pre-update cumulative regrets have the wrong shape")
        if not bool(np.isfinite(preupdate[candidate_mask]).all()) or bool(
            (preupdate[candidate_mask] < -1.0e-7).any()
        ):
            raise ValueError("pre-update cumulative regrets must be finite and non-negative")
        if not bool(np.isnan(preupdate[~candidate_mask]).all()):
            raise ValueError("pre-update cumulative regret padding must be NaN")
        safe_preupdate = np.where(candidate_mask, np.maximum(preupdate, 0.0), 0.0)
        preupdate_total = safe_preupdate.sum(axis=1, keepdims=True)
        uniform = candidate_mask / candidate_mask.sum(axis=1, keepdims=True)
        expected_strategy = np.where(
            preupdate_total > 1.0e-12,
            safe_preupdate / np.maximum(preupdate_total, 1.0e-12),
            uniform,
        )
        preupdate_strategy_residual = float(
            np.max(np.abs(expected_strategy - strategy))
        )
        if preupdate_strategy_residual > 2.0e-6:
            raise ValueError(
                "recorded solver strategy does not match pre-update cumulative regrets: "
                f"{preupdate_strategy_residual:.6g}"
            )
        postupdate = np.maximum(
            safe_preupdate + finite_instantaneous, 0.0
        ) * candidate_mask
        postupdate_total = postupdate.sum(axis=1, keepdims=True)
        target_update_policy = np.where(
            postupdate_total > 1.0e-12,
            postupdate / np.maximum(postupdate_total, 1.0e-12),
            uniform,
        )
        update_kl = (
            target_update_policy
            * (
                np.log(np.maximum(target_update_policy, 1.0e-12))
                - np.log(np.maximum(strategy, 1.0e-12))
            )
        ).sum(axis=1)
        current_to_target_update_kl = float(np.mean(update_kl))
        if regret_target == "external":
            if "external_regret_schema" in keys and str(
                np.asarray(data["external_regret_schema"]).item()
            ) != "preupdate_cumulative_v2":
                raise ValueError("unexpected pre-update external regret schema")
        elif instantaneous_schema not in {
            None,
            "synchronous_full_traversal_preupdate_v1",
            "synchronous_consensus_preupdate_v2",
        }:
            raise ValueError("unexpected synchronous regret schema")

    iterations = np.asarray(data["cfr_iteration"], dtype=np.int64)
    weights = np.asarray(data["sample_weight"], dtype=np.float64)
    chance_reach = np.asarray(
        data["cfr_chance_sampling_reach"], dtype=np.float64
    )
    opponent_reach = np.asarray(
        data["cfr_opponent_sampling_reach"], dtype=np.float64
    )
    external = np.asarray(data["cfr_is_external"], dtype=bool)
    roles = np.asarray(data["cfr_player_role"], dtype=np.int8)
    depths = np.asarray(data["cfr_depth"], dtype=np.int16)
    one_dimensional = (
        iterations,
        weights,
        chance_reach,
        opponent_reach,
        external,
        roles,
        depths,
    )
    if any(values.shape != (rows,) for values in one_dimensional):
        raise ValueError("external regret row metadata has the wrong shape")
    if bool((iterations < 1).any()) or not bool(np.allclose(weights, iterations)):
        raise ValueError("external regret iteration weights are inconsistent")
    if regret_target == "external" and not bool(external.all()):
        raise ValueError("external regret shard contains non-external rows")
    if regret_target == "synchronous" and bool(external.any()):
        raise ValueError("synchronous regret shard contains external rows")
    if bool(((roles != 0) & (roles != 1)).any()) or bool((depths < 0).any()):
        raise ValueError("external regret role or depth metadata is invalid")
    for name, reach in (
        ("chance", chance_reach),
        ("opponent", opponent_reach),
    ):
        if regret_target == "external":
            if not bool(np.isfinite(reach).all()) or bool(
                ((reach <= 0.0) | (reach > 1.0 + 1.0e-7)).any()
            ):
                raise ValueError(f"external regret {name} sampling reach is invalid")
        elif not bool(np.isnan(reach).all()):
            raise ValueError(
                f"synchronous regret must not report a sampled {name} reach"
            )
    leaky = np.asarray(data["leaky"], dtype=bool)
    if bool(leaky.any()):
        raise ValueError("external regret training refuses leaky rows")

    consensus_repeats = 1
    consensus_regret_std_mean = None
    consensus_regret_standard_error_mean = None
    consensus_signal_to_noise_median = None
    if instantaneous_schema == "synchronous_consensus_preupdate_v2":
        consensus_required = {
            "cfr_consensus_repeats",
            "cfr_instantaneous_regret_std",
            "cfr_is_root",
            "label_samples",
            "root_samples",
            "synchronous_regret_repeats",
        }
        consensus_missing = consensus_required.difference(keys)
        if consensus_missing:
            raise ValueError(
                "synchronous consensus dataset is missing "
                f"{sorted(consensus_missing)}"
            )
        consensus_repeats = int(
            np.asarray(data["synchronous_regret_repeats"]).item()
        )
        if consensus_repeats < 2:
            raise ValueError("synchronous consensus requires at least two repeats")
        row_repeats = np.asarray(data["cfr_consensus_repeats"], dtype=np.int64)
        if row_repeats.shape != (rows,) or not bool(
            (row_repeats == consensus_repeats).all()
        ):
            raise ValueError("synchronous consensus repeat metadata is inconsistent")
        root_rows = np.asarray(data["cfr_is_root"], dtype=bool)
        if root_rows.shape != (rows,) or not bool(root_rows.all()):
            raise ValueError("synchronous consensus v2 supports root rows only")
        if not bool((iterations == 1).all()) or not bool((roles == 0).all()) or not bool(
            (depths == 0).all()
        ):
            raise ValueError(
                "synchronous consensus v2 requires first-update root records"
            )
        dispersion = np.asarray(
            data["cfr_instantaneous_regret_std"], dtype=np.float64
        )
        if dispersion.shape != actions.shape:
            raise ValueError("synchronous consensus dispersion has the wrong shape")
        if not bool(np.isfinite(dispersion[candidate_mask]).all()) or bool(
            (dispersion[candidate_mask] < 0.0).any()
        ):
            raise ValueError(
                "synchronous consensus dispersion must be finite and non-negative"
            )
        if not bool(np.isnan(dispersion[~candidate_mask]).all()):
            raise ValueError("synchronous consensus dispersion padding must be NaN")
        root_samples = int(np.asarray(data["root_samples"]).item())
        label_samples = np.asarray(data["label_samples"], dtype=np.int64)
        if root_samples < 1 or label_samples.shape != (rows,) or not bool(
            (label_samples == root_samples * consensus_repeats).all()
        ):
            raise ValueError("synchronous consensus hidden-root counts are inconsistent")
        valid_dispersion = dispersion[candidate_mask]
        standard_error = valid_dispersion / np.sqrt(consensus_repeats)
        consensus_regret_std_mean = float(valid_dispersion.mean())
        consensus_regret_standard_error_mean = float(standard_error.mean())
        consensus_signal_to_noise_median = float(
            np.median(
                np.abs(instantaneous[candidate_mask])
                / np.maximum(standard_error, 1.0e-8)
            )
        )
    elif regret_target == "synchronous" and "synchronous_regret_repeats" in keys:
        if int(np.asarray(data["synchronous_regret_repeats"]).item()) != 1:
            raise ValueError("single-solve synchronous schema reports multiple repeats")

    game_ids = np.asarray(data["game_id"], dtype=np.int64)
    winners = np.asarray(data["winner"], dtype=np.int8)
    if game_ids.shape != (rows,) or winners.shape != (rows,):
        raise ValueError("external regret game metadata has the wrong shape")
    for game_id in np.unique(game_ids):
        if len(np.unique(winners[game_ids == game_id])) != 1:
            raise ValueError("external regret game has inconsistent winner labels")

    valid_targets = instantaneous[candidate_mask]
    positive = int((valid_targets > 1.0e-7).sum())
    negative = int((valid_targets < -1.0e-7).sum())
    zero = int(len(valid_targets) - positive - negative)
    role_counts = {
        str(role): int((roles == role).sum()) for role in np.unique(roles)
    }
    depth_counts = {
        str(depth): int((depths == depth).sum()) for depth in np.unique(depths)
    }
    return {
        "regret_target": regret_target,
        "instantaneous_regret_schema": instantaneous_schema,
        "rows": rows,
        "games": int(len(np.unique(game_ids))),
        "candidate_labels": int(len(valid_targets)),
        "positive_labels": positive,
        "negative_labels": negative,
        "zero_labels": zero,
        "role_counts": role_counts,
        "depth_counts": depth_counts,
        "iteration_min": int(iterations.min()),
        "iteration_max": int(iterations.max()),
        "chance_reach_min": (
            float(chance_reach.min()) if regret_target == "external" else None
        ),
        "chance_reach_max": (
            float(chance_reach.max()) if regret_target == "external" else None
        ),
        "opponent_reach_min": (
            float(opponent_reach.min()) if regret_target == "external" else None
        ),
        "opponent_reach_max": (
            float(opponent_reach.max()) if regret_target == "external" else None
        ),
        "positive_fraction": positive / len(valid_targets),
        "negative_fraction": negative / len(valid_targets),
        "zero_fraction": zero / len(valid_targets),
        "strategy_zero_action_fraction": float(
            (candidate_mask & (strategy <= 0.0)).sum() / candidate_mask.sum()
        ),
        "weighted_regret_residual_max": max_residual,
        "has_preupdate_cumulative_regrets": has_preupdate_regrets,
        "preupdate_strategy_residual_max": preupdate_strategy_residual,
        "current_to_target_update_kl": current_to_target_update_kl,
        "consensus_repeats": consensus_repeats,
        "consensus_regret_std_mean": consensus_regret_std_mean,
        "consensus_regret_standard_error_mean": (
            consensus_regret_standard_error_mean
        ),
        "consensus_signal_to_noise_median": consensus_signal_to_noise_median,
    }


def audit_external_regret_dataset(
    data,
    *,
    residual_tolerance: float = 1.0e-5,
) -> dict[str, object]:
    """Backward-compatible strict audit for external-sampling shards."""
    statistics = audit_instantaneous_regret_dataset(
        data, residual_tolerance=residual_tolerance
    )
    if statistics["regret_target"] != "external":
        raise ValueError("expected an external-sampling regret shard")
    return statistics


def canonicalize_cfr_advantage_dataset(
    data,
    cfg: GameConfig,
    *,
    eagerness_alpha: float,
) -> dict[str, np.ndarray]:
    if eagerness_alpha <= 0.0:
        raise ValueError("eagerness alpha must be positive")
    required = {
        "obs",
        "action_mask",
        "player",
        "game_id",
        "sample_weight",
        "cfr_actions",
        "cfr_action_values",
        "cfr_action_advantages",
        "cfr_cumulative_regrets",
    }
    missing = required.difference(data.files if hasattr(data, "files") else data)
    if missing:
        raise ValueError(f"CFR advantage dataset is missing {sorted(missing)}")
    observations = np.asarray(data["obs"], dtype=np.float32)
    legal_masks = np.asarray(data["action_mask"], dtype=bool)
    players = np.asarray(data["player"], dtype=np.int64)
    actions = np.asarray(data["cfr_actions"], dtype=np.int64)
    action_values = np.asarray(data["cfr_action_values"], dtype=np.float32)
    advantages = np.asarray(data["cfr_action_advantages"], dtype=np.float32)
    regrets = np.asarray(data["cfr_cumulative_regrets"], dtype=np.float32)
    instantaneous_regrets = (
        np.asarray(data["cfr_instantaneous_regrets"], dtype=np.float32)
        if "cfr_instantaneous_regrets" in data
        else np.full_like(regrets, np.nan)
    )
    preupdate_cumulative_regrets = (
        np.asarray(
            data["cfr_preupdate_cumulative_regrets"], dtype=np.float32
        )
        if "cfr_preupdate_cumulative_regrets" in data
        else np.full_like(regrets, np.nan)
    )
    solver_strategies = np.zeros_like(regrets, dtype=np.float32)
    solver_iterations = np.zeros(len(observations), dtype=np.int16)
    solver_iteration_fractions = np.zeros(len(observations), dtype=np.float32)
    rows = len(observations)
    if observations.shape != (rows, encoding.obs_size(cfg)):
        raise ValueError("CFR advantage observation shape mismatch")
    if legal_masks.shape != (rows, cfg.num_actions) or players.shape != (rows,):
        raise ValueError("CFR advantage state arrays have the wrong shape")
    if actions.ndim != 2 or not (
        actions.shape
        == action_values.shape
        == advantages.shape
        == regrets.shape
        == instantaneous_regrets.shape
        == preupdate_cumulative_regrets.shape
    ):
        raise ValueError("CFR advantage candidate arrays have the wrong shape")
    if "cfr_iteration" in data:
        solver_iterations = np.asarray(data["cfr_iteration"], dtype=np.int16)
        if solver_iterations.shape != (rows,) or np.any(solver_iterations < 0):
            raise ValueError("CFR solver iterations are invalid")
        iteration_horizon = (
            int(np.asarray(data["cfr_iterations"]).item())
            if "cfr_iterations" in data
            else int(solver_iterations.max(initial=0))
        )
        if iteration_horizon <= 0 or np.any(solver_iterations > iteration_horizon):
            raise ValueError("CFR solver iteration horizon is invalid")
        solver_iteration_fractions = (
            solver_iterations.astype(np.float32) / float(iteration_horizon)
        )
    if "topk_actions" in data or "topk_scores" in data:
        if "topk_actions" not in data or "topk_scores" not in data:
            raise ValueError("CFR solver strategy needs actions and log scores")
        strategy_actions = np.asarray(data["topk_actions"], dtype=np.int64)
        strategy_scores = np.asarray(data["topk_scores"], dtype=np.float32)
        if strategy_actions.shape != actions.shape or strategy_scores.shape != actions.shape:
            raise ValueError("CFR solver strategy arrays have the wrong shape")
        strategy_support = strategy_actions >= 0
        if not np.all(np.isfinite(strategy_scores[strategy_support])) or not np.all(
            np.isneginf(strategy_scores[~strategy_support])
        ):
            raise ValueError("CFR solver strategy log scores are invalid")
        for row in range(rows):
            for column in np.flatnonzero(strategy_support[row]):
                matches = np.flatnonzero(actions[row] == strategy_actions[row, column])
                if len(matches) != 1:
                    raise ValueError("CFR solver strategy action is not a candidate")
                solver_strategies[row, matches[0]] = np.exp(
                    strategy_scores[row, column]
                )
        if not np.allclose(
            solver_strategies.sum(axis=1), 1.0, atol=2.0e-6, rtol=2.0e-6
        ):
            raise ValueError("CFR solver strategy probabilities do not sum to one")
    if "leaky" in data and bool(np.asarray(data["leaky"], dtype=bool).any()):
        raise ValueError("CFR advantage training refuses leaky rows")

    canonical_observations = np.empty_like(observations)
    canonical_legal = np.empty_like(legal_masks)
    canonical_actions = np.full_like(actions, -1)
    candidate_mask = actions >= 0
    for row in range(rows):
        player = int(players[row])
        observation = observations[row].copy()
        if cfg.belief_version >= 4:
            planes = observation.reshape(encoding.obs_shape(cfg))
            progress_plane = encoding.no_combat_progress_plane(cfg)
            ratio = np.clip(planes[progress_plane], 0.0, 1.0)
            planes[progress_plane] = 1.0 - np.power(
                1.0 - ratio, eagerness_alpha
            )
        canonical_observations[row] = encoding.canonicalize_observation(
            observation, cfg, player
        )
        canonical_legal[row] = encoding.canonicalize_mask(
            legal_masks[row], cfg, player
        )
        for column in np.flatnonzero(candidate_mask[row]):
            action = encoding.canonicalize_action(
                int(actions[row, column]), cfg, player
            )
            if not canonical_legal[row, action]:
                raise ValueError("CFR advantage dataset contains an illegal action")
            canonical_actions[row, column] = action

    for name, values in (("action values", action_values), ("advantages", advantages)):
        if not np.all(np.isnan(values[~candidate_mask])):
            raise ValueError(f"CFR {name} padding must be NaN")
        finite = np.isfinite(values) & candidate_mask
        missing = np.isnan(values) & candidate_mask
        if np.any(finite.any(axis=1) & missing.any(axis=1)):
            raise ValueError(
                f"CFR {name} must be either fully labelled or fully missing per row"
            )
    labelled_targets = []
    for name, values in (
        ("cumulative regrets", regrets),
        ("instantaneous regrets", instantaneous_regrets),
    ):
        if not np.all(np.isnan(values[~candidate_mask])):
            raise ValueError(f"CFR {name} padding must be NaN")
        finite = np.isfinite(values) & candidate_mask
        missing = np.isnan(values) & candidate_mask
        if np.any(finite.any(axis=1) & missing.any(axis=1)):
            raise ValueError(
                f"CFR {name} must be either fully labelled or fully missing per row"
            )
        labelled_targets.append(finite.any(axis=1))
    if np.any(~(labelled_targets[0] | labelled_targets[1])):
        raise ValueError("every CFR row needs a cumulative or instantaneous regret target")
    if np.any(regrets[np.isfinite(regrets)] < -1.0e-7):
        raise ValueError("CFR cumulative regrets must be non-negative")
    if not np.all(np.isnan(preupdate_cumulative_regrets[~candidate_mask])):
        raise ValueError("CFR pre-update cumulative regret padding must be NaN")
    preupdate_finite = np.isfinite(preupdate_cumulative_regrets) & candidate_mask
    preupdate_missing = np.isnan(preupdate_cumulative_regrets) & candidate_mask
    if np.any(preupdate_finite.any(axis=1) & preupdate_missing.any(axis=1)):
        raise ValueError(
            "CFR pre-update cumulative regrets must be fully labelled per row"
        )
    if np.any(preupdate_cumulative_regrets[preupdate_finite] < -1.0e-7):
        raise ValueError("CFR pre-update cumulative regrets must be non-negative")
    weights = np.asarray(data["sample_weight"], dtype=np.float32)
    if weights.shape != (rows,) or np.any(weights < 0.0):
        raise ValueError("CFR advantage row weights are invalid")
    player_roles = np.full(rows, -1, dtype=np.int8)
    if "cfr_player_role" in data:
        player_roles = np.asarray(data["cfr_player_role"], dtype=np.int8)
        if player_roles.shape != (rows,) or np.any(
            (player_roles != 0) & (player_roles != 1)
        ):
            raise ValueError("CFR information-set player roles are invalid")
    return {
        "observations": canonical_observations,
        "legal_masks": canonical_legal,
        "players": players.astype(np.int8),
        "actions": canonical_actions,
        "candidate_mask": candidate_mask,
        "action_values": action_values,
        "advantages": advantages,
        "cumulative_regrets": regrets,
        "instantaneous_regrets": instantaneous_regrets,
        "solver_strategies": solver_strategies,
        "solver_iterations": solver_iterations,
        "solver_iteration_fractions": solver_iteration_fractions,
        "preupdate_cumulative_regrets": preupdate_cumulative_regrets,
        "sample_weights": weights,
        "game_ids": np.asarray(data["game_id"], dtype=np.int64),
        "player_roles": player_roles,
    }


def cfr_advantage_loss(
    scores: torch.Tensor,
    target_advantages: torch.Tensor,
    candidate_mask: torch.Tensor,
    row_weights: torch.Tensor,
    *,
    pairwise_coefficient: float,
    center_regression: bool = True,
    sign_coefficient: float = 0.0,
    regret_policy_coefficient: float = 0.0,
    regret_policy_temperature: float = 1.0,
    regret_policy_blend: float = 1.0,
    preupdate_cumulative_regrets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if scores.shape != target_advantages.shape or scores.shape != candidate_mask.shape:
        raise ValueError("CFR advantage tensors must share a shape")
    if row_weights.shape != (len(scores),) or min(
        pairwise_coefficient, sign_coefficient, regret_policy_coefficient
    ) < 0.0:
        raise ValueError("CFR advantage loss weights are invalid")
    if regret_policy_temperature <= 0.0 or not 0.0 <= regret_policy_blend <= 1.0:
        raise ValueError("CFR regret policy calibration is invalid")
    valid = candidate_mask.to(torch.bool)
    if bool((valid.sum(dim=-1) < 1).any()):
        raise ValueError("CFR advantage rows need at least one candidate")
    if preupdate_cumulative_regrets is not None:
        if preupdate_cumulative_regrets.shape != scores.shape:
            raise ValueError("pre-update cumulative regrets have the wrong shape")
        if bool(
            (
                valid
                & (
                    ~torch.isfinite(preupdate_cumulative_regrets)
                    | (preupdate_cumulative_regrets < 0.0)
                )
            ).any()
        ):
            raise ValueError("pre-update cumulative regrets are invalid")
    target = torch.where(valid, target_advantages, torch.zeros_like(target_advantages))
    count = valid.sum(dim=-1).clamp_min(1).to(scores.dtype)
    centered_scores = scores - (
        torch.where(valid, scores, torch.zeros_like(scores)).sum(dim=-1) / count
    ).unsqueeze(-1)
    centered_target = target - (target.sum(dim=-1) / count).unsqueeze(-1)
    regression_scores = centered_scores if center_regression else scores
    regression_target = centered_target if center_regression else target
    regression_per_row = (
        F.smooth_l1_loss(regression_scores, regression_target, reduction="none")
        * valid
    ).sum(dim=-1) / count

    target_margin = centered_target.unsqueeze(2) - centered_target.unsqueeze(1)
    ordered_pairs = (
        valid.unsqueeze(2)
        & valid.unsqueeze(1)
        & (target_margin > 1.0e-6)
    )
    pair_weight = target_margin.clamp_min(0.0) * ordered_pairs
    pair_weight_sum = pair_weight.sum(dim=(1, 2))
    eligible = pair_weight_sum > 0.0
    score_margin = centered_scores.unsqueeze(2) - centered_scores.unsqueeze(1)
    pairwise_per_row = (
        F.softplus(-score_margin) * pair_weight
    ).sum(dim=(1, 2)) / pair_weight_sum.clamp_min(1.0e-12)
    weights = row_weights.clamp_min(0.0)
    normalizer = weights.sum().clamp_min(1.0e-12)
    regression = (weights * regression_per_row).sum() / normalizer
    pair_weights = weights * eligible.to(weights.dtype)
    pair_normalizer = pair_weights.sum().clamp_min(1.0e-12)
    pairwise = (pair_weights * pairwise_per_row).sum() / pair_normalizer
    sign_loss = scores.new_zeros(())
    policy_loss = scores.new_zeros(())
    if not center_regression:
        positive_target = valid & (target > 1.0e-6)
        negative_target = valid & (target < -1.0e-6)
        positive_sign_loss = (
            F.softplus(-scores) * positive_target
        ).sum() / positive_target.sum().clamp_min(1)
        negative_sign_loss = (
            F.softplus(scores) * negative_target
        ).sum() / negative_target.sum().clamp_min(1)
        sign_loss = 0.5 * (positive_sign_loss + negative_sign_loss)

        uniform = valid.to(scores.dtype) / count.unsqueeze(-1)
        if preupdate_cumulative_regrets is None:
            target_positive = target.clamp_min(0.0) * valid
            target_total = target_positive.sum(dim=-1, keepdim=True)
            target_policy = torch.where(
                target_total > 1.0e-12,
                target_positive / target_total.clamp_min(1.0e-12),
                uniform,
            )
            policy_logits = scores / float(regret_policy_temperature)
            policy_logits = policy_logits.masked_fill(
                ~valid, torch.finfo(policy_logits.dtype).min
            )
            predicted_training_policy = torch.softmax(policy_logits, dim=-1)
        else:
            preupdate_for_loss = torch.where(
                valid,
                preupdate_cumulative_regrets,
                torch.zeros_like(preupdate_cumulative_regrets),
            )
            target_postupdate = (
                preupdate_for_loss + target
            ).clamp_min(0.0) * valid
            target_total = target_postupdate.sum(dim=-1, keepdim=True)
            target_policy = torch.where(
                target_total > 1.0e-12,
                target_postupdate / target_total.clamp_min(1.0e-12),
                uniform,
            )
            smooth_postupdate = F.softplus(
                (preupdate_for_loss + scores)
                / float(regret_policy_temperature)
            ) * float(regret_policy_temperature)
            smooth_postupdate = smooth_postupdate * valid
            predicted_training_policy = smooth_postupdate / smooth_postupdate.sum(
                dim=-1, keepdim=True
            ).clamp_min(1.0e-12)
        policy_cross_entropy = -(
            target_policy
            * torch.log(predicted_training_policy.clamp_min(1.0e-12))
        ).sum(dim=-1)
        policy_loss = (weights * policy_cross_entropy).sum() / normalizer
    loss = (
        regression
        + float(pairwise_coefficient) * pairwise
        + float(sign_coefficient) * sign_loss
        + float(regret_policy_coefficient) * policy_loss
    )
    with torch.no_grad():
        correct_weight = pair_weight * (score_margin > 0.0)
        pair_accuracy_per_row = correct_weight.sum(dim=(1, 2)) / pair_weight_sum.clamp_min(
            1.0e-12
        )
        pair_accuracy = (
            pair_weights * pair_accuracy_per_row
        ).sum() / pair_normalizer
        top1_accuracy = (
            weights
            * (
                scores.masked_fill(~valid, torch.finfo(scores.dtype).min).argmax(dim=-1)
                == target.masked_fill(~valid, torch.finfo(target.dtype).min).argmax(dim=-1)
            ).to(weights.dtype)
        ).sum() / normalizer
    statistics = {
        "regression_loss": regression,
        "pairwise_loss": pairwise,
        "pair_accuracy": pair_accuracy,
        "top1_accuracy": top1_accuracy,
        "eligible_row_rate": eligible.to(torch.float32).mean(),
        "sign_loss": sign_loss,
        "regret_policy_loss": policy_loss,
        "_row_weight_sum": weights.sum(),
        "_pair_weight_sum": pair_weights.sum(),
        "_row_count": scores.new_tensor(float(len(scores))),
        "_eligible_count": eligible.sum().to(scores.dtype),
    }
    if not center_regression:
        with torch.no_grad():
            positive_target = valid & (target > 1.0e-6)
            negative_target = valid & (target < -1.0e-6)
            positive_accuracy = (
                ((scores > 0.0) & positive_target).sum()
                / positive_target.sum().clamp_min(1)
            )
            negative_accuracy = (
                ((scores < 0.0) & negative_target).sum()
                / negative_target.sum().clamp_min(1)
            )
            balanced_sign_accuracy = 0.5 * (
                positive_accuracy + negative_accuracy
            )

            predicted_positive = scores.clamp_min(0.0) * valid
            predicted_total = predicted_positive.sum(dim=-1, keepdim=True)
            predicted_policy = torch.where(
                predicted_total > 1.0e-12,
                predicted_positive / predicted_total.clamp_min(1.0e-12),
                uniform,
            )
            predicted_policy = (
                float(regret_policy_blend) * predicted_policy
                + (1.0 - float(regret_policy_blend)) * uniform
            )
            policy_kl_per_row = (
                target_policy
                * (
                    torch.log(target_policy.clamp_min(1.0e-12))
                    - torch.log(predicted_policy.clamp_min(1.0e-12))
                )
            ).sum(dim=-1)
            statistics.update(
                {
                    "positive_sign_accuracy": positive_accuracy,
                    "negative_sign_accuracy": negative_accuracy,
                    "balanced_sign_accuracy": balanced_sign_accuracy,
                    "_positive_sign_count": positive_target.sum().to(
                        scores.dtype
                    ),
                    "_negative_sign_count": negative_target.sum().to(
                        scores.dtype
                    ),
                    "_positive_sign_loss": positive_sign_loss,
                    "_negative_sign_loss": negative_sign_loss,
                    "regret_matching_kl": (
                        weights * policy_kl_per_row
                    ).sum()
                    / normalizer,
                }
            )
            if preupdate_cumulative_regrets is not None:
                preupdate = torch.where(
                    valid,
                    preupdate_cumulative_regrets,
                    torch.zeros_like(preupdate_cumulative_regrets),
                )
                current_total = preupdate.sum(dim=-1, keepdim=True)
                current_policy = torch.where(
                    current_total > 1.0e-12,
                    preupdate / current_total.clamp_min(1.0e-12),
                    uniform,
                )
                target_postupdate = (preupdate + target).clamp_min(0.0) * valid
                target_postupdate_total = target_postupdate.sum(
                    dim=-1, keepdim=True
                )
                target_update_policy = torch.where(
                    target_postupdate_total > 1.0e-12,
                    target_postupdate
                    / target_postupdate_total.clamp_min(1.0e-12),
                    uniform,
                )
                predicted_postupdate = (preupdate + scores).clamp_min(0.0) * valid
                predicted_postupdate_total = predicted_postupdate.sum(
                    dim=-1, keepdim=True
                )
                predicted_update_policy = torch.where(
                    predicted_postupdate_total > 1.0e-12,
                    predicted_postupdate
                    / predicted_postupdate_total.clamp_min(1.0e-12),
                    uniform,
                )
                predicted_update_policy = (
                    float(regret_policy_blend) * predicted_update_policy
                    + (1.0 - float(regret_policy_blend)) * current_policy
                )
                update_kl = (
                    target_update_policy
                    * (
                        torch.log(target_update_policy.clamp_min(1.0e-12))
                        - torch.log(predicted_update_policy.clamp_min(1.0e-12))
                    )
                ).sum(dim=-1)
                current_update_kl = (
                    target_update_policy
                    * (
                        torch.log(target_update_policy.clamp_min(1.0e-12))
                        - torch.log(current_policy.clamp_min(1.0e-12))
                    )
                ).sum(dim=-1)
                statistics.update(
                    {
                        "regret_update_kl": (
                            weights * update_kl
                        ).sum()
                        / normalizer,
                        "no_update_regret_kl": (
                            weights * current_update_kl
                        ).sum()
                        / normalizer,
                    }
                )
    return loss, statistics
