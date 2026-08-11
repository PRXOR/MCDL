"""Variance diagnostics for full-board outcome-sampling baselines."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..game.env import JunqiEnv


ActorValueBatchFn = Callable[[Sequence[JunqiEnv]], np.ndarray]


def successor_state_action_baselines(
    env: JunqiEnv,
    actions: Sequence[int],
    *,
    root_player: int,
    actor_value_batch_fn: ActorValueBatchFn,
) -> np.ndarray:
    """Evaluate one-step successors in ``root_player`` perspective.

    The learned callback receives only non-terminal successor states and must
    return each successor's current-actor value. Terminal actions use the exact
    game payoff, so the baseline never approximates an already known result.
    """
    if env.done or env.board is None:
        raise ValueError("successor baselines require a live environment")
    if root_player not in (0, 1):
        raise ValueError("root player must be 0 or 1")
    action_tuple = tuple(int(action) for action in actions)
    if not action_tuple or len(set(action_tuple)) != len(action_tuple):
        raise ValueError("successor baseline actions must be non-empty and unique")
    legal = set(env.legal_actions())
    if any(action not in legal for action in action_tuple):
        raise ValueError("successor baseline received an illegal action")

    values = np.empty(len(action_tuple), dtype=np.float64)
    pending_indices: list[int] = []
    pending_envs: list[JunqiEnv] = []
    for index, action in enumerate(action_tuple):
        successor = env.clone()
        successor.step(action)
        if successor.done:
            values[index] = (
                0.0
                if successor.winner is None
                else (1.0 if successor.winner == root_player else -1.0)
            )
        else:
            pending_indices.append(index)
            pending_envs.append(successor)

    if pending_envs:
        actor_values = np.asarray(
            actor_value_batch_fn(pending_envs), dtype=np.float64
        )
        if actor_values.shape != (len(pending_envs),):
            raise ValueError("actor value callback returned the wrong shape")
        if not np.all(np.isfinite(actor_values)):
            raise ValueError("actor value callback returned non-finite values")
        for index, successor, actor_value in zip(
            pending_indices, pending_envs, actor_values, strict=True
        ):
            values[index] = (
                actor_value
                if successor.current_player == root_player
                else -actor_value
            )
    return np.clip(values, -1.0, 1.0)


def group_balanced_baseline_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    group_ids: np.ndarray,
) -> dict[str, float | int]:
    """Measure residual scale while giving every public root equal mass."""
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    group_ids = np.asarray(group_ids, dtype=np.int64)
    if (
        targets.ndim != 1
        or targets.shape != predictions.shape
        or targets.shape != group_ids.shape
        or len(targets) == 0
    ):
        raise ValueError("baseline metric arrays must be matching non-empty vectors")
    if not np.all(np.isfinite(targets)) or not np.all(np.isfinite(predictions)):
        raise ValueError("baseline metric arrays must be finite")

    unique, inverse, counts = np.unique(
        group_ids, return_inverse=True, return_counts=True
    )
    weights = 1.0 / counts[inverse].astype(np.float64)
    weights /= weights.sum()
    residuals = targets - predictions
    target_mean = float(np.sum(weights * targets))
    residual_mean = float(np.sum(weights * residuals))
    target_second_moment = float(np.sum(weights * np.square(targets)))
    residual_second_moment = float(np.sum(weights * np.square(residuals)))
    target_variance = float(
        np.sum(weights * np.square(targets - target_mean))
    )
    residual_variance = float(
        np.sum(weights * np.square(residuals - residual_mean))
    )
    return {
        "rows": int(len(targets)),
        "groups": int(len(unique)),
        "rmse": float(np.sqrt(residual_second_moment)),
        "residual_second_moment": residual_second_moment,
        "residual_second_moment_ratio_to_zero": (
            residual_second_moment / target_second_moment
            if target_second_moment > 1.0e-12
            else 0.0
        ),
        "residual_mean": residual_mean,
        "residual_variance": residual_variance,
        "target_second_moment": target_second_moment,
        "target_variance": target_variance,
        "explained_variance": (
            1.0 - residual_variance / target_variance
            if target_variance > 1.0e-12
            else 0.0
        ),
        "prediction_mean": float(np.sum(weights * predictions)),
        "target_mean": target_mean,
    }


def paired_group_bootstrap_mse(
    targets: np.ndarray,
    candidate_predictions: np.ndarray,
    reference_predictions: np.ndarray,
    group_ids: np.ndarray,
    *,
    bootstrap_samples: int,
    seed: int,
    confidence_level: float = 0.90,
) -> dict[str, float | int]:
    """Paired public-root bootstrap for candidate/reference residual MSE."""
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence level must be in (0, 1)")
    targets = np.asarray(targets, dtype=np.float64)
    candidate_predictions = np.asarray(candidate_predictions, dtype=np.float64)
    reference_predictions = np.asarray(reference_predictions, dtype=np.float64)
    group_ids = np.asarray(group_ids, dtype=np.int64)
    if (
        targets.ndim != 1
        or targets.shape != candidate_predictions.shape
        or targets.shape != reference_predictions.shape
        or targets.shape != group_ids.shape
        or len(targets) == 0
    ):
        raise ValueError("bootstrap arrays must be matching non-empty vectors")
    if not all(
        np.all(np.isfinite(values))
        for values in (targets, candidate_predictions, reference_predictions)
    ):
        raise ValueError("bootstrap arrays must be finite")

    unique = np.unique(group_ids)
    candidate_group_mse = np.asarray(
        [
            np.mean((targets[group_ids == group] - candidate_predictions[group_ids == group]) ** 2)
            for group in unique
        ],
        dtype=np.float64,
    )
    reference_group_mse = np.asarray(
        [
            np.mean((targets[group_ids == group] - reference_predictions[group_ids == group]) ** 2)
            for group in unique
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(bootstrap_samples, len(unique)))
    candidate_boot = candidate_group_mse[draws].mean(axis=1)
    reference_boot = reference_group_mse[draws].mean(axis=1)
    gain_boot = reference_boot - candidate_boot
    ratio_boot = candidate_boot / np.maximum(reference_boot, 1.0e-12)
    tail = (1.0 - confidence_level) / 2.0
    candidate_mse = float(candidate_group_mse.mean())
    reference_mse = float(reference_group_mse.mean())
    return {
        "groups": int(len(unique)),
        "bootstrap_samples": int(bootstrap_samples),
        "confidence_level": float(confidence_level),
        "candidate_mse": candidate_mse,
        "reference_mse": reference_mse,
        "mse_gain": reference_mse - candidate_mse,
        "mse_ratio": candidate_mse / max(reference_mse, 1.0e-12),
        "mse_gain_ci_low": float(np.quantile(gain_boot, tail)),
        "mse_gain_ci_high": float(np.quantile(gain_boot, 1.0 - tail)),
        "mse_ratio_ci_low": float(np.quantile(ratio_boot, tail)),
        "mse_ratio_ci_high": float(np.quantile(ratio_boot, 1.0 - tail)),
        "probability_positive_gain": float(np.mean(gain_boot > 0.0)),
    }
