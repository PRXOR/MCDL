"""Outcome-supervised value leaves for public-belief search."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..game import encoding
from ..game.config import GameConfig


def canonicalize_leaf_observations(
    observations: np.ndarray,
    players: np.ndarray,
    cfg: GameConfig,
    *,
    eagerness_alpha: float,
) -> np.ndarray:
    """Apply deployment progress shaping and actor-relative board orientation."""
    if eagerness_alpha <= 0.0:
        raise ValueError("eagerness alpha must be positive")
    observations = np.asarray(observations, dtype=np.float32)
    players = np.asarray(players, dtype=np.int64)
    rows = len(observations)
    expected_observation_size = int(np.prod(encoding.obs_shape(cfg)))
    if observations.shape != (rows, expected_observation_size):
        raise ValueError("value dataset observation shape mismatch")
    if players.shape != (rows,) or not np.all(np.isin(players, (0, 1))):
        raise ValueError("value dataset player must be a 0/1 vector")
    if not np.all(np.isfinite(observations)):
        raise ValueError("value dataset contains non-finite observations")

    planes = observations.copy().reshape(rows, *encoding.obs_shape(cfg))
    progress_plane = encoding.no_combat_progress_plane(cfg)
    ratio = np.clip(planes[:, progress_plane], 0.0, 1.0)
    planes[:, progress_plane] = 1.0 - np.power(
        1.0 - ratio, float(eagerness_alpha)
    )
    player_one = players == 1
    planes[player_one] = planes[player_one, :, ::-1, ::-1]
    return planes.reshape(rows, -1)


def canonicalize_value_leaf_dataset(
    data: Mapping[str, np.ndarray],
    cfg: GameConfig,
    *,
    eagerness_alpha: float,
) -> dict[str, np.ndarray]:
    """Validate and canonicalize complete-game outcome trajectories."""
    if eagerness_alpha <= 0.0:
        raise ValueError("eagerness alpha must be positive")
    required = {"obs", "player", "winner", "game_id", "move_id"}
    missing = required.difference(data)
    if missing:
        raise ValueError(f"value dataset is missing arrays: {sorted(missing)}")

    observations = np.asarray(data["obs"], dtype=np.float32)
    players = np.asarray(data["player"], dtype=np.int64)
    winners = np.asarray(data["winner"], dtype=np.int64)
    game_ids = np.asarray(data["game_id"], dtype=np.int64)
    move_ids = np.asarray(data["move_id"], dtype=np.int64)
    rows = len(observations)
    for name, values in (
        ("player", players),
        ("winner", winners),
        ("game_id", game_ids),
        ("move_id", move_ids),
    ):
        if values.shape != (rows,):
            raise ValueError(f"value dataset {name} shape mismatch")
    if rows == 0 or len(np.unique(game_ids)) < 2:
        raise ValueError("value dataset requires at least two non-empty games")
    if not np.all(np.isin(winners, (-1, 0, 1))):
        raise ValueError("value dataset winner must be -1, 0, or 1")
    if np.any(move_ids < 0):
        raise ValueError("value dataset contains a negative move id")
    if "leaky" in data and np.any(np.asarray(data["leaky"], dtype=bool)):
        raise ValueError("value dataset is marked leaky")

    for game_id in np.unique(game_ids):
        selected = game_ids == game_id
        if len(np.unique(winners[selected])) != 1:
            raise ValueError(f"game {int(game_id)} changes terminal winner")
        if len(np.unique(move_ids[selected])) != int(selected.sum()):
            raise ValueError(f"game {int(game_id)} contains duplicate move ids")

    canonical_observations = canonicalize_leaf_observations(
        observations,
        players,
        cfg,
        eagerness_alpha=eagerness_alpha,
    )

    targets = np.where(
        winners < 0,
        0.0,
        np.where(winners == players, 1.0, -1.0),
    ).astype(np.float32)
    return {
        "observations": canonical_observations,
        "targets": targets,
        "game_ids": game_ids,
        "move_ids": move_ids,
    }


def game_balanced_value_weights(game_ids: np.ndarray) -> np.ndarray:
    """Give every complete game equal total weight and keep mean weight one."""
    game_ids = np.asarray(game_ids, dtype=np.int64)
    if game_ids.ndim != 1 or len(game_ids) == 0:
        raise ValueError("game ids must be a non-empty vector")
    _unique, inverse, counts = np.unique(
        game_ids, return_inverse=True, return_counts=True
    )
    weights = 1.0 / counts[inverse].astype(np.float64)
    return (weights / weights.mean()).astype(np.float32)


def split_value_games(
    game_ids: np.ndarray,
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return row indices for a deterministic disjoint game-level split."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation fraction must be in (0, 1)")
    game_ids = np.asarray(game_ids, dtype=np.int64)
    unique_games = np.unique(game_ids)
    if len(unique_games) < 2:
        raise ValueError("game-level split requires at least two games")
    rng = np.random.default_rng(seed)
    shuffled = unique_games.copy()
    rng.shuffle(shuffled)
    validation_count = min(
        len(shuffled) - 1,
        max(1, int(round(len(shuffled) * validation_fraction))),
    )
    validation_games = shuffled[:validation_count]
    validation_mask = np.isin(game_ids, validation_games)
    return np.flatnonzero(~validation_mask), np.flatnonzero(validation_mask)


def weighted_value_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if predictions.shape != targets.shape or predictions.shape != weights.shape:
        raise ValueError("value metric arrays must have matching shapes")
    if predictions.ndim != 1 or len(predictions) == 0:
        raise ValueError("value metric arrays must be non-empty vectors")
    if not np.all(np.isfinite(predictions)) or not np.all(np.isfinite(targets)):
        raise ValueError("value metric arrays must be finite")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("value metric weights must be finite and non-negative")
    normalizer = float(weights.sum())
    if normalizer <= 0.0:
        raise ValueError("value metric weights must have positive mass")
    mean_target = float(np.sum(weights * targets) / normalizer)
    residual = predictions - targets
    mse = float(np.sum(weights * residual**2) / normalizer)
    target_variance = float(
        np.sum(weights * (targets - mean_target) ** 2) / normalizer
    )
    mean_residual = float(np.sum(weights * residual) / normalizer)
    residual_variance = float(
        np.sum(weights * (residual - mean_residual) ** 2) / normalizer
    )
    explained_variance = (
        1.0 - residual_variance / target_variance
        if target_variance > 1.0e-12
        else 0.0
    )
    sign_accuracy = float(
        np.sum(weights * (np.sign(predictions) == np.sign(targets))) / normalizer
    )
    return {
        "mse": mse,
        "explained_variance": explained_variance,
        "sign_accuracy": sign_accuracy,
        "prediction_mean": float(np.sum(weights * predictions) / normalizer),
        "target_mean": mean_target,
    }
