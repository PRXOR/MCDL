"""Game-grouped calibration diagnostics for information-state value models."""

from __future__ import annotations

import numpy as np


def value_regression_metrics(
    predictions: np.ndarray, targets: np.ndarray
) -> dict[str, float]:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if predictions.shape != targets.shape or predictions.ndim != 1:
        raise ValueError("value predictions and targets must be matching vectors")
    if len(predictions) == 0 or not np.all(np.isfinite(predictions)):
        raise ValueError("value predictions must be non-empty and finite")
    if not np.all(np.isfinite(targets)):
        raise ValueError("value targets must be finite")
    residual = targets - predictions
    target_variance = float(np.var(targets))
    prediction_std = float(np.std(predictions))
    target_std = float(np.std(targets))
    correlation = (
        float(np.corrcoef(predictions, targets)[0, 1])
        if prediction_std > 0.0 and target_std > 0.0
        else 0.0
    )
    explained_variance = (
        1.0 - float(np.var(residual)) / target_variance
        if target_variance > 0.0
        else 0.0
    )
    return {
        "rows": float(len(predictions)),
        "mse": float(np.mean(residual**2)),
        "mae": float(np.mean(np.abs(residual))),
        "bias": float(np.mean(predictions - targets)),
        "correlation": correlation,
        "explained_variance": explained_variance,
        "sign_accuracy": float(
            np.mean(np.sign(predictions) == np.sign(targets))
        ),
        "prediction_mean": float(np.mean(predictions)),
        "prediction_std": prediction_std,
    }


def crossfit_linear_value_calibration(
    predictions: np.ndarray,
    targets: np.ndarray,
    game_ids: np.ndarray,
    *,
    folds: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    game_ids = np.asarray(game_ids)
    if predictions.shape != targets.shape or game_ids.shape != predictions.shape:
        raise ValueError("crossfit value arrays must have matching shapes")
    unique_games = np.unique(game_ids)
    if folds < 2 or len(unique_games) < folds:
        raise ValueError("crossfit calibration needs at least one game per fold")
    rng = np.random.default_rng(seed)
    shuffled = unique_games.copy()
    rng.shuffle(shuffled)
    fold_by_game = {
        game: index % folds for index, game in enumerate(shuffled.tolist())
    }
    calibrated = np.empty_like(predictions)
    slopes = []
    intercepts = []
    for fold in range(folds):
        validation = np.asarray(
            [fold_by_game[game] == fold for game in game_ids], dtype=bool
        )
        training = ~validation
        design = np.column_stack(
            [predictions[training], np.ones(int(training.sum()))]
        )
        slope, intercept = np.linalg.lstsq(
            design, targets[training], rcond=None
        )[0]
        calibrated[validation] = (
            slope * predictions[validation] + intercept
        )
        slopes.append(float(slope))
        intercepts.append(float(intercept))
    return calibrated, {
        "mean_slope": float(np.mean(slopes)),
        "mean_intercept": float(np.mean(intercepts)),
        "folds": float(folds),
    }
