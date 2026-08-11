import numpy as np

from junqi.train.value_calibration import (
    crossfit_linear_value_calibration,
    value_regression_metrics,
)


def test_value_metrics_report_perfect_prediction():
    targets = np.asarray([-1.0, 1.0, -1.0, 1.0])

    metrics = value_regression_metrics(targets, targets)

    assert metrics["mse"] == 0.0
    assert metrics["correlation"] == 1.0
    assert metrics["explained_variance"] == 1.0
    assert metrics["sign_accuracy"] == 1.0


def test_grouped_crossfit_calibration_does_not_split_games():
    game_ids = np.repeat(np.arange(10), 2)
    predictions = np.linspace(-1.0, 1.0, len(game_ids))
    targets = 2.0 * predictions + 0.25

    calibrated, fit = crossfit_linear_value_calibration(
        predictions, targets, game_ids, folds=5, seed=3
    )

    np.testing.assert_allclose(calibrated, targets, atol=1.0e-12)
    assert np.isclose(fit["mean_slope"], 2.0)
    assert np.isclose(fit["mean_intercept"], 0.25)
