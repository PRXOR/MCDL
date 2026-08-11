import numpy as np
import pytest

from scripts.audit_reduced_conservative_strategy import (
    _source_profile,
    _weighted_distribution_metrics,
    conservative_blend,
)
from scripts.refit_reduced_average_policy import _validate_initial_network_kwargs


def test_conservative_blend_preserves_valid_distributions():
    average = np.asarray([[0.5, 0.5, 0.0], [0.25, 0.0, 0.75]])
    direct = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    valid = np.asarray([[True, True, False], [True, False, True]])

    mixed = conservative_blend(average, direct, valid, 0.5)

    np.testing.assert_allclose(mixed, [[0.75, 0.25, 0.0], [0.125, 0.0, 0.875]])
    np.testing.assert_allclose(mixed.sum(axis=1), 1.0)


def test_conservative_blend_rejects_invalid_fraction():
    rows = np.asarray([[0.5, 0.5]])
    with pytest.raises(ValueError, match="direct fraction"):
        conservative_blend(rows, rows, np.ones_like(rows, dtype=bool), 1.1)


def test_weighted_distribution_metrics_use_row_weights():
    target = np.asarray([[1.0, 0.0], [0.5, 0.5]])
    reference = np.asarray([[0.5, 0.5], [0.5, 0.5]])
    valid = np.ones_like(target, dtype=bool)

    report = _weighted_distribution_metrics(
        target, reference, np.asarray([3.0, 1.0]), valid
    )

    assert report["weighted_entropy"] == pytest.approx(0.25 * np.log(2.0))
    assert report["weighted_kl_to_reference"] == pytest.approx(0.75 * np.log(2.0))
    assert report["weighted_tv_to_reference"] == pytest.approx(0.375)


def test_source_profile_supports_training_and_refit_reports():
    profile = {"exploitability": 0.1}
    assert _source_profile({"memory_average": profile}, "memory_average") is profile
    assert _source_profile(
        {"final": {"memory_average": profile}}, "memory_average"
    ) is profile
    with pytest.raises(ValueError, match="no memory_average"):
        _source_profile({}, "memory_average")


def test_initial_policy_requires_matching_network_and_state():
    expected = {"channels": 64, "blocks_per_level": 1}
    _validate_initial_network_kwargs(
        {"network_kwargs": expected, "network": {}}, expected
    )
    with pytest.raises(ValueError, match="network mismatch"):
        _validate_initial_network_kwargs(
            {"network_kwargs": {"channels": 32}, "network": {}}, expected
        )
    with pytest.raises(ValueError, match="no network state"):
        _validate_initial_network_kwargs({"network_kwargs": expected}, expected)
