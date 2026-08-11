import numpy as np
import pytest

from scripts.audit_reduced_policy_aliasing import alias_projection


def test_alias_projection_reports_irreducible_weighted_kl():
    observations = np.asarray([[[1.0]], [[1.0]], [[2.0]]], dtype=np.float32)
    legal_masks = np.asarray([[True, True], [True, True], [True, True]])
    action_indices = np.asarray([[0, 1], [1, 0], [0, 1]])
    action_valid = np.ones_like(action_indices, dtype=bool)
    targets = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    weights = np.asarray([1.0, 3.0, 2.0])

    report, collapsed = alias_projection(
        observations,
        legal_masks,
        action_indices,
        action_valid,
        targets,
        weights,
    )

    # The second row stores action 1 first, so the shared canonical policy is
    # action0=1/4 and action1=3/4 for the aliased input.
    np.testing.assert_allclose(collapsed[0], [0.25, 0.75])
    np.testing.assert_allclose(collapsed[1], [0.75, 0.25])
    np.testing.assert_allclose(collapsed[2], [1.0, 0.0])
    expected = (np.log(4.0) + 3.0 * np.log(4.0 / 3.0)) / 6.0
    assert report["weighted_irreducible_kl"] == pytest.approx(expected)
    assert report["unique_inputs"] == 2
    assert report["duplicate_groups"] == 1
    assert report["conflicting_groups"] == 1


def test_alias_projection_has_zero_floor_for_consistent_targets():
    observations = np.zeros((2, 1, 1), dtype=np.float32)
    legal_masks = np.ones((2, 2), dtype=bool)
    action_indices = np.asarray([[0, 1], [0, 1]])
    action_valid = np.ones_like(action_indices, dtype=bool)
    targets = np.asarray([[0.2, 0.8], [0.2, 0.8]])

    report, collapsed = alias_projection(
        observations,
        legal_masks,
        action_indices,
        action_valid,
        targets,
        np.asarray([1.0, 2.0]),
    )

    assert report["weighted_irreducible_kl"] == pytest.approx(0.0)
    assert report["conflicting_groups"] == 0
    np.testing.assert_allclose(collapsed, targets)
