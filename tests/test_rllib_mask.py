import pytest

from junqi.train.rllib_mask import _infer_plane_channels


def test_infer_plane_channels_from_flat_v2_obs():
    assert _infer_plane_channels((2220,), 12, 5) == 37


def test_infer_plane_channels_from_flat_v3_obs():
    assert _infer_plane_channels((2760,), 12, 5) == 46


def test_infer_plane_channels_rejects_non_divisible_shape():
    with pytest.raises(ValueError):
        _infer_plane_channels((2761,), 12, 5)
