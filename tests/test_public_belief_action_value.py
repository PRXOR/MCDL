import numpy as np
import pytest

from junqi.train.public_belief_action_value import (
    paired_action_return_bootstrap,
    split_half_action_return_agreement,
)


def _paired_data() -> dict[str, np.ndarray]:
    rows = []
    for candidate, outcome in ((0, 1.0), (1, -1.0)):
        for belief in range(4):
            for repeat in range(4):
                rows.append((0, candidate, belief, repeat, outcome))
    columns = list(zip(*rows, strict=True))
    return {
        "root_id": np.asarray(columns[0]),
        "candidate_index": np.asarray(columns[1]),
        "belief_sample": np.asarray(columns[2]),
        "continuation_repeat": np.asarray(columns[3]),
        "target_outcome": np.asarray(columns[4]),
    }


@pytest.mark.parametrize("split_axis", ["belief", "continuation"])
def test_split_half_uses_one_independent_axis(split_axis: str) -> None:
    report = split_half_action_return_agreement(
        _paired_data(),
        minimum_difference=0.25,
        split_axis=split_axis,
    )
    assert report["split_axis"] == split_axis
    assert report["decisive_pairs_in_both_halves"] == 1
    assert report["pair_direction_agreement"] == 1.0


def test_nested_bootstrap_accepts_stable_paired_difference() -> None:
    report = paired_action_return_bootstrap(
        _paired_data(),
        minimum_difference=0.25,
        bootstrap_samples=100,
        seed=7,
    )
    assert report["pairs"] == 1
    assert report["decisive_pairs"] == 1
    assert report["reliable_decisive_pairs"] == 1
    assert report["reliable_decisive_rate"] == 1.0
    assert report["minimum_coordinates_per_pair"] == 16


def test_paired_statistics_reject_incomplete_coordinate_grid() -> None:
    data = _paired_data()
    incomplete = {key: value[:-1] for key, value in data.items()}
    with pytest.raises(ValueError, match="grid is incomplete"):
        paired_action_return_bootstrap(incomplete, minimum_difference=0.25)
