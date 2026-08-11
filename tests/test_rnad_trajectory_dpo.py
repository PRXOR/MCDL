import numpy as np

from junqi.train.rnad_teacher_ppo import TeacherPPOTrajectory
from junqi.train.rnad_trajectory_dpo import grouped_trajectory_preferences


def _trajectory(group_id, outcome):
    return TeacherPPOTrajectory(
        observations=np.zeros((1, 3), dtype=np.float32),
        legal_masks=np.ones((1, 4), dtype=bool),
        actions=np.zeros(1, dtype=np.int64),
        behavior_log_probs=np.zeros(1, dtype=np.float32),
        behavior_values=np.zeros(1, dtype=np.float32),
        outcome=float(outcome),
        model_player=0,
        length=1,
        combats=0,
        group_id=group_id,
    )


def test_grouped_trajectory_preferences_are_outcome_ordered_and_group_balanced():
    trajectories = [
        _trajectory(0, 1),
        _trajectory(0, -1),
        _trajectory(0, -1),
        _trajectory(1, 1),
        _trajectory(1, 0),
        _trajectory(2, -1),
        _trajectory(2, -1),
    ]
    preferences = grouped_trajectory_preferences(trajectories)
    for preferred, rejected in zip(
        preferences["preferred"], preferences["rejected"], strict=True
    ):
        assert trajectories[preferred].outcome > trajectories[rejected].outcome
    totals = [
        preferences["weights"][preferences["group_ids"] == group].sum()
        for group in (0, 1)
    ]
    np.testing.assert_allclose(totals, np.ones(2))
    assert 2 not in preferences["group_ids"]
