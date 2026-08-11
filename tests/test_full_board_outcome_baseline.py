import numpy as np
import pytest

from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.train.full_board_outcome_baseline import (
    group_balanced_baseline_metrics,
    paired_group_bootstrap_mse,
    successor_state_action_baselines,
)


def test_group_balanced_metrics_do_not_overweight_large_roots():
    targets = np.asarray([1.0, 1.0, 1.0, -1.0])
    predictions = np.asarray([1.0, 1.0, 1.0, 1.0])
    groups = np.asarray([0, 0, 0, 1])
    metrics = group_balanced_baseline_metrics(targets, predictions, groups)
    assert metrics["residual_second_moment"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(2.0))


def test_paired_group_bootstrap_detects_deterministic_improvement():
    targets = np.asarray([1.0, -1.0, 1.0, -1.0])
    candidate = targets.copy()
    reference = np.zeros_like(targets)
    groups = np.asarray([0, 0, 1, 1])
    report = paired_group_bootstrap_mse(
        targets,
        candidate,
        reference,
        groups,
        bootstrap_samples=100,
        seed=7,
    )
    assert report["mse_ratio"] == 0.0
    assert report["mse_ratio_ci_high"] == 0.0
    assert report["probability_positive_gain"] == 1.0


def test_successor_baseline_flips_next_actor_value_and_preserves_root():
    cfg = GameConfig(board_type="grid", max_moves=40, shaping=False)
    env = JunqiEnv(cfg)
    env.reset(seed=3)
    action = env.legal_actions()[0]
    root_player = env.current_player
    called = []

    def actor_values(successors):
        called.extend(successors)
        return np.full(len(successors), 0.25)

    values = successor_state_action_baselines(
        env,
        [action],
        root_player=root_player,
        actor_value_batch_fn=actor_values,
    )
    if called:
        assert called[0].current_player == 1 - root_player
        assert values[0] == pytest.approx(-0.25)
    else:
        assert values[0] in (-1.0, 0.0, 1.0)


def test_successor_baseline_rejects_illegal_actions_without_mutating_env():
    cfg = GameConfig(board_type="grid", max_moves=40, shaping=False)
    env = JunqiEnv(cfg)
    env.reset(seed=5)
    before = env.clone()
    illegal = int(np.flatnonzero(~env.legal_mask())[0])
    with pytest.raises(ValueError, match="illegal"):
        successor_state_action_baselines(
            env,
            [illegal],
            root_player=env.current_player,
            actor_value_batch_fn=lambda successors: np.zeros(len(successors)),
        )
    assert env.move_count == before.move_count
    assert np.array_equal(env.board.owner, before.board.owner)
    assert np.array_equal(env.board.piece, before.board.piece)
