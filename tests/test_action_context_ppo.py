import numpy as np
import torch

from junqi.game.config import GameConfig
from junqi.train.action_context_ppo import (
    ActionContextMetaController,
    MetaControllerTrajectory,
    meta_gae_targets,
)


def _config():
    return GameConfig(
        height=12,
        width=5,
        setup_rows=6,
        board_type="junqi",
        max_moves=8,
        belief_version=4,
        shaping=False,
        draw_penalty=0.0,
    )


def test_meta_controller_starts_at_requested_probability_and_zero_value():
    cfg = _config()
    network = ActionContextMetaController(
        cfg,
        input_channels=8,
        hidden_channels=8,
        blocks=1,
        initial_teacher_probability=0.2,
    )
    logits, values = network(
        torch.randn(3, 8, cfg.height, cfg.width),
        torch.as_tensor([1, 62, 123]),
        torch.as_tensor([62, 123, 184]),
        torch.zeros(3, 3),
    )
    torch.testing.assert_close(torch.sigmoid(logits), torch.full((3,), 0.2))
    torch.testing.assert_close(values, torch.zeros(3))


def test_meta_gae_propagates_terminal_outcome():
    trajectory = MetaControllerTrajectory(
        features=np.zeros((3, 8, 12, 5), dtype=np.float16),
        student_actions=np.asarray([1, 2, 3]),
        teacher_actions=np.asarray([4, 5, 6]),
        context=np.zeros((3, 3), dtype=np.float32),
        treatments=np.asarray([0, 1, 0]),
        behavior_teacher_probabilities=np.full(3, 0.2, dtype=np.float32),
        behavior_values=np.zeros(3, dtype=np.float32),
        outcome=1.0,
        game_id=0,
        model_player=0,
        env_steps=6,
        combats=1,
        phase_bypasses=0,
        teacher_unavailable=0,
        same_candidates=0,
    )
    advantage, returns = meta_gae_targets(trajectory, gamma=1.0, gae_lambda=1.0)
    np.testing.assert_allclose(advantage, np.ones(3))
    np.testing.assert_allclose(returns, np.ones(3))
