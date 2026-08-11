import numpy as np
import pytest
import torch

from junqi.game import encoding
from junqi.game.config import GameConfig
from junqi.train.rnad_matchup_iql import (
    ActionContextBinaryQNet,
    BinaryTreatmentQNet,
    IQLFeatureCritic,
    action_context_scalars,
    expectile_loss,
    game_balanced_weights,
    game_folds,
    load_treatment_action_context,
    matchup_dataset_from_arrays,
    n_step_transition_links,
)


def _config() -> GameConfig:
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


def _valid_arrays(cfg: GameConfig) -> dict[str, np.ndarray]:
    count = 3
    masks = np.zeros((count, cfg.num_actions), dtype=bool)
    masks[:, 1] = True
    return {
        "observations": np.zeros((count, encoding.obs_size(cfg)), dtype=np.float32),
        "legal_masks": masks,
        "actions": np.ones(count, dtype=np.int64),
        "behavior_log_probs": np.log(
            np.asarray([0.5, 0.25, 1.0], dtype=np.float32)
        ),
        "behavior_probabilities": np.asarray([0.5, 0.25, 1.0], dtype=np.float32),
        "rewards": np.asarray([0.0, 1.0, -1.0], dtype=np.float32),
        "dones": np.asarray([False, True, True]),
        "next_indices": np.asarray([1, -1, -1], dtype=np.int64),
        "outcomes": np.asarray([1.0, 1.0, -1.0], dtype=np.float32),
        "game_ids": np.asarray([10, 10, 11], dtype=np.int64),
        "timesteps": np.asarray([0, 1, 0], dtype=np.int32),
        "model_players": np.asarray([0, 0, 1], dtype=np.int8),
        "teacher_overrides": np.zeros(count, dtype=bool),
        "action_in_deployment_support": np.ones(count, dtype=bool),
    }


def test_matchup_dataset_validates_same_game_next_decisions():
    cfg = _config()
    dataset = matchup_dataset_from_arrays(_valid_arrays(cfg), cfg)
    assert len(dataset) == 3
    assert dataset.next_indices.tolist() == [1, -1, -1]


def test_matchup_dataset_rejects_cross_game_next_pointer():
    cfg = _config()
    arrays = _valid_arrays(cfg)
    arrays["next_indices"][0] = 2
    with pytest.raises(ValueError, match="next-state"):
        matchup_dataset_from_arrays(arrays, cfg)


def test_matchup_dataset_allows_only_override_outside_deployment_support():
    cfg = _config()
    arrays = _valid_arrays(cfg)
    arrays["legal_masks"][2, 1] = False
    arrays["action_in_deployment_support"][2] = False
    with pytest.raises(ValueError, match="teacher overrides"):
        matchup_dataset_from_arrays(arrays, cfg)
    arrays["teacher_overrides"][2] = True
    matchup_dataset_from_arrays(arrays, cfg)


def test_game_balancing_assigns_equal_total_weight_per_game():
    game_ids = np.asarray([0, 0, 0, 1, 2, 2], dtype=np.int64)
    weights = game_balanced_weights(game_ids)
    totals = [float(weights[game_ids == game].sum()) for game in range(3)]
    np.testing.assert_allclose(totals, totals[0])
    assert np.isclose(weights.mean(), 1.0)


def test_game_folds_are_disjoint_and_complete():
    game_ids = np.repeat(np.arange(12), 2)
    folds = game_folds(game_ids, folds=5, seed=77)
    combined = np.concatenate(folds)
    assert sorted(combined.tolist()) == list(range(12))
    assert sum(len(set(left) & set(right)) for left in folds for right in folds if left is not right) == 0


def test_iql_feature_critic_and_expectile_have_gradients():
    cfg = _config()
    critic = IQLFeatureCritic(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    features = torch.randn(4, 8, cfg.height, cfg.width)
    actions = torch.as_tensor([1, 62, 123, 184], dtype=torch.long)
    q1, q2, values = critic(features, actions)
    assert q1.shape == q2.shape == values.shape == (4,)
    difference = torch.as_tensor([-2.0, 2.0])
    torch.testing.assert_close(
        expectile_loss(difference, 0.7), torch.as_tensor([1.2, 2.8])
    )
    loss = (q1.square() + q2.square() + values.square()).mean()
    loss.backward()
    assert any(parameter.grad is not None for parameter in critic.parameters())


def test_binary_treatment_q_starts_at_zero_and_trains_both_heads():
    cfg = _config()
    network = BinaryTreatmentQNet(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    features = torch.randn(4, 8, cfg.height, cfg.width)
    context = torch.as_tensor([[0.0, 0.0], [0.2, 1.0], [0.4, 0.0], [0.8, 1.0]])
    q1, q2 = network(features, context)
    torch.testing.assert_close(q1, torch.zeros_like(q1))
    torch.testing.assert_close(q2, torch.zeros_like(q2))
    (q1.sum() + q2.sum()).backward()
    assert network.q1[-1].weight.grad is not None
    assert network.q2[-1].weight.grad is not None


def test_action_context_q_uses_candidate_pairs_and_starts_at_zero():
    cfg = _config()
    network = ActionContextBinaryQNet(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    features = torch.randn(4, 8, cfg.height, cfg.width)
    student = torch.as_tensor([1, 62, 123, 184], dtype=torch.long)
    teacher = torch.as_tensor([62, 123, 184, 245], dtype=torch.long)
    context = torch.as_tensor(
        [[0.0, 0.0, -0.1], [0.2, 1.0, -0.2], [0.4, 0.0, -0.3], [0.8, 1.0, -0.4]]
    )
    q1, q2 = network(features, student, teacher, context)
    torch.testing.assert_close(q1, torch.zeros_like(q1))
    torch.testing.assert_close(q2, torch.zeros_like(q2))
    (q1.sum() + q2.sum()).backward()
    assert network.q1[-1].weight.grad is not None
    assert network.q2[-1].weight.grad is not None

    with pytest.raises(ValueError, match=r"\[batch, 3\]"):
        network(features, student, teacher, context[:, :2])


def test_action_context_scalars_bound_log_probability():
    context = action_context_scalars(
        np.asarray([0, 75]),
        np.asarray([0, 1]),
        np.asarray([1.0, 1.0e-20]),
        timestep_scale=75.0,
    )
    np.testing.assert_allclose(context[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(context[1], [1.0, 1.0, -1.0])


def test_n_step_transition_links_stop_at_terminal():
    bootstrap, rewards, terminal, steps = n_step_transition_links(
        np.asarray([1, 2, 3, -1, 5, -1]),
        np.asarray([False, False, False, True, False, True]),
        np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, -1.0]),
        n_step=2,
    )
    assert bootstrap.tolist() == [2, 3, -1, -1, -1, -1]
    assert terminal.tolist() == [False, False, True, True, True, True]
    assert rewards.tolist() == [0.0, 0.0, 1.0, 1.0, -1.0, -1.0]
    assert steps.tolist() == [2, 2, 2, 1, 2, 1]


def test_treatment_action_context_loader_validates_candidate_probabilities(tmp_path):
    cfg = _config()
    path = tmp_path / "context.npz"
    np.savez_compressed(
        path,
        student_candidate_actions=np.asarray([1, 2]),
        teacher_proposal_actions=np.asarray([3, 4]),
        teacher_available=np.asarray([True, True]),
        student_candidate_probabilities=np.asarray([0.25, 0.5], dtype=np.float32),
    )
    context = load_treatment_action_context(path, cfg, expected_rows=2)
    assert context["student_candidate_actions"].tolist() == [1, 2]
    assert context["teacher_proposal_actions"].tolist() == [3, 4]
