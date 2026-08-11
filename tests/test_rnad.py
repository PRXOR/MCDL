import numpy as np
import torch

from junqi.train.rnad import (
    full_episode_rnad_targets,
    full_episode_two_player_vtrace,
    interpolate_regularization_policy,
    neurd_loss,
    polyak_update_,
    rnad_transform_rewards,
    solve_normal_form_rnad,
)
from junqi.train.rnad_benchmarks import kuhn_poker_payoff_matrix, zero_sum_nash_gap
from junqi.train.policy_population import (
    bootstrap_symmetric_zero_sum_population,
    solve_symmetric_zero_sum_population,
)


def test_rnad_reward_transform_preserves_zero_sum_at_every_turn():
    rewards = np.asarray([[0.0, 0.0], [1.0, -1.0], [-0.3, 0.3]])
    transformed = rnad_transform_rewards(
        rewards,
        actors=np.asarray([0, 1, 0]),
        policy_action_prob=np.asarray([0.7, 0.2, 0.5]),
        regularization_action_prob=np.asarray([0.4, 0.6, 0.5]),
        eta=0.2,
    )
    np.testing.assert_allclose(transformed.sum(axis=1), rewards.sum(axis=1), atol=1e-12)
    assert transformed[0, 0] < rewards[0, 0]
    assert transformed[0, 1] > rewards[0, 1]


def test_on_policy_full_episode_vtrace_equals_exact_turn_based_returns():
    actors = np.asarray([0, 1, 0, 1])
    rewards = np.asarray(
        [[0.1, -0.1], [0.2, -0.2], [1.0, -1.0], [0.3, -0.3]]
    )
    targets = full_episode_two_player_vtrace(
        rewards,
        actors,
        target_action_prob=np.asarray([0.4, 0.6, 0.7, 0.5]),
        behavior_action_prob=np.asarray([0.4, 0.6, 0.7, 0.5]),
        actor_values=np.asarray([0.7, -0.4, 0.2, -0.1]),
    )
    exact = np.flip(np.cumsum(np.flip(rewards, axis=0), axis=0), axis=0)
    rows = np.arange(len(actors))
    np.testing.assert_allclose(targets[rows, actors], exact[rows, actors], atol=1e-12)
    # Values on opponent turns are carry state; the critic does not regress them.
    assert targets[1, 0] == targets[2, 0]
    assert targets[2, 1] == targets[3, 1]


def test_neurd_gradient_bypasses_softmax_probability_scaling():
    logits = torch.tensor([[3.0, 0.0, -2.0]], requires_grad=True)
    q_values = torch.tensor([[2.0, 0.0, -1.0]])
    legal = torch.ones_like(logits, dtype=torch.bool)
    loss = neurd_loss(logits, q_values, legal, beta=None)
    loss.backward()

    with torch.no_grad():
        probs = torch.softmax(logits, dim=-1)
        advantages = q_values - (probs * q_values).sum(dim=-1, keepdim=True)
    torch.testing.assert_close(logits.grad, -advantages)
    assert abs(float(logits.grad[0, 2])) > 0.1


def test_one_step_all_action_q_estimator_is_unbiased():
    target = np.asarray([[0.25, 0.75]])
    regularization = target.copy()
    legal = np.ones_like(target, dtype=bool)

    sampled0 = full_episode_rnad_targets(
        rewards=np.asarray([[1.0, -1.0]]),
        actors=np.asarray([0]),
        actions=np.asarray([0]),
        target_policy=target,
        regularization_policy=regularization,
        behavior_action_prob=np.asarray([0.25]),
        actor_values=np.asarray([0.0]),
        legal_mask=legal,
        eta=0.0,
    )
    sampled1 = full_episode_rnad_targets(
        rewards=np.asarray([[-1.0, 1.0]]),
        actors=np.asarray([0]),
        actions=np.asarray([1]),
        target_policy=target,
        regularization_policy=regularization,
        behavior_action_prob=np.asarray([0.75]),
        actor_values=np.asarray([0.0]),
        legal_mask=legal,
        eta=0.0,
    )
    expected_q = 0.25 * sampled0.q_values[0] + 0.75 * sampled1.q_values[0]
    np.testing.assert_allclose(expected_q, np.asarray([1.0, -1.0]))


def test_neurd_masks_illegal_action_gradients():
    logits = torch.zeros((1, 3), requires_grad=True)
    q_values = torch.tensor([[1.0, 1000.0, -1.0]])
    legal = torch.tensor([[True, False, True]])
    neurd_loss(logits, q_values, legal, beta=None).backward()
    assert logits.grad[0, 1] == 0.0


def test_polyak_and_regularization_policy_updates():
    online = torch.nn.Linear(2, 1, bias=False)
    target = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        online.weight.fill_(2.0)
        target.weight.fill_(0.0)
    polyak_update_(target, online, tau=0.25)
    torch.testing.assert_close(target.weight, torch.full_like(target.weight, 0.5))

    mixed = interpolate_regularization_policy(
        np.asarray([0.9, 0.1]), np.asarray([0.2, 0.8]), alpha=0.25
    )
    np.testing.assert_allclose(mixed, np.asarray([0.725, 0.275]))


def test_matching_pennies_reproduces_paper_first_fixed_point_and_converges():
    payoff = np.asarray([[1.0, -1.0], [-1.0, 1.0]])
    initial = np.asarray([0.999, 0.001])
    result = solve_normal_form_rnad(
        payoff,
        initial,
        initial,
        eta=0.2,
        outer_iterations=6,
        inner_steps=5_000,
        step_size=0.05,
    )
    first0, first1 = result.outer_history[0]
    np.testing.assert_allclose(first0, np.asarray([0.896, 0.104]), atol=0.002)
    np.testing.assert_allclose(first1, np.asarray([0.263, 0.737]), atol=0.002)
    np.testing.assert_allclose(result.policy0, np.asarray([0.5, 0.5]), atol=0.002)
    np.testing.assert_allclose(result.policy1, np.asarray([0.5, 0.5]), atol=0.002)


def test_kuhn_poker_approaches_known_value_with_small_nash_gap():
    payoff = kuhn_poker_payoff_matrix()
    uniform = np.full(64, 1.0 / 64.0)
    result = solve_normal_form_rnad(
        payoff,
        uniform,
        uniform,
        eta=0.2,
        outer_iterations=30,
        inner_steps=5_000,
        step_size=0.04,
    )
    value = float(result.policy0 @ payoff @ result.policy1)
    assert abs(value - (-1.0 / 18.0)) < 0.002
    assert zero_sum_nash_gap(payoff, result.policy0, result.policy1) < 0.01


def test_population_solver_finds_rock_paper_scissors_mixture():
    payoff = np.asarray(
        [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]
    )
    result = solve_symmetric_zero_sum_population(payoff)
    np.testing.assert_allclose(result["mixture"], np.full(3, 1.0 / 3.0))
    assert result["nash_gap"] < 1.0e-10


def test_population_solver_selects_dominant_available_policy():
    payoff = np.asarray(
        [[0.0, -1.0, -1.0], [1.0, 0.0, -1.0], [1.0, 1.0, 0.0]]
    )
    result = solve_symmetric_zero_sum_population(payoff)
    np.testing.assert_allclose(result["mixture"], [0.0, 0.0, 1.0])
    assert result["nash_gap"] == 0.0


def test_population_bootstrap_reports_stable_dominant_policy():
    counts = np.zeros((3, 3, 3), dtype=np.int64)

    def set_pair(left, right, wins, draws, losses):
        counts[left, right] = [wins, draws, losses]
        counts[right, left] = [losses, draws, wins]

    set_pair(0, 1, 100, 0, 900)
    set_pair(0, 2, 50, 0, 950)
    set_pair(1, 2, 100, 0, 900)
    result = bootstrap_symmetric_zero_sum_population(
        counts, samples=100, seed=17
    )
    assert result["samples"] == 100
    assert result["mixture_weight_ci95_low"][2] > 0.99
    assert result["support_probability"][2] == 1.0
    assert result["support_probability"][0] == 0.0
    assert result["support_probability"][1] == 0.0
