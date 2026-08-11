import numpy as np

from junqi.game import encoding
from junqi.game.board import Board
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece
from junqi.agents.deployment_policy import (
    DeploymentPolicyAgent,
    ExploratoryPolicyRanker,
    discretize_distribution,
    eagerness_ratio,
    prepare_deployment_distribution,
    prepare_anchored_budgeted_distribution,
    prepare_policy_distribution,
    repetition_filtered_mask,
)


def test_continuous_policy_distribution_only_masks_and_normalizes():
    probabilities = np.asarray([0.01, 0.09, 0.3, 0.6], dtype=np.float64)
    legal = np.asarray([True, False, True, True])
    actual = prepare_policy_distribution(
        probabilities,
        legal,
        mode="continuous",
        threshold=0.5,
        bins=1,
    )
    expected = np.asarray([0.01, 0.0, 0.3, 0.6]) / 0.91
    np.testing.assert_allclose(actual, expected)


def test_thresholded_policy_distribution_does_not_quantize_kept_mass():
    probabilities = np.asarray([0.51, 0.29, 0.19, 0.01], dtype=np.float64)
    legal = np.ones(4, dtype=bool)
    actual = prepare_policy_distribution(
        probabilities,
        legal,
        mode="thresholded",
        threshold=0.02,
        bins=2,
    )
    np.testing.assert_allclose(actual, np.asarray([0.51, 0.29, 0.19, 0.0]) / 0.99)


def test_budgeted_policy_uses_discrete_support_with_continuous_mass():
    probabilities = np.asarray([0.51, 0.29, 0.19, 0.01], dtype=np.float64)
    legal = np.ones(4, dtype=bool)
    discrete = prepare_policy_distribution(
        probabilities, legal, mode="discrete", threshold=0.0, bins=4
    )
    actual = prepare_policy_distribution(
        probabilities, legal, mode="budgeted", threshold=0.0, bins=4
    )
    np.testing.assert_array_equal(actual > 0.0, discrete > 0.0)
    np.testing.assert_allclose(actual, np.asarray([0.51, 0.29, 0.0, 0.0]) / 0.8)


def test_anchored_budgeted_policy_keeps_baseline_support_after_current_shift():
    support = np.asarray([0.51, 0.29, 0.19, 0.01])
    current = np.asarray([0.1, 0.2, 0.6, 0.1])
    legal = np.ones(4, dtype=bool)
    actual = prepare_anchored_budgeted_distribution(
        current, support, legal, threshold=0.0, bins=4
    )
    np.testing.assert_allclose(actual, np.asarray([0.1, 0.2, 0.0, 0.0]) / 0.3)


def test_threshold_and_discretization_remove_tail_on_probability_grid():
    probs = np.asarray([0.7, 0.2, 0.099, 0.001])
    legal = np.ones(4, dtype=bool)
    deployed = prepare_deployment_distribution(
        probs, legal, threshold=0.01, bins=10
    )
    assert np.isclose(deployed.sum(), 1.0)
    assert deployed[3] == 0.0
    np.testing.assert_allclose(deployed * 10, np.round(deployed * 10))


def test_discretization_is_descending_and_exactly_normalized():
    deployed = discretize_distribution(np.asarray([0.51, 0.29, 0.20]), bins=10)
    np.testing.assert_array_equal(deployed, np.asarray([0.6, 0.3, 0.1]))
    assert np.isclose(deployed.sum(), 1.0)


def test_repetition_filter_blocks_quiet_reverse_when_alternative_exists():
    cfg = GameConfig()
    env = JunqiEnv(cfg)
    env.board = Board(cfg)
    env.current_player = 0
    env.board.owner[1, 1] = 0
    env.board.piece[1, 1] = int(Piece.PLATOON)
    env.board.owner[0, 0] = 0
    env.board.piece[0, 0] = int(Piece.FLAG)
    env.board.owner[4, 4] = 1
    env.board.piece[4, 4] = int(Piece.FLAG)
    env._public_move_history = [(0, (1, 0), (1, 1), False)]

    reverse = encoding.coords_to_action(1, 1, 2, cfg)
    assert env.legal_mask(0)[reverse]
    filtered = repetition_filtered_mask(env, 0)
    assert not filtered[reverse]
    assert filtered.sum() > 0


def test_eagerness_transform_is_bounded_and_monotonic():
    values = [eagerness_ratio(x, alpha=2.0) for x in (0.0, 0.25, 0.5, 1.0)]
    assert values == sorted(values)
    assert values[0] == 0.0
    assert values[-1] == 1.0
    assert values[2] > 0.5


def test_deployment_agent_is_seeded_and_provider_sees_only_public_inputs():
    env = JunqiEnv(GameConfig(belief_version=4))
    env.reset(seed=13)
    calls = []

    def uniform_provider(observation, legal_mask, *, player, eagerness):
        calls.append((observation.copy(), legal_mask.copy(), player, eagerness))
        return legal_mask.astype(np.float64)

    first = DeploymentPolicyAgent(uniform_provider, seed=77, bins=100)
    second = DeploymentPolicyAgent(uniform_provider, seed=77, bins=100)
    assert first.act(env, 0) == second.act(env, 0)
    assert len(calls) == 2
    assert calls[0][0].shape == (env.obs_size,)
    assert calls[0][1].shape == (env.num_actions,)
    assert calls[0][2] == 0


def test_deployment_agent_passes_raw_progress_to_transforming_provider():
    env = JunqiEnv(GameConfig(belief_version=4, max_no_combat_moves=100))
    env.reset(seed=17)
    env._no_combat_count = 50

    class TransformingProvider:
        def __init__(self):
            self.eagerness = None

        @staticmethod
        def transform_eagerness(value):
            return eagerness_ratio(value, 2.0)

        def __call__(self, _observation, legal_mask, *, player, eagerness):
            del player
            self.eagerness = eagerness
            return legal_mask.astype(np.float64)

    provider = TransformingProvider()
    agent = DeploymentPolicyAgent(provider, policy_mode="continuous", seed=3)
    agent.distribution(env, 0)
    assert provider.eagerness == 0.5


def test_deployment_agent_ranks_every_legal_action_stably():
    env = JunqiEnv(GameConfig(belief_version=4))
    env.reset(seed=19)
    legal = env.legal_actions(0)
    preferred = legal[-1]

    def provider(_observation, legal_mask, *, player, eagerness):
        del player, eagerness
        probabilities = legal_mask.astype(np.float64)
        probabilities[preferred] = 100.0
        return probabilities

    agent = DeploymentPolicyAgent(provider, policy_mode="continuous", seed=3)
    ranked = agent.rank_actions(env, 0)
    assert ranked[0][1] == preferred
    assert {action for _score, action in ranked} == set(legal)
    assert len(agent.rank_actions(env, 0, limit=3)) == 3


def test_exploratory_policy_ranker_is_information_state_deterministic():
    env = JunqiEnv(GameConfig(belief_version=4))
    env.reset(seed=23)

    def provider(_observation, legal_mask, *, player, eagerness):
        del player, eagerness
        scores = np.arange(len(legal_mask), dtype=np.float64)
        return np.where(legal_mask, scores + 1.0, 0.0)

    base = DeploymentPolicyAgent(provider, policy_mode="continuous", seed=9)
    ranker = ExploratoryPolicyRanker(base, exploratory_slots=1, seed=11)
    first = ranker.rank_actions(env, 0, limit=4)
    second = ranker.rank_actions(env.clone(), 0, limit=4)
    assert first == second
    policy_top = base.rank_actions(env, 0)
    assert first[:3] == policy_top[:3]
    assert first[3] in policy_top[3:]
