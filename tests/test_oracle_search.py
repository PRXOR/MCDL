import numpy as np
import pytest

from junqi.agents.belief_search import (
    BeliefConsistentSearchAgent,
    ExpectedValueRecoveredBeliefSearchAgent,
    PolicyGuidedRecoveredBeliefSearchAgent,
    RecoveredBeliefSearchAgent,
)
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.agents.oracle_search import OracleSearchAgent
from junqi.agents.public_belief_search import (
    PublicBeliefCFRResolverAgent,
    PublicBeliefResolverAgent,
    RecoveredBeliefLeafEvaluator,
    SampledCFRNode,
    sampled_cfr_root_action_values,
    solve_sampled_cfr,
)
from junqi.agents.recovered_search import RecoveredSearchAgent
from junqi.game.board import Board, initial_belief_mask
from junqi.game.config import GameConfig
from junqi.game.encoding import action_to_coords
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece
from junqi.train.sb3_env import make_sb3_opponent


def make_env() -> JunqiEnv:
    cfg = GameConfig(height=5, width=5, setup_rows=1, max_moves=40)
    env = JunqiEnv(cfg)
    env.board = Board(cfg)
    env.current_player = 0
    env.move_count = 0
    env.done = False
    env.winner = None
    return env


def place(env: JunqiEnv, r: int, c: int, player: int, piece: Piece) -> None:
    assert env.board is not None
    env.board.owner[r, c] = player
    env.board.piece[r, c] = int(piece)


def make_consistent_belief_env() -> JunqiEnv:
    env = JunqiEnv(GameConfig(height=5, width=5, setup_rows=1, max_moves=40))
    env.reset(seed=23)
    return env


def test_oracle_search_plays_legal_action():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 4, 4, 0, Piece.FLAG)
    place(env, 2, 3, 1, Piece.PLATOON)
    place(env, 0, 0, 1, Piece.FLAG)

    action = OracleSearchAgent(depth=2, top_k=8, seed=0).act(env, 0)

    assert action in env.legal_actions(0)


def test_oracle_search_rank_actions_are_sorted_and_legal():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 4, 4, 0, Piece.FLAG)
    place(env, 2, 3, 1, Piece.PLATOON)
    place(env, 0, 0, 1, Piece.FLAG)

    ranked = OracleSearchAgent(depth=2, top_k=8, seed=0).rank_actions(env, 0, limit=4)

    assert 1 <= len(ranked) <= 4
    assert all(action in env.legal_actions(0) for _, action in ranked)
    assert all(ranked[i][0] >= ranked[i + 1][0] for i in range(len(ranked) - 1))


def test_oracle_search_avoids_greedy_capture_that_allows_flag_loss():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 2, 1, 0, Piece.FLAG)
    place(env, 2, 3, 1, Piece.PLATOON)
    place(env, 1, 1, 1, Piece.CORPS)
    place(env, 0, 0, 1, Piece.FLAG)

    greedy_action = OracleExpertAgent(seed=0).act(env, 0)
    search_action = OracleSearchAgent(depth=2, top_k=8, seed=0).act(env, 0)

    assert action_to_coords(greedy_action, env.cfg) == (2, 2, 2, 3)
    assert action_to_coords(search_action, env.cfg) != (2, 2, 2, 3)


def test_oracle_search_can_be_constructed_as_training_opponent():
    opponent = make_sb3_opponent("oracle_search", seed=0)

    assert isinstance(opponent, OracleSearchAgent)


def test_oracle_search_training_opponent_accepts_depth_options():
    opponent = make_sb3_opponent("oracle_search:depth=3,top_k=5", seed=0)

    assert isinstance(opponent, OracleSearchAgent)
    assert opponent.depth == 3
    assert opponent.top_k == 5


def test_belief_search_ranks_consensus_legal_action():
    env = make_consistent_belief_env()

    agent = BeliefConsistentSearchAgent(
        depth=1,
        top_k=4,
        samples=3,
        min_agreement=0.0,
        min_margin=0.0,
        seed=0,
    )
    ranked = agent.rank_actions(env, 0, limit=3)

    assert 1 <= len(ranked) <= 3
    assert all(action in env.legal_actions(0) for _, action in ranked)
    assert agent.last_consensus_info["accepted"] == 1
    assert agent.last_consensus_info["samples"] == 3
    assert 0.0 <= agent.last_consensus_info["agreement"] <= 1.0
    assert sum(count for _, count in agent.last_action_votes) == 3
    assert agent.last_action_votes[0][0] == ranked[0][1]


def test_belief_search_can_be_constructed_as_training_opponent():
    opponent = make_sb3_opponent("belief_search:depth=3,top_k=5,samples=7,min_agreement=0.75,min_margin=0.25", seed=0)

    assert isinstance(opponent, BeliefConsistentSearchAgent)
    assert opponent.depth == 3
    assert opponent.top_k == 5
    assert opponent.samples == 7
    assert opponent.min_agreement == 0.75
    assert opponent.min_margin == 0.25


def test_recovered_search_plays_legal_action():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 4, 4, 0, Piece.FLAG)
    place(env, 2, 3, 1, Piece.PLATOON)
    place(env, 0, 0, 1, Piece.FLAG)

    action = RecoveredSearchAgent(depth=2, top_k=8, seed=0).act(env, 0)

    assert action in env.legal_actions(0)


def test_recovered_search_can_be_constructed_as_training_opponent():
    opponent = make_sb3_opponent("recovered_search:depth=2,top_k=6,tt_size=128,tie_break=first", seed=0)

    assert isinstance(opponent, RecoveredSearchAgent)
    assert opponent.depth == 2
    assert opponent.top_k == 6
    assert opponent.tt_size == 128
    assert opponent.tie_break == "first"


def test_recovered_search_can_preserve_explicit_root_candidates():
    env = make_consistent_belief_env()
    candidates = env.legal_actions(0)[-2:]
    agent = RecoveredSearchAgent(depth=1, top_k=1, seed=0)

    ranked = agent.rank_actions(env, 0, root_actions=candidates)

    assert len(ranked) == 2
    assert {action for _, action in ranked} == set(candidates)


def test_recovered_search_rejects_invalid_tie_break():
    try:
        make_sb3_opponent("recovered_search:tie_break=middle", seed=0)
    except ValueError as exc:
        assert "tie_break" in str(exc)
    else:
        raise AssertionError("invalid recovered_search tie_break should fail")


def test_recovered_belief_search_can_be_constructed_as_training_opponent():
    opponent = make_sb3_opponent(
        "recovered_belief_search:depth=1,top_k=3,samples=2,min_agreement=0.5,min_margin=0.0,time_limit_ms=50,tt_size=64",
        seed=0,
    )

    assert isinstance(opponent, RecoveredBeliefSearchAgent)
    assert opponent.depth == 1
    assert opponent.top_k == 3
    assert opponent.samples == 2
    assert opponent.time_limit_ms == 50
    assert opponent.tt_size == 64


def test_recovered_belief_search_ranks_consensus_legal_action():
    env = make_consistent_belief_env()

    agent = RecoveredBeliefSearchAgent(
        depth=1,
        top_k=3,
        samples=2,
        min_agreement=0.0,
        min_margin=0.0,
        time_limit_ms=50,
        seed=0,
    )
    ranked = agent.rank_actions(env, 0, limit=2)

    assert 1 <= len(ranked) <= 2
    assert all(action in env.legal_actions(0) for _, action in ranked)
    assert agent.last_consensus_info["accepted"] == 1


def test_expected_recovered_belief_search_uses_cross_sample_mean():
    env = make_consistent_belief_env()
    actions = env.legal_actions(0)[:2]
    agent = ExpectedValueRecoveredBeliefSearchAgent(
        depth=1,
        top_k=1,
        samples=3,
        min_agreement=0.0,
        min_margin=-1.0,
        time_limit_ms=0,
        seed=0,
    )
    rows = iter(
        [
            [(1000.0, actions[0]), (0.0, actions[1])],
            [(1.0, actions[1]), (0.0, actions[0])],
            [(1.0, actions[1]), (0.0, actions[0])],
        ]
    )
    agent._sample_env = lambda sampled_env, _player: sampled_env
    agent._fallback.rank_actions = lambda *_args, **_kwargs: next(rows)
    env.legal_actions = lambda _player=None: actions

    ranked = agent.rank_actions(env, 0)

    assert ranked[0][1] == actions[0]
    assert agent.last_consensus_info["agreement"] == 1.0 / 3.0


def test_expected_recovered_belief_search_can_be_constructed():
    opponent = make_sb3_opponent(
        "recovered_belief_expected_search:depth=1,top_k=3,samples=2,risk_penalty=0.5",
        seed=0,
    )

    assert isinstance(opponent, ExpectedValueRecoveredBeliefSearchAgent)
    assert opponent.samples == 2
    assert opponent.risk_penalty == 0.5


def test_policy_guided_belief_search_includes_policy_root_candidate():
    env = make_consistent_belief_env()
    selected = []

    def probability_fn(_observation, legal, **_kwargs):
        probabilities = np.zeros(env.num_actions, dtype=np.float64)
        action = int(np.flatnonzero(legal)[-1])
        probabilities[action] = 1.0
        selected.append(action)
        return probabilities

    agent = PolicyGuidedRecoveredBeliefSearchAgent(
        probability_fn,
        depth=1,
        top_k=1,
        samples=1,
        prior_top_k=1,
        min_agreement=0.0,
        min_margin=0.0,
        time_limit_ms=0,
        seed=5,
    )
    ranked = agent.rank_actions(env, 0, limit=1)

    assert ranked[0][1] == selected[0]
    assert ranked[0][1] in env.legal_actions(0)


def test_belief_determinization_conserves_live_and_dead_piece_counts():
    env = make_consistent_belief_env()
    assert env.board is not None
    opponent_positions = list(zip(*np.where(env.board.owner == 1)))
    dead_position = opponent_positions[0]
    env.board._clear(*dead_position)
    env.board.opponent_dead_belief_masks[0].append(initial_belief_mask(env.cfg))
    agent = RecoveredBeliefSearchAgent(
        depth=1,
        top_k=2,
        samples=1,
        min_agreement=0.0,
        min_margin=0.0,
        time_limit_ms=0,
        seed=7,
    )

    for _ in range(20):
        sampled = agent.sample_total_opponent_summary(env, 0)
        assert sampled == {
            piece: count for piece, count in env.cfg.pieces.items() if count > 0
        }


def test_belief_fallback_reuses_samples_instead_of_true_board_search():
    env = make_consistent_belief_env()
    agent = RecoveredBeliefSearchAgent(
        depth=1,
        top_k=2,
        samples=2,
        min_agreement=2.0,
        min_margin=2.0,
        time_limit_ms=0,
        seed=11,
    )
    ranked = agent.rank_actions(env, env.current_player, limit=2)
    assert ranked == []
    assert agent.last_consensus_info["accepted"] == 0

    def reject_true_board_search(*_args, **_kwargs):
        raise AssertionError("fallback leaked into true-board search")

    agent._fallback.act = reject_true_board_search
    action = agent.fallback_action(env, env.current_player)
    assert action in env.legal_actions()


def test_public_belief_resolver_plays_legal_action_and_reports_search():
    env = make_consistent_belief_env()
    agent = PublicBeliefResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        rollout_horizon=2,
        root_samples=2,
        candidate_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        seed=91,
    )

    action = agent.act(env, env.current_player)

    assert action in env.legal_actions()
    assert agent.last_search_info["candidates"] == 2
    assert agent.last_search_info["root_samples"] == 2
    assert 0.0 <= agent.last_search_info["agreement"] <= 1.0


def test_sampled_cfr_converges_to_matching_pennies_equilibrium():
    opponent_information_set = b"opponent"

    def opponent_node(root_action: int) -> SampledCFRNode:
        return SampledCFRNode(
            player=1,
            information_set=opponent_information_set,
            actions=(0, 1),
            children=tuple(
                SampledCFRNode.terminal(
                    1.0 if opponent_action == root_action else -1.0
                )
                for opponent_action in (0, 1)
            ),
        )

    root = SampledCFRNode(
        player=0,
        information_set=b"root",
        actions=(0, 1),
        children=(opponent_node(0), opponent_node(1)),
    )

    result = solve_sampled_cfr([root], iterations=2_000)

    np.testing.assert_allclose(
        result.average_strategies[(0, b"root")], [0.5, 0.5], atol=0.03
    )
    np.testing.assert_allclose(
        result.average_strategies[(1, opponent_information_set)],
        [0.5, 0.5],
        atol=0.03,
    )
    assert result.information_sets == 2
    assert result.merged_nodes == 1
    np.testing.assert_allclose(
        sampled_cfr_root_action_values([root], result), [0.0, 0.0], atol=0.03
    )
    assert np.all(result.cumulative_regrets[(0, b"root")] >= 0.0)


def test_sampled_cfr_uses_validated_initial_regrets():
    root = SampledCFRNode(
        player=0,
        information_set=b"root-prior",
        actions=(10, 20),
        children=(
            SampledCFRNode.terminal(0.0),
            SampledCFRNode.terminal(0.0),
        ),
    )

    result = solve_sampled_cfr(
        [root],
        iterations=1,
        initial_regrets={(0, b"root-prior"): np.asarray([3.0, 1.0])},
    )

    np.testing.assert_allclose(
        result.average_strategies[(0, b"root-prior")], [0.75, 0.25]
    )
    with pytest.raises(ValueError, match="initial regrets are invalid"):
        solve_sampled_cfr(
            [root],
            iterations=1,
            initial_regrets={(0, b"root-prior"): np.asarray([1.0, -1.0])},
        )
    with pytest.raises(ValueError, match="key is unknown"):
        solve_sampled_cfr(
            [root],
            iterations=1,
            initial_regrets={(0, b"missing"): np.asarray([1.0, 1.0])},
        )


def test_sampled_cfr_external_sampling_emits_signed_counterfactual_regrets():
    opponent_information_set = b"opponent"

    def opponent_node(root_action: int) -> SampledCFRNode:
        return SampledCFRNode(
            player=1,
            information_set=opponent_information_set,
            actions=(0, 1),
            children=tuple(
                SampledCFRNode.terminal(
                    1.0 if opponent_action == root_action else -1.0
                )
                for opponent_action in (0, 1)
            ),
        )

    root = SampledCFRNode(
        player=0,
        information_set=b"root",
        actions=(0, 1),
        children=(opponent_node(0), opponent_node(1)),
    )

    result = solve_sampled_cfr(
        [root],
        iterations=64,
        external_sampling_rng=np.random.default_rng(397),
    )

    samples = result.external_regret_samples
    strategy_samples = result.external_strategy_samples
    assert len(samples) == 128
    assert len(strategy_samples) == 192
    assert sum(sample.player == 0 for sample in strategy_samples) == 64
    assert sum(sample.player == 1 for sample in strategy_samples) == 128
    assert {sample.traverser for sample in samples} == {0, 1}
    assert {sample.iteration for sample in samples} == set(range(1, 65))
    assert any(np.any(sample.regrets > 0.0) for sample in samples)
    assert any(np.any(sample.regrets < 0.0) for sample in samples)
    for sample in samples:
        assert sample.information_key[0] == sample.traverser
        assert sample.regrets.shape == sample.strategy.shape == (2,)
        assert sample.cumulative_regrets.shape == (2,)
        assert np.all(sample.cumulative_regrets >= 0.0)
        total = float(sample.cumulative_regrets.sum())
        expected = (
            sample.cumulative_regrets / total
            if total > 1.0e-12
            else np.full(2, 0.5)
        )
        np.testing.assert_allclose(sample.strategy, expected)
        assert abs(float(sample.strategy @ sample.regrets)) < 1.0e-10
        assert sample.chance_sampling_reach == 1.0
        assert 0.0 < sample.opponent_sampling_reach <= 1.0
    for sample in strategy_samples:
        assert sample.player != sample.traverser
        assert sample.information_key[0] == sample.player
        assert sample.strategy.shape == (2,)
        assert np.isclose(sample.strategy.sum(), 1.0)
        assert sample.chance_sampling_reach == 1.0
        assert 0.0 < sample.opponent_sampling_reach <= 1.0


def test_sampled_cfr_records_exact_preupdate_synchronous_regret_delta():
    root = SampledCFRNode(
        player=0,
        information_set=b"synchronous-root",
        actions=(0, 1),
        children=(
            SampledCFRNode.terminal(1.0),
            SampledCFRNode.terminal(-1.0),
        ),
    )

    result = solve_sampled_cfr(
        [root], iterations=3, synchronous_regret_iterations=(1, 3)
    )

    samples = result.synchronous_regret_samples
    assert [sample.iteration for sample in samples] == [1, 3]
    first = samples[0]
    np.testing.assert_allclose(first.cumulative_regrets, [0.0, 0.0])
    np.testing.assert_allclose(first.strategy, [0.5, 0.5])
    np.testing.assert_allclose(first.regrets, [1.0, -1.0])
    assert abs(float(first.strategy @ first.regrets)) < 1.0e-12
    with pytest.raises(ValueError, match="outside the solve horizon"):
        solve_sampled_cfr(
            [root], iterations=3, synchronous_regret_iterations=(0,)
        )


def test_sampled_cfr_recursive_action_baseline_is_unbiased_and_reduces_variance():
    def tree() -> SampledCFRNode:
        return SampledCFRNode(
            player=0,
            information_set=b"baseline-root",
            actions=(0, 1),
            children=(
                SampledCFRNode(
                    player=1,
                    information_set=b"baseline-left",
                    actions=(10, 11),
                    children=(
                        SampledCFRNode.terminal(1.0),
                        SampledCFRNode.terminal(-1.0),
                    ),
                    action_baselines=(1.0, -1.0),
                ),
                SampledCFRNode(
                    player=1,
                    information_set=b"baseline-right",
                    actions=(20, 21),
                    children=(
                        SampledCFRNode.terminal(-1.0),
                        SampledCFRNode.terminal(1.0),
                    ),
                    action_baselines=(-1.0, 1.0),
                ),
            ),
        )

    zero_samples = []
    baseline_samples = []
    for seed in range(300):
        zero = solve_sampled_cfr(
            [tree()],
            iterations=1,
            external_sampling_rng=np.random.default_rng(seed),
        )
        baseline = solve_sampled_cfr(
            [tree()],
            iterations=1,
            external_sampling_rng=np.random.default_rng(seed),
            use_action_baselines=True,
        )
        zero_root = next(
            sample
            for sample in zero.external_regret_samples
            if sample.information_key == (0, b"baseline-root")
        )
        baseline_root = next(
            sample
            for sample in baseline.external_regret_samples
            if sample.information_key == (0, b"baseline-root")
        )
        zero_samples.append(float(zero_root.regrets[0]))
        baseline_samples.append(float(baseline_root.regrets[0]))

    assert abs(float(np.mean(zero_samples))) < 0.1
    assert np.var(zero_samples) > 0.4
    np.testing.assert_allclose(baseline_samples, 0.0, atol=1.0e-12)


def test_sampled_cfr_rejects_malformed_action_baselines():
    root = SampledCFRNode(
        player=0,
        information_set=b"bad-baseline",
        actions=(0, 1),
        children=(SampledCFRNode.terminal(0.0), SampledCFRNode.terminal(0.0)),
        action_baselines=(0.0,),
    )
    with pytest.raises(ValueError, match="action baselines"):
        solve_sampled_cfr([root], iterations=1, use_action_baselines=True)


def test_sampled_cfr_external_sampling_repeats_are_indexed_per_iteration():
    root = SampledCFRNode(
        player=0,
        information_set=b"repeat-root",
        actions=(0, 1),
        children=(SampledCFRNode.terminal(1.0), SampledCFRNode.terminal(-1.0)),
    )
    result = solve_sampled_cfr(
        [root],
        iterations=2,
        external_sampling_rng=np.random.default_rng(9),
        external_sampling_repeats=3,
    )
    root_samples = [
        sample
        for sample in result.external_regret_samples
        if sample.information_key == (0, b"repeat-root")
    ]
    assert len(root_samples) == 6
    assert [sample.external_sample_index for sample in root_samples] == [
        0,
        1,
        2,
        0,
        1,
        2,
    ]


def test_sampled_cfr_chance_enumeration_removes_root_truth_variance():
    def chance_root(left: float, right: float) -> SampledCFRNode:
        return SampledCFRNode(
            player=0,
            information_set=b"shared-chance-root",
            actions=(0, 1),
            children=(
                SampledCFRNode.terminal(left),
                SampledCFRNode.terminal(right),
            ),
        )

    roots = [chance_root(1.0, -1.0), chance_root(-1.0, 1.0)]
    sampled = solve_sampled_cfr(
        roots,
        iterations=1,
        external_sampling_rng=np.random.default_rng(11),
        external_sampling_repeats=300,
    )
    stratified = solve_sampled_cfr(
        roots,
        iterations=1,
        external_sampling_rng=np.random.default_rng(11),
        external_sampling_repeats=300,
        external_enumerate_chance=True,
    )
    sampled_values = [
        sample.regrets[0]
        for sample in sampled.external_regret_samples
        if sample.information_key == (0, b"shared-chance-root")
    ]
    stratified_values = [
        sample.regrets[0]
        for sample in stratified.external_regret_samples
        if sample.information_key == (0, b"shared-chance-root")
    ]
    assert len(sampled_values) == len(stratified_values) == 300
    assert np.var(sampled_values) > 0.9
    np.testing.assert_allclose(stratified_values, 0.0, atol=1.0e-12)
    assert all(
        sample.chance_sampling_reach == 1.0
        for sample in stratified.external_regret_samples
        if sample.information_key == (0, b"shared-chance-root")
    )


def test_public_belief_cfr_resolver_plays_legal_action_and_reports_search():
    env = make_consistent_belief_env()
    agent = PublicBeliefCFRResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        rollout_horizon=2,
        root_samples=2,
        root_top_k=2,
        action_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        cfr_iterations=32,
        seed=191,
    )

    action = agent.act(env, env.current_player)

    assert action in env.legal_actions()
    assert agent.last_search_info["candidates"] == 2
    assert agent.last_search_info["root_samples"] == 2
    assert agent.last_search_info["information_sets"] >= 1
    assert agent.last_search_info["decision_nodes"] >= 2
    assert agent.last_search_info["leaf_nodes"] >= 1
    assert np.isclose(sum(agent.last_root_strategy.values()), 1.0)
    assert agent.last_root_strategy.keys() == agent.last_root_action_values.keys()
    assert agent.last_root_strategy.keys() == agent.last_root_advantages.keys()
    assert agent.last_root_strategy.keys() == agent.last_root_regrets.keys()
    weighted_advantage = sum(
        agent.last_root_strategy[action] * agent.last_root_advantages[action]
        for action in agent.last_root_strategy
    )
    assert abs(weighted_advantage) < 1.0e-8
    assert len(agent.last_information_sets) == agent.last_search_info[
        "information_sets"
    ]
    assert sum(
        record.occurrences for record in agent.last_information_sets
    ) == agent.last_search_info["decision_nodes"]
    root_records = [record for record in agent.last_information_sets if record.is_root]
    assert len(root_records) == 1
    assert root_records[0].player_role == 0
    assert root_records[0].depth == 0
    for record in agent.last_information_sets:
        assert record.observation.shape == env.observe(record.player).shape
        assert record.legal_mask.shape == env.legal_mask(record.player).shape
        assert record.average_strategy.shape == (len(record.actions),)
        assert record.cumulative_regrets.shape == (len(record.actions),)
        assert np.isclose(record.average_strategy.sum(), 1.0)
        assert np.all(record.cumulative_regrets >= 0.0)
        assert all(record.legal_mask[action] for action in record.actions)
        assert record.occurrences >= 1
    assert agent.last_external_regret_samples == []
    assert agent.last_external_strategy_samples == []
    assert agent.last_synchronous_regret_samples == []


def test_public_belief_cfr_resolver_applies_root_regret_prior_once():
    env = make_consistent_belief_env()
    calls = []

    def root_prior(prior_env, player, actions, iterations):
        calls.append((prior_env.move_count, player, actions, iterations))
        return np.asarray([1.0, 0.0], dtype=np.float64)

    agent = PublicBeliefCFRResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        rollout_horizon=1,
        root_samples=2,
        root_top_k=2,
        action_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        cfr_iterations=1,
        root_regret_prior=root_prior,
        seed=193,
    )

    ranked = agent.rank_actions(env, env.current_player)

    assert len(calls) == 1
    assert calls[0][1] == env.current_player
    assert calls[0][2] == tuple(action for _score, action in ranked)
    assert calls[0][3] == 1
    assert agent.last_search_info["root_prior_enabled"] == 1
    assert agent.last_search_info["root_prior_mass"] == pytest.approx(1.0)
    assert agent.last_search_info["root_prior_final_kl"] == pytest.approx(0.0)
    assert ranked[0][0] == pytest.approx(1.0)


def test_public_belief_cfr_resolver_applies_observation_only_information_priors():
    env = make_consistent_belief_env()
    calls = []

    def information_prior(inputs):
        calls.append(inputs)
        priors = []
        for item in inputs:
            assert item.observation.flags.writeable is False
            assert item.legal_mask.flags.writeable is False
            assert all(item.legal_mask[action] for action in item.actions)
            values = np.zeros(len(item.actions), dtype=np.float64)
            values[0] = 2.0
            priors.append(values)
        return priors

    agent = PublicBeliefCFRResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        rollout_horizon=2,
        root_samples=2,
        root_top_k=2,
        action_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        cfr_iterations=1,
        information_regret_prior_batch_fn=information_prior,
        collect_external_regrets=True,
        seed=195,
    )

    ranked = agent.rank_actions(env, env.current_player)

    assert len(calls) == 1
    assert len(calls[0]) == agent.last_search_info["information_sets"]
    assert sum(item.is_root for item in calls[0]) == 1
    assert agent.last_search_info["information_prior_enabled"] == 1
    assert agent.last_search_info["information_prior_sets"] == len(calls[0])
    assert ranked[0][0] == pytest.approx(1.0)
    assert agent.last_external_strategy_samples
    for sample in agent.last_external_regret_samples:
        assert sample.cumulative_regrets[0] == pytest.approx(2.0)
        assert np.all(sample.cumulative_regrets[1:] == 0.0)
    for sample in agent.last_external_strategy_samples:
        assert sample.strategy[0] == pytest.approx(1.0)
        assert np.all(sample.strategy[1:] == 0.0)


def test_public_belief_cfr_resolver_rejects_ambiguous_regret_priors():
    with pytest.raises(ValueError, match="mutually exclusive"):
        PublicBeliefCFRResolverAgent(
            lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
            root_regret_prior=lambda *_args: np.ones(1),
            information_regret_prior_batch_fn=lambda _inputs: (),
        )


def test_public_belief_cfr_resolver_exposes_nonleaky_external_regret_samples():
    env = make_consistent_belief_env()
    agent = PublicBeliefCFRResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        rollout_horizon=2,
        root_samples=2,
        root_top_k=2,
        action_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        cfr_iterations=16,
        collect_external_regrets=True,
        seed=192,
    )

    action = agent.act(env, env.current_player)

    assert action in env.legal_actions()
    samples = agent.last_external_regret_samples
    strategy_samples = agent.last_external_strategy_samples
    assert samples
    assert strategy_samples
    assert len(samples) == agent.last_search_info["external_regret_samples"]
    assert len(strategy_samples) == agent.last_search_info[
        "external_strategy_samples"
    ]
    assert {sample.traverser for sample in samples} == {0, 1}
    for sample in samples:
        state = sample.information_state
        assert sample.traverser == state.player_role
        assert (
            sample.regrets.shape
            == sample.cumulative_regrets.shape
            == sample.strategy.shape
            == (len(state.actions),)
        )
        assert np.all(sample.cumulative_regrets >= 0.0)
        assert abs(float(sample.strategy @ sample.regrets)) < 1.0e-6
        assert state.observation.shape == env.observe(state.player).shape
        assert all(state.legal_mask[action] for action in state.actions)
        assert 1 <= sample.iteration <= 16
        assert 0.0 < sample.chance_sampling_reach <= 1.0
        assert 0.0 < sample.opponent_sampling_reach <= 1.0
    for sample in strategy_samples:
        state = sample.information_state
        assert sample.player_role == state.player_role
        assert sample.player_role != sample.traverser
        assert sample.strategy.shape == (len(state.actions),)
        assert np.isclose(sample.strategy.sum(), 1.0)
        assert all(state.legal_mask[action] for action in state.actions)


def test_public_belief_cfr_resolver_populates_successor_action_baselines():
    env = make_consistent_belief_env()
    baseline_calls = []

    def baseline(successors, root_player):
        baseline_calls.append((len(successors), root_player))
        return np.zeros(len(successors), dtype=np.float32)

    agent = PublicBeliefCFRResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        action_baseline_batch_fn=baseline,
        rollout_horizon=2,
        root_samples=2,
        root_top_k=2,
        action_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        cfr_iterations=8,
        collect_external_regrets=True,
        seed=194,
    )

    action = agent.act(env, env.current_player)

    assert action in env.legal_actions()
    assert baseline_calls
    assert {root_player for _rows, root_player in baseline_calls} == {
        env.current_player
    }
    assert agent.last_search_info["action_baseline_nodes"] > 0
    assert agent.last_external_regret_samples


def test_public_belief_cfr_resolver_exposes_first_synchronous_updates():
    env = make_consistent_belief_env()
    agent = PublicBeliefCFRResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        rollout_horizon=2,
        root_samples=2,
        root_top_k=2,
        action_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        cfr_iterations=4,
        collect_synchronous_regrets=True,
        seed=194,
    )

    action = agent.act(env, env.current_player)

    assert action in env.legal_actions()
    samples = agent.last_synchronous_regret_samples
    assert samples
    assert len(samples) == agent.last_search_info["synchronous_regret_samples"]
    assert {sample.iteration for sample in samples} == {1}
    assert sum(sample.information_state.is_root for sample in samples) == 1
    for sample in samples:
        assert np.all(sample.cumulative_regrets == 0.0)
        assert abs(float(sample.strategy @ sample.regrets)) < 1.0e-6
        assert np.isnan(sample.chance_sampling_reach)
        assert np.isnan(sample.opponent_sampling_reach)


def test_public_belief_cfr_resolver_uses_optional_candidate_prior():
    env = make_consistent_belief_env()

    class CandidatePrior:
        def __init__(self):
            self.calls = 0

        def rank_actions(self, state, actor, *, limit=None):
            self.calls += 1
            actions = list(reversed(state.legal_actions(actor)))
            if limit is not None:
                actions = actions[:limit]
            return [(float(len(actions) - index), action) for index, action in enumerate(actions)]

    prior = CandidatePrior()
    agent = PublicBeliefCFRResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        rollout_horizon=2,
        root_samples=2,
        root_top_k=2,
        action_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        cfr_iterations=8,
        candidate_ranker=prior,
        seed=193,
    )

    action = agent.act(env, env.current_player)

    assert action in env.legal_actions()
    assert prior.calls > 0


def test_public_belief_cfr_resolver_can_limit_candidate_prior_to_nonroot():
    env = make_consistent_belief_env()
    root_move = env.move_count

    class CandidatePrior:
        def __init__(self):
            self.move_counts = []

        def rank_actions(self, state, actor, *, limit=None):
            self.move_counts.append(state.move_count)
            actions = state.legal_actions(actor)[:limit]
            return [(1.0, action) for action in actions]

    prior = CandidatePrior()
    agent = PublicBeliefCFRResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        rollout_horizon=2,
        root_samples=2,
        root_top_k=2,
        action_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        cfr_iterations=8,
        candidate_ranker=prior,
        candidate_ranker_at_root=False,
        seed=194,
    )

    action = agent.act(env, env.current_player)

    assert action in env.legal_actions()
    assert prior.move_counts
    assert all(move_count > root_move for move_count in prior.move_counts)


def test_public_belief_cfr_resolver_prefers_root_specific_candidate_ranker():
    env = make_consistent_belief_env()

    class CandidatePrior:
        def __init__(self):
            self.calls = 0

        def rank_actions(self, state, actor, *, limit=None):
            self.calls += 1
            actions = state.legal_actions(actor)[:limit]
            return [(1.0, action) for action in actions]

    shared_prior = CandidatePrior()
    root_prior = CandidatePrior()
    agent = PublicBeliefCFRResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        rollout_horizon=1,
        root_samples=2,
        root_top_k=2,
        action_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        cfr_iterations=8,
        candidate_ranker=shared_prior,
        root_candidate_ranker=root_prior,
        seed=195,
    )

    action = agent.act(env, env.current_player)

    assert action in env.legal_actions()
    assert root_prior.calls > 0
    assert shared_prior.calls == 0


def test_public_belief_resolver_exposes_common_truth_candidate_branches():
    env = make_consistent_belief_env()
    agent = PublicBeliefResolverAgent(
        lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
        rollout_horizon=2,
        root_samples=3,
        candidate_top_k=2,
        candidate_samples=2,
        search_depth=1,
        search_top_k=2,
        seed=93,
    )
    candidates, branches = agent.sample_candidate_branches(env, env.current_player)
    assert len(candidates) == 2
    assert len(branches) == 6
    for sample in range(3):
        selected = [branch for branch in branches if branch.sample_index == sample]
        assert [branch.action for branch in selected] == candidates
        assert [branch.candidate_index for branch in selected] == [0, 1]
        assert all(branch.env.move_count >= env.move_count + 1 for branch in selected)


def test_public_belief_resolver_is_invariant_to_hidden_truth_swap():
    left = make_consistent_belief_env()
    right = left.clone()
    assert right.board is not None
    hidden = list(
        zip(*np.where((right.board.owner == 1) & ~right.board.revealed))
    )
    first = hidden[0]
    second = next(
        position
        for position in hidden[1:]
        if right.board.piece[position] != right.board.piece[first]
    )
    right.board.piece[first], right.board.piece[second] = (
        right.board.piece[second],
        right.board.piece[first],
    )

    def make_agent():
        return PublicBeliefResolverAgent(
            lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
            rollout_horizon=2,
            root_samples=2,
            candidate_top_k=2,
            candidate_samples=2,
            search_depth=1,
            search_top_k=2,
            seed=92,
        )

    left_ranked = make_agent().rank_actions(left, 0)
    right_ranked = make_agent().rank_actions(right, 0)

    assert left_ranked == right_ranked


def test_public_belief_cfr_resolver_is_invariant_to_hidden_truth_swap():
    left = make_consistent_belief_env()
    right = left.clone()
    assert right.board is not None
    hidden = list(
        zip(*np.where((right.board.owner == 1) & ~right.board.revealed))
    )
    first = hidden[0]
    second = next(
        position
        for position in hidden[1:]
        if right.board.piece[position] != right.board.piece[first]
    )
    right.board.piece[first], right.board.piece[second] = (
        right.board.piece[second],
        right.board.piece[first],
    )

    def make_agent():
        return PublicBeliefCFRResolverAgent(
            lambda leaves, _root: np.zeros(len(leaves), dtype=np.float32),
            rollout_horizon=2,
            root_samples=2,
            root_top_k=2,
            action_top_k=2,
            candidate_samples=2,
            search_depth=1,
            search_top_k=2,
            cfr_iterations=16,
            seed=192,
        )

    left_ranked = make_agent().rank_actions(left, 0)
    right_ranked = make_agent().rank_actions(right, 0)

    assert left_ranked == right_ranked


def test_recovered_belief_leaf_is_invariant_to_hidden_truth_swap():
    left = make_consistent_belief_env()
    right = left.clone()
    hidden = list(zip(*np.where((right.board.owner == 1) & ~right.board.revealed)))
    first = hidden[0]
    second = next(
        position
        for position in hidden[1:]
        if right.board.piece[position] != right.board.piece[first]
    )
    right.board.piece[first], right.board.piece[second] = (
        right.board.piece[second],
        right.board.piece[first],
    )
    left_value = RecoveredBeliefLeafEvaluator(samples=3, seed=99)([left], 0)
    right_value = RecoveredBeliefLeafEvaluator(samples=3, seed=99)([right], 0)
    np.testing.assert_allclose(left_value, right_value)
