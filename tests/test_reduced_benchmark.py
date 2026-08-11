import numpy as np
import pytest

import junqi.game.reduced_benchmark as reduced_benchmark
from junqi.game import encoding
from junqi.game.config import GameConfig
from junqi.game.pieces import Piece
from junqi.game.reduced_benchmark import (
    ReducedJunqiTree,
    enumerate_reduced_layouts,
    make_reduced_initial_env,
    reduced_benchmark_mask,
)
from scripts.analyze_reduced_rnad_coverage import _training_weight_coverage


def _config(max_moves: int = 1) -> GameConfig:
    return GameConfig(
        height=4,
        width=5,
        setup_rows=2,
        board_type="junqi",
        max_moves=max_moves,
        belief_version=4,
        shaping=False,
        pieces={Piece.FLAG: 1, Piece.ENGINEER: 1, Piece.PLATOON: 1},
    )


def _expanded_chance_config(max_moves: int = 1) -> GameConfig:
    return GameConfig(
        height=4,
        width=5,
        setup_rows=2,
        board_type="junqi",
        max_moves=max_moves,
        belief_version=4,
        shaping=False,
        pieces={
            Piece.FLAG: 1,
            Piece.ENGINEER: 1,
            Piece.PLATOON: 1,
            Piece.COMPANY: 1,
        },
    )


def test_reduced_layouts_match_micro_setup_support():
    cfg = _config()
    layouts0 = enumerate_reduced_layouts(cfg, 0)
    layouts1 = enumerate_reduced_layouts(cfg, 1)
    assert len(layouts0) == 4
    assert len(layouts1) == 4
    assert len(set(layouts0)) == len(layouts0)
    assert len(set(layouts1)) == len(layouts1)

    env = make_reduced_initial_env(cfg, layouts0[0], layouts1[0])
    assert np.count_nonzero(env.board.owner == 0) == 3
    assert np.count_nonzero(env.board.owner == 1) == 3
    assert env.current_player == 0
    reduced = reduced_benchmark_mask(env, 0)
    assert reduced.any()
    for action in np.flatnonzero(reduced):
        _fr, _fc, tr, tc = encoding.action_to_coords(int(action), cfg)
        assert env.board.owner[tr, tc] == 1


def test_expanded_reduced_layouts_add_only_hidden_frontline_permutations():
    cfg = _expanded_chance_config()
    layouts0 = enumerate_reduced_layouts(cfg, 0)
    layouts1 = enumerate_reduced_layouts(cfg, 1)
    assert len(layouts0) == 12
    assert len(layouts1) == 12
    assert len(set(layouts0)) == len(layouts0)
    assert len(set(layouts1)) == len(layouts1)
    assert all(layout.company_cell is not None for layout in layouts0 + layouts1)

    first = make_reduced_initial_env(cfg, layouts0[0], layouts1[0])
    assert np.count_nonzero(first.board.owner == 0) == 4
    assert np.count_nonzero(first.board.owner == 1) == 4
    second = make_reduced_initial_env(cfg, layouts0[1], layouts1[0])
    np.testing.assert_array_equal(first.board.owner, second.board.owner)
    assert not np.array_equal(first.board.piece, second.board.piece)


def test_expanded_reduced_tree_has_nine_times_the_chance_support():
    baseline = ReducedJunqiTree(_config(max_moves=1), action_mode="forward_lateral")
    expanded = ReducedJunqiTree(
        _expanded_chance_config(max_moves=1), action_mode="forward_lateral"
    )
    assert baseline.stats()["chance_outcomes"] == 16
    assert expanded.stats()["chance_outcomes"] == 144
    assert expanded.stats()["chance_outcomes"] == 9 * baseline.stats()["chance_outcomes"]


def test_reduced_tree_best_response_and_cfr_contracts():
    tree = ReducedJunqiTree(_config(max_moves=1))
    assert tree.stats()["chance_outcomes"] == 4 * 4
    assert tree.stats()["max_depth"] == 0
    uniform = tree.uniform_strategy()
    report = tree.exploitability(uniform)
    outcomes = tree.outcome_probabilities(uniform)
    assert report.player0_gap >= 0.0
    assert report.player1_gap >= 0.0
    assert np.isclose(report.nash_conv, 2.0 * report.exploitability)
    assert np.isclose(sum(outcomes.values()), 1.0)

    result = tree.solve_cfr_plus(10, report_every=5)
    tree.validate_strategy(result.strategy)
    assert result.checkpoints[-1]["iteration"] == 10.0

    coverage = tree.best_response_coverage(uniform, 0, top_k=3)
    assert coverage["player"] == 0
    assert np.isclose(
        coverage["best_response_value"], report.best_response_player0
    )
    assert 0.0 <= coverage["weighted_current_choice_probability"] <= 1.0
    assert len(coverage["top_coverage_pressure"]) <= 3


def test_dcfr_plus_one_iteration_matches_cfr_plus():
    tree = ReducedJunqiTree(_config(max_moves=3), action_mode="forward_lateral")
    baseline = tree.solve_cfr_plus(1)
    discounted = tree.solve_dcfr_plus(1, alpha=2.0, gamma=2.0)
    predictive = tree.solve_dcfr_plus(
        1,
        alpha=2.3,
        gamma=2.0,
        predictive=True,
    )
    for infoset_id in baseline.strategy:
        np.testing.assert_allclose(
            discounted.strategy[infoset_id], baseline.strategy[infoset_id]
        )
        np.testing.assert_allclose(
            predictive.strategy[infoset_id], baseline.strategy[infoset_id]
        )


@pytest.mark.parametrize(
    ("alpha", "gamma", "message"),
    [
        (0.0, 2.0, "alpha"),
        (float("inf"), 2.0, "alpha"),
        (2.0, -1.0, "gamma"),
        (2.0, float("nan"), "gamma"),
    ],
)
def test_dcfr_plus_rejects_invalid_discount_parameters(alpha, gamma, message):
    tree = ReducedJunqiTree(_config(max_moves=1))
    with pytest.raises(ValueError, match=message):
        tree.solve_dcfr_plus(2, alpha=alpha, gamma=gamma)


def test_predictive_dcfr_plus_is_deterministic_and_distinct():
    tree = ReducedJunqiTree(_config(max_moves=5), action_mode="forward_lateral")
    first = tree.solve_dcfr_plus(
        8,
        alpha=2.3,
        gamma=2.0,
        predictive=True,
        report_every=4,
    )
    second = tree.solve_dcfr_plus(
        8,
        alpha=2.3,
        gamma=2.0,
        predictive=True,
        report_every=4,
    )
    tree.validate_strategy(first.strategy)
    assert first.checkpoints == second.checkpoints
    for infoset_id in first.strategy:
        np.testing.assert_array_equal(
            first.strategy[infoset_id], second.strategy[infoset_id]
        )


def test_predictive_dcfr_plus_uses_discounted_one_step_regret():
    cumulative = np.asarray([2.0, 1.0, 0.5])
    previous = np.asarray([-0.25, 0.75, -1.0])
    ordinary = reduced_benchmark._dcfr_matching_regret(
        cumulative,
        previous,
        0.5,
        predictive=False,
    )
    predictive = reduced_benchmark._dcfr_matching_regret(
        cumulative,
        previous,
        0.5,
        predictive=True,
    )
    np.testing.assert_array_equal(ordinary, cumulative)
    np.testing.assert_allclose(predictive, [0.75, 1.25, 0.0])


def test_counterfactual_regret_report_matches_profile_contracts():
    tree = ReducedJunqiTree(_config(max_moves=6), action_mode="forward_lateral")
    strategy = tree.uniform_strategy()
    report = tree.counterfactual_regret_deltas(strategy)

    assert len(report.deltas) == len(tree.infosets)
    assert report.own_reaches.shape == (len(tree.infosets),)
    assert np.all(np.isfinite(report.own_reaches))
    assert np.all(report.own_reaches >= 0.0)
    assert np.isclose(report.profile_value_player0, tree.expected_value(strategy))
    for infoset_id, delta in enumerate(report.deltas):
        assert delta.shape == (len(tree.infosets[infoset_id].actions),)
        assert np.all(np.isfinite(delta))
        assert np.isclose(
            np.dot(strategy[infoset_id], delta), 0.0, atol=1.0e-10
        )


def test_horizon_seven_recall_keeps_prior_private_infosets_distinct(monkeypatch):
    cfg = _expanded_chance_config(max_moves=7)
    layouts0 = enumerate_reduced_layouts(cfg, 0)
    layouts1 = enumerate_reduced_layouts(cfg, 1)

    def minimal_layouts(_cfg, player):
        return [layouts0[0], layouts0[2]] if player == 0 else [layouts1[1]]

    monkeypatch.setattr(
        reduced_benchmark, "enumerate_reduced_layouts", minimal_layouts
    )
    tree = ReducedJunqiTree(cfg, action_mode="forward_lateral")

    legacy_aliases: dict[tuple[object, ...], list[int]] = {}
    for (player, recall, observation), infoset_id in tree._infoset_lookup.items():
        action_only_key = (
            player,
            tuple(action for _prior_infoset, action in recall),
            observation,
        )
        legacy_aliases.setdefault(action_only_key, []).append(infoset_id)
    split_aliases = [
        infosets for infosets in legacy_aliases.values() if len(infosets) > 1
    ]

    assert tree.stats()["chance_outcomes"] == 2
    assert split_aliases
    assert all(tree.infosets[index].depth == 6 for index in split_aliases[0])
    report = tree.counterfactual_regret_deltas(tree.uniform_strategy())
    assert np.all(np.isfinite(report.own_reaches))


def test_external_sampling_report_is_reproducible_and_traverser_only():
    tree = ReducedJunqiTree(_config(max_moves=6), action_mode="forward_lateral")
    strategy = tree.uniform_strategy()
    first = tree.sample_external_regrets(
        strategy, 0, np.random.default_rng(123)
    )
    second = tree.sample_external_regrets(
        strategy, 0, np.random.default_rng(123)
    )

    assert first.sampled_root_index == second.sampled_root_index
    assert first.sampled_profile_utility == second.sampled_profile_utility
    assert first.visited_nodes == second.visited_nodes
    assert first.visited_terminals > 0
    assert first.opponent_infosets == second.opponent_infosets
    assert all(
        tree.infosets[index].player == 1 for index in first.opponent_infosets
    )
    assert first.deltas.keys() == second.deltas.keys()
    assert all(tree.infosets[index].player == 0 for index in first.deltas)
    for infoset_id, delta in first.deltas.items():
        np.testing.assert_array_equal(delta, second.deltas[infoset_id])
        assert delta.shape == (len(tree.infosets[infoset_id].actions),)
        assert np.isclose(
            np.dot(strategy[infoset_id], delta), 0.0, atol=1.0e-10
        )


def test_external_sampling_rejects_invalid_arguments():
    tree = ReducedJunqiTree(_config())
    strategy = tree.uniform_strategy()
    with pytest.raises(ValueError, match="traverser"):
        tree.sample_external_regrets(strategy, 2, np.random.default_rng(0))
    with pytest.raises(TypeError, match="numpy Generator"):
        tree.sample_external_regrets(strategy, 0, object())
    with pytest.raises(ValueError, match="root index"):
        tree.sample_external_regrets(
            strategy, 0, np.random.default_rng(0), root_index=999
        )


def test_external_sampling_can_pin_a_chance_root():
    tree = ReducedJunqiTree(_config(max_moves=6), action_mode="forward_lateral")
    strategy = tree.uniform_strategy()
    first = tree.sample_external_regrets(
        strategy, 0, np.random.default_rng(91), root_index=3
    )
    second = tree.sample_external_regrets(
        strategy, 0, np.random.default_rng(91), root_index=3
    )
    assert first.sampled_root_index == 3
    assert second.sampled_root_index == 3
    assert first.opponent_infosets == second.opponent_infosets
    assert first.deltas.keys() == second.deltas.keys()


def test_outcome_sampling_report_is_reproducible_and_single_trajectory():
    tree = ReducedJunqiTree(_config(max_moves=6), action_mode="forward_lateral")
    strategy = tree.uniform_strategy()
    first = tree.sample_outcome_regrets(
        strategy, 0, np.random.default_rng(831), exploration=0.2
    )
    second = tree.sample_outcome_regrets(
        strategy, 0, np.random.default_rng(831), exploration=0.2
    )
    assert first.sampled_root_index == second.sampled_root_index
    assert first.visited_infosets == second.visited_infosets
    assert first.trajectory_sampling_probability == pytest.approx(
        second.trajectory_sampling_probability
    )
    assert first.trajectory_sampling_probability > 0.0
    assert first.visited_nodes == len(first.visited_infosets) + 1
    assert first.deltas.keys() == second.deltas.keys()
    for infoset, delta in first.deltas.items():
        np.testing.assert_array_equal(delta, second.deltas[infoset])


def test_outcome_sampling_regret_estimate_converges_to_exact_delta():
    tree = ReducedJunqiTree(_config(max_moves=6), action_mode="forward_lateral")
    strategy = tree.uniform_strategy()
    exact = tree.counterfactual_regret_deltas(strategy)
    rng = np.random.default_rng(832)
    sums = [np.zeros_like(delta) for delta in exact.deltas]
    samples = 4_000
    for traverser in (0, 1):
        reports = tree.sample_outcome_regret_batch(
            strategy,
            traverser,
            rng,
            samples=samples,
            exploration=0.2,
        )
        for report in reports:
            for infoset, delta in report.deltas.items():
                sums[infoset] += delta
    estimate = [value / samples for value in sums]
    errors = np.concatenate(
        [
            estimate[index] - exact.deltas[index]
            for index in range(len(tree.infosets))
        ]
    )
    assert float(np.sqrt(np.mean(np.square(errors)))) < 0.04


def test_outcome_sampling_rejects_invalid_arguments():
    tree = ReducedJunqiTree(_config())
    strategy = tree.uniform_strategy()
    with pytest.raises(ValueError, match="traverser"):
        tree.sample_outcome_regrets(strategy, 2, np.random.default_rng(0))
    with pytest.raises(ValueError, match="exploration"):
        tree.sample_outcome_regrets(
            strategy, 0, np.random.default_rng(0), exploration=0.0
        )


def test_exact_outcome_baseline_reduces_regret_estimator_variance():
    tree = ReducedJunqiTree(_config(max_moves=6), action_mode="forward_lateral")
    strategy = tree.uniform_strategy()
    baseline = tree.exact_node_action_values(strategy, 0)
    plain = tree.sample_outcome_regret_batch(
        strategy,
        0,
        np.random.default_rng(833),
        samples=1000,
        exploration=0.2,
    )
    corrected = tree.sample_outcome_regret_batch(
        strategy,
        0,
        np.random.default_rng(833),
        samples=1000,
        exploration=0.2,
        baseline_action_values=baseline,
    )
    plain_weights = np.asarray(
        [report.maximum_absolute_importance_weight for report in plain]
    )
    corrected_weights = np.asarray(
        [report.maximum_absolute_importance_weight for report in corrected]
    )
    assert float(np.mean(corrected_weights)) < float(np.mean(plain_weights))


def test_exact_infoset_baseline_is_shared_across_hidden_nodes():
    tree = ReducedJunqiTree(_config(max_moves=6), action_mode="forward_lateral")
    strategy = tree.uniform_strategy()
    baseline = tree.exact_infoset_action_baselines(strategy, 0)
    nodes_by_infoset: dict[int, list[int]] = {}
    for node_id, node in enumerate(tree.nodes):
        if not node.terminal:
            nodes_by_infoset.setdefault(node.infoset, []).append(node_id)
    repeated = [nodes for nodes in nodes_by_infoset.values() if len(nodes) > 1]
    assert repeated
    for nodes in repeated:
        for node_id in nodes[1:]:
            np.testing.assert_array_equal(baseline[nodes[0]], baseline[node_id])


def test_forward_lateral_mode_expands_exact_tree_without_changing_chance():
    cfg = _config(max_moves=6)
    forced = ReducedJunqiTree(cfg)
    expanded = ReducedJunqiTree(cfg, action_mode="forward_lateral")
    assert forced.stats()["action_mode"] == "forced_contact"
    assert expanded.stats()["action_mode"] == "forward_lateral"
    assert expanded.stats()["chance_outcomes"] == forced.stats()["chance_outcomes"]
    assert expanded.stats()["nodes"] > forced.stats()["nodes"]
    assert expanded.stats()["infosets"] > forced.stats()["infosets"]
    assert expanded.outcome_probabilities(expanded.uniform_strategy())["draw"] < 0.3


def test_reduced_tree_rejects_unknown_action_mode():
    with pytest.raises(ValueError, match="unknown reduced action mode"):
        ReducedJunqiTree(_config(), action_mode="anything")


def test_reduced_coverage_rejects_invalid_arguments():
    tree = ReducedJunqiTree(_config())
    uniform = tree.uniform_strategy()
    with pytest.raises(ValueError, match="best-response player"):
        tree.best_response_coverage(uniform, 2)
    with pytest.raises(ValueError, match="top_k"):
        tree.best_response_coverage(uniform, 0, top_k=-1)


def test_training_weight_coverage_returns_finite_response_masses():
    tree = ReducedJunqiTree(_config())
    strategy = tree.uniform_strategy()
    weights = np.ones(len(tree.infosets), dtype=np.float64)
    weights[0] = 0.0

    report = _training_weight_coverage(tree, strategy, 0, weights)

    assert report["player"] == 0
    assert 0.0 <= report["trained_infoset_fraction"] <= 1.0
    assert all(
        0.0 <= value <= 1.0
        for value in report["best_response_mass_by_training_weight"].values()
    )
