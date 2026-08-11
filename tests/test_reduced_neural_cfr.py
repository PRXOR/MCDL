import numpy as np
import pytest
import torch

from junqi.agents.rnad_network import RNaDNetworkOutput
from junqi.game.config import GameConfig
from junqi.game.pieces import Piece
from junqi.game.reduced_benchmark import ExternalSamplingReport, ReducedJunqiTree
from junqi.train.reduced_neural_cfr import (
    LinearCFRMemory,
    SampledLinearCFRMemory,
    build_canonical_dataset,
    gather_action_scores,
    regret_matching_rows,
    rows_to_strategy,
    solve_sampled_linear_cfr,
    stratified_chance_root_indices,
)
from scripts.train_reduced_sampled_neural_cfr import (
    _advantage_training_contract,
    _iteration_advantage_network,
    _memory_regret_matching_strategy,
    _validate_resume_contract,
)


def _config() -> GameConfig:
    return GameConfig(
        height=4,
        width=5,
        setup_rows=2,
        board_type="junqi",
        max_moves=2,
        belief_version=4,
        shaping=False,
        pieces={Piece.FLAG: 1, Piece.ENGINEER: 1, Piece.PLATOON: 1},
    )


def test_resume_extension_only_changes_iterations_and_output_directory():
    saved = {
        "iterations": 100,
        "output_dir": "source",
        "learning_rate": 3.0e-4,
        "seed": 7,
    }
    expected = {
        **saved,
        "iterations": 150,
        "output_dir": "destination",
    }

    _validate_resume_contract(saved, expected, allow_extension=True)
    _validate_resume_contract(saved, saved.copy(), allow_extension=False)


def test_advantage_warm_start_reuses_only_the_previous_network():
    cfg = _config()
    kwargs = {"channels": 8, "blocks_per_level": 1, "policy_embedding": 4}
    device = torch.device("cpu")
    previous = _iteration_advantage_network(
        cfg,
        kwargs,
        device,
        None,
        warm_start=True,
    )
    reused = _iteration_advantage_network(
        cfg,
        kwargs,
        device,
        previous,
        warm_start=True,
    )
    reset = _iteration_advantage_network(
        cfg,
        kwargs,
        device,
        previous,
        warm_start=False,
    )
    assert reused is previous
    assert reset is not previous


@pytest.mark.parametrize("warm_start", [False, True])
def test_advantage_training_contract_matches_initialization(warm_start):
    contract = _advantage_training_contract(warm_start)
    assert contract["reinitialize_each_iteration"] is not warm_start
    assert contract["warm_start_each_iteration"] is warm_start
    assert contract["optimizer_reset_each_iteration"] is True
    assert ("warm-started" in contract["description"]) is warm_start


def test_resume_extension_rejects_frozen_field_change():
    saved = {
        "iterations": 100,
        "output_dir": "source",
        "learning_rate": 3.0e-4,
    }
    expected = {
        **saved,
        "iterations": 150,
        "output_dir": "destination",
        "learning_rate": 1.0e-4,
    }

    with pytest.raises(ValueError, match="frozen training field"):
        _validate_resume_contract(saved, expected, allow_extension=True)


@pytest.mark.parametrize(
    ("iterations", "output_dir", "message"),
    [
        (100, "destination", "increase total iterations"),
        (150, "source", "new output directory"),
    ],
)
def test_resume_extension_rejects_nonextension(iterations, output_dir, message):
    saved = {"iterations": 100, "output_dir": "source", "seed": 7}
    expected = {**saved, "iterations": iterations, "output_dir": output_dir}

    with pytest.raises(ValueError, match=message):
        _validate_resume_contract(saved, expected, allow_extension=True)


def test_canonical_dataset_preserves_local_action_support():
    tree = ReducedJunqiTree(_config(), action_mode="forward_lateral")
    dataset = build_canonical_dataset(tree)
    assert dataset.observations.shape[0] == len(tree.infosets)
    assert dataset.legal_masks.shape == (len(tree.infosets), tree.cfg.num_actions)
    assert np.array_equal(dataset.action_valid.sum(axis=1), dataset.action_counts)
    for infoset_id, count in enumerate(dataset.action_counts):
        actions = dataset.action_indices[infoset_id, :count]
        assert np.all(dataset.legal_masks[infoset_id, actions])


def test_regret_matching_uses_positive_regrets_and_uniform_fallback():
    valid = np.asarray([[True, True, True], [True, True, False]])
    advantages = np.asarray([[-1.0, 2.0, 6.0], [-2.0, 0.0, 100.0]])
    actual = regret_matching_rows(advantages, valid)
    np.testing.assert_allclose(actual[0], [0.0, 0.25, 0.75])
    np.testing.assert_allclose(actual[1], [0.5, 0.5, 0.0])
    argmax = regret_matching_rows(
        advantages, valid, nonpositive_fallback="argmax"
    )
    np.testing.assert_allclose(argmax[1], [0.0, 1.0, 0.0])


def test_gather_action_scores_combines_source_and_destination_logits():
    source = torch.tensor([[10.0, 20.0]])
    destination = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    output = RNaDNetworkOutput(
        source_logits=source,
        destination_logits=destination,
        value=torch.zeros(1),
        destination_values=torch.zeros((1, 2)),
    )
    indices = torch.tensor([[1, 2, 0]])
    valid = torch.tensor([[True, True, False]])
    actual = gather_action_scores(output, indices, valid)
    torch.testing.assert_close(actual, torch.tensor([[12.0, 23.0, 0.0]]))


def test_linear_memory_matches_iteration_and_reach_weighting():
    tree = ReducedJunqiTree(_config(), action_mode="forward_lateral")
    dataset = build_canonical_dataset(tree)
    memory = LinearCFRMemory(dataset.action_counts)
    first = tree.uniform_strategy()
    first_report = tree.counterfactual_regret_deltas(first)
    memory.add(1, first, first_report, regret_scale=2.0)

    second_rows = regret_matching_rows(
        memory.advantage_targets(), dataset.action_valid
    )
    second = rows_to_strategy(second_rows, dataset.action_counts)
    second_report = tree.counterfactual_regret_deltas(second)
    memory.add(2, second, second_report, regret_scale=2.0)

    expected = np.zeros_like(memory.advantage_sums)
    for infoset_id, count in enumerate(dataset.action_counts):
        expected[infoset_id, :count] = (
            2.0 * first_report.deltas[infoset_id]
            + 4.0 * second_report.deltas[infoset_id]
        ) / 3.0
    np.testing.assert_allclose(memory.advantage_targets(), expected)
    average = memory.average_strategy(second)
    tree.validate_strategy(average)
    assert memory.advantage_samples == 2 * len(tree.infosets)
    assert memory.strategy_samples <= memory.advantage_samples


def test_reduced_neural_cfr_helpers_reject_invalid_rows():
    with pytest.raises(ValueError, match="legal action"):
        regret_matching_rows(np.zeros((1, 2)), np.zeros((1, 2), dtype=bool))
    with pytest.raises(ValueError, match="strategy row"):
        rows_to_strategy(np.asarray([[0.0, 0.0]]), np.asarray([2]))


def test_linear_memory_delays_only_average_strategy_samples():
    tree = ReducedJunqiTree(_config(), action_mode="forward_lateral")
    dataset = build_canonical_dataset(tree)
    memory = LinearCFRMemory(dataset.action_counts, averaging_delay=1)
    strategy = tree.uniform_strategy()
    report = tree.counterfactual_regret_deltas(strategy)
    memory.add(1, strategy, report)
    assert memory.advantage_samples == len(tree.infosets)
    assert memory.strategy_samples == 0
    assert np.all(memory.average_strategy_weights == 0.0)

    memory.add(2, strategy, report)
    assert memory.advantage_samples == 2 * len(tree.infosets)
    assert memory.strategy_samples > 0
    np.testing.assert_allclose(
        memory.average_strategy(strategy)[0], strategy[0]
    )


def test_linear_memory_rejects_negative_averaging_delay():
    with pytest.raises(ValueError, match="averaging_delay"):
        LinearCFRMemory(np.asarray([2]), averaging_delay=-1)


def test_sampled_linear_memory_preserves_sample_and_strategy_weights():
    tree = ReducedJunqiTree(_config(), action_mode="forward_lateral")
    dataset = build_canonical_dataset(tree)
    players = np.asarray([info.player for info in tree.infosets])
    memory = SampledLinearCFRMemory(
        dataset.action_counts, players, averaging_delay=1
    )
    strategy = tree.uniform_strategy()
    first_reports = [
        tree.sample_external_regrets(strategy, player, np.random.default_rng(10 + player))
        for player in (0, 1)
    ]
    memory.add_iteration(1, strategy, first_reports, regret_scale=2.0)
    assert memory.strategy_samples == 0
    assert memory.advantage_samples == sum(
        len(report.deltas) for report in first_reports
    )

    second_reports = [
        tree.sample_external_regrets(strategy, player, np.random.default_rng(20 + player))
        for player in (0, 1)
    ]
    memory.add_iteration(2, strategy, second_reports, regret_scale=2.0)
    assert memory.iterations == 2
    np.testing.assert_array_equal(memory.traversals, np.asarray([2, 2]))
    assert memory.strategy_samples == sum(
        len(report.opponent_infosets) for report in second_reports
    )
    averaged = memory.average_strategy(strategy)
    for infoset_id, probabilities in averaged.items():
        np.testing.assert_allclose(probabilities, strategy[infoset_id])

    targets = memory.advantage_targets()
    visited = np.flatnonzero(memory.advantage_weights > 0.0)
    for infoset_id in visited:
        count = int(dataset.action_counts[infoset_id])
        assert np.isclose(
            np.dot(strategy[infoset_id], targets[infoset_id, :count]),
            0.0,
            atol=1.0e-10,
        )


def test_sampled_linear_memory_rejects_invalid_sequence():
    memory = SampledLinearCFRMemory(
        np.asarray([2, 3]), np.asarray([0, 1]), averaging_delay=0
    )
    with pytest.raises(ValueError, match="requires reports"):
        memory.add_iteration(
            1,
            {0: np.asarray([0.5, 0.5]), 1: np.asarray([0.2, 0.3, 0.5])},
            [],
        )


def test_sampled_linear_memory_state_round_trip_and_contract_checks():
    tree = ReducedJunqiTree(_config(), action_mode="forward_lateral")
    dataset = build_canonical_dataset(tree)
    players = np.asarray([info.player for info in tree.infosets])
    memory = SampledLinearCFRMemory(
        dataset.action_counts, players, averaging_delay=1
    )
    strategy = tree.uniform_strategy()
    reports = [
        tree.sample_external_regrets(
            strategy, player, np.random.default_rng(80 + player)
        )
        for player in (0, 1)
    ]
    memory.add_iteration(1, strategy, reports, regret_scale=2.0)
    restored = SampledLinearCFRMemory(
        dataset.action_counts, players, averaging_delay=1
    )
    restored.load_state_dict(memory.state_dict())
    for name, value in memory.state_dict().items():
        restored_value = restored.state_dict()[name]
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(restored_value, value)
        else:
            assert restored_value == value

    mismatch = restored.state_dict()
    mismatch["averaging_delay"] = 2
    with pytest.raises(ValueError, match="averaging-delay"):
        restored.load_state_dict(mismatch)


def test_sampled_strategy_memory_uses_visit_multiplicity_and_linear_weight():
    memory = SampledLinearCFRMemory(
        np.asarray([2, 2]), np.asarray([0, 1]), averaging_delay=0
    )

    def report(traverser, delta_infoset, opponent_infosets):
        return ExternalSamplingReport(
            traverser=traverser,
            deltas={delta_infoset: np.asarray([1.0, -1.0])},
            opponent_infosets=opponent_infosets,
            sampled_profile_utility=0.0,
            sampled_root_index=0,
            visited_nodes=1,
            visited_terminals=1,
        )

    first = {0: np.asarray([0.5, 0.5]), 1: np.asarray([0.25, 0.75])}
    memory.add_iteration(
        1,
        first,
        [report(0, 0, (1, 1)), report(1, 1, (0,))],
    )
    second = {0: np.asarray([1.0, 0.0]), 1: np.asarray([0.8, 0.2])}
    memory.add_iteration(
        2,
        second,
        [report(0, 0, (1,)), report(1, 1, (0, 0, 0))],
    )

    averaged = memory.average_strategy(second)
    np.testing.assert_allclose(
        averaged[0], (first[0] + 6.0 * second[0]) / 7.0
    )
    np.testing.assert_allclose(
        averaged[1], (2.0 * first[1] + 2.0 * second[1]) / 4.0
    )
    np.testing.assert_allclose(memory.average_strategy_weights, [7.0, 4.0])


def test_sampled_memory_diagnostic_uses_learner_nonpositive_fallback():
    targets = np.asarray([[-1.0, -2.0], [0.0, 0.0]])
    valid = np.ones_like(targets, dtype=bool)
    weights = np.asarray([3.0, 0.0])
    fallback_rows = np.asarray([[0.2, 0.8], [0.3, 0.7]])
    action_counts = np.asarray([2, 2])

    argmax = _memory_regret_matching_strategy(
        targets,
        valid,
        weights,
        fallback_rows,
        action_counts,
        nonpositive_fallback="argmax",
    )
    uniform = _memory_regret_matching_strategy(
        targets,
        valid,
        weights,
        fallback_rows,
        action_counts,
        nonpositive_fallback="uniform",
    )

    np.testing.assert_array_equal(argmax[0], np.asarray([1.0, 0.0]))
    np.testing.assert_array_equal(uniform[0], np.asarray([0.5, 0.5]))
    np.testing.assert_array_equal(argmax[1], fallback_rows[1])
    np.testing.assert_array_equal(uniform[1], fallback_rows[1])


def test_sampled_linear_cfr_control_is_reproducible():
    tree = ReducedJunqiTree(_config(), action_mode="forward_lateral")
    first = solve_sampled_linear_cfr(
        tree,
        iterations=4,
        traversals_per_player=2,
        seed=44,
        averaging_delay=1,
        report_every=2,
    )
    second = solve_sampled_linear_cfr(
        tree,
        iterations=4,
        traversals_per_player=2,
        seed=44,
        averaging_delay=1,
        report_every=2,
    )
    tree.validate_strategy(first.average_strategy)
    assert first.checkpoints == second.checkpoints
    assert len(first.checkpoints) == 2
    np.testing.assert_array_equal(first.memory.traversals, np.asarray([8, 8]))


def test_stratified_chance_roots_are_balanced_and_reproducible():
    first = stratified_chance_root_indices(7, 17, np.random.default_rng(45))
    second = stratified_chance_root_indices(7, 17, np.random.default_rng(45))
    np.testing.assert_array_equal(first, second)
    counts = np.bincount(first, minlength=7)
    assert counts.max() - counts.min() <= 1
    assert set(first) == set(range(7))


def test_stratified_sampled_linear_cfr_control_is_reproducible():
    tree = ReducedJunqiTree(_config(), action_mode="forward_lateral")
    first = solve_sampled_linear_cfr(
        tree,
        iterations=3,
        traversals_per_player=len(tree.root_nodes) + 3,
        seed=46,
        averaging_delay=1,
        chance_sampling="stratified",
    )
    second = solve_sampled_linear_cfr(
        tree,
        iterations=3,
        traversals_per_player=len(tree.root_nodes) + 3,
        seed=46,
        averaging_delay=1,
        chance_sampling="stratified",
    )
    assert first.checkpoints == second.checkpoints
    for infoset in first.average_strategy:
        np.testing.assert_array_equal(
            first.average_strategy[infoset], second.average_strategy[infoset]
        )
