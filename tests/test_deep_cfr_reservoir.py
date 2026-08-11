from types import SimpleNamespace

import numpy as np
import pytest

from junqi.train.deep_cfr_reservoir import (
    AlgorithmRReservoir,
    DeepCFRAdvantageSample,
    DeepCFRReplay,
    DeepCFRStrategySample,
    advantage_sample_from_record,
    deep_cfr_loss_weights,
    iteration_loss_weights,
    strategy_sample_from_record,
)


def _advantage(player: int, iteration: int) -> DeepCFRAdvantageSample:
    return DeepCFRAdvantageSample(
        player=player,
        player_role=player,
        traverser_role=player,
        iteration=iteration,
        local_iteration=1,
        observation=np.asarray([float(iteration), 0.0]),
        legal_mask=np.asarray([True, False, True]),
        actions=np.asarray([0, 2]),
        regrets=np.asarray([1.0, -1.0]),
        behavior_strategy=np.asarray([0.5, 0.5]),
    )


def _strategy(player: int, iteration: int) -> DeepCFRStrategySample:
    return DeepCFRStrategySample(
        player=player,
        player_role=player,
        traverser_role=1 - player,
        iteration=iteration,
        local_iteration=1,
        observation=np.asarray([float(iteration), 0.0]),
        legal_mask=np.asarray([True, False, True]),
        actions=np.asarray([0, 2]),
        strategy=np.asarray([0.25, 0.75]),
    )


def test_algorithm_r_is_bounded_and_reproducible() -> None:
    left = AlgorithmRReservoir[int](5, seed=11)
    right = AlgorithmRReservoir[int](5, seed=11)
    left.extend(range(100))
    right.extend(range(100))
    assert left.seen == right.seen == 100
    assert len(left) == len(right) == 5
    assert left.snapshot() == right.snapshot()
    assert any(value >= 5 for value in left.snapshot())


def test_deep_cfr_replay_isolates_player_and_target_memories() -> None:
    replay = DeepCFRReplay(
        advantage_capacity=2, strategy_capacity=3, seed=17
    )
    for iteration in range(1, 6):
        replay.add_advantage(_advantage(0, iteration))
    replay.add_advantage(_advantage(1, 1))
    replay.add_strategy(_strategy(1, 1))
    statistics = replay.statistics()
    assert statistics["advantage"][0] == {"stored": 2, "seen": 5}
    assert statistics["advantage"][1] == {"stored": 1, "seen": 1}
    assert statistics["strategy"][0] == {"stored": 0, "seen": 0}
    assert statistics["strategy"][1] == {"stored": 1, "seen": 1}


def test_iteration_weights_are_linear_and_mean_one() -> None:
    weights = iteration_loss_weights(
        [_advantage(0, 1), _advantage(0, 2), _advantage(0, 3)]
    )
    np.testing.assert_allclose(weights, [0.5, 1.0, 1.5])


def test_enumerated_chance_weights_preserve_probability_mass() -> None:
    samples = [
        DeepCFRAdvantageSample(
            player=0,
            player_role=0,
            traverser_role=0,
            iteration=2,
            local_iteration=1,
            observation=np.asarray([0.0]),
            legal_mask=np.asarray([True, True]),
            actions=np.asarray([0, 1]),
            regrets=np.asarray([1.0, -1.0]),
            behavior_strategy=np.asarray([0.5, 0.5]),
            chance_sampling_reach=reach,
        )
        for reach in (0.25, 0.75)
    ]
    np.testing.assert_allclose(
        deep_cfr_loss_weights(samples, chance_enumerated=True),
        [0.5, 1.5],
    )
    np.testing.assert_allclose(
        deep_cfr_loss_weights(samples, chance_enumerated=False),
        [1.0, 1.0],
    )


def test_replay_state_round_trip_preserves_future_algorithm_r_stream() -> None:
    replay = DeepCFRReplay(
        advantage_capacity=3, strategy_capacity=2, seed=29
    )
    for iteration in range(1, 8):
        replay.add_advantage(_advantage(iteration % 2, iteration))
        replay.add_strategy(_strategy((iteration + 1) % 2, iteration))
    restored = DeepCFRReplay.from_state_dict(replay.state_dict())
    for iteration in range(8, 20):
        sample = _advantage(iteration % 2, iteration)
        replay.add_advantage(sample)
        restored.add_advantage(sample)
    assert replay.statistics() == restored.statistics()
    for player in (0, 1):
        left = replay.advantage[player].snapshot()
        right = restored.advantage[player].snapshot()
        assert [sample.iteration for sample in left] == [
            sample.iteration for sample in right
        ]


def test_advantage_validation_rejects_nonzero_strategy_expectation() -> None:
    with pytest.raises(ValueError, match="nonzero expectation"):
        DeepCFRAdvantageSample(
            player=0,
            player_role=0,
            traverser_role=0,
            iteration=1,
            local_iteration=1,
            observation=np.asarray([0.0]),
            legal_mask=np.asarray([True, True]),
            actions=np.asarray([0, 1]),
            regrets=np.asarray([1.0, 1.0]),
            behavior_strategy=np.asarray([0.5, 0.5]),
        )


def test_cfr_records_convert_without_losing_role_or_iteration() -> None:
    state = SimpleNamespace(
        player=1,
        player_role=0,
        observation=np.asarray([1.0, 2.0]),
        legal_mask=np.asarray([True, True]),
        actions=(0, 1),
        information_set=b"state",
    )
    regret_record = SimpleNamespace(
        information_state=state,
        regrets=np.asarray([0.5, -0.5]),
        strategy=np.asarray([0.5, 0.5]),
        iteration=7,
        traverser=0,
        chance_sampling_reach=0.25,
        opponent_sampling_reach=0.5,
    )
    strategy_record = SimpleNamespace(
        information_state=state,
        strategy=np.asarray([0.25, 0.75]),
        iteration=7,
        player_role=0,
        traverser=1,
        chance_sampling_reach=0.25,
        opponent_sampling_reach=0.5,
    )
    advantage = advantage_sample_from_record(
        regret_record, iteration=11, source_game_id=5, source_state_id=17
    )
    strategy = strategy_sample_from_record(
        strategy_record, iteration=11, source_game_id=5, source_state_id=17
    )
    assert advantage.player == strategy.player == 1
    assert advantage.iteration == strategy.iteration == 11
    assert advantage.local_iteration == strategy.local_iteration == 7
    assert advantage.information_set == strategy.information_set == b"state"
    assert advantage.source_game_id == strategy.source_game_id == 5
    assert advantage.source_state_id == strategy.source_state_id == 17


def test_replay_ingests_both_resolver_memories() -> None:
    state = SimpleNamespace(
        player=0,
        player_role=0,
        observation=np.asarray([1.0]),
        legal_mask=np.asarray([True, True]),
        actions=(0, 1),
        information_set=b"root",
    )
    common = {
        "information_state": state,
        "strategy": np.asarray([0.5, 0.5]),
        "iteration": 3,
        "traverser": 0,
        "chance_sampling_reach": 1.0,
        "opponent_sampling_reach": 1.0,
    }
    regret = SimpleNamespace(
        **common, regrets=np.asarray([1.0, -1.0])
    )
    strategy = SimpleNamespace(
        **dict(common, traverser=1), player_role=0
    )
    resolver = SimpleNamespace(
        last_external_regret_samples=[regret],
        last_external_strategy_samples=[strategy, strategy],
    )
    replay = DeepCFRReplay(
        advantage_capacity=4, strategy_capacity=4, seed=23
    )
    added = replay.ingest_resolver(resolver, iteration=9)
    assert added == {
        "advantage": 1,
        "advantage_traversals": 1,
        "strategy": 2,
    }
    assert replay.statistics()["advantage"][0]["seen"] == 1
    assert replay.statistics()["strategy"][0]["seen"] == 2


def test_replay_averages_root_repeats_and_preserves_traversal_weight() -> None:
    state = SimpleNamespace(
        player=0,
        player_role=0,
        observation=np.asarray([1.0]),
        legal_mask=np.asarray([True, True]),
        actions=(0, 1),
        information_set=b"root-average",
        is_root=True,
    )
    common = {
        "information_state": state,
        "strategy": np.asarray([0.5, 0.5]),
        "iteration": 1,
        "traverser": 0,
        "chance_sampling_reach": 1.0,
        "opponent_sampling_reach": 1.0,
    }
    resolver = SimpleNamespace(
        last_external_regret_samples=[
            SimpleNamespace(**common, regrets=np.asarray([1.0, -1.0])),
            SimpleNamespace(**common, regrets=np.asarray([3.0, -3.0])),
        ],
        last_external_strategy_samples=[],
    )
    replay = DeepCFRReplay(
        advantage_capacity=4, strategy_capacity=4, seed=31
    )

    added = replay.ingest_resolver(
        resolver,
        iteration=3,
        source_game_id=7,
        source_state_id=19,
        aggregate_root_repeats=True,
    )

    assert added == {
        "advantage": 1,
        "advantage_traversals": 2,
        "strategy": 0,
    }
    sample = replay.advantage[0].snapshot()[0]
    np.testing.assert_allclose(sample.regrets, [2.0, -2.0])
    assert sample.traversal_count == 2
    assert sample.source_game_id == 7
    assert sample.source_state_id == 19
