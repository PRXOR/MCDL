import numpy as np
import torch

from junqi.agents.public_belief_search import CFRInformationSetInput
from junqi.agents.rnad_network import RNaDPolicyValueNet
from junqi.game import encoding
from junqi.game.config import GameConfig
from junqi.game.pieces import Piece
from junqi.train.deep_cfr_reservoir import (
    DeepCFRAdvantageSample,
    DeepCFRReplay,
    DeepCFRStrategySample,
)
from junqi.train.full_board_deep_cfr import (
    DeepCFRRegretPrior,
    fit_advantage_network,
    fit_average_strategy_network,
    load_deep_cfr_replay,
    save_deep_cfr_replay,
)
from scripts.train_full_board_deep_cfr import _validation_game_ids


def _config() -> GameConfig:
    return GameConfig(
        height=4,
        width=5,
        setup_rows=2,
        board_type="junqi",
        max_moves=4,
        belief_version=4,
        shaping=False,
        pieces={Piece.FLAG: 1, Piece.ENGINEER: 1, Piece.PLATOON: 1},
    )


def _state(cfg: GameConfig, player: int):
    observation = np.zeros(encoding.obs_size(cfg), dtype=np.float32)
    legal = np.zeros(cfg.num_actions, dtype=bool)
    actions = np.asarray([5, 6], dtype=np.int64)
    legal[actions] = True
    return observation, legal, actions


def _network(cfg: GameConfig) -> RNaDPolicyValueNet:
    return RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=4
    )


def test_player_specific_regret_prior_returns_nonnegative_rows() -> None:
    cfg = _config()
    networks = {0: _network(cfg), 1: _network(cfg)}
    for network in networks.values():
        for parameter in network.parameters():
            parameter.data.zero_()
    networks[0].source_head.bias.data.fill_(2.0)
    networks[1].source_head.bias.data.fill_(-2.0)
    requests = []
    for player in (0, 1):
        observation, legal, actions = _state(cfg, player)
        requests.append(
            CFRInformationSetInput(
                information_set=bytes([player]),
                player=player,
                player_role=player,
                depth=player,
                observation=observation,
                legal_mask=legal,
                actions=tuple(actions.tolist()),
                is_root=player == 0,
            )
        )
    prior = DeepCFRRegretPrior(networks, cfg, batch_size=1)

    rows = prior(requests)

    np.testing.assert_allclose(rows[0], [2.0, 2.0])
    np.testing.assert_allclose(rows[1], [0.0, 0.0])
    assert prior.calls == 1
    assert prior.rows == 2
    assert prior.uniform_rows == 1


def test_advantage_and_average_strategy_training_are_finite() -> None:
    cfg = _config()
    advantage_samples = []
    strategy_samples = []
    for iteration in range(1, 5):
        observation, legal, actions = _state(cfg, 0)
        advantage_samples.append(
            DeepCFRAdvantageSample(
                player=0,
                player_role=0,
                traverser_role=0,
                iteration=iteration,
                local_iteration=1,
                observation=observation,
                legal_mask=legal,
                actions=actions,
                regrets=np.asarray([1.0, -1.0], dtype=np.float32),
                behavior_strategy=np.asarray([0.5, 0.5], dtype=np.float32),
                chance_sampling_reach=0.5,
            )
        )
        strategy_samples.append(
            DeepCFRStrategySample(
                player=iteration % 2,
                player_role=1,
                traverser_role=0,
                iteration=iteration,
                local_iteration=1,
                observation=observation,
                legal_mask=legal,
                actions=actions,
                strategy=np.asarray([0.75, 0.25], dtype=np.float32),
                chance_sampling_reach=0.5,
            )
        )
    advantage_metrics = fit_advantage_network(
        _network(cfg),
        advantage_samples,
        cfg,
        chance_enumerated=True,
        steps=2,
        batch_size=2,
        learning_rate=1.0e-3,
        gradient_clip=10.0,
        rng=np.random.default_rng(7),
        validation_samples=advantage_samples,
        evaluation_interval=1,
        patience=1,
        weight_decay=1.0e-4,
    )
    strategy_metrics = fit_average_strategy_network(
        _network(cfg),
        strategy_samples,
        cfg,
        chance_enumerated=True,
        steps=2,
        batch_size=2,
        learning_rate=1.0e-3,
        gradient_clip=10.0,
        rng=np.random.default_rng(8),
        validation_samples=strategy_samples,
        evaluation_interval=1,
        patience=1,
        weight_decay=1.0e-4,
        condition_on_support=True,
    )
    assert np.isfinite(advantage_metrics["weighted_mse"])
    assert np.isfinite(advantage_metrics["validation_weighted_mse"])
    assert advantage_metrics["target_scale"] > 0.0
    assert np.isfinite(strategy_metrics["weighted_policy_kl"])
    assert np.isfinite(strategy_metrics["validation_weighted_policy_kl"])
    assert np.isfinite(
        strategy_metrics["validation_weighted_conditional_policy_kl"]
    )
    assert strategy_metrics["condition_on_support"] == 1
    assert 0.0 <= strategy_metrics["weighted_support_mass"] <= 1.0


def test_game_validation_assignment_is_stable_as_replay_grows() -> None:
    early = _validation_game_ids(list(range(20)), fraction=0.2, seed=13)
    later = _validation_game_ids(list(range(40)), fraction=0.2, seed=13)
    assert early == {game for game in later if game < 20}
    assert early
    assert len(early) < 20


def test_replay_checkpoint_round_trip(tmp_path) -> None:
    replay = DeepCFRReplay(
        advantage_capacity=4, strategy_capacity=4, seed=9
    )
    cfg = _config()
    observation, legal, actions = _state(cfg, 0)
    replay.add_advantage(
        DeepCFRAdvantageSample(
            player=0,
            player_role=0,
            traverser_role=0,
            iteration=1,
            local_iteration=1,
            observation=observation,
            legal_mask=legal,
            actions=actions,
            regrets=np.asarray([1.0, -1.0], dtype=np.float32),
            behavior_strategy=np.asarray([0.5, 0.5], dtype=np.float32),
        )
    )
    path = tmp_path / "replay.pt"
    save_deep_cfr_replay(replay, path)
    restored = load_deep_cfr_replay(path)
    assert restored.statistics() == replay.statistics()
    np.testing.assert_array_equal(
        restored.advantage[0].snapshot()[0].actions,
        replay.advantage[0].snapshot()[0].actions,
    )
