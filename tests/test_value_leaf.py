import numpy as np
import pytest
import torch

from scripts.generate_public_belief_sibling_values import (
    _continue_with_agents,
    _policy_candidate_actions,
)
from junqi.agents.rnad_network import RNaDPolicyValueNet
from junqi.agents.spatial_value_leaf import SpatialResidualValueLeaf
from junqi.game.board import Board
from junqi.game import encoding
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.spatial_value_leaf import load_value_leaf_model
from junqi.train.sibling_value import (
    audit_terminal_selfplay_action_return_dataset,
    audit_terminal_selfplay_sibling_dataset,
    build_sibling_pairs,
    game_balanced_pair_comparison,
    sibling_pair_metrics,
)
from junqi.train.value_leaf import (
    canonicalize_value_leaf_dataset,
    game_balanced_value_weights,
    split_value_games,
    weighted_value_metrics,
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


def test_value_leaf_dataset_canonicalizes_perspective_and_progress():
    cfg = _config()
    shape = encoding.obs_shape(cfg)
    observations = np.zeros((4, int(np.prod(shape))), dtype=np.float32)
    planes = observations.reshape(4, *shape)
    progress_plane = (
        3 * encoding.NUM_PIECE_TYPES
        + 10
        + encoding.PUBLIC_MOVE_HISTORY_LENGTH
    )
    planes[:, progress_plane] = 0.5
    planes[2, 0, 0, 1] = 1.0
    data = {
        "obs": observations,
        "player": np.asarray([0, 1, 1, 0], dtype=np.int8),
        "winner": np.asarray([0, 0, 1, 1], dtype=np.int8),
        "game_id": np.asarray([10, 10, 11, 11]),
        "move_id": np.asarray([0, 1, 0, 1]),
        "leaky": np.zeros(4, dtype=bool),
    }
    actual = canonicalize_value_leaf_dataset(data, cfg, eagerness_alpha=2.0)
    canonical = actual["observations"].reshape(4, *shape)
    np.testing.assert_allclose(canonical[:, progress_plane], 0.75)
    assert canonical[2, 0, -1, -2] == 1.0
    np.testing.assert_array_equal(
        actual["targets"], np.asarray([1.0, -1.0, 1.0, -1.0])
    )


def test_value_leaf_game_weights_and_split_keep_games_disjoint():
    game_ids = np.asarray([0, 0, 0, 1, 2, 2, 3, 3, 3, 3])
    weights = game_balanced_value_weights(game_ids)
    totals = [weights[game_ids == game].sum() for game in np.unique(game_ids)]
    np.testing.assert_allclose(totals, np.full(4, totals[0]))
    np.testing.assert_allclose(weights.mean(), 1.0)

    training, validation = split_value_games(
        game_ids, validation_fraction=0.25, seed=7
    )
    assert set(game_ids[training]).isdisjoint(set(game_ids[validation]))
    assert set(training).union(validation) == set(range(len(game_ids)))


def test_weighted_value_metrics_respect_game_weights():
    metrics = weighted_value_metrics(
        np.asarray([1.0, -1.0, 0.0]),
        np.asarray([1.0, 1.0, 0.0]),
        np.asarray([1.0, 0.0, 2.0]),
    )
    assert metrics["mse"] == 0.0
    assert metrics["sign_accuracy"] == 1.0


def test_value_leaf_checkpoint_loads_as_deployable_network(tmp_path):
    cfg = _config()
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    checkpoint = tmp_path / "value_leaf.pt"
    torch.save(
        {
            "format": "rnad-v4-value-leaf-v1",
            "network_kwargs": {
                "channels": 8,
                "blocks_per_level": 1,
                "policy_embedding": 8,
            },
            "network": network.state_dict(),
            "base_checkpoint": "base.pt",
            "training": {},
        },
        checkpoint,
    )
    loaded = load_rnad_network_checkpoint(checkpoint, cfg)
    for expected, actual in zip(
        network.parameters(), loaded.parameters(), strict=True
    ):
        torch.testing.assert_close(expected, actual)
    assert not loaded.training


def test_spatial_residual_value_leaf_starts_at_exact_base_value():
    cfg = _config()
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    leaf = SpatialResidualValueLeaf(
        network, hidden_channels=4, mlp_hidden=8, dropout=0.0
    )
    observations = torch.randn(3, int(np.prod(encoding.obs_shape(cfg))))
    with torch.no_grad():
        expected = network(observations).value
        actual = leaf(observations)
    torch.testing.assert_close(actual, expected)
    assert all(not parameter.requires_grad for parameter in network.parameters())
    assert all(
        parameter.requires_grad for parameter in leaf.spatial_head.parameters()
    )


def test_spatial_value_leaf_checkpoint_roundtrip(tmp_path):
    cfg = _config()
    base = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    base_checkpoint = tmp_path / "base.pt"
    network_kwargs = {
        "channels": 8,
        "blocks_per_level": 1,
        "policy_embedding": 8,
    }
    torch.save(
        {
            "format": "rnad-v4-stage2",
            "network_kwargs": network_kwargs,
            "network": base.state_dict(),
        },
        base_checkpoint,
    )
    leaf = SpatialResidualValueLeaf(
        base, hidden_channels=4, mlp_hidden=8, dropout=0.0
    )
    with torch.no_grad():
        leaf.spatial_head.readout[-1].bias.fill_(0.25)
    checkpoint = tmp_path / "spatial.pt"
    torch.save(
        {
            "format": "rnad-v4-spatial-value-leaf-v1",
            "base_checkpoint": str(base_checkpoint),
            "architecture": {
                "hidden_channels": 4,
                "mlp_hidden": 8,
                "dropout": 0.0,
            },
            "spatial_head": leaf.spatial_head.state_dict(),
        },
        checkpoint,
    )
    loaded = load_value_leaf_model(checkpoint, cfg)
    observations = torch.randn(2, int(np.prod(encoding.obs_shape(cfg))))
    with torch.no_grad():
        torch.testing.assert_close(loaded(observations), leaf(observations))


def test_sibling_pairs_are_group_balanced_and_ranked():
    groups = np.asarray([0, 0, 0, 1, 1])
    utilities = np.asarray([1.0, 0.0, -1.0, -0.5, 0.5])
    pairs = build_sibling_pairs(groups, utilities)
    for group in np.unique(pairs["group_ids"]):
        np.testing.assert_allclose(
            pairs["weights"][pairs["group_ids"] == group].sum(),
            pairs["weights"][pairs["group_ids"] == 0].sum(),
        )
    predictions = utilities.copy()
    metrics = sibling_pair_metrics(
        predictions,
        pairs,
        np.arange(len(pairs["preferred"])),
        temperature=0.25,
    )
    assert metrics["pair_accuracy"] == 1.0
    assert metrics["mean_margin"] > 0.0


def test_policy_sibling_candidates_keep_top_actions_and_explore_legal_tail():
    env = JunqiEnv(_config())
    env.reset(seed=41)
    legal = env.legal_actions(0)
    ranking = list(reversed(legal))

    class RankedAgent:
        def rank_actions(self, _env, _player):
            return [(float(len(ranking) - index), action) for index, action in enumerate(ranking)]

    selected = _policy_candidate_actions(
        RankedAgent(),
        env,
        0,
        top_k=4,
        exploration_candidates=1,
        rng=np.random.default_rng(17),
    )
    assert selected[:3] == ranking[:3]
    assert selected[3] in set(legal).difference(ranking[:3])
    assert len(set(selected)) == 4


def test_terminal_sibling_continuation_preserves_exact_outcome():
    cfg = _config()
    env = JunqiEnv(cfg)
    env.board = Board(cfg)
    env.board.owner[1, 0] = 0
    env.board.piece[1, 0] = int(Piece.ENGINEER)
    env.board.owner[0, 0] = 0
    env.board.piece[0, 0] = int(Piece.FLAG)
    env.board.owner[-1, 0] = 1
    env.board.piece[-1, 0] = int(Piece.FLAG)
    env.current_player = 0
    env.done = True
    env.winner = 0

    outcome, utility, length = _continue_with_agents(
        env,
        root_player=0,
        agents={},
        tiebreak_scale=0.0,
    )
    assert (outcome, utility, length) == (1.0, 1.0, 0)


def test_terminal_selfplay_sibling_audit_checks_root_legality():
    cfg = _config()
    rows = 4
    observation_size = int(np.prod(encoding.obs_shape(cfg)))
    root_masks = np.zeros((rows, cfg.num_actions), dtype=bool)
    candidate_actions = np.asarray([3, 4, 3, 4])
    root_masks[:, 3] = True
    root_masks[:, 4] = True
    data = {
        "obs": np.zeros((rows, observation_size), dtype=np.float32),
        "root_obs": np.zeros((rows, observation_size), dtype=np.float32),
        "root_legal_mask": root_masks,
        "leaf_player": np.asarray([1, 1, 0, 0]),
        "root_player": np.asarray([0, 0, 1, 1]),
        "root_sign": np.full(rows, -1.0, dtype=np.float32),
        "target_utility": np.asarray([1.0, -1.0, -1.0, 1.0]),
        "target_outcome": np.asarray([1.0, -1.0, -1.0, 1.0]),
        "group_id": np.asarray([10, 10, 11, 11]),
        "game_id": np.asarray([5, 5, 6, 6]),
        "candidate_index": np.asarray([0, 1, 0, 1]),
        "candidate_action": candidate_actions,
        "continuation_length": np.asarray([5, 7, 4, 8]),
        "continuation_repeat": np.zeros(rows, dtype=np.int16),
        "leaky": np.zeros(rows, dtype=bool),
        "target_schema": np.asarray("terminal_selfplay_policy_evaluation_v2"),
        "continuation_checkpoint": np.asarray("candidate.pt"),
        "continuation_policy_mode": np.asarray("budgeted"),
        "continuation_repeats": np.asarray(1),
        "proposal_source": np.asarray("policy_topk_plus_uniform_tail"),
        "exploration_candidates": np.asarray(1),
        "terminal_tiebreak_scale": np.asarray(0.0),
        "rollout_horizon": np.asarray(1),
        "root_samples": np.asarray(1),
        "selection_contract": np.asarray("decisive_groups_only_v1"),
        "generated_games": np.asarray(2),
        "requested_roots": np.asarray(2),
        "roots_collected": np.asarray(2),
        "root_collection_rate": np.asarray(1.0),
        "raw_rows": np.asarray(4),
        "raw_groups": np.asarray(2),
        "decisive_groups": np.asarray(2),
        "decisive_group_rate": np.asarray(1.0),
        "terminal_leaves": np.asarray(0),
        "raw_wins": np.asarray(2),
        "raw_losses": np.asarray(2),
        "raw_draws": np.asarray(0),
        "raw_draw_rate": np.asarray(0.0),
    }
    report = audit_terminal_selfplay_sibling_dataset(
        data, cfg, eagerness_alpha=2.0
    )
    assert report["status"] == "accepted"
    assert report["groups"] == 2
    assert report["decisive_group_rate"] == 1.0

    data["root_legal_mask"] = root_masks.copy()
    data["root_legal_mask"][0, candidate_actions[0]] = False
    with pytest.raises(ValueError, match="illegal at its root"):
        audit_terminal_selfplay_sibling_dataset(
            data, cfg, eagerness_alpha=2.0
        )


def test_terminal_action_return_audit_requires_complete_public_root_coverage():
    cfg = _config()
    rows = 4
    observation_size = int(np.prod(encoding.obs_shape(cfg)))
    masks = np.zeros((rows, cfg.num_actions), dtype=bool)
    actions = np.asarray([3, 4, 3, 4])
    masks[:, 3] = True
    masks[:, 4] = True
    data = {
        "obs": np.zeros((rows, observation_size), dtype=np.float32),
        "root_obs": np.zeros((rows, observation_size), dtype=np.float32),
        "root_legal_mask": masks,
        "leaf_player": np.asarray([1, 1, 0, 0]),
        "root_player": np.asarray([0, 0, 1, 1]),
        "root_sign": np.full(rows, -1.0, dtype=np.float32),
        "target_utility": np.asarray([1.0, -1.0, 1.0, 1.0]),
        "target_outcome": np.asarray([1.0, -1.0, 1.0, 1.0]),
        "group_id": np.asarray([10, 10, 11, 11]),
        "root_id": np.asarray([20, 20, 21, 21]),
        "game_id": np.asarray([5, 5, 6, 6]),
        "root_move_id": np.asarray([0, 0, 4, 4]),
        "belief_sample": np.zeros(rows, dtype=np.int16),
        "candidate_index": np.asarray([0, 1, 0, 1]),
        "candidate_action": actions,
        "continuation_length": np.asarray([5, 7, 4, 8]),
        "continuation_repeat": np.zeros(rows, dtype=np.int16),
        "leaky": np.zeros(rows, dtype=bool),
        "target_schema": np.asarray(
            "terminal_selfplay_public_belief_action_return_v1"
        ),
        "continuation_checkpoint": np.asarray("candidate.pt"),
        "continuation_policy_mode": np.asarray("budgeted"),
        "continuation_repeats": np.asarray(1),
        "proposal_source": np.asarray("policy_topk_plus_uniform_tail"),
        "exploration_candidates": np.asarray(1),
        "terminal_tiebreak_scale": np.asarray(0.0),
        "rollout_horizon": np.asarray(1),
        "root_samples": np.asarray(1),
        "selection_contract": np.asarray("all_groups_public_root_v1"),
        "generated_games": np.asarray(2),
        "requested_roots": np.asarray(2),
        "roots_collected": np.asarray(2),
        "root_collection_rate": np.asarray(1.0),
        "raw_rows": np.asarray(4),
        "raw_groups": np.asarray(2),
        "retained_groups": np.asarray(2),
        "decisive_groups": np.asarray(1),
        "decisive_group_rate": np.asarray(0.5),
        "terminal_leaves": np.asarray(0),
        "raw_wins": np.asarray(3),
        "raw_losses": np.asarray(1),
        "raw_draws": np.asarray(0),
        "raw_draw_rate": np.asarray(0.0),
    }
    report = audit_terminal_selfplay_action_return_dataset(
        data, cfg, eagerness_alpha=2.0
    )
    assert report["status"] == "accepted"
    assert report["rollouts_per_action"] == 1
    assert report["decisive_groups"] == 1

    data["belief_sample"] = np.asarray([0, 0, 0, 1])
    with pytest.raises(ValueError, match="belief sample is out of range"):
        audit_terminal_selfplay_action_return_dataset(
            data, cfg, eagerness_alpha=2.0
        )


def test_game_balanced_pair_comparison_bootstraps_games_not_rows():
    groups = np.asarray([0, 0, 1, 1, 2, 2])
    utilities = np.asarray([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    pairs = build_sibling_pairs(groups, utilities)
    candidate = utilities.copy()
    baseline = -utilities
    comparison = game_balanced_pair_comparison(
        candidate,
        baseline,
        pairs,
        pair_game_ids=np.asarray([10, 10, 11]),
        temperature=0.25,
        bootstrap_samples=100,
        seed=5,
    )
    assert comparison["games"] == 2
    assert comparison["candidate_pair_accuracy"] == 1.0
    assert comparison["baseline_pair_accuracy"] == 0.0
    assert comparison["pair_accuracy_gain_ci90_low"] == 1.0
