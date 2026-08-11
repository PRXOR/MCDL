import numpy as np
import pytest
import torch

from junqi.agents.rnad_network import RNaDPolicyValueNet
from junqi.game.config import GameConfig
from junqi.game import encoding
from junqi.game.env import JunqiEnv
from junqi.game.pieces import ALL_PIECES, Piece
from junqi.train.particle_range_dataset import (
    PARTICLE_RANGE_SCHEMA,
    audit_particle_range_dataset,
    game_disjoint_split,
)
from junqi.train.particle_range_value import (
    ParticleRangeValueHead,
    ParticleRangeValueModel,
    PublicScalarValueHead,
    encode_truth_board,
    encode_truth_particle,
    privileged_particle_observations,
    truth_particle_channels,
)


def _env() -> JunqiEnv:
    env = JunqiEnv(
        GameConfig(
            height=4,
            width=5,
            setup_rows=2,
            board_type="junqi",
            max_moves=4,
            belief_version=4,
            shaping=False,
            pieces={Piece.FLAG: 1, Piece.ENGINEER: 1, Piece.PLATOON: 1},
        )
    )
    env.reset(seed=41)
    return env


def test_truth_particle_is_viewer_relative_and_canonical() -> None:
    env = _env()
    assert env.board is not None
    encoded0 = encode_truth_particle(env, 0)
    encoded1 = encode_truth_particle(env, 1)
    piece_count = len(ALL_PIECES)
    assert encoded0.shape == encoded1.shape == (
        truth_particle_channels(),
        env.cfg.height,
        env.cfg.width,
    )
    assert encoded0[:piece_count].sum() == env.cfg.pieces_per_player
    assert encoded0[piece_count:].sum() == env.cfg.pieces_per_player
    assert encoded1[:piece_count].sum() == env.cfg.pieces_per_player
    np.testing.assert_array_equal(
        encoded1[:piece_count],
        np.flip(encoded0[piece_count:], axis=(1, 2)),
    )
    np.testing.assert_array_equal(
        encode_truth_board(env.board.owner, env.board.piece, env.cfg, 1),
        encoded1,
    )


def test_particle_range_head_is_permutation_equivariant() -> None:
    torch.manual_seed(3)
    head = ParticleRangeValueHead(
        public_channels=8, hidden_channels=8, blocks=1
    ).eval()
    public = torch.randn(2, 8, 4, 5)
    particles = torch.randn(2, 3, truth_particle_channels(), 4, 5)
    weights = torch.tensor([[0.2, 0.3, 0.5], [0.4, 0.1, 0.5]])
    order = torch.tensor([2, 0, 1])
    with torch.no_grad():
        original = head(public, particles, weights)
        permuted = head(public, particles[:, order], weights[:, order])
    torch.testing.assert_close(
        permuted.particle_values, original.particle_values[:, order]
    )
    torch.testing.assert_close(permuted.range_value, original.range_value)


def test_particle_range_model_bounds_values_and_rejects_bad_weights() -> None:
    env = _env()
    backbone = RNaDPolicyValueNet(
        env.cfg, channels=8, blocks_per_level=1, policy_embedding=4
    )
    model = ParticleRangeValueModel(
        backbone, hidden_channels=8, blocks=1
    )
    observations = torch.as_tensor(
        np.stack([env.observe(0), env.observe(1)]), dtype=torch.float32
    )
    particle = torch.as_tensor(
        np.stack(
            [encode_truth_particle(env, 0), encode_truth_particle(env, 1)]
        ),
        dtype=torch.float32,
    )
    particles = particle[:, None].repeat(1, 2, 1, 1, 1)
    output = model(observations, particles)
    assert output.particle_values.shape == (2, 2)
    assert output.range_value.shape == (2,)
    assert bool((output.particle_values.abs() <= 1.0).all())
    with pytest.raises(ValueError, match="positive probability mass"):
        model(observations, particles, torch.zeros(2, 2))


def test_public_scalar_control_bounds_values() -> None:
    head = PublicScalarValueHead(
        public_channels=8, hidden_channels=8, blocks=1
    )
    values = head(torch.randn(3, 8, 4, 5))
    assert values.shape == (3,)
    assert bool((values.abs() <= 1.0).all())


def test_privileged_projection_only_replaces_hidden_belief_planes() -> None:
    env = _env()
    public = env.observe(0)[None]
    truth = encode_truth_particle(env, 0)[None, None]
    projected = privileged_particle_observations(public, truth, env.cfg)[0, 0]
    public_planes = public.reshape(encoding.obs_shape(env.cfg))
    projected_planes = projected.reshape(encoding.obs_shape(env.cfg))
    piece_count = len(ALL_PIECES)
    belief_base = 2 * piece_count + 7
    hidden = public_planes[belief_base : belief_base + piece_count].sum(axis=0) > 0
    np.testing.assert_array_equal(
        projected_planes[belief_base : belief_base + piece_count, hidden],
        truth[0, 0, piece_count:][:, hidden],
    )
    np.testing.assert_array_equal(
        projected_planes[:belief_base], public_planes[:belief_base]
    )
    np.testing.assert_array_equal(
        projected_planes[belief_base + piece_count :],
        public_planes[belief_base + piece_count :],
    )


def _audited_dataset() -> tuple[dict[str, np.ndarray], GameConfig]:
    env = _env()
    assert env.board is not None
    owners = np.stack([env.board.owner, env.board.owner], axis=0)
    pieces = np.stack([env.board.piece, env.board.piece], axis=0)
    owners = np.stack([owners, owners], axis=0).astype(np.int8)
    pieces = np.stack([pieces, pieces], axis=0).astype(np.int8)
    outcomes = np.asarray(
        [[[1, -1], [-1, 1]], [[1, 1], [-1, -1]]], dtype=np.int8
    )
    observations = np.stack(
        [
            encoding.canonicalize_observation(env.observe(0), env.cfg, 0),
            encoding.canonicalize_observation(env.observe(1), env.cfg, 1),
        ]
    )
    data = {
        "public_obs": observations.astype(np.float32),
        "truth_owner": owners,
        "truth_piece": pieces,
        "opponent_dead_counts": np.zeros((2, 2, len(ALL_PIECES)), np.int16),
        "particle_outcomes": outcomes,
        "continuation_lengths": np.ones_like(outcomes, dtype=np.int16),
        "particle_targets": outcomes.mean(axis=2).astype(np.float32),
        "particle_target_std": outcomes.std(axis=2).astype(np.float32),
        "particle_weights": np.full((2, 2), 0.5, dtype=np.float32),
        "root_player": np.asarray([0, 1], dtype=np.int8),
        "root_id": np.asarray([10, 20], dtype=np.int64),
        "game_id": np.asarray([1, 2], dtype=np.int32),
        "root_move_id": np.asarray([0, 0], dtype=np.int32),
        "leaky": np.zeros(2, dtype=bool),
        "target_schema": np.asarray(PARTICLE_RANGE_SCHEMA),
        "continuation_checkpoint": np.asarray("frozen.pt"),
        "continuation_policy_mode": np.asarray("budgeted"),
        "continuation_repeats": np.asarray(2, dtype=np.int16),
        "particles_per_root": np.asarray(2, dtype=np.int16),
        "sampler_contract": np.asarray("recovered_count_consistent_v1"),
        "selection_contract": np.asarray("all_reachable_roots_v1"),
        "observation_orientation": np.asarray("canonical_root_player_v1"),
        "generated_games": np.asarray(2, dtype=np.int32),
        "requested_roots": np.asarray(2, dtype=np.int32),
        "roots_collected": np.asarray(2, dtype=np.int32),
        "root_collection_rate": np.asarray(1.0),
        "raw_wins": np.asarray(4, dtype=np.int64),
        "raw_losses": np.asarray(4, dtype=np.int64),
        "raw_draws": np.asarray(0, dtype=np.int64),
        "raw_draw_rate": np.asarray(0.0),
        "seed": np.asarray(3, dtype=np.int64),
    }
    return data, env.cfg


def test_particle_range_dataset_audits_counts_and_game_split() -> None:
    data, cfg = _audited_dataset()
    audit = audit_particle_range_dataset(data, cfg)
    assert audit["status"] == "accepted"
    train, validation = game_disjoint_split(
        data["game_id"], validation_fraction=0.5, seed=7
    )
    assert len(train) == len(validation) == 1
    assert data["game_id"][train[0]] != data["game_id"][validation[0]]

    broken = dict(data)
    broken["opponent_dead_counts"] = data["opponent_dead_counts"].copy()
    broken["opponent_dead_counts"][0, 0, 0] = 1
    with pytest.raises(ValueError, match="count conservation"):
        audit_particle_range_dataset(broken, cfg)
