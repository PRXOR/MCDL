"""观测编码与动作索引单测。"""

import numpy as np

from junqi.game import encoding
from junqi.game.board import NUM_DIRS, Board
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.game.pieces import RANK, Piece


def test_obs_shape_and_size():
    cfg = GameConfig()
    c, h, w = encoding.obs_shape(cfg)
    assert (h, w) == (cfg.height, cfg.width)
    assert c == 2 * encoding.NUM_PIECE_TYPES + 13
    assert encoding.obs_size(cfg) == c * h * w


def test_belief_v3_adds_candidate_piece_planes():
    cfg = GameConfig(belief_version=3)
    c, h, w = encoding.obs_shape(cfg)
    assert (h, w) == (cfg.height, cfg.width)
    assert c == 3 * encoding.NUM_PIECE_TYPES + 10


def test_belief_v4_adds_public_history_and_progress_planes():
    cfg = GameConfig(belief_version=4)
    c, h, w = encoding.obs_shape(cfg)
    assert (h, w) == (cfg.height, cfg.width)
    assert c == 3 * encoding.NUM_PIECE_TYPES + 12 + encoding.PUBLIC_MOVE_HISTORY_LENGTH


def test_belief_v5_separates_revealed_commander_from_turn_plane():
    cfg = GameConfig(belief_version=5)
    board = Board(cfg)
    row, col = cfg.height - 1, cfg.width - 1
    board.owner[row, col] = 1
    board.piece[row, col] = int(Piece.COMMANDER)
    board.revealed[row, col] = True
    planes = encoding.encode_observation(
        board, viewer=0, current_player=0, move_count=0
    )
    piece_count = encoding.NUM_PIECE_TYPES
    commander = encoding._PIECE_INDEX[Piece.COMMANDER]
    revealed_commander_plane = piece_count + 1 + commander
    turn_plane = 2 * piece_count + 1
    assert planes.shape[0] == (
        3 * piece_count + 13 + encoding.PUBLIC_MOVE_HISTORY_LENGTH
    )
    assert planes[revealed_commander_plane, row, col] == 1.0
    assert np.all(planes[turn_plane] == 1.0)
    assert revealed_commander_plane != turn_plane


def test_belief_v4_public_history_is_player_relative_without_piece_identity():
    cfg = GameConfig(belief_version=4, max_moves=100)
    board = Board(cfg)
    history = [
        (0, (0, 0), (1, 0), False),
        (1, (4, 4), (3, 4), True),
    ]
    base = 3 * encoding.NUM_PIECE_TYPES + 10

    view0 = encoding.encode_observation(
        board,
        viewer=0,
        current_player=0,
        move_count=2,
        move_history=history,
        no_combat_count=25,
        repetition_count=2,
    )
    view1 = encoding.encode_observation(
        board,
        viewer=1,
        current_player=0,
        move_count=2,
        move_history=history,
        no_combat_count=25,
        repetition_count=2,
    )

    assert view0[base, 4, 4] == -0.5
    assert view0[base, 3, 4] == 0.5
    assert view1[base, 4, 4] == -1.0
    assert view1[base, 3, 4] == 1.0
    assert view0[base + 1, 0, 0] == -0.75
    assert view0[base + 1, 1, 0] == 0.75
    assert np.isclose(view0[base + encoding.PUBLIC_MOVE_HISTORY_LENGTH].mean(), 0.25)
    assert np.isclose(
        view0[base + encoding.PUBLIC_MOVE_HISTORY_LENGTH + 1].mean(), 2.0 / 3.0
    )


def test_belief_v4_hidden_identity_swap_does_not_change_public_observation():
    cfg = GameConfig(belief_version=4)
    env = JunqiEnv(cfg)
    before, _ = env.reset(seed=31)
    assert env.board is not None
    positions = list(zip(*np.where((env.board.owner == 1) & ~env.board.revealed)))
    first = positions[0]
    second = next(rc for rc in positions[1:] if env.board.piece[rc] != env.board.piece[first])
    env.board.piece[first], env.board.piece[second] = (
        env.board.piece[second],
        env.board.piece[first],
    )
    after = env.observe(0)
    np.testing.assert_array_equal(before, after)


def test_action_index_roundtrip():
    cfg = GameConfig()
    for from_r in range(cfg.height):
        for from_c in range(cfg.width):
            for d in range(NUM_DIRS):
                a = encoding.coords_to_action(from_r, from_c, d, cfg)
                rr, rc, tr, tc = encoding.action_to_coords(a, cfg)
                assert (rr, rc) == (from_r, from_c)
                assert 0 <= a < cfg.num_actions


def test_own_pieces_visible_opponent_hidden():
    cfg = GameConfig()
    board = Board(cfg)
    # 玩家0 一个司令；玩家1 一个未揭示连长
    board.owner[0, 0] = 0
    board.piece[0, 0] = int(Piece.COMMANDER)
    rr, cc = cfg.height - 1, cfg.width - 1
    board.owner[rr, cc] = 1
    board.piece[rr, cc] = int(Piece.COMPANY)

    planes = encoding.encode_observation(board, viewer=0, current_player=0, move_count=0)
    p = encoding.NUM_PIECE_TYPES
    cmd_idx = encoding._PIECE_INDEX[Piece.COMMANDER]
    comp_idx = encoding._PIECE_INDEX[Piece.COMPANY]

    # 己方司令在己方平面上可见
    assert planes[cmd_idx][0, 0] == 1.0
    # 对手"存在"平面标记了 (5,5)
    assert planes[p][rr, cc] == 1.0
    # 对手未揭示 -> 身份平面全 0
    assert planes[p + 1 + comp_idx].sum() == 0.0


def test_revealed_opponent_identity_shown():
    cfg = GameConfig()
    board = Board(cfg)
    rr, cc = cfg.height - 1, cfg.width - 1
    board.owner[rr, cc] = 1
    board.piece[rr, cc] = int(Piece.COMPANY)
    board.revealed[rr, cc] = True
    planes = encoding.encode_observation(board, viewer=0, current_player=0, move_count=0)
    p = encoding.NUM_PIECE_TYPES
    comp_idx = encoding._PIECE_INDEX[Piece.COMPANY]
    assert planes[p + 1 + comp_idx][rr, cc] == 1.0


def test_current_player_and_progress_planes():
    cfg = GameConfig(max_moves=100)
    board = Board(cfg)
    p = encoding.NUM_PIECE_TYPES
    planes0 = encoding.encode_observation(board, viewer=0, current_player=0, move_count=50)
    assert planes0[2 * p].mean() == 1.0      # 轮到 viewer
    assert np.isclose(planes0[2 * p + 1].mean(), 0.5)  # 50/100
    planes1 = encoding.encode_observation(board, viewer=0, current_player=1, move_count=50)
    assert planes1[2 * p].mean() == 0.0      # 不是 viewer


def test_legal_mask_matches_env():
    env = JunqiEnv(GameConfig())
    env.reset(seed=11)
    mask = env.legal_mask()
    moves = set(env.legal_actions())
    assert set(np.where(mask)[0].tolist()) == moves


def test_factorized_junqi_masks_reconstruct_flat_legal_mask():
    cfg = GameConfig(
        height=12,
        width=5,
        setup_rows=6,
        board_type="junqi",
    )
    env = JunqiEnv(cfg)
    env.reset(seed=17)
    conditional = env.factorized_legal_mask()
    source = env.legal_source_mask()
    destination = env.legal_destination_mask()

    assert conditional.shape == (cfg.num_cells, cfg.num_cells)
    np.testing.assert_array_equal(conditional.reshape(-1), env.legal_mask())
    np.testing.assert_array_equal(source, conditional.any(axis=1))
    np.testing.assert_array_equal(destination, conditional.any(axis=0))
    source_cell = int(np.flatnonzero(source)[0])
    np.testing.assert_array_equal(
        env.legal_destination_mask(source_cell), conditional[source_cell]
    )


def test_canonical_action_transform_is_involution():
    cfg = GameConfig()
    for action in range(cfg.num_actions):
        transformed = encoding.transform_action_180(action, cfg)
        assert encoding.transform_action_180(transformed, cfg) == action


def test_canonical_mask_preserves_legal_action_count():
    cfg = GameConfig()
    env = JunqiEnv(cfg)
    env.reset(seed=4)
    mask = env.legal_mask(1)
    cmask = encoding.canonicalize_mask(mask, cfg, player=1)
    assert cmask.sum() == mask.sum()
    for action in np.where(mask)[0]:
        caction = encoding.canonicalize_action(int(action), cfg, player=1)
        assert cmask[caction]
        assert encoding.decanonicalize_action(caction, cfg, player=1) == action


def test_canonical_observation_rotates_player_one():
    cfg = GameConfig()
    env = JunqiEnv(cfg)
    env.reset(seed=5)
    obs = env.observe(1)
    cobs = encoding.canonicalize_observation(obs, cfg, player=1)
    restored = encoding.canonicalize_observation(cobs, cfg, player=1)
    np.testing.assert_array_equal(restored, obs)


def test_moved_opponent_marked_not_mine_or_flag():
    cfg = GameConfig()
    board = Board(cfg)
    board.owner[0, 0] = 1
    board.piece[0, 0] = int(Piece.PLATOON)

    action = encoding.coords_to_action(0, 0, 1, cfg)
    board.apply_action(action, 1)

    planes = encoding.encode_observation(board, viewer=0, current_player=0, move_count=1)
    p = encoding.NUM_PIECE_TYPES
    assert planes[2 * p + 9][1, 0] == 1.0


def test_combat_winner_updates_min_rank_lower_bound():
    cfg = GameConfig()
    board = Board(cfg)
    board.owner[0, 0] = 0
    board.piece[0, 0] = int(Piece.COMMANDER)
    board.owner[0, 1] = 1
    board.piece[0, 1] = int(Piece.COMPANY)

    action = encoding.coords_to_action(0, 0, 3, cfg)
    board.apply_action(action, 0)

    planes = encoding.encode_observation(board, viewer=1, current_player=1, move_count=1)
    p = encoding.NUM_PIECE_TYPES
    expected = float(RANK[Piece.COMPANY] + 1) / float(max(RANK.values()))
    assert np.isclose(planes[2 * p + 8][0, 1], expected)
    assert planes[2 * p + 9][0, 1] == 1.0


def test_engineer_that_defuses_mine_marked_known_engineer():
    cfg = GameConfig()
    board = Board(cfg)
    board.owner[0, 0] = 0
    board.piece[0, 0] = int(Piece.ENGINEER)
    board.owner[0, 1] = 1
    board.piece[0, 1] = int(Piece.LANDMINE)

    action = encoding.coords_to_action(0, 0, 3, cfg)
    board.apply_action(action, 0)

    planes = encoding.encode_observation(board, viewer=1, current_player=1, move_count=1)
    p = encoding.NUM_PIECE_TYPES
    assert planes[2 * p + 7][0, 1] == 1.0


def test_last_combat_channels_survive_both_die():
    cfg = GameConfig()
    board = Board(cfg)
    board.owner[0, 0] = 0
    board.piece[0, 0] = int(Piece.COMPANY)
    board.owner[0, 1] = 1
    board.piece[0, 1] = int(Piece.COMPANY)

    action = encoding.coords_to_action(0, 0, 3, cfg)
    board.apply_action(action, 0)

    planes = encoding.encode_observation(board, viewer=0, current_player=1, move_count=1)
    p = encoding.NUM_PIECE_TYPES
    expected = float(RANK[Piece.COMPANY]) / float(max(RANK.values()))
    assert np.isclose(planes[2 * p + 10][0, 0], expected)
    assert np.isclose(planes[2 * p + 11][0, 1], expected)
    assert planes[2 * p + 12][0, 1] == 0.0


def test_belief_v3_hidden_opponent_has_candidate_distribution():
    cfg = GameConfig(belief_version=3)
    board = Board(cfg)
    board.owner[4, 4] = 1
    board.piece[4, 4] = int(Piece.COMMANDER)

    planes = encoding.encode_observation(board, viewer=0, current_player=0, move_count=0)
    base = 2 * encoding.NUM_PIECE_TYPES + 7
    probs = planes[base : base + encoding.NUM_PIECE_TYPES, 4, 4]
    assert np.isclose(float(probs.sum()), 1.0)
    assert probs[encoding._PIECE_INDEX[Piece.COMMANDER]] > 0.0


def test_belief_v3_revealed_unique_piece_removed_from_hidden_candidates():
    cfg = GameConfig(belief_version=3)
    board = Board(cfg)
    board.owner[0, 1] = 1
    board.piece[0, 1] = int(Piece.COMMANDER)
    board.revealed[0, 1] = True
    board.owner[4, 4] = 1
    board.piece[4, 4] = int(Piece.COMPANY)

    planes = encoding.encode_observation(board, viewer=0, current_player=0, move_count=0)
    base = 2 * encoding.NUM_PIECE_TYPES + 7
    probs = planes[base : base + encoding.NUM_PIECE_TYPES, 4, 4]
    assert np.isclose(float(probs.sum()), 1.0)
    assert probs[encoding._PIECE_INDEX[Piece.COMMANDER]] == 0.0


def test_belief_v3_unknown_dead_enemy_reweights_survivors_without_exact_leak():
    cfg = GameConfig(belief_version=3)
    board = Board(cfg)
    board.owner[0, 0] = 0
    board.piece[0, 0] = int(Piece.COMMANDER)
    board.owner[0, 1] = 1
    board.piece[0, 1] = int(Piece.COMPANY)
    board.owner[4, 4] = 1
    board.piece[4, 4] = int(Piece.COMMANDER)

    action = encoding.coords_to_action(0, 0, 3, cfg)
    board.apply_action(action, 0)

    planes = encoding.encode_observation(board, viewer=0, current_player=1, move_count=1)
    base = 2 * encoding.NUM_PIECE_TYPES + 7
    probs = planes[base : base + encoding.NUM_PIECE_TYPES, 4, 4]
    cmd = probs[encoding._PIECE_INDEX[Piece.COMMANDER]]
    company = probs[encoding._PIECE_INDEX[Piece.COMPANY]]
    flag = probs[encoding._PIECE_INDEX[Piece.FLAG]]
    assert np.isclose(float(probs.sum()), 1.0)
    assert cmd > company
    assert company > 0.0
    assert np.isclose(float(company), float(flag))


def test_belief_v3_moved_opponent_excludes_flag_and_mine():
    cfg = GameConfig(belief_version=3)
    board = Board(cfg)
    board.owner[0, 0] = 1
    board.piece[0, 0] = int(Piece.PLATOON)

    action = encoding.coords_to_action(0, 0, 1, cfg)
    board.apply_action(action, 1)

    planes = encoding.encode_observation(board, viewer=0, current_player=0, move_count=1)
    base = 2 * encoding.NUM_PIECE_TYPES + 7
    assert planes[base + encoding._PIECE_INDEX[Piece.FLAG], 1, 0] == 0.0
    assert planes[base + encoding._PIECE_INDEX[Piece.LANDMINE], 1, 0] == 0.0
    assert np.isclose(float(planes[base : base + encoding.NUM_PIECE_TYPES, 1, 0].sum()), 1.0)


def test_belief_v3_revealed_combat_winner_uses_identity_not_candidate_planes():
    cfg = GameConfig(belief_version=3)
    board = Board(cfg)
    board.owner[0, 0] = 0
    board.piece[0, 0] = int(Piece.COMMANDER)
    board.owner[0, 1] = 1
    board.piece[0, 1] = int(Piece.COMPANY)

    action = encoding.coords_to_action(0, 0, 3, cfg)
    board.apply_action(action, 0)

    planes = encoding.encode_observation(board, viewer=1, current_player=1, move_count=1)
    base = 2 * encoding.NUM_PIECE_TYPES + 7
    identity = encoding.NUM_PIECE_TYPES + 1 + encoding._PIECE_INDEX[Piece.COMMANDER]
    assert planes[identity, 0, 1] == 1.0
    assert planes[base : base + encoding.NUM_PIECE_TYPES, 0, 1].sum() == 0.0


def test_belief_v3_last_combat_hides_dead_opponent_rank_from_attacker():
    cfg = GameConfig(belief_version=3)
    board = Board(cfg)
    board.owner[0, 0] = 0
    board.piece[0, 0] = int(Piece.COMMANDER)
    board.owner[0, 1] = 1
    board.piece[0, 1] = int(Piece.COMPANY)

    action = encoding.coords_to_action(0, 0, 3, cfg)
    board.apply_action(action, 0)

    planes = encoding.encode_observation(board, viewer=0, current_player=1, move_count=1)
    combat_base = 2 * encoding.NUM_PIECE_TYPES + 7 + encoding.NUM_PIECE_TYPES
    own_rank = float(RANK[Piece.COMMANDER]) / float(max(RANK.values()))
    assert np.isclose(planes[combat_base, 0, 0], own_rank)
    assert planes[combat_base + 1, 0, 1] == 0.0
    assert planes[combat_base + 2, 0, 1] == 1.0


def test_belief_v3_last_combat_hides_surviving_opponent_rank_from_defender_channel():
    cfg = GameConfig(belief_version=3)
    board = Board(cfg)
    board.owner[0, 0] = 0
    board.piece[0, 0] = int(Piece.COMMANDER)
    board.owner[0, 1] = 1
    board.piece[0, 1] = int(Piece.COMPANY)

    action = encoding.coords_to_action(0, 0, 3, cfg)
    board.apply_action(action, 0)

    planes = encoding.encode_observation(board, viewer=1, current_player=1, move_count=1)
    combat_base = 2 * encoding.NUM_PIECE_TYPES + 7 + encoding.NUM_PIECE_TYPES
    own_rank = float(RANK[Piece.COMPANY]) / float(max(RANK.values()))
    assert planes[combat_base, 0, 0] == 0.0
    assert np.isclose(planes[combat_base + 1, 0, 1], own_rank)
    assert planes[combat_base + 2, 0, 1] == 1.0
