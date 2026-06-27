"""观测编码与动作索引单测。"""

import numpy as np

from junqi.game import encoding
from junqi.game.board import NUM_DIRS, Board
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece


def test_obs_shape_and_size():
    cfg = GameConfig()
    c, h, w = encoding.obs_shape(cfg)
    assert (h, w) == (cfg.height, cfg.width)
    assert c == 2 * encoding.NUM_PIECE_TYPES + 8
    assert encoding.obs_size(cfg) == c * h * w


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
