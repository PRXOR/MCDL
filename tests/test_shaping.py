"""reward shaping 单测：材料增量计算 + selfplay 信用分配 + 默认关闭时零影响。"""

import numpy as np

from junqi.game.board import NUM_DIRS, Board
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv, shaping_delta
from junqi.game.pieces import MATERIAL_VALUE, Combat, Piece


def _two_piece_board(cfg, atk, dfn):
    """玩家0 的 atk 在 (2,2)，玩家1 的 dfn 在 (2,3)，其余各放一旗避免提前终局。"""
    b = Board(cfg)
    b.owner[2, 2] = 0
    b.piece[2, 2] = int(atk)
    b.owner[2, 3] = 1
    b.piece[2, 3] = int(dfn)
    b.owner[0, 0] = 0
    b.piece[0, 0] = int(Piece.FLAG)
    b.owner[cfg.height - 1, cfg.width - 1] = 1
    b.piece[cfg.height - 1, cfg.width - 1] = int(Piece.FLAG)
    return b


def test_shaping_disabled_returns_zero():
    cfg = GameConfig(shaping=False)
    b = _two_piece_board(cfg, Piece.COMMANDER, Piece.COMPANY)
    res = b.apply_action((2 * cfg.width + 2) * NUM_DIRS + 3, 0)
    assert shaping_delta(res, cfg) == (0.0, 0.0)


def test_shaping_atk_wins_zero_sum_transfer():
    cfg = GameConfig(shaping=True, shaping_scale=1.0)
    b = _two_piece_board(cfg, Piece.COMMANDER, Piece.COMPANY)
    res = b.apply_action((2 * cfg.width + 2) * NUM_DIRS + 3, 0)
    assert res.combat == Combat.ATK_WINS
    s0, s1 = shaping_delta(res, cfg)
    v = MATERIAL_VALUE[Piece.COMPANY]
    assert np.isclose(s0, +v)   # 玩家0 吃掉连长
    assert np.isclose(s1, -v)   # 玩家1 失去连长
    assert np.isclose(s0 + s1, 0.0)


def test_shaping_def_wins():
    cfg = GameConfig(shaping=True, shaping_scale=1.0)
    # 玩家0 用连长撞玩家1 司令 -> 攻击方阵亡
    b = _two_piece_board(cfg, Piece.COMPANY, Piece.COMMANDER)
    res = b.apply_action((2 * cfg.width + 2) * NUM_DIRS + 3, 0)
    assert res.combat == Combat.DEF_WINS
    s0, s1 = shaping_delta(res, cfg)
    v = MATERIAL_VALUE[Piece.COMPANY]
    assert np.isclose(s0, -v)
    assert np.isclose(s1, +v)


def test_shaping_both_die_each_loses_own():
    cfg = GameConfig(shaping=True, shaping_scale=1.0)
    # 同级连长互撞 -> 双亡，各损失自己连长价值
    b = _two_piece_board(cfg, Piece.COMPANY, Piece.COMPANY)
    res = b.apply_action((2 * cfg.width + 2) * NUM_DIRS + 3, 0)
    assert res.combat == Combat.BOTH_DIE
    s0, s1 = shaping_delta(res, cfg)
    v = MATERIAL_VALUE[Piece.COMPANY]
    assert np.isclose(s0, -v)
    assert np.isclose(s1, -v)


def test_shaping_scale_applied():
    cfg = GameConfig(shaping=True, shaping_scale=0.1)
    b = _two_piece_board(cfg, Piece.COMMANDER, Piece.COMPANY)
    res = b.apply_action((2 * cfg.width + 2) * NUM_DIRS + 3, 0)
    s0, s1 = shaping_delta(res, cfg)
    assert np.isclose(s0, 0.1 * MATERIAL_VALUE[Piece.COMPANY])


def test_flag_capture_not_counted_as_material():
    cfg = GameConfig(shaping=True, shaping_scale=1.0)
    b = _two_piece_board(cfg, Piece.COMMANDER, Piece.FLAG)
    res = b.apply_action((2 * cfg.width + 2) * NUM_DIRS + 3, 0)
    assert res.flag_captured
    # 夺旗不计材料 shaping（由终局 ±1 处理）
    s0, s1 = shaping_delta(res, cfg)
    assert (s0, s1) == (0.0, 0.0)


def test_step_penalty_in_info():
    cfg = GameConfig(shaping=True, shaping_scale=1.0, step_penalty=0.01)
    env = JunqiEnv(cfg)
    env.reset(seed=1)
    mover = env.current_player
    # 选一个移动到空格的动作（不交战），shaping 仅含 step_penalty
    obs, reward, done, info = env.step(env.legal_actions()[0])
    s = info["shaping"]
    # 行动方应被扣 step_penalty（移动到空格无材料变化）
    assert np.isclose(s[mover], -0.01)


def test_env_step_returns_shaping_tuple():
    cfg = GameConfig(shaping=True)
    env = JunqiEnv(cfg)
    env.reset(seed=2)
    _, _, _, info = env.step(env.legal_actions()[0])
    assert "shaping" in info
    assert isinstance(info["shaping"], tuple) and len(info["shaping"]) == 2
