"""reward shaping 单测：材料增量计算 + selfplay 信用分配 + 默认关闭时零影响。"""

import numpy as np

from junqi.game.board import NUM_DIRS, Board
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv, shaping_delta
from junqi.game.pieces import MATERIAL_VALUE, Combat, Piece
from junqi.train.sb3_env import JunqiSB3Env, RecoveredRewardPotential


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


def test_quiet_move_penalty_only_applies_without_combat():
    cfg = GameConfig(shaping=True, shaping_scale=0.0, quiet_move_penalty=0.03)
    env = JunqiEnv(cfg)
    env.reset(seed=8)
    mover = env.current_player

    _, _, _, info = env.step(env.legal_actions()[0])

    assert info["last_move"].combat is None
    assert np.isclose(info["shaping"][mover], -0.03)

    combat_env = JunqiEnv(cfg)
    combat_env.reset(seed=9)
    combat_env.board = _two_piece_board(cfg, Piece.COMMANDER, Piece.COMPANY)
    combat_env.current_player = 0
    combat_env._position_visits = {combat_env._position_key(): 1}
    _, _, _, combat_info = combat_env.step((2 * cfg.width + 2) * NUM_DIRS + 3)
    assert combat_info["last_move"].combat == Combat.ATK_WINS
    assert np.isclose(combat_info["shaping"][0], 0.0)


def test_repetition_penalty_charged_to_player_recreating_position():
    cfg = GameConfig(shaping=True, repetition_penalty=0.05)
    env = JunqiEnv(cfg)
    env.reset(seed=3)
    board = env.board
    board.owner[:] = -1
    board.piece[:] = int(Piece.EMPTY)
    board.revealed[:] = False
    board.owner[0, 0] = 0
    board.piece[0, 0] = int(Piece.FLAG)
    board.owner[4, 4] = 1
    board.piece[4, 4] = int(Piece.FLAG)
    board.owner[2, 1] = 0
    board.piece[2, 1] = int(Piece.COMMANDER)
    board.owner[3, 3] = 1
    board.piece[3, 3] = int(Piece.COMMANDER)
    env.current_player = 0
    env._position_visits = {env._position_key(): 1}

    w = cfg.width
    env.step((2 * w + 1) * NUM_DIRS + 3)  # p0 right
    env.step((3 * w + 3) * NUM_DIRS + 2)  # p1 left
    env.step((2 * w + 2) * NUM_DIRS + 2)  # p0 left
    _, _, done, info = env.step((3 * w + 2) * NUM_DIRS + 3)  # p1 right

    assert not done
    assert info["repetition_count"] == 1
    assert np.isclose(info["shaping"][0], 0.0)
    assert np.isclose(info["shaping"][1], -0.05)


def test_repetition_penalty_defaults_to_disabled():
    assert GameConfig().repetition_penalty == 0.0
    assert GameConfig().quiet_move_penalty == 0.0


def test_terminal_move_clears_repetition_diagnostic():
    cfg = GameConfig(shaping=True, repetition_penalty=0.05, max_moves=1)
    env = JunqiEnv(cfg)
    env.reset(seed=7)
    env._last_repetition_count = 3

    _, _, done, info = env.step(env.legal_actions()[0])

    assert done
    assert info["repetition_count"] == 0


def test_env_step_returns_shaping_tuple():
    cfg = GameConfig(shaping=True)
    env = JunqiEnv(cfg)
    env.reset(seed=2)
    _, _, _, info = env.step(env.legal_actions()[0])
    assert "shaping" in info
    assert isinstance(info["shaping"], tuple) and len(info["shaping"]) == 2


def test_recovered_reward_potential_is_bounded_and_zero_sum():
    env = JunqiEnv(GameConfig())
    env.reset(seed=4)
    potential = RecoveredRewardPotential(normalizer=3000.0)
    p0 = potential(env, 0)
    p1 = potential(env, 1)
    assert -1.0 <= p0 <= 1.0
    assert np.isclose(p0, -p1)


def test_sb3_env_adds_transition_potential_difference():
    cfg = GameConfig(shaping=False, max_moves=400)
    wrapped = JunqiSB3Env(
        cfg,
        opponent_name="random",
        seed=5,
        alternate_player=False,
        reward_potential=lambda env, player: float(env.move_count),
        reward_potential_coeff=0.25,
        reward_potential_gamma=0.5,
    )
    wrapped.reset(seed=6)
    before = wrapped.env.move_count
    action = wrapped.env.legal_actions(wrapped.ppo_player)[0]
    _, reward, terminated, _, info = wrapped.step(action)
    assert not terminated
    expected = 0.25 * (0.5 * wrapped.env.move_count - before)
    assert np.isclose(info["reward_potential_shaping"], expected)
    assert np.isclose(reward, expected)
