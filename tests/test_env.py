"""环境与棋盘单测：布局合法性、走子、掩码、终局。"""

import numpy as np

from junqi.game.board import NUM_DIRS, Board
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece, is_movable


def test_random_setup_counts_and_regions():
    cfg = GameConfig()
    rng = np.random.default_rng(0)
    board = Board.random_setup(cfg, rng)
    for player in (0, 1):
        # 棋子总数正确
        assert int(np.sum(board.owner == player)) == cfg.pieces_per_player
        # 落在各自布局区
        rows = np.where(board.owner == player)[0]
        if player == 0:
            assert rows.max() < cfg.setup_rows
        else:
            assert rows.min() >= cfg.height - cfg.setup_rows
    # 每方恰好一面军旗
    for player in (0, 1):
        flags = np.sum((board.owner == player) & (board.piece == int(Piece.FLAG)))
        assert flags == 1


def test_default_config_is_rank_only_minimal():
    cfg = GameConfig()
    assert cfg.pieces.get(Piece.BOMB, 0) == 0
    assert cfg.pieces.get(Piece.LANDMINE, 0) == 0
    assert cfg.pieces == {
        Piece.FLAG: 1,
        Piece.ENGINEER: 1,
        Piece.PLATOON: 1,
        Piece.COMPANY: 1,
        Piece.COMMANDER: 1,
    }


def test_legal_moves_nonempty_at_start():
    env = JunqiEnv(GameConfig())
    env.reset(seed=1)
    moves = env.legal_actions()
    assert len(moves) > 0
    # 掩码与列表一致
    mask = env.legal_mask()
    assert mask.sum() == len(moves)
    for a in moves:
        assert mask[a]


def test_legal_moves_only_from_own_movable():
    env = JunqiEnv(GameConfig())
    env.reset(seed=2)
    board = env.board
    for a in env.legal_actions(player=0):
        r, c, d = board.decode_action(a)
        assert board.owner[r, c] == 0
        assert is_movable(board.piece_at(r, c))
        # 目标不能是己方
        from junqi.game.board import DIRECTIONS
        dr, dc = DIRECTIONS[d]
        nr, nc = r + dr, c + dc
        assert board.in_bounds(nr, nc)
        assert board.owner[nr, nc] != 0


def test_move_to_empty():
    cfg = GameConfig()
    board = Board(cfg)
    # 手工放一个可动子在空旷处
    board.owner[2, 2] = 0
    board.piece[2, 2] = int(Piece.COMMANDER)
    w = cfg.width
    # 向右移动 (dir=3)
    action = (2 * w + 2) * NUM_DIRS + 3
    res = board.apply_action(action, 0)
    assert res.combat is None
    assert board.owner[2, 2] == -1
    assert board.owner[2, 3] == 0
    assert board.piece_at(2, 3) == Piece.COMMANDER


def test_attack_resolution_and_reveal():
    cfg = GameConfig()
    board = Board(cfg)
    board.owner[2, 2] = 0
    board.piece[2, 2] = int(Piece.COMMANDER)
    board.owner[2, 3] = 1
    board.piece[2, 3] = int(Piece.COMPANY)
    w = cfg.width
    action = (2 * w + 2) * NUM_DIRS + 3  # 向右攻击
    res = board.apply_action(action, 0)
    from junqi.game.pieces import Combat
    assert res.combat == Combat.ATK_WINS
    assert board.owner[2, 3] == 0
    assert board.piece_at(2, 3) == Piece.COMMANDER
    assert board.revealed[2, 3]  # 交战后攻击方身份揭示
    assert board.owner[2, 2] == -1


def test_flag_capture_ends_game():
    cfg = GameConfig()
    env = JunqiEnv(cfg)
    env.reset(seed=3)
    board = env.board
    # 清空并手工构造：玩家0 司令紧邻玩家1 军旗
    board.owner[:] = -1
    board.piece[:] = int(Piece.EMPTY)
    board.revealed[:] = False
    board.owner[2, 2] = 0
    board.piece[2, 2] = int(Piece.COMMANDER)
    board.owner[2, 3] = 1
    board.piece[2, 3] = int(Piece.FLAG)
    # 玩家1 也得有旗以外的存在不影响；给玩家0 也放个旗免得反向终局判定
    board.owner[0, 0] = 0
    board.piece[0, 0] = int(Piece.FLAG)
    env.current_player = 0
    w = cfg.width
    action = (2 * w + 2) * NUM_DIRS + 3
    obs, reward, done, info = env.step(action)
    assert done
    assert reward == 1.0
    assert info["winner"] == 0


def test_full_random_game_terminates():
    # 随机对弈应能在 max_moves 内结束且不抛异常
    cfg = GameConfig(max_moves=300)
    env = JunqiEnv(cfg)
    rng = np.random.default_rng(7)
    for game in range(20):
        env.reset(seed=game)
        steps = 0
        while not env.done:
            moves = env.legal_actions()
            if not moves:
                # 当前方无路可走 —— step 不会发生，应由上一手判定终局；保险起见跳出
                break
            a = int(rng.choice(moves))
            env.step(a)
            steps += 1
            assert steps <= cfg.max_moves + 1
        assert env.done or len(env.legal_actions()) == 0
