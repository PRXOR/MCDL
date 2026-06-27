from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.game.board import Board
from junqi.game.config import GameConfig
from junqi.game.encoding import action_to_coords
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece
from junqi.train.sb3_env import make_sb3_opponent


def make_env() -> JunqiEnv:
    cfg = GameConfig(height=6, width=6, setup_rows=2, max_moves=80)
    env = JunqiEnv(cfg)
    env.board = Board(cfg)
    env.current_player = 0
    env.move_count = 0
    env.done = False
    env.winner = None
    return env


def place(env: JunqiEnv, r: int, c: int, player: int, piece: Piece) -> None:
    assert env.board is not None
    env.board.owner[r, c] = player
    env.board.piece[r, c] = int(piece)


def test_oracle_prioritizes_flag_capture():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 2, 3, 1, Piece.FLAG)
    place(env, 4, 4, 1, Piece.PLATOON)

    action = OracleExpertAgent(seed=0).act(env, 0)
    assert action_to_coords(action, env.cfg) == (2, 2, 2, 3)


def test_oracle_avoids_obvious_losing_attack_when_safe_move_exists():
    env = make_env()
    place(env, 2, 2, 0, Piece.PLATOON)
    place(env, 2, 3, 1, Piece.COMMANDER)

    action = OracleExpertAgent(seed=0).act(env, 0)
    assert action_to_coords(action, env.cfg) != (2, 2, 2, 3)


def test_oracle_prefers_engineer_defusing_mine():
    env = make_env()
    place(env, 2, 2, 0, Piece.ENGINEER)
    place(env, 2, 3, 1, Piece.LANDMINE)
    place(env, 4, 4, 1, Piece.PLATOON)

    action = OracleExpertAgent(seed=0).act(env, 0)
    assert action_to_coords(action, env.cfg) == (2, 2, 2, 3)


def test_oracle_top_actions_are_sorted():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 2, 3, 1, Piece.FLAG)
    place(env, 4, 4, 1, Piece.PLATOON)

    top = OracleExpertAgent(seed=0).top_actions(env, 0, k=4)
    assert len(top) == 4
    assert all(top[i][0] >= top[i + 1][0] for i in range(len(top) - 1))
    assert action_to_coords(top[0][1], env.cfg) == (2, 2, 2, 3)


def test_oracle_marks_hidden_target_attack_as_leaky():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 2, 3, 1, Piece.PLATOON)
    action = next(a for a in env.legal_actions(0) if action_to_coords(a, env.cfg) == (2, 2, 2, 3))
    oracle = OracleExpertAgent(seed=0)

    assert oracle.is_leaky_action(env, 0, action)
    assert env.board is not None
    env.board.revealed[2, 3] = True
    assert not oracle.is_leaky_action(env, 0, action)


def test_oracle_can_be_constructed_as_training_opponent():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 2, 3, 1, Piece.FLAG)
    oracle = make_sb3_opponent("oracle", seed=0)
    action = oracle.act(env, 0)
    assert action in env.legal_actions(0)


def test_oracle_mix_can_be_constructed_as_training_opponent():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 4, 4, 1, Piece.FLAG)
    pool = make_sb3_opponent("oracle_mix", seed=0)
    pool.reset()
    action = pool.act(env, 0)
    assert action in env.legal_actions(0)
