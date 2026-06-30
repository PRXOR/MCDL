from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.agents.oracle_search import OracleSearchAgent
from junqi.game.board import Board
from junqi.game.config import GameConfig
from junqi.game.encoding import action_to_coords
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece
from junqi.train.sb3_env import make_sb3_opponent


def make_env() -> JunqiEnv:
    cfg = GameConfig(height=5, width=5, setup_rows=1, max_moves=40)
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


def test_oracle_search_plays_legal_action():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 4, 4, 0, Piece.FLAG)
    place(env, 2, 3, 1, Piece.PLATOON)
    place(env, 0, 0, 1, Piece.FLAG)

    action = OracleSearchAgent(depth=2, top_k=8, seed=0).act(env, 0)

    assert action in env.legal_actions(0)


def test_oracle_search_avoids_greedy_capture_that_allows_flag_loss():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 2, 1, 0, Piece.FLAG)
    place(env, 2, 3, 1, Piece.PLATOON)
    place(env, 1, 1, 1, Piece.CORPS)
    place(env, 0, 0, 1, Piece.FLAG)

    greedy_action = OracleExpertAgent(seed=0).act(env, 0)
    search_action = OracleSearchAgent(depth=2, top_k=8, seed=0).act(env, 0)

    assert action_to_coords(greedy_action, env.cfg) == (2, 2, 2, 3)
    assert action_to_coords(search_action, env.cfg) != (2, 2, 2, 3)


def test_oracle_search_can_be_constructed_as_training_opponent():
    opponent = make_sb3_opponent("oracle_search", seed=0)

    assert isinstance(opponent, OracleSearchAgent)
