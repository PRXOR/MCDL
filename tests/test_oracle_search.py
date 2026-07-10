from junqi.agents.belief_search import BeliefConsistentSearchAgent, RecoveredBeliefSearchAgent
from junqi.agents.oracle_expert import OracleExpertAgent
from junqi.agents.oracle_search import OracleSearchAgent
from junqi.agents.recovered_search import RecoveredSearchAgent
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


def test_oracle_search_rank_actions_are_sorted_and_legal():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 4, 4, 0, Piece.FLAG)
    place(env, 2, 3, 1, Piece.PLATOON)
    place(env, 0, 0, 1, Piece.FLAG)

    ranked = OracleSearchAgent(depth=2, top_k=8, seed=0).rank_actions(env, 0, limit=4)

    assert 1 <= len(ranked) <= 4
    assert all(action in env.legal_actions(0) for _, action in ranked)
    assert all(ranked[i][0] >= ranked[i + 1][0] for i in range(len(ranked) - 1))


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


def test_oracle_search_training_opponent_accepts_depth_options():
    opponent = make_sb3_opponent("oracle_search:depth=3,top_k=5", seed=0)

    assert isinstance(opponent, OracleSearchAgent)
    assert opponent.depth == 3
    assert opponent.top_k == 5


def test_belief_search_ranks_consensus_legal_action():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 4, 4, 0, Piece.FLAG)
    place(env, 2, 3, 1, Piece.PLATOON)
    place(env, 0, 0, 1, Piece.FLAG)

    agent = BeliefConsistentSearchAgent(
        depth=1,
        top_k=4,
        samples=3,
        min_agreement=0.0,
        min_margin=0.0,
        seed=0,
    )
    ranked = agent.rank_actions(env, 0, limit=3)

    assert 1 <= len(ranked) <= 3
    assert all(action in env.legal_actions(0) for _, action in ranked)
    assert agent.last_consensus_info["accepted"] == 1
    assert agent.last_consensus_info["samples"] == 3
    assert 0.0 <= agent.last_consensus_info["agreement"] <= 1.0


def test_belief_search_can_be_constructed_as_training_opponent():
    opponent = make_sb3_opponent("belief_search:depth=3,top_k=5,samples=7,min_agreement=0.75,min_margin=0.25", seed=0)

    assert isinstance(opponent, BeliefConsistentSearchAgent)
    assert opponent.depth == 3
    assert opponent.top_k == 5
    assert opponent.samples == 7
    assert opponent.min_agreement == 0.75
    assert opponent.min_margin == 0.25


def test_recovered_search_plays_legal_action():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 4, 4, 0, Piece.FLAG)
    place(env, 2, 3, 1, Piece.PLATOON)
    place(env, 0, 0, 1, Piece.FLAG)

    action = RecoveredSearchAgent(depth=2, top_k=8, seed=0).act(env, 0)

    assert action in env.legal_actions(0)


def test_recovered_search_can_be_constructed_as_training_opponent():
    opponent = make_sb3_opponent("recovered_search:depth=2,top_k=6,tt_size=128,tie_break=first", seed=0)

    assert isinstance(opponent, RecoveredSearchAgent)
    assert opponent.depth == 2
    assert opponent.top_k == 6
    assert opponent.tt_size == 128
    assert opponent.tie_break == "first"


def test_recovered_search_rejects_invalid_tie_break():
    try:
        make_sb3_opponent("recovered_search:tie_break=middle", seed=0)
    except ValueError as exc:
        assert "tie_break" in str(exc)
    else:
        raise AssertionError("invalid recovered_search tie_break should fail")


def test_recovered_belief_search_can_be_constructed_as_training_opponent():
    opponent = make_sb3_opponent(
        "recovered_belief_search:depth=1,top_k=3,samples=2,min_agreement=0.5,min_margin=0.0,time_limit_ms=50,tt_size=64",
        seed=0,
    )

    assert isinstance(opponent, RecoveredBeliefSearchAgent)
    assert opponent.depth == 1
    assert opponent.top_k == 3
    assert opponent.samples == 2
    assert opponent.time_limit_ms == 50
    assert opponent.tt_size == 64


def test_recovered_belief_search_ranks_consensus_legal_action():
    env = make_env()
    place(env, 2, 2, 0, Piece.COMMANDER)
    place(env, 4, 4, 0, Piece.FLAG)
    place(env, 2, 3, 1, Piece.PLATOON)
    place(env, 0, 0, 1, Piece.FLAG)

    agent = RecoveredBeliefSearchAgent(
        depth=1,
        top_k=3,
        samples=2,
        min_agreement=0.0,
        min_margin=0.0,
        time_limit_ms=50,
        seed=0,
    )
    ranked = agent.rank_actions(env, 0, limit=2)

    assert 1 <= len(ranked) <= 2
    assert all(action in env.legal_actions(0) for _, action in ranked)
    assert agent.last_consensus_info["accepted"] == 1
