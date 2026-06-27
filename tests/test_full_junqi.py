import numpy as np

from junqi.agents.heuristic_agent import HeuristicAgent
from junqi.game.board import (
    Board,
    EXTRA_RAIL_EDGES,
    RAIL_COLS,
    RAIL_ROWS,
    all_rail_edges,
    all_road_edges,
    camp_cells,
    hq_cells,
    rail_cells,
    rail_neighbors,
    reconstruct_move_path,
    road_neighbors,
)
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece


def full_cfg():
    return game_config_from_dict(
        {
            "board_type": "junqi",
            "height": 12,
            "width": 5,
            "setup_rows": 6,
            "max_moves": 400,
            "pieces": {
                "FLAG": 1,
                "LANDMINE": 3,
                "BOMB": 2,
                "ENGINEER": 3,
                "PLATOON": 3,
                "COMPANY": 3,
                "BATTALION": 2,
                "REGIMENT": 2,
                "BRIGADE": 2,
                "DIVISION": 2,
                "CORPS": 1,
                "COMMANDER": 1,
            },
        }
    )


def place(board, r, c, player, piece):
    board.owner[r, c] = player
    board.piece[r, c] = int(piece)


def test_full_setup_obeys_standard_constraints():
    cfg = full_cfg()
    board = Board.random_setup(cfg, np.random.default_rng(0))
    assert cfg.num_actions == cfg.num_cells * cfg.num_cells
    for player in (0, 1):
        assert int(np.sum(board.owner == player)) == 25
        flag_locs = list(zip(*np.where((board.owner == player) & (board.piece == int(Piece.FLAG)))))
        assert len(flag_locs) == 1
        assert flag_locs[0] in hq_cells(cfg, player)
        for r, c in camp_cells(cfg, player):
            assert board.owner[r, c] == -1
        bomb_rows = np.where((board.owner == player) & (board.piece == int(Piece.BOMB)))[0].tolist()
        assert all(r != (cfg.setup_rows - 1 if player == 0 else cfg.height - cfg.setup_rows) for r in bomb_rows)
        mine_rows = np.where((board.owner == player) & (board.piece == int(Piece.LANDMINE)))[0].tolist()
        allowed = {0, 1} if player == 0 else {cfg.height - 2, cfg.height - 1}
        assert all(r in allowed for r in mine_rows)


def test_camp_occupied_by_enemy_cannot_be_attacked():
    cfg = full_cfg()
    board = Board(cfg)
    place(board, 2, 0, 0, Piece.PLATOON)
    place(board, 2, 1, 1, Piece.ENGINEER)  # player0 side camp
    targets = {a % cfg.num_cells for a in board.legal_moves(0)}
    assert 2 * cfg.width + 1 not in targets


def test_piece_in_headquarters_cannot_move():
    cfg = full_cfg()
    board = Board(cfg)
    place(board, 0, 1, 0, Piece.COMMANDER)
    assert board.legal_moves(0) == []


def test_central_mountain_boundary_blocks_non_rail_roads():
    cfg = full_cfg()
    assert (6, 1) not in road_neighbors(cfg, 5, 1)
    assert (6, 3) not in road_neighbors(cfg, 5, 3)
    assert (6, 0) in road_neighbors(cfg, 5, 0)
    assert (6, 2) in road_neighbors(cfg, 5, 2)
    assert (6, 4) in road_neighbors(cfg, 5, 4)


def test_camp_diagonal_roads_exist_but_not_arbitrary_diagonals():
    cfg = full_cfg()
    assert (2, 1) in road_neighbors(cfg, 1, 0)
    assert (2, 1) in road_neighbors(cfg, 1, 2)
    assert (1, 1) not in road_neighbors(cfg, 0, 0)


def test_railway_allows_straight_long_move():
    cfg = full_cfg()
    board = Board(cfg)
    place(board, 1, 0, 0, Piece.COMMANDER)
    actions = board.legal_moves(0)
    targets = {a % cfg.num_cells for a in actions}
    assert 1 * cfg.width + 4 in targets
    assert 5 * cfg.width + 0 in targets


def test_engineer_can_turn_on_unblocked_railway():
    cfg = full_cfg()
    board = Board(cfg)
    place(board, 1, 0, 0, Piece.ENGINEER)
    actions = board.legal_moves(0)
    targets = {a % cfg.num_cells for a in actions}
    assert 5 * cfg.width + 4 in targets
    assert 10 * cfg.width + 4 in targets


def test_engineer_turning_railway_action_executes_to_target():
    cfg = full_cfg()
    board = Board(cfg)
    place(board, 1, 0, 0, Piece.ENGINEER)
    target = 5 * cfg.width + 4
    action = 1 * cfg.width * cfg.num_cells + target
    assert action in board.legal_moves(0)
    board.apply_action(action, 0)
    assert board.owner[5, 4] == 0
    assert board.piece[5, 4] == int(Piece.ENGINEER)
    assert board.owner[1, 0] == -1


def test_railway_is_blocked_by_any_piece():
    cfg = full_cfg()
    board = Board(cfg)
    place(board, 1, 0, 0, Piece.COMMANDER)
    place(board, 1, 2, 0, Piece.LANDMINE)
    actions = board.legal_moves(0)
    targets = {a % cfg.num_cells for a in actions}
    assert 1 * cfg.width + 1 in targets
    assert 1 * cfg.width + 3 not in targets


def test_env_rejects_full_board_nonexistent_path():
    cfg = full_cfg()
    env = JunqiEnv(cfg)
    env.reset(seed=0)
    env.board = Board(cfg)
    env.current_player = 0
    place(env.board, 5, 1, 0, Piece.COMMANDER)
    # 中央山界列 1 没有从 row5 到 row6 的线路。
    illegal = (5 * cfg.width + 1) * cfg.num_cells + (6 * cfg.width + 1)
    assert illegal not in env.legal_actions(0)
    try:
        env.step(illegal)
    except ValueError:
        pass
    else:
        raise AssertionError("env.step should reject nonexistent full-board paths")


def test_full_piece_ordering_includes_all_standard_ranks():
    cfg = full_cfg()
    assert cfg.pieces_per_player == 25
    assert cfg.pieces[Piece.COMMANDER] == 1
    assert cfg.pieces[Piece.CORPS] == 1
    assert cfg.pieces[Piece.DIVISION] == 2
    assert cfg.pieces[Piece.BRIGADE] == 2
    assert cfg.pieces[Piece.REGIMENT] == 2
    assert cfg.pieces[Piece.BATTALION] == 2
    assert cfg.pieces[Piece.COMPANY] == 3
    assert cfg.pieces[Piece.PLATOON] == 3
    assert cfg.pieces[Piece.ENGINEER] == 3


def test_heuristic_agent_handles_full_board_action_encoding():
    cfg = full_cfg()
    env = JunqiEnv(cfg)
    env.reset(seed=0)
    agent = HeuristicAgent(seed=0)
    action = agent.act(env, env.current_player)
    assert action in env.legal_actions(env.current_player)


# --------------------------------------------------------------------------- #
#  Railway topology: centre column has NO vertical railway
# --------------------------------------------------------------------------- #

def test_rail_cols_outer_only():
    """连续纵向铁路仅存在于 col 0 和 col 4。"""
    assert RAIL_COLS == (0, 4)


def test_center_column_mountain_border_rail_segment():
    """中心列 col 2 仅在山界处 (5,2)↔(6,2) 有铁路连接。"""
    cfg = full_cfg()
    assert (6, 2) in rail_neighbors(cfg, 5, 2)
    assert (5, 2) in rail_neighbors(cfg, 6, 2)
    assert EXTRA_RAIL_EDGES[(5, 2)] == [(6, 2)]
    assert EXTRA_RAIL_EDGES[(6, 2)] == [(5, 2)]


def test_center_column_no_continuous_vertical_railway():
    """中心列 col 2 上除山界处外没有纵向铁路：(2,2)-(3,2) 等不是铁路邻居。"""
    cfg = full_cfg()
    # (2,2) 不在铁路格中（不在横向铁路排，不在纵向铁路列）
    assert (2, 2) not in rail_cells(cfg)
    assert (3, 2) not in rail_cells(cfg)
    assert (4, 2) not in rail_cells(cfg)
    assert (7, 2) not in rail_cells(cfg)
    assert (8, 2) not in rail_cells(cfg)
    assert (9, 2) not in rail_cells(cfg)
    # 但横向铁路排上的 col 2 格子是铁路格
    for r in RAIL_ROWS:
        assert (r, 2) in rail_cells(cfg)


def test_center_column_no_vertical_rail_except_border():
    """(1,2) 在横向铁路排上，但没有纵向铁路邻居（向下到 (2,2) 不是铁路）。"""
    cfg = full_cfg()
    neighbors = rail_neighbors(cfg, 1, 2)
    assert (2, 2) not in neighbors  # 向下不是铁路
    assert (0, 2) not in neighbors  # 向上不是铁路
    assert (1, 1) in neighbors   # 水平方向是铁路
    assert (1, 3) in neighbors


def test_outer_column_has_continuous_vertical_railway():
    """col 0 和 col 4 有连续纵向铁路。"""
    cfg = full_cfg()
    assert (2, 0) in rail_neighbors(cfg, 1, 0)
    assert (2, 4) in rail_neighbors(cfg, 1, 4)
    assert (9, 0) in rail_neighbors(cfg, 10, 0)
    assert (9, 4) in rail_neighbors(cfg, 10, 4)


def test_piece_cannot_rail_from_23_to_opponent_13():
    """棋子不能从 (4,2) 经铁路直接到 (6,2)：(4,2) 不在铁路上。
    也不能从 (4,2) 到 (7,2)。"""
    cfg = full_cfg()
    board = Board(cfg)
    place(board, 4, 2, 0, Piece.COMMANDER)
    actions = board.legal_moves(0)
    targets = {a % cfg.num_cells for a in actions}
    # (4,2) 不在铁路上，只能走一步公路
    assert 6 * cfg.width + 2 not in targets   # (6,2) 不可达
    assert 7 * cfg.width + 2 not in targets   # (7,2) 不可达
    assert 5 * cfg.width + 2 in targets       # (5,2) 一步公路可达


def test_piece_at_border_can_cross_mountain_by_rail():
    """棋子在 (5,2) 可以经铁路跨过山界到 (6,2)。"""
    cfg = full_cfg()
    board = Board(cfg)
    place(board, 5, 2, 0, Piece.COMMANDER)
    actions = board.legal_moves(0)
    targets = {a % cfg.num_cells for a in actions}
    assert 6 * cfg.width + 2 in targets       # (6,2) 经铁路可达
    assert 7 * cfg.width + 2 not in targets   # (7,2) 不能继续沿铁路


def test_commander_at_outer_column_can_rail_move_vertically():
    """司令在 (1,0) 可以沿 col 0 纵向铁路远距离移动。"""
    cfg = full_cfg()
    board = Board(cfg)
    place(board, 1, 0, 0, Piece.COMMANDER)
    actions = board.legal_moves(0)
    targets = {a % cfg.num_cells for a in actions}
    assert 5 * cfg.width + 0 in targets
    assert 10 * cfg.width + 0 in targets


# --------------------------------------------------------------------------- #
#  Path reconstruction for GUI arrows
# --------------------------------------------------------------------------- #

def test_reconstruct_road_move_path():
    cfg = full_cfg()
    path = reconstruct_move_path(cfg, (0, 2), (1, 2))
    assert path == [(0, 2), (1, 2)]


def test_reconstruct_straight_rail_path():
    cfg = full_cfg()
    path = reconstruct_move_path(cfg, (1, 0), (10, 0))
    assert path[0] == (1, 0)
    assert path[-1] == (10, 0)
    assert all(cell in rail_cells(cfg) for cell in path)


def test_reconstruct_engineer_bent_path():
    """工兵从 (1,2) 到 (10,0) 需要沿铁路绕行。"""
    cfg = full_cfg()
    path = reconstruct_move_path(cfg, (1, 2), (10, 0))
    assert path[0] == (1, 2)
    assert path[-1] == (10, 0)
    assert all(cell in rail_cells(cfg) for cell in path)
    assert len(path) > 2  # 不是直线


def test_all_rail_edges_include_mountain_border_center():
    """铁路边中包含山界中心段 (5,2)-(6,2)。"""
    cfg = full_cfg()
    edges_set = set()
    for a, b in all_rail_edges(cfg):
        edges_set.add((a, b))
        edges_set.add((b, a))
    assert ((5, 2), (6, 2)) in edges_set
    # 中心列非山界处不是铁路边
    assert ((1, 2), (2, 2)) not in edges_set


def test_all_road_edges_contains_hq_to_rail():
    """公路边中应包含大本营排到铁路排的连接（如 (0,2)-(1,2)）。"""
    cfg = full_cfg()
    edges_set = set()
    for a, b in all_road_edges(cfg):
        edges_set.add((a, b))
        edges_set.add((b, a))
    assert ((0, 2), (1, 2)) in edges_set
