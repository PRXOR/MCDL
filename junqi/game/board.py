"""棋盘状态、随机布局、走子生成与执行。

棋盘用三个 [H, W] 数组表示：
    owner[r,c]    : 该格归属玩家（-1 空，0/1 玩家）
    piece[r,c]    : 该格棋子种类（Piece 值，0=EMPTY）
    revealed[r,c] : 该格棋子身份是否已对对手揭示（碰子后公开，随棋子移动而保留）

非完全信息约定（v0 简化、对称、可由 GameConfig 调整后扩展）：
    交战后存活子保持 revealed=True；阵亡对手棋子的身份不作为公开信息进入观测。
    因此每个玩家可见：己方全部 + 对手已揭示存活子的身份 + 对手未揭示子的"存在"。

v1 扩展点（已在相关处标注）：铁路滑行移动、布阵阶段、地雷可被反复触发等。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import GameConfig
from .pieces import ALL_PIECES, RANK, SYMBOL, Combat, Piece, is_movable, resolve

# 四个正交方向：索引 0..3 -> (dr, dc)。顺序固定（上下左右），编码依赖此顺序。
DIRECTIONS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
NUM_DIRS = 4

PIECE_BIT: dict[Piece, int] = {piece: 1 << i for i, piece in enumerate(ALL_PIECES)}


def initial_belief_mask(cfg: GameConfig) -> int:
    mask = 0
    for piece, count in cfg.pieces.items():
        if count > 0:
            mask |= PIECE_BIT[piece]
    return mask


def hq_cells(cfg: GameConfig, player: int) -> set[tuple[int, int]]:
    if cfg.board_type != "junqi":
        return set()
    row = 0 if player == 0 else cfg.height - 1
    return {(row, 1), (row, 3)}


def camp_cells(cfg: GameConfig, player: int | None = None) -> set[tuple[int, int]]:
    if cfg.board_type != "junqi":
        return set()
    top = {(2, 1), (2, 3), (3, 2), (4, 1), (4, 3)}
    bottom = {(cfg.height - 1 - r, c) for r, c in top}
    if player == 0:
        return top
    if player == 1:
        return bottom
    return top | bottom


RAIL_ROWS: tuple[int, ...] = (1, 5, 6, 10)
RAIL_COLS: tuple[int, ...] = (0, 4)

# 中心列 (col 2) 的纵向铁路仅存在于山界处一小段：(5,2) ↔ (6,2)。
# 其余中心列位置之间都是普通公路，不能沿铁路直线长距离移动。
EXTRA_RAIL_EDGES: dict[tuple[int, int], list[tuple[int, int]]] = {
    (5, 2): [(6, 2)],
    (6, 2): [(5, 2)],
}


def rail_cells(cfg: GameConfig) -> set[tuple[int, int]]:
    """标准二人军棋铁路格集合。

    横向铁路：第 1,5,6,10 排（全部列）。
    纵向铁路：col 0 和 col 4，从第 1 排到第 10 排（连续）。
    中心列 (col 2)：没有连续纵向铁路，仅在山界处 (5,2)↔(6,2) 有一小段铁路。
    第 0 排（大本营排）和最后一排不在铁路上。
    """
    if cfg.board_type != "junqi":
        return set()
    cells: set[tuple[int, int]] = set()
    for r in RAIL_ROWS:
        for c in range(cfg.width):
            cells.add((r, c))
    for c in RAIL_COLS:
        for r in range(1, 11):
            cells.add((r, c))
    return cells


def rail_neighbors(cfg: GameConfig, r: int, c: int) -> list[tuple[int, int]]:
    """标准军棋铁路图邻接。

    横向铁路排 (1,5,6,10) 上左右相邻铁路格互连。
    纵向铁路列 (0,4) 上上下相邻铁路格互连。
    中心列 (2) 仅在山界处 (5,2)↔(6,2) 有铁路连接。
    """
    if cfg.board_type != "junqi" or (r, c) not in rail_cells(cfg):
        return []
    out: list[tuple[int, int]] = []
    if r in RAIL_ROWS:
        for dc in (-1, 1):
            nc = c + dc
            if 0 <= nc < cfg.width and (r, nc) in rail_cells(cfg):
                out.append((r, nc))
    if c in RAIL_COLS:
        for dr in (-1, 1):
            nr = r + dr
            if 0 <= nr < cfg.height and (nr, c) in rail_cells(cfg):
                out.append((nr, c))
    for nr, nc in EXTRA_RAIL_EDGES.get((r, c), []):
        if (nr, nc) not in out:
            out.append((nr, nc))
    return out


def road_neighbors(cfg: GameConfig, r: int, c: int) -> list[tuple[int, int]]:
    """标准军棋公路线/一步线邻接。

    采用 12x5 常见二人棋盘：相邻正交点有公路线，但中央山界阻断
    row 5 和 row 6 在列 1、3 的直连；行营额外有对角线通路。
    铁路相邻段也可作为一步移动线路。
    """
    if cfg.board_type != "junqi":
        return [(r + dr, c + dc) for dr, dc in DIRECTIONS]
    out: set[tuple[int, int]] = set()
    for dr, dc in DIRECTIONS:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < cfg.height and 0 <= nc < cfg.width):
            continue
        if {r, nr} == {5, 6} and c == nc and c in (1, 3):
            continue
        out.add((nr, nc))

    camps = camp_cells(cfg)
    if (r, c) in camps:
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < cfg.height and 0 <= nc < cfg.width:
                out.add((nr, nc))
    else:
        for nr, nc in camps:
            if abs(nr - r) == 1 and abs(nc - c) == 1:
                out.add((nr, nc))

    out.update(rail_neighbors(cfg, r, c))
    return sorted(out)


def all_road_edges(cfg: GameConfig) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """返回所有公路边（无重复），供 GUI 绘制细线。"""
    if cfg.board_type != "junqi":
        return []
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for r in range(cfg.height):
        for c in range(cfg.width):
            for nr, nc in road_neighbors(cfg, r, c):
                a, b = (r, c), (nr, nc)
                edge = (a, b) if a <= b else (b, a)
                edges.add(edge)
    return sorted(edges)


def all_rail_edges(cfg: GameConfig) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """返回所有铁路边（无重复），供 GUI 绘制粗线。"""
    if cfg.board_type != "junqi":
        return []
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for r in range(cfg.height):
        for c in range(cfg.width):
            if (r, c) not in rail_cells(cfg):
                continue
            for nr, nc in rail_neighbors(cfg, r, c):
                a, b = (r, c), (nr, nc)
                edge = (a, b) if a <= b else (b, a)
                edges.add(edge)
    return sorted(edges)


def reconstruct_move_path(
    cfg: GameConfig, from_rc: tuple[int, int], to_rc: tuple[int, int]
) -> list[tuple[int, int]]:
    """重建一步移动的实际路径（供 GUI 绘制箭头）。

    - 一步公路/行营对角移动：直接返回 [from, to]。
    - 直线铁路移动：返回沿途所有铁路格。
    - 工兵铁路转弯移动：BFS 找最短铁路路径。
    """
    if from_rc == to_rc:
        return [from_rc]
    if to_rc in road_neighbors(cfg, *from_rc):
        return [from_rc, to_rc]
    rails = rail_cells(cfg)
    r1, c1 = from_rc
    r2, c2 = to_rc
    if from_rc in rails:
        if r1 == r2:
            step = 1 if c2 > c1 else -1
            path = [(r1, c) for c in range(c1, c2 + step, step)]
            if all(cell in rails for cell in path):
                return path
        if c1 == c2:
            step = 1 if r2 > r1 else -1
            path = [(r, c1) for r in range(r1, r2 + step, step)]
            if all(cell in rails for cell in path):
                return path
    return _bfs_rail_path(cfg, from_rc, to_rc)


def _bfs_rail_path(
    cfg: GameConfig, start: tuple[int, int], target: tuple[int, int]
) -> list[tuple[int, int]]:
    seen = {start}
    queue: list[tuple[tuple[int, int], list[tuple[int, int]]]] = [(start, [start])]
    while queue:
        current, path = queue.pop(0)
        for nr, nc in rail_neighbors(cfg, *current):
            if (nr, nc) in seen:
                continue
            new_path = path + [(nr, nc)]
            if (nr, nc) == target:
                return new_path
            seen.add((nr, nc))
            queue.append(((nr, nc), new_path))
    return [start, target]


def is_front_setup_row(cfg: GameConfig, player: int, row: int) -> bool:
    return row == (cfg.setup_rows - 1 if player == 0 else cfg.height - cfg.setup_rows)


def is_back_two_setup_rows(cfg: GameConfig, player: int, row: int) -> bool:
    if player == 0:
        return row in (0, 1)
    return row in (cfg.height - 2, cfg.height - 1)


@dataclass
class MoveResult:
    """一次走子的结果，供 env 计算奖励/终局、供 CLI 叙述。"""

    from_rc: tuple[int, int]
    to_rc: tuple[int, int]
    combat: Combat | None          # None 表示移动到空格（未交战）
    attacker_piece: Piece
    defender_piece: Piece          # EMPTY 表示目标格本为空
    flag_captured: bool            # 是否夺取了对方军旗
    moving_player: int


class Board:
    """可变的棋盘状态。"""

    def __init__(self, cfg: GameConfig) -> None:
        self.cfg = cfg
        h, w = cfg.height, cfg.width
        self.owner = np.full((h, w), -1, dtype=np.int8)
        self.piece = np.zeros((h, w), dtype=np.int8)
        self.revealed = np.zeros((h, w), dtype=bool)
        self.move_counts = np.zeros((h, w), dtype=np.int16)
        self.rail_turned = np.zeros((h, w), dtype=bool)
        self.belief_min_rank = np.zeros((h, w), dtype=np.int8)
        self.cannot_be_mine_flag = np.zeros((h, w), dtype=bool)
        self.belief_possible = np.zeros((h, w), dtype=np.uint16)
        self.opponent_dead_belief_masks: list[list[int]] = [[], []]
        self.last_move: tuple[tuple[int, int], tuple[int, int]] | None = None
        self.last_combat: MoveResult | None = None

    # ---------------------------------------------------------------- 构造

    @classmethod
    def random_setup(cls, cfg: GameConfig, rng: np.random.Generator) -> "Board":
        """生成一局随机合法布局。

        玩家0 占据行 [0, setup_rows)，玩家1 占据行 [H-setup_rows, H)。
        在各自区域内随机摆放（v0：军旗位置不受额外约束——v1 可加"军旗须在后排"等）。
        """
        board = cls(cfg)
        h = cfg.height
        for player in (0, 1):
            if cfg.board_type == "junqi":
                board._random_setup_junqi_player(player, rng)
                continue
            rows = range(0, cfg.setup_rows) if player == 0 else range(h - cfg.setup_rows, h)
            cells = [(r, c) for r in rows for c in range(cfg.width)]
            board._place_random_piece_list(player, cells, cfg.piece_list(), rng)
        return board

    def _place_random_piece_list(
        self, player: int, cells: list[tuple[int, int]], pieces: list[Piece], rng: np.random.Generator
    ) -> None:
        idx = rng.permutation(len(cells))[: len(pieces)]
        order = rng.permutation(len(pieces))
        possible = initial_belief_mask(self.cfg)
        for slot, piece_i in zip(idx.tolist(), order.tolist()):
            r, c = cells[slot]
            self.owner[r, c] = player
            self.piece[r, c] = int(pieces[piece_i])
            self.belief_possible[r, c] = possible

    def _random_setup_junqi_player(self, player: int, rng: np.random.Generator) -> None:
        rows = range(0, self.cfg.setup_rows) if player == 0 else range(self.cfg.height - self.cfg.setup_rows, self.cfg.height)
        camps = camp_cells(self.cfg, player)
        hqs = list(hq_cells(self.cfg, player))
        cells = [(r, c) for r in rows for c in range(self.cfg.width) if (r, c) not in camps]
        flag_count = self.cfg.pieces.get(Piece.FLAG, 0)
        if flag_count != 1:
            raise ValueError("junqi board_type requires exactly one FLAG per player")
        possible = initial_belief_mask(self.cfg)
        flag_cell = hqs[int(rng.integers(0, len(hqs)))]
        self.owner[flag_cell] = player
        self.piece[flag_cell] = int(Piece.FLAG)
        self.belief_possible[flag_cell] = possible

        remaining: list[Piece] = []
        for piece in self.cfg.piece_list():
            if piece != Piece.FLAG:
                remaining.append(piece)
        available = [cell for cell in cells if cell != flag_cell]
        for piece in remaining:
            legal = available
            if piece == Piece.BOMB:
                legal = [cell for cell in available if not is_front_setup_row(self.cfg, player, cell[0])]
            elif piece == Piece.LANDMINE:
                legal = [cell for cell in available if is_back_two_setup_rows(self.cfg, player, cell[0])]
            if not legal:
                raise ValueError(f"no legal setup cell for {piece.name}")
            chosen = legal[int(rng.integers(0, len(legal)))]
            available.remove(chosen)
            self.owner[chosen] = player
            self.piece[chosen] = int(piece)
            self.belief_possible[chosen] = possible

    def clone(self) -> "Board":
        """深拷贝（agents 模拟 / 评估时用）。"""
        b = Board(self.cfg)
        b.owner = self.owner.copy()
        b.piece = self.piece.copy()
        b.revealed = self.revealed.copy()
        b.move_counts = self.move_counts.copy()
        b.rail_turned = self.rail_turned.copy()
        b.belief_min_rank = self.belief_min_rank.copy()
        b.cannot_be_mine_flag = self.cannot_be_mine_flag.copy()
        b.belief_possible = self.belief_possible.copy()
        b.opponent_dead_belief_masks = [list(masks) for masks in self.opponent_dead_belief_masks]
        b.last_move = self.last_move
        b.last_combat = self.last_combat
        return b

    # ---------------------------------------------------------------- 查询

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.cfg.height and 0 <= c < self.cfg.width

    def piece_at(self, r: int, c: int) -> Piece:
        return Piece(int(self.piece[r, c]))

    def has_flag(self, player: int) -> bool:
        return bool(np.any((self.owner == player) & (self.piece == int(Piece.FLAG))))

    def movable_cells(self, player: int) -> list[tuple[int, int]]:
        """该玩家所有"持可动棋子"的格子坐标。"""
        out: list[tuple[int, int]] = []
        rows, cols = np.where(self.owner == player)
        for r, c in zip(rows.tolist(), cols.tolist()):
            if self.cfg.board_type == "junqi" and (r, c) in hq_cells(self.cfg, player):
                continue  # 进入大本营的棋子不能再移动。
            if is_movable(self.piece_at(r, c)):
                out.append((r, c))
        return out

    def legal_moves(self, player: int) -> list[int]:
        """返回该玩家所有合法动作的索引列表（action = cell_index*4 + dir）。

        合法：from 持己方可动子；to 在界内；to 非己方占据格。
        """
        w = self.cfg.width
        actions: list[int] = []
        if self.cfg.board_type == "junqi":
            for r, c in self.movable_cells(player):
                actions.extend(self._junqi_legal_moves_from(player, r, c))
            return sorted(set(actions))
        for r, c in self.movable_cells(player):
            for d, (dr, dc) in enumerate(DIRECTIONS):
                nr, nc = r + dr, c + dc
                if not self.in_bounds(nr, nc):
                    continue
                if self.owner[nr, nc] == player:
                    continue  # 不能走向己方棋子
                actions.append((r * w + c) * NUM_DIRS + d)
        return actions

    def _can_enter(self, player: int, r: int, c: int) -> bool:
        if not self.in_bounds(r, c):
            return False
        if self.owner[r, c] == player:
            return False
        # 行营内棋子不得被攻击；空行营可以进入。
        if (r, c) in camp_cells(self.cfg) and self.owner[r, c] == 1 - player:
            return False
        return True

    def _action(self, r: int, c: int, nr: int, nc: int) -> int:
        return (r * self.cfg.width + c) * self.cfg.num_cells + (nr * self.cfg.width + nc)

    def _step_action(self, r: int, c: int, nr: int, nc: int) -> int:
        if self.cfg.board_type == "junqi":
            return self._action(r, c, nr, nc)
        dr, dc = nr - r, nc - c
        d = DIRECTIONS.index((dr, dc))
        return (r * self.cfg.width + c) * NUM_DIRS + d

    def _junqi_legal_moves_from(self, player: int, r: int, c: int) -> list[int]:
        actions: list[int] = []
        for nr, nc in road_neighbors(self.cfg, r, c):
            if self._can_enter(player, nr, nc):
                actions.append(self._action(r, c, nr, nc))
        if (r, c) not in rail_cells(self.cfg):
            return actions
        if self.piece_at(r, c) == Piece.ENGINEER:
            actions.extend(self._engineer_rail_moves(player, r, c))
        else:
            actions.extend(self._straight_rail_moves(player, r, c))
        return actions

    def _rail_neighbors(self, r: int, c: int) -> list[tuple[int, int]]:
        return rail_neighbors(self.cfg, r, c)

    def _straight_rail_moves(self, player: int, r: int, c: int) -> list[int]:
        actions: list[int] = []
        rails = rail_cells(self.cfg)
        for d, (dr, dc) in enumerate(DIRECTIONS):
            nr, nc = r + dr, c + dc
            while (nr, nc) in rails and (nr, nc) in rail_neighbors(self.cfg, nr - dr, nc - dc):
                if self.owner[nr, nc] == player:
                    break
                if (nr, nc) in camp_cells(self.cfg) and self.owner[nr, nc] == 1 - player:
                    break
                actions.append(self._action(r, c, nr, nc))
                if self.owner[nr, nc] == 1 - player:
                    break
                nr += dr
                nc += dc
        return actions

    def _engineer_rail_moves(self, player: int, r: int, c: int) -> list[int]:
        actions: list[int] = []
        seen = {(r, c)}
        queue = [(r, c)]
        while queue:
            cr, cc = queue.pop(0)
            for nr, nc in self._rail_neighbors(cr, cc):
                if (nr, nc) in seen or not self._can_enter(player, nr, nc):
                    continue
                seen.add((nr, nc))
                dr = 0 if nr == r else (1 if nr > r else -1)
                dc = 0 if nc == c else (1 if nc > c else -1)
                if abs(nr - r) + abs(nc - c) == 1:
                    actions.append(self._step_action(r, c, nr, nc))
                else:
                    actions.append(self._action(r, c, nr, nc))
                if self.owner[nr, nc] == -1:
                    queue.append((nr, nc))
        return actions

    # ---------------------------------------------------------------- 执行

    def decode_action(self, action: int) -> tuple[int, int, int]:
        """action 索引 -> (from_r, from_c, dir)。"""
        if self.cfg.board_type == "junqi":
            from_cell = action // self.cfg.num_cells
            to_cell = action % self.cfg.num_cells
            r, c = divmod(from_cell, self.cfg.width)
            nr, nc = divmod(to_cell, self.cfg.width)
            dr = 0 if nr == r else (1 if nr > r else -1)
            dc = 0 if nc == c else (1 if nc > c else -1)
            if (dr, dc) not in DIRECTIONS:
                return r, c, 0
            return r, c, DIRECTIONS.index((dr, dc))
        w = self.cfg.width
        d = action % NUM_DIRS
        cell = action // NUM_DIRS
        r, c = divmod(cell, w)
        return r, c, d

    def apply_action(self, action: int, player: int) -> MoveResult:
        """执行一个（假定合法的）动作并就地修改棋盘。返回 MoveResult。"""
        if self.cfg.board_type == "junqi":
            from_cell = action // self.cfg.num_cells
            to_cell = action % self.cfg.num_cells
            r, c = divmod(from_cell, self.cfg.width)
            nr, nc = divmod(to_cell, self.cfg.width)
        else:
            r, c, d = self.decode_action(action)
            dr, dc = DIRECTIONS[d]
            nr, nc = r + dr, c + dc

        attacker = self.piece_at(r, c)
        target = self.piece_at(nr, nc)
        atk_revealed = bool(self.revealed[r, c])
        self.last_move = ((r, c), (nr, nc))

        # 工兵检测：如果起点和终点都在铁路上，且不在同一直线上，
        # 则只有工兵能走（转弯铁路）。标记该子，供 belief 编码。
        if self.cfg.board_type == "junqi":
            rails = rail_cells(self.cfg)
            if (r, c) in rails and (nr, nc) in rails and r != nr and c != nc:
                self.rail_turned[r, c] = True

        # 目标空格：直接移动（保留 revealed 标记随子移动）。
        if self.owner[nr, nc] == -1:
            self._move_piece(r, c, nr, nc)
            return MoveResult(
                from_rc=(r, c), to_rc=(nr, nc), combat=None,
                attacker_piece=attacker, defender_piece=Piece.EMPTY,
                flag_captured=False, moving_player=player,
            )

        # 目标为敌子：交战。
        outcome = resolve(attacker, target, mine_kills_both=self.cfg.mine_kills_both)
        flag_captured = target == Piece.FLAG
        self.last_combat = MoveResult(
            from_rc=(r, c), to_rc=(nr, nc), combat=outcome,
            attacker_piece=attacker, defender_piece=target,
            flag_captured=flag_captured, moving_player=player,
        )
        attacker_mask = self._combatant_mask(r, c)
        defender_mask = self._combatant_mask(nr, nc)

        if outcome == Combat.ATK_WINS:
            self._record_opponent_dead_belief(
                player,
                self._constrain_defender_mask(defender_mask, attacker, outcome),
            )
            min_rank = self._attacker_min_rank_after_win(r, c, target)
            known_engineer = target == Piece.LANDMINE and attacker == Piece.ENGINEER
            if known_engineer:
                min_rank = max(min_rank, RANK[Piece.ENGINEER])
            self._clear(nr, nc)
            self._move_piece(r, c, nr, nc)
            self.belief_min_rank[nr, nc] = max(self.belief_min_rank[nr, nc], min_rank)
            self._ensure_possible(nr, nc)
            self.belief_possible[nr, nc] = self._constrain_min_rank(self.belief_possible[nr, nc], min_rank)
            self.cannot_be_mine_flag[nr, nc] = True
            self._exclude_stationary_pieces(nr, nc)
            if known_engineer:
                self.rail_turned[nr, nc] = True
                self.belief_possible[nr, nc] = PIECE_BIT[Piece.ENGINEER]
            self.revealed[nr, nc] = True        # 攻击方身份在交战中已公开
        elif outcome == Combat.DEF_WINS:
            if target != Piece.LANDMINE:
                self.belief_min_rank[nr, nc] = max(
                    self.belief_min_rank[nr, nc], self._defender_min_rank_after_win(attacker)
                )
                self._ensure_possible(nr, nc)
                self.belief_possible[nr, nc] = self._constrain_min_rank(
                    self.belief_possible[nr, nc], self._defender_min_rank_after_win(attacker)
                )
                self.cannot_be_mine_flag[nr, nc] = True
                self._exclude_stationary_pieces(nr, nc)
            self._record_opponent_dead_belief(
                1 - player,
                self._constrain_attacker_mask(attacker_mask, target, outcome),
            )
            self._clear(r, c)
            self.revealed[nr, nc] = True         # 防守方存活并已公开
        else:  # BOTH_DIE
            self._record_opponent_dead_belief(
                player,
                self._constrain_defender_mask(defender_mask, attacker, outcome),
            )
            self._record_opponent_dead_belief(
                1 - player,
                self._constrain_attacker_mask(attacker_mask, target, outcome),
            )
            self._clear(r, c)
            self._clear(nr, nc)

        # 攻击方若存活前已被揭示，move_piece 已保留；此处无需额外处理。
        _ = atk_revealed
        return MoveResult(
            from_rc=(r, c), to_rc=(nr, nc), combat=outcome,
            attacker_piece=attacker, defender_piece=target,
            flag_captured=flag_captured, moving_player=player,
        )


    # ---------------------------------------------------------------- 内部

    def _combatant_mask(self, r: int, c: int) -> int:
        piece = self.piece_at(r, c)
        if piece == Piece.EMPTY:
            return 0
        if self.revealed[r, c]:
            return PIECE_BIT[piece]
        return int(self.belief_possible[r, c]) or initial_belief_mask(self.cfg)

    def _record_opponent_dead_belief(self, viewer: int, mask: int) -> None:
        if 0 <= viewer <= 1 and mask:
            self.opponent_dead_belief_masks[viewer].append(int(mask))

    def _constrain_defender_mask(self, mask: int, attacker: Piece, outcome: Combat) -> int:
        constrained = 0
        for piece in ALL_PIECES:
            if mask & PIECE_BIT[piece] and resolve(attacker, piece, mine_kills_both=self.cfg.mine_kills_both) == outcome:
                constrained |= PIECE_BIT[piece]
        return constrained or int(mask)

    def _constrain_attacker_mask(self, mask: int, defender: Piece, outcome: Combat) -> int:
        constrained = 0
        for piece in ALL_PIECES:
            if mask & PIECE_BIT[piece] and resolve(piece, defender, mine_kills_both=self.cfg.mine_kills_both) == outcome:
                constrained |= PIECE_BIT[piece]
        return constrained or int(mask)

    def _move_piece(self, r: int, c: int, nr: int, nc: int) -> None:
        self.owner[nr, nc] = self.owner[r, c]
        self.piece[nr, nc] = self.piece[r, c]
        self.revealed[nr, nc] = self.revealed[r, c]
        self.move_counts[nr, nc] = self.move_counts[r, c] + 1
        self.rail_turned[nr, nc] = self.rail_turned[r, c]
        self.belief_min_rank[nr, nc] = self.belief_min_rank[r, c]
        self.cannot_be_mine_flag[nr, nc] = True
        self.belief_possible[nr, nc] = self.belief_possible[r, c] or initial_belief_mask(self.cfg)
        self._exclude_stationary_pieces(nr, nc)
        self._clear(r, c)

    def _clear(self, r: int, c: int) -> None:
        self.owner[r, c] = -1
        self.piece[r, c] = int(Piece.EMPTY)
        self.revealed[r, c] = False
        self.move_counts[r, c] = 0
        self.rail_turned[r, c] = False
        self.belief_min_rank[r, c] = 0
        self.cannot_be_mine_flag[r, c] = False
        self.belief_possible[r, c] = 0

    def _attacker_min_rank_after_win(self, r: int, c: int, defender: Piece) -> int:
        current = int(self.belief_min_rank[r, c])
        defender_rank = RANK.get(defender, 0)
        if defender_rank > 0:
            return max(current, defender_rank + 1)
        return current

    def _defender_min_rank_after_win(self, attacker: Piece) -> int:
        attacker_rank = RANK.get(attacker, 0)
        if attacker_rank > 0:
            return attacker_rank + 1
        return 0

    def _exclude_stationary_pieces(self, r: int, c: int) -> None:
        self.belief_possible[r, c] &= np.uint16(~(PIECE_BIT[Piece.FLAG] | PIECE_BIT[Piece.LANDMINE]) & 0xFFFF)

    def _ensure_possible(self, r: int, c: int) -> None:
        if not self.belief_possible[r, c]:
            self.belief_possible[r, c] = initial_belief_mask(self.cfg)

    def _constrain_min_rank(self, mask: int, min_rank: int) -> int:
        if min_rank <= 0:
            return int(mask)
        out = 0
        for piece in ALL_PIECES:
            rank = RANK.get(piece, 0)
            if rank >= min_rank:
                out |= PIECE_BIT[piece]
        constrained = int(mask) & out
        return constrained if constrained else int(mask)

    # ---------------------------------------------------------------- 显示

    def render(self, viewer: int | None = None) -> str:
        """ASCII 棋盘。

        viewer=None：上帝视角（显示全部真实棋子）。
        viewer in {0,1}：迷雾视角——己方显示真身，对手仅在 revealed 时显示真身，
                         否则显示 '?'；空格 '.'。
        """
        h, w = self.cfg.height, self.cfg.width
        lines = []
        header = "    " + " ".join(f"{c:>2}" for c in range(w))
        lines.append(header)
        for r in range(h):
            cells = []
            for c in range(w):
                owner = int(self.owner[r, c])
                if owner == -1:
                    cells.append(" .")
                    continue
                p = self.piece_at(r, c)
                if viewer is None or owner == viewer or self.revealed[r, c]:
                    sym = SYMBOL[p]
                else:
                    sym = "?"
                # 玩家0 大写，玩家1 小写，便于区分双方
                sym = sym.upper() if owner == 0 else sym.lower()
                cells.append(f"{sym:>2}")
            lines.append(f"{r:>2}  " + " ".join(cells))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.render(viewer=None)
