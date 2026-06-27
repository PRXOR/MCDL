"""观测编码与动作索引。

把棋盘状态编码成 DeepNash 风格的平面堆叠 [C, H, W]，从指定玩家视角（含迷雾）。

平面构成（C = 2*P + 13，其中 P = 棋子种类数）：
    [0 .. P-1]      己方每种棋子的 presence
    [P]             对手"存在"（不分种类）
    [P+1 .. 2P]     对手"已揭示身份"的每种棋子 presence
    [2P]            当前行动方是否为该 viewer
    [2P+1]          步数进度 move_count / max_moves
    [2P+2]          viewer 持可动子的格
    [2P+3]          对手每格移动次数（归一化）—— 移动过的子不是地雷
    [2P+4]          己方每格移动次数（归一化）
    [2P+5]          最近一步起点 one-hot
    [2P+6]          最近一步终点 one-hot
    [2P+7]          对手确定为工兵的棋子
    [2P+8]          对手棋子的最小可能军衔（归一化）
    [2P+9]          对手棋子确定不是地雷/军旗
    [2P+10]         最近战斗攻击方军衔（起点局部标记）
    [2P+11]         最近战斗防守方军衔（终点局部标记）
    [2P+12]         最近战斗结果（终点局部标记：攻胜=1，守胜=-1，同归=0）
"""

from __future__ import annotations

import numpy as np

from .board import NUM_DIRS, Board
from .board import DIRECTIONS
from .config import GameConfig
from .pieces import ALL_PIECES, RANK, Piece, is_movable

# 棋子种类数（不含 EMPTY）。
NUM_PIECE_TYPES = len(ALL_PIECES)
# piece -> 在 [0,P) 中的平面下标。
_PIECE_INDEX: dict[Piece, int] = {p: i for i, p in enumerate(ALL_PIECES)}


def num_obs_channels() -> int:
    return 2 * NUM_PIECE_TYPES + 13


def obs_shape(cfg: GameConfig) -> tuple[int, int, int]:
    return (num_obs_channels(), cfg.height, cfg.width)


def obs_size(cfg: GameConfig) -> int:
    """展平后的观测维度（MLP 输入维度）。"""
    c, h, w = obs_shape(cfg)
    return c * h * w


def encode_observation(
    board: Board, viewer: int, current_player: int, move_count: int
) -> np.ndarray:
    """把棋盘编码为 [C, H, W] float32 平面，从 viewer 视角（含迷雾）。

    belief 通道（2P+3 起）：
      [2P+3] 对手每格移动次数（归一化）—— 静止子可能是雷/弹/旗
      [2P+4] 己方每格移动次数（归一化）
      [2P+5] 最近一步的起点（空间 one-hot）
      [2P+6] 最近一步的终点（空间 one-hot）
      [2P+7] 对手确定为工兵
      [2P+8] 对手最小可能军衔（不包含 max_rank）
      [2P+9] 对手确定不是地雷/军旗
      [2P+10..12] 最近战斗双方军衔与结果
    """
    cfg = board.cfg
    h, w = cfg.height, cfg.width
    p = NUM_PIECE_TYPES
    planes = np.zeros((num_obs_channels(), h, w), dtype=np.float32)

    opp = 1 - viewer
    own_mask = board.owner == viewer
    opp_mask = board.owner == opp

    # 己方每种棋子 presence
    for piece, pi in _PIECE_INDEX.items():
        planes[pi][own_mask & (board.piece == int(piece))] = 1.0

    # 对手存在
    planes[p][opp_mask] = 1.0

    # 对手已揭示身份
    revealed_opp = opp_mask & board.revealed
    for piece, pi in _PIECE_INDEX.items():
        planes[p + 1 + pi][revealed_opp & (board.piece == int(piece))] = 1.0

    # 标量：当前是否轮到 viewer
    planes[2 * p][:, :] = 1.0 if current_player == viewer else 0.0

    # 标量：步数进度
    planes[2 * p + 1][:, :] = float(move_count) / float(max(cfg.max_moves, 1))

    # viewer 的可动子来源提示
    rows, cols = np.where(own_mask)
    for r, c in zip(rows.tolist(), cols.tolist()):
        if is_movable(board.piece_at(r, c)):
            planes[2 * p + 2][r, c] = 1.0

    # belief: 对手每格移动次数（归一化）
    max_mc = max(int(board.move_counts.max()), 1)
    planes[2 * p + 3][:, :] = np.where(
        opp_mask, board.move_counts.astype(np.float32) / max_mc, 0.0
    )

    # belief: 己方每格移动次数（归一化）
    planes[2 * p + 4][:, :] = np.where(
        own_mask, board.move_counts.astype(np.float32) / max_mc, 0.0
    )

    # belief: 最近一步起点和终点
    if board.last_move is not None:
        (lr, lc), (tr, tc) = board.last_move
        if 0 <= lr < h and 0 <= lc < w:
            planes[2 * p + 5][lr, lc] = 1.0
        if 0 <= tr < h and 0 <= tc < w:
            planes[2 * p + 6][tr, tc] = 1.0

    # belief: 对手确定为工兵的棋子（铁路转弯或拆雷等规则可推出）。
    planes[2 * p + 7][:, :] = np.where(opp_mask & board.rail_turned, 1.0, 0.0)

    # belief: 对手棋子的最小可能军衔。只编码下界，不编码 max_rank。
    max_rank = max(RANK.values())
    planes[2 * p + 8][:, :] = np.where(
        opp_mask, board.belief_min_rank.astype(np.float32) / float(max_rank), 0.0
    )

    # belief: 对手移动过或交战存活过，因此确定不是地雷/军旗。
    planes[2 * p + 9][:, :] = np.where(opp_mask & board.cannot_be_mine_flag, 1.0, 0.0)

    # belief: 最近一次战斗的局部信息。双方均在战斗中公开身份，
    # 即便同归后棋子消失，也保留一回合可见的战斗线索。
    if board.last_combat is not None and board.last_combat.combat is not None:
        result = board.last_combat
        (ar, ac), (dr, dc) = result.from_rc, result.to_rc
        if 0 <= ar < h and 0 <= ac < w:
            planes[2 * p + 10][ar, ac] = float(RANK.get(result.attacker_piece, 0)) / float(max_rank)
        if 0 <= dr < h and 0 <= dc < w:
            planes[2 * p + 11][dr, dc] = float(RANK.get(result.defender_piece, 0)) / float(max_rank)
            if result.combat.name == "ATK_WINS":
                planes[2 * p + 12][dr, dc] = 1.0
            elif result.combat.name == "DEF_WINS":
                planes[2 * p + 12][dr, dc] = -1.0
            else:
                planes[2 * p + 12][dr, dc] = 0.0

    return planes


def encode_flat(
    board: Board, viewer: int, current_player: int, move_count: int
) -> np.ndarray:
    """展平观测（MLP 用）。"""
    return encode_observation(board, viewer, current_player, move_count).reshape(-1)


def canonicalize_observation(obs: np.ndarray, cfg: GameConfig, player: int) -> np.ndarray:
    """把 player 视角观测转到统一朝向：玩家0不变，玩家1旋转 180 度。

    输入/输出均为展平观测。旋转只发生在空间维度，不改变通道语义（己方/敌方平面
    已经由 encode_observation 按 viewer 组织）。
    """
    if player == 0:
        return obs
    planes = obs.reshape(obs_shape(cfg))
    return np.flip(planes, axis=(1, 2)).copy().reshape(-1)


def transform_action_180(action: int, cfg: GameConfig) -> int:
    """动作索引旋转 180 度。该变换是 involution，可用于 canonical/decanonical。"""
    from_r, from_c, to_r, to_c = action_to_coords(action, cfg)
    fr = cfg.height - 1 - from_r
    fc = cfg.width - 1 - from_c
    tr = cfg.height - 1 - to_r
    tc = cfg.width - 1 - to_c
    if cfg.board_type == "junqi":
        return (fr * cfg.width + fc) * cfg.num_cells + (tr * cfg.width + tc)
    dr, dc = tr - fr, tc - fc
    direction = DIRECTIONS.index((dr, dc))
    return coords_to_action(fr, fc, direction, cfg)


def canonicalize_action(action: int, cfg: GameConfig, player: int) -> int:
    return action if player == 0 else transform_action_180(action, cfg)


def decanonicalize_action(action: int, cfg: GameConfig, player: int) -> int:
    return action if player == 0 else transform_action_180(action, cfg)


def canonicalize_mask(mask: np.ndarray, cfg: GameConfig, player: int) -> np.ndarray:
    """把绝对动作 mask 转为 canonical 动作 mask。"""
    if player == 0:
        return mask
    out = np.zeros_like(mask)
    for action in np.where(mask)[0].tolist():
        out[canonicalize_action(int(action), cfg, player)] = True
    return out


def legal_action_mask(board: Board, player: int) -> np.ndarray:
    """返回长度 num_actions 的 bool 掩码，True=合法。"""
    mask = np.zeros(board.cfg.num_actions, dtype=bool)
    for a in board.legal_moves(player):
        mask[a] = True
    return mask


def action_to_coords(action: int, cfg: GameConfig) -> tuple[int, int, int, int]:
    """action -> (from_r, from_c, to_r, to_c)，便于 CLI 展示。"""
    from .board import DIRECTIONS

    if cfg.board_type == "junqi":
        from_cell = action // cfg.num_cells
        to_cell = action % cfg.num_cells
        fr, fc = divmod(from_cell, cfg.width)
        tr, tc = divmod(to_cell, cfg.width)
        return fr, fc, tr, tc
    w = cfg.width
    d = action % NUM_DIRS
    cell = action // NUM_DIRS
    r, c = divmod(cell, w)
    dr, dc = DIRECTIONS[d]
    return r, c, r + dr, c + dc


def coords_to_action(from_r: int, from_c: int, direction: int, cfg: GameConfig) -> int:
    """(from_r, from_c, dir) -> action 索引。与 action_to_coords 互逆。"""
    if cfg.board_type == "junqi":
        dr, dc = DIRECTIONS[direction]
        to_r = from_r + dr
        to_c = from_c + dc
        return (from_r * cfg.width + from_c) * cfg.num_cells + (to_r * cfg.width + to_c)
    return (from_r * cfg.width + from_c) * NUM_DIRS + direction
