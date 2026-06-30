"""Observation encoding and action indexing utilities."""

from __future__ import annotations

import numpy as np

from .board import DIRECTIONS, NUM_DIRS, Board, PIECE_BIT, initial_belief_mask
from .config import GameConfig
from .pieces import ALL_PIECES, RANK, Piece, is_movable

NUM_PIECE_TYPES = len(ALL_PIECES)
_PIECE_INDEX: dict[Piece, int] = {p: i for i, p in enumerate(ALL_PIECES)}


def num_obs_channels(cfg: GameConfig | None = None) -> int:
    """Return observation channel count for the configured belief layout."""
    if cfg is not None and cfg.belief_version >= 3:
        # v3: common 2P+7 channels, P candidate-probability channels, 3 combat channels.
        return 3 * NUM_PIECE_TYPES + 10
    # v2: historical common 2P+7 channels, 3 belief-summary channels, 3 combat channels.
    return 2 * NUM_PIECE_TYPES + 13


def obs_shape(cfg: GameConfig) -> tuple[int, int, int]:
    return (num_obs_channels(cfg), cfg.height, cfg.width)


def obs_size(cfg: GameConfig) -> int:
    c, h, w = obs_shape(cfg)
    return c * h * w


def _expected_dead_counts(board: Board, viewer: int, available: np.ndarray) -> np.ndarray:
    dead_masks = getattr(board, "opponent_dead_belief_masks", [[], []])[viewer]
    expected = np.zeros(NUM_PIECE_TYPES, dtype=np.float64)
    remaining = available.astype(np.float64, copy=True)
    for mask in dead_masks:
        allowed = np.array(
            [1.0 if mask & PIECE_BIT[piece] else 0.0 for piece in ALL_PIECES],
            dtype=np.float64,
        )
        weights = remaining * allowed
        if weights.sum() <= 0.0:
            weights = allowed
        if weights.sum() <= 0.0:
            continue
        dist = weights / weights.sum()
        expected += dist
        remaining = np.maximum(remaining - dist, 0.0)
    return expected


def _hidden_candidate_probabilities(
    board: Board, viewer: int, opp_mask: np.ndarray, hidden_mask: np.ndarray
) -> dict[tuple[int, int], dict[Piece, float]]:
    """Estimate hidden opponent piece probabilities with global count priors."""
    cfg = board.cfg
    positions = list(zip(*np.where(hidden_mask)))
    if not positions:
        return {}

    revealed_opp = opp_mask & board.revealed
    remaining: dict[Piece, float] = {}
    for piece in ALL_PIECES:
        total = int(cfg.pieces.get(piece, 0))
        known = int(np.count_nonzero(revealed_opp & (board.piece == int(piece))))
        remaining[piece] = float(max(total - known, 0))

    allowed = np.zeros((len(positions), NUM_PIECE_TYPES), dtype=np.float64)
    default_mask = initial_belief_mask(cfg)
    for row, (r, c) in enumerate(positions):
        mask = int(board.belief_possible[r, c]) or default_mask
        for piece, pi in _PIECE_INDEX.items():
            if mask & PIECE_BIT[piece]:
                allowed[row, pi] = 1.0

    available = np.array([remaining[piece] for piece in ALL_PIECES], dtype=np.float64)
    weights = np.maximum(available - _expected_dead_counts(board, viewer, available), 0.0)
    matrix = allowed * weights[None, :]

    empty_rows = matrix.sum(axis=1) <= 0.0
    if np.any(empty_rows):
        matrix[empty_rows] = allowed[empty_rows]

    if matrix.sum() <= 0.0:
        return {}

    target = weights.copy()
    target[allowed.sum(axis=0) <= 0.0] = 0.0
    if target.sum() > 0.0:
        target *= float(len(positions)) / float(target.sum())

        for _ in range(8):
            row_sums = matrix.sum(axis=1, keepdims=True)
            matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0.0)

            col_sums = matrix.sum(axis=0)
            scale = np.divide(target, col_sums, out=np.ones_like(target), where=col_sums > 0.0)
            matrix *= scale[None, :]

    row_sums = matrix.sum(axis=1, keepdims=True)
    matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0.0)

    out: dict[tuple[int, int], dict[Piece, float]] = {}
    for row, rc in enumerate(positions):
        probs = {
            piece: float(matrix[row, pi])
            for piece, pi in _PIECE_INDEX.items()
            if matrix[row, pi] > 0.0
        }
        if probs:
            out[(int(rc[0]), int(rc[1]))] = probs
    return out


def encode_observation(
    board: Board, viewer: int, current_player: int, move_count: int
) -> np.ndarray:
    """Encode board state from ``viewer`` perspective as ``[C, H, W]``.

    Common channels for v2 and v3:
    - ``[0..P-1]`` own piece identity planes.
    - ``[P]`` opponent piece existence.
    - ``[P+1..2P]`` revealed opponent identity planes.
    - ``[2P..2P+6]`` turn, progress, mobility, move counts, and last move.

    v2 keeps the original three compact belief-summary channels at
    ``[2P+7..2P+9]``. v3 replaces those overlapping summaries with ``P``
    candidate-probability channels for unrevealed opponent pieces. Revealed
    opponent pieces remain represented only in the revealed identity planes.
    """
    cfg = board.cfg
    h, w = cfg.height, cfg.width
    p = NUM_PIECE_TYPES
    planes = np.zeros((num_obs_channels(cfg), h, w), dtype=np.float32)

    opp = 1 - viewer
    own_mask = board.owner == viewer
    opp_mask = board.owner == opp

    for piece, pi in _PIECE_INDEX.items():
        planes[pi][own_mask & (board.piece == int(piece))] = 1.0

    planes[p][opp_mask] = 1.0

    revealed_opp = opp_mask & board.revealed
    for piece, pi in _PIECE_INDEX.items():
        planes[p + 1 + pi][revealed_opp & (board.piece == int(piece))] = 1.0

    planes[2 * p][:, :] = 1.0 if current_player == viewer else 0.0
    planes[2 * p + 1][:, :] = float(move_count) / float(max(cfg.max_moves, 1))

    rows, cols = np.where(own_mask)
    for r, c in zip(rows.tolist(), cols.tolist()):
        if is_movable(board.piece_at(r, c)):
            planes[2 * p + 2][r, c] = 1.0

    max_mc = max(int(board.move_counts.max()), 1)
    move_counts = board.move_counts.astype(np.float32) / float(max_mc)
    planes[2 * p + 3][:, :] = np.where(opp_mask, move_counts, 0.0)
    planes[2 * p + 4][:, :] = np.where(own_mask, move_counts, 0.0)

    if board.last_move is not None:
        (lr, lc), (tr, tc) = board.last_move
        if 0 <= lr < h and 0 <= lc < w:
            planes[2 * p + 5][lr, lc] = 1.0
        if 0 <= tr < h and 0 <= tc < w:
            planes[2 * p + 6][tr, tc] = 1.0

    max_rank = max(RANK.values())
    if cfg.belief_version >= 3:
        belief_base = 2 * p + 7
        combat_base = belief_base + p
        hidden_probs = _hidden_candidate_probabilities(board, viewer, opp_mask, opp_mask & ~board.revealed)
        for (r, c), probs in hidden_probs.items():
            for piece, prob in probs.items():
                planes[belief_base + _PIECE_INDEX[piece]][r, c] = prob
    else:
        planes[2 * p + 7][:, :] = np.where(opp_mask & board.rail_turned, 1.0, 0.0)
        planes[2 * p + 8][:, :] = np.where(
            opp_mask, board.belief_min_rank.astype(np.float32) / float(max_rank), 0.0
        )
        planes[2 * p + 9][:, :] = np.where(opp_mask & board.cannot_be_mine_flag, 1.0, 0.0)
        combat_base = 2 * p + 10

    if board.last_combat is not None and board.last_combat.combat is not None:
        result = board.last_combat
        (ar, ac), (dr, dc) = result.from_rc, result.to_rc
        attacker_visible = cfg.belief_version < 3 or result.moving_player == viewer
        defender_visible = cfg.belief_version < 3 or result.moving_player != viewer
        if 0 <= ar < h and 0 <= ac < w:
            if attacker_visible:
                planes[combat_base][ar, ac] = float(RANK.get(result.attacker_piece, 0)) / float(max_rank)
        if 0 <= dr < h and 0 <= dc < w:
            if defender_visible:
                planes[combat_base + 1][dr, dc] = float(RANK.get(result.defender_piece, 0)) / float(max_rank)
            if result.combat.name == "ATK_WINS":
                planes[combat_base + 2][dr, dc] = 1.0
            elif result.combat.name == "DEF_WINS":
                planes[combat_base + 2][dr, dc] = -1.0
            else:
                planes[combat_base + 2][dr, dc] = 0.0

    return planes


def encode_flat(
    board: Board, viewer: int, current_player: int, move_count: int
) -> np.ndarray:
    return encode_observation(board, viewer, current_player, move_count).reshape(-1)


def canonicalize_observation(obs: np.ndarray, cfg: GameConfig, player: int) -> np.ndarray:
    """Rotate player-1 observations into the canonical player-0 orientation."""
    if player == 0:
        return obs
    planes = obs.reshape(obs_shape(cfg))
    return np.flip(planes, axis=(1, 2)).copy().reshape(-1)


def transform_action_180(action: int, cfg: GameConfig) -> int:
    """Rotate an action by 180 degrees. This transform is an involution."""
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
    """Convert an absolute legal-action mask to canonical orientation."""
    if player == 0:
        return mask
    out = np.zeros_like(mask)
    for action in np.where(mask)[0].tolist():
        out[canonicalize_action(int(action), cfg, player)] = True
    return out


def legal_action_mask(board: Board, player: int) -> np.ndarray:
    mask = np.zeros(board.cfg.num_actions, dtype=bool)
    for a in board.legal_moves(player):
        mask[a] = True
    return mask


def action_to_coords(action: int, cfg: GameConfig) -> tuple[int, int, int, int]:
    """Convert action index to ``(from_r, from_c, to_r, to_c)``."""
    if cfg.board_type == "junqi":
        from_cell = action // cfg.num_cells
        to_cell = action % cfg.num_cells
        fr, fc = divmod(from_cell, cfg.width)
        tr, tc = divmod(to_cell, cfg.width)
        return fr, fc, tr, tc
    d = action % NUM_DIRS
    cell = action // NUM_DIRS
    r, c = divmod(cell, cfg.width)
    dr, dc = DIRECTIONS[d]
    return r, c, r + dr, c + dc


def coords_to_action(from_r: int, from_c: int, direction: int, cfg: GameConfig) -> int:
    """Convert ``(from_r, from_c, direction)`` to an action index."""
    if cfg.board_type == "junqi":
        dr, dc = DIRECTIONS[direction]
        to_r = from_r + dr
        to_c = from_c + dc
        return (from_r * cfg.width + from_c) * cfg.num_cells + (to_r * cfg.width + to_c)
    return (from_r * cfg.width + from_c) * NUM_DIRS + direction
