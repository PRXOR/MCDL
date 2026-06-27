"""完全明棋专家智能体。

该 agent 有意使用上帝视角读取双方棋子真身，只用于 teacher / benchmark /
数据生成器，不应作为最终非完全信息实战策略。
"""

from __future__ import annotations

import numpy as np

from ..game.board import hq_cells
from ..game.encoding import action_to_coords
from ..game.env import JunqiEnv
from ..game.pieces import MATERIAL_VALUE, RANK, Combat, Piece, resolve
from .base import Agent


class OracleExpertAgent(Agent):
    """基于完全明棋信息的强战术启发式专家。"""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, env: JunqiEnv, player: int) -> int:
        scored = self.score_actions(env, player)
        if not scored:
            raise RuntimeError("OracleExpertAgent: 无合法动作可选")
        best = max(score for score, _ in scored)
        cands = [action for score, action in scored if np.isclose(score, best)]
        return int(self._rng.choice(cands))

    def score_actions(self, env: JunqiEnv, player: int) -> list[tuple[float, int]]:
        """Return oracle scores for legal actions as ``(score, action)`` pairs."""
        moves = env.legal_actions(player)
        return [(self._score_action(env, player, action), action) for action in moves]

    def top_actions(self, env: JunqiEnv, player: int, k: int = 8) -> list[tuple[float, int]]:
        """Return top-k legal actions sorted by descending oracle score."""
        scored = self.score_actions(env, player)
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:k]

    def is_leaky_action(self, env: JunqiEnv, player: int, action: int) -> bool:
        """Whether this action relies on full-info hidden target identity.

        This is intentionally conservative for BC data filtering: an attack on an
        unrevealed enemy piece is marked leaky, because oracle knows the target's
        true identity while the student only sees an unknown piece plus belief
        channels. Capturing a flag is also leaky unless it was already revealed.
        """
        board = env.board
        assert board is not None
        _, _, nr, nc = action_to_coords(action, env.cfg)
        return bool(int(board.owner[nr, nc]) == 1 - player and not board.revealed[nr, nc])

    def _score_action(self, env: JunqiEnv, player: int, action: int) -> float:
        board = env.board
        assert board is not None
        cfg = env.cfg
        opp = 1 - player
        r, c, nr, nc = action_to_coords(action, cfg)
        attacker = board.piece_at(r, c)
        target_owner = int(board.owner[nr, nc])

        score = float(self._rng.normal(0.0, 1e-3))
        score += self._progress_to_enemy_flag(board, player, r, c, nr, nc) * 20.0
        score += self._position_bonus(board, player, attacker, nr, nc)

        if target_owner == opp:
            target = board.piece_at(nr, nc)
            score += self._combat_score(env, player, attacker, target, nr, nc)
        else:
            score += self._threat_bonus(env, player, attacker, nr, nc)
            score += self._engineer_control_bonus(board, player, attacker, r, c, nr, nc)
        return score

    def _combat_score(
        self, env: JunqiEnv, player: int, attacker: Piece, target: Piece, nr: int, nc: int
    ) -> float:
        cfg = env.cfg
        board = env.board
        assert board is not None
        atk_val = MATERIAL_VALUE.get(attacker, 0.0)
        def_val = MATERIAL_VALUE.get(target, 0.0)
        outcome = resolve(attacker, target, mine_kills_both=cfg.mine_kills_both)

        if target == Piece.FLAG:
            return 100_000.0
        if outcome == Combat.ATK_WINS:
            score = 1_000.0 + def_val * 160.0 - atk_val * 8.0
            if target == Piece.LANDMINE and attacker == Piece.ENGINEER:
                score += 500.0
            if target == Piece.ENGINEER:
                score += 260.0 + self._own_flag_threat(board, player, nr, nc) * 70.0
            return score
        if outcome == Combat.BOTH_DIE:
            trade = def_val - atk_val
            return 80.0 * trade - 25.0
        return -1_000.0 - atk_val * 180.0

    def _threat_bonus(self, env: JunqiEnv, player: int, piece: Piece, r: int, c: int) -> float:
        board = env.board
        assert board is not None
        opp = 1 - player
        bonus = 0.0
        for action in board.legal_moves(player):
            fr, fc, tr, tc = action_to_coords(action, env.cfg)
            if (fr, fc) != (r, c) or int(board.owner[tr, tc]) != opp:
                continue
            target = board.piece_at(tr, tc)
            if target == Piece.FLAG:
                bonus += 2_000.0
                continue
            outcome = resolve(piece, target, mine_kills_both=env.cfg.mine_kills_both)
            if outcome == Combat.ATK_WINS:
                bonus += 40.0 + MATERIAL_VALUE.get(target, 0.0) * 25.0
        return bonus

    def _position_bonus(self, board, player: int, piece: Piece, r: int, c: int) -> float:
        score = 0.0
        if piece == Piece.ENGINEER:
            score += self._progress_to_enemy_backline(board, player, r) * 8.0
        score += self._own_flag_threat(board, player, r, c) * 3.0
        return score

    def _engineer_control_bonus(
        self, board, player: int, piece: Piece, r: int, c: int, nr: int, nc: int
    ) -> float:
        opp = 1 - player
        engineer_cells = [
            (er, ec)
            for er, ec in zip(*np.where((board.owner == opp) & (board.piece == int(Piece.ENGINEER))))
        ]
        if not engineer_cells:
            return 0.0
        before = min(abs(r - er) + abs(c - ec) for er, ec in engineer_cells)
        after = min(abs(nr - er) + abs(nc - ec) for er, ec in engineer_cells)
        rank = RANK.get(piece, 0)
        return max(0, before - after) * (12.0 + rank * 3.0)

    def _progress_to_enemy_flag(self, board, player: int, r: int, c: int, nr: int, nc: int) -> float:
        opp = 1 - player
        flags = list(zip(*np.where((board.owner == opp) & (board.piece == int(Piece.FLAG)))))
        if not flags:
            return 0.0
        before = min(abs(r - fr) + abs(c - fc) for fr, fc in flags)
        after = min(abs(nr - fr) + abs(nc - fc) for fr, fc in flags)
        return float(before - after)

    def _progress_to_enemy_backline(self, board, player: int, r: int) -> float:
        if board.cfg.board_type != "junqi":
            return 0.0
        return float(1 if (player == 0 and r > board.cfg.height // 2) or (player == 1 and r < board.cfg.height // 2) else 0)

    def _own_flag_threat(self, board, player: int, r: int, c: int) -> float:
        flags = list(zip(*np.where((board.owner == player) & (board.piece == int(Piece.FLAG)))))
        if not flags and board.cfg.board_type == "junqi":
            flags = list(hq_cells(board.cfg, player))
        if not flags:
            return 0.0
        dist = min(abs(r - fr) + abs(c - fc) for fr, fc in flags)
        return max(0.0, 8.0 - float(dist))
