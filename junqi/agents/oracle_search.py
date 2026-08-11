"""Full-information shallow search oracle.

This agent is intentionally leaky: it reads true hidden piece identities and is
only suitable as a benchmark, pressure-test opponent, or teacher component.
"""

from __future__ import annotations

import math

import numpy as np

from ..game.board import hq_cells
from ..game.env import JunqiEnv
from ..game.pieces import MATERIAL_VALUE, Piece
from .base import Agent
from .oracle_expert import OracleExpertAgent


class OracleSearchAgent(Agent):
    """Alpha-beta search using full board information and oracle move ordering."""

    def __init__(
        self,
        *,
        depth: int = 2,
        top_k: int = 8,
        seed: int | None = None,
    ) -> None:
        if depth < 1:
            raise ValueError("OracleSearchAgent depth must be >= 1")
        self.depth = int(depth)
        self.top_k = int(top_k)
        self._rng = np.random.default_rng(seed)
        self._oracle = OracleExpertAgent(seed=seed)

    def act(self, env: JunqiEnv, player: int) -> int:
        moves = env.legal_actions(player)
        if not moves:
            raise RuntimeError("OracleSearchAgent: no legal actions")
        ordered = self._ordered_actions(env, player, moves)
        best_score = -math.inf
        best_actions: list[int] = []
        alpha = -math.inf
        beta = math.inf
        for action in ordered:
            child = self._next_env(env, action)
            score = self._search(child, player, self.depth - 1, alpha, beta)
            if score > best_score + 1e-9:
                best_score = score
                best_actions = [action]
            elif abs(score - best_score) <= 1e-9:
                best_actions.append(action)
            alpha = max(alpha, best_score)
        return int(self._rng.choice(best_actions))

    def rank_actions(self, env: JunqiEnv, player: int, *, limit: int | None = None) -> list[tuple[float, int]]:
        """Return searched action scores sorted best-first.

        This is intended for offline teacher datasets.  It scores each top-level
        candidate independently so the returned values can be used as soft
        distillation targets.
        """
        moves = env.legal_actions(player)
        if not moves:
            return []
        ordered = self._ordered_actions(env, player, moves)
        if limit is not None and limit > 0:
            ordered = ordered[:limit]
        scored = [
            (self._search(self._next_env(env, action), player, self.depth - 1, -math.inf, math.inf), action)
            for action in ordered
        ]
        return sorted(scored, key=lambda item: item[0], reverse=True)

    def _search(
        self,
        env: JunqiEnv,
        root_player: int,
        depth: int,
        alpha: float,
        beta: float,
    ) -> float:
        if env.done:
            return self._terminal_value(env, root_player)
        if depth <= 0:
            return self._evaluate(env, root_player)

        player = env.current_player
        moves = env.legal_actions(player)
        if not moves:
            return -100_000.0 if player == root_player else 100_000.0
        ordered = self._ordered_actions(env, player, moves)

        if player == root_player:
            value = -math.inf
            for action in ordered:
                value = max(value, self._search(self._next_env(env, action), root_player, depth - 1, alpha, beta))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value

        value = math.inf
        for action in ordered:
            value = min(value, self._search(self._next_env(env, action), root_player, depth - 1, alpha, beta))
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    def _ordered_actions(self, env: JunqiEnv, player: int, moves: list[int]) -> list[int]:
        scored = self._oracle.score_actions(env, player)
        score_by_action = {action: score for score, action in scored}
        ordered = sorted(moves, key=lambda action: score_by_action.get(action, 0.0), reverse=True)
        if self.top_k > 0:
            return ordered[: self.top_k]
        return ordered

    def _next_env(self, env: JunqiEnv, action: int) -> JunqiEnv:
        assert env.board is not None
        new = JunqiEnv(env.cfg)
        new.board = env.board.clone()
        new.current_player = env.current_player
        new.move_count = env.move_count
        new.done = env.done
        new.winner = env.winner
        new.last_move = env.last_move
        new._last_shaping = env._last_shaping
        new._position_visits = dict(env._position_visits)
        new._last_repetition_count = env._last_repetition_count
        new._public_move_history = list(env._public_move_history)
        new._no_combat_count = env._no_combat_count
        new.step(action)
        return new

    def _terminal_value(self, env: JunqiEnv, root_player: int) -> float:
        if env.winner is None:
            return 0.0
        return 100_000.0 if env.winner == root_player else -100_000.0

    def _evaluate(self, env: JunqiEnv, root_player: int) -> float:
        board = env.board
        assert board is not None
        opp = 1 - root_player
        return (
            self._material_score(env, root_player)
            + self._flag_pressure(board, root_player, opp)
            - self._flag_pressure(board, opp, root_player)
            + self._mobility_score(env, root_player)
        )

    def _material_score(self, env: JunqiEnv, player: int) -> float:
        board = env.board
        assert board is not None
        total = 0.0
        for owner, sign in ((player, 1.0), (1 - player, -1.0)):
            rows, cols = np.where(board.owner == owner)
            for r, c in zip(rows.tolist(), cols.tolist()):
                piece = board.piece_at(r, c)
                if piece == Piece.FLAG:
                    total += sign * 80.0
                else:
                    total += sign * MATERIAL_VALUE.get(piece, 0.0) * 100.0
        return total

    def _flag_pressure(self, board, attacker: int, defender: int) -> float:
        attacker_cells = [
            (r, c)
            for r, c in zip(*np.where(board.owner == attacker))
            if board.piece_at(r, c) not in (Piece.FLAG, Piece.LANDMINE)
        ]
        flag_cells = list(zip(*np.where((board.owner == defender) & (board.piece == int(Piece.FLAG)))))
        if not flag_cells:
            flag_cells = list(hq_cells(board.cfg, defender))
        if not attacker_cells or not flag_cells:
            return 0.0
        best = min(abs(ar - fr) + abs(ac - fc) for ar, ac in attacker_cells for fr, fc in flag_cells)
        return max(0.0, 14.0 - float(best)) * 12.0

    def _mobility_score(self, env: JunqiEnv, player: int) -> float:
        return 0.5 * (len(env.legal_actions(player)) - len(env.legal_actions(1 - player)))
