"""Recovered-style Junqi search agent.

The recovered Android engine described in
``cnvcs-reverse/work/recovered_ai_algorithm.md`` combines a concrete hidden
board sample with iterative alpha-beta/PVS search, a transposition table, move
ordering, and material/positional tables.  This module implements the same core
ideas against the current two-player ``JunqiEnv`` API.

It is intentionally a full-information benchmark/teacher component.  For
non-leaky use, wrap this kind of search behind observation-consistent belief
sampling rather than calling it directly on the true board.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from ..game.board import camp_cells, hq_cells, rail_cells
from ..game.encoding import action_to_coords
from ..game.env import JunqiEnv
from ..game.pieces import MATERIAL_VALUE, RANK, Combat, Piece, is_movable, resolve
from .base import Agent
from .oracle_expert import OracleExpertAgent

WIN_SCORE = 100_000.0
PVS_EPS = 1.0e-6


@dataclass
class _TTEntry:
    depth: int
    score: float
    flag: str
    best_action: int | None


class RecoveredSearchAgent(Agent):
    """PVS alpha-beta agent inspired by the recovered legacy Junqi engine."""

    def __init__(
        self,
        *,
        depth: int = 3,
        top_k: int = 10,
        time_limit_ms: int = 0,
        tt_size: int = 200_000,
        tie_break: str = "random",
        seed: int | None = None,
    ) -> None:
        if depth < 1:
            raise ValueError("RecoveredSearchAgent depth must be >= 1")
        if tie_break not in {"random", "first"}:
            raise ValueError("RecoveredSearchAgent tie_break must be 'random' or 'first'")
        self.depth = int(depth)
        self.top_k = int(top_k)
        self.time_limit_ms = int(time_limit_ms)
        self.tt_size = int(tt_size)
        self.tie_break = tie_break
        self._rng = np.random.default_rng(seed)
        self._oracle = OracleExpertAgent(seed=seed)
        self._tt: dict[tuple, _TTEntry] = {}
        self._deadline: float | None = None

    def act(self, env: JunqiEnv, player: int) -> int:
        legal = env.legal_actions(player)
        if not legal:
            raise RuntimeError("RecoveredSearchAgent: no legal actions")
        ranked = self.rank_actions(env, player)
        if not ranked:
            return int(self._rng.choice(legal))
        if self.tie_break == "first":
            return int(ranked[0][1])
        best = ranked[0][0]
        cands = [action for score, action in ranked if abs(score - best) <= 1e-9]
        return int(self._rng.choice(cands))

    def evaluate(self, env: JunqiEnv, player: int) -> float:
        """Return the recovered engine's full-state static value for ``player``."""
        if player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        return float(self._evaluate(env, player))

    def rank_actions(
        self,
        env: JunqiEnv,
        player: int,
        *,
        limit: int | None = None,
        root_action_scores: dict[int, float] | None = None,
        root_actions: list[int] | None = None,
    ) -> list[tuple[float, int]]:
        legal = env.legal_actions(player)
        if root_actions is None:
            moves = legal
        else:
            legal_set = set(legal)
            moves = list(dict.fromkeys(int(action) for action in root_actions))
            invalid = [action for action in moves if action not in legal_set]
            if invalid:
                raise ValueError(f"root_actions contains illegal actions: {invalid[:3]}")
        if not moves:
            return []
        self._tt = {}
        self._deadline = None
        if self.time_limit_ms > 0:
            self._deadline = time.perf_counter() + self.time_limit_ms / 1000.0

        last_completed: list[tuple[float, int]] = []
        max_depth = self.depth
        for depth in range(1, max_depth + 1):
            if self._timed_out():
                break
            scored = self._rank_at_depth(
                env,
                player,
                moves,
                depth,
                limit=limit,
                root_action_scores=root_action_scores,
                preserve_root_actions=root_actions is not None,
            )
            if scored:
                last_completed = scored
            if self._decisive(scored):
                break
        return last_completed

    def _rank_at_depth(
        self,
        env: JunqiEnv,
        root_player: int,
        moves: list[int],
        depth: int,
        *,
        limit: int | None,
        root_action_scores: dict[int, float] | None,
        preserve_root_actions: bool,
    ) -> list[tuple[float, int]]:
        ordered = self._ordered_actions(
            env,
            root_player,
            moves,
            tt_action=None,
            extra_scores=root_action_scores,
            apply_top_k=not preserve_root_actions,
        )
        if limit is not None and limit > 0:
            ordered = ordered[:limit]
        scored: list[tuple[float, int]] = []
        alpha = -math.inf
        beta = math.inf
        for action in ordered:
            if self._timed_out():
                break
            score = self._search(self._next_env(env, action), root_player, depth - 1, alpha, beta)
            scored.append((score, action))
            alpha = max(alpha, score)
        return sorted(scored, key=lambda item: item[0], reverse=True)

    def _search(self, env: JunqiEnv, root_player: int, depth: int, alpha: float, beta: float) -> float:
        if self._timed_out():
            return self._evaluate(env, root_player)
        if env.done:
            return self._terminal_value(env, root_player)
        if depth <= 0:
            return self._evaluate(env, root_player)

        player = env.current_player
        moves = env.legal_actions(player)
        if not moves:
            return -WIN_SCORE if player == root_player else WIN_SCORE

        key = self._hash_key(env, root_player)
        alpha_orig, beta_orig = alpha, beta
        tt_action = None
        entry = self._tt.get(key)
        if entry is not None:
            tt_action = entry.best_action
            if entry.depth >= depth:
                if entry.flag == "exact":
                    return entry.score
                if entry.flag == "lower":
                    alpha = max(alpha, entry.score)
                elif entry.flag == "upper":
                    beta = min(beta, entry.score)
                if alpha >= beta:
                    return entry.score

        ordered = self._ordered_actions(env, player, moves, tt_action=tt_action)
        best_action = ordered[0] if ordered else None
        first = True
        if player == root_player:
            value = -math.inf
            for action in ordered:
                if self._timed_out():
                    break
                child = self._next_env(env, action)
                if first:
                    score = self._search(child, root_player, depth - 1, alpha, beta)
                else:
                    score = self._search(child, root_player, depth - 1, alpha, alpha + PVS_EPS)
                    if alpha < score < beta:
                        score = self._search(child, root_player, depth - 1, alpha, beta)
                first = False
                if score > value:
                    value = score
                    best_action = action
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        else:
            value = math.inf
            for action in ordered:
                if self._timed_out():
                    break
                child = self._next_env(env, action)
                if first:
                    score = self._search(child, root_player, depth - 1, alpha, beta)
                else:
                    score = self._search(child, root_player, depth - 1, beta - PVS_EPS, beta)
                    if alpha < score < beta:
                        score = self._search(child, root_player, depth - 1, alpha, beta)
                first = False
                if score < value:
                    value = score
                    best_action = action
                beta = min(beta, value)
                if alpha >= beta:
                    break

        if value == math.inf or value == -math.inf:
            value = self._evaluate(env, root_player)
        if value <= alpha_orig:
            flag = "upper"
        elif value >= beta_orig:
            flag = "lower"
        else:
            flag = "exact"
        self._tt_store(key, _TTEntry(depth=depth, score=value, flag=flag, best_action=best_action))
        return value

    def _ordered_actions(
        self,
        env: JunqiEnv,
        player: int,
        moves: list[int],
        *,
        tt_action: int | None,
        extra_scores: dict[int, float] | None = None,
        apply_top_k: bool = True,
    ) -> list[int]:
        oracle_scores = {action: score for score, action in self._oracle.score_actions(env, player)}
        scored = []
        for action in moves:
            bonus = self._move_order_bonus(env, player, action)
            if extra_scores is not None:
                bonus += float(extra_scores.get(action, 0.0))
            if tt_action is not None and action == tt_action:
                bonus += 1_000_000.0
            scored.append((oracle_scores.get(action, 0.0) + bonus, action))
        scored.sort(key=lambda item: item[0], reverse=True)
        ordered = [action for _, action in scored]
        if apply_top_k and self.top_k > 0:
            return ordered[: self.top_k]
        return ordered

    def _move_order_bonus(self, env: JunqiEnv, player: int, action: int) -> float:
        board = env.board
        assert board is not None
        r, c, nr, nc = action_to_coords(action, env.cfg)
        mover = board.piece_at(r, c)
        target_owner = int(board.owner[nr, nc])
        target = board.piece_at(nr, nc)
        bonus = 0.0
        if target_owner == 1 - player:
            if target == Piece.FLAG:
                bonus += 500_000.0
            else:
                outcome = resolve(mover, target, mine_kills_both=env.cfg.mine_kills_both)
                if outcome == Combat.ATK_WINS:
                    bonus += 5_000.0 + MATERIAL_VALUE.get(target, 0.0) * 1_000.0
                elif outcome == Combat.BOTH_DIE:
                    bonus += 500.0 + (MATERIAL_VALUE.get(target, 0.0) - MATERIAL_VALUE.get(mover, 0.0)) * 400.0
                else:
                    bonus -= 5_000.0 + MATERIAL_VALUE.get(mover, 0.0) * 1_000.0
        bonus += self._progress_to_flag(board, player, r, c, nr, nc) * 30.0
        return bonus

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
        return WIN_SCORE if env.winner == root_player else -WIN_SCORE

    def _evaluate(self, env: JunqiEnv, root_player: int) -> float:
        board = env.board
        assert board is not None
        opp = 1 - root_player
        return (
            self._side_static_score(env, root_player)
            - self._side_static_score(env, opp)
            + self._attack_map_score(env, root_player)
            - self._attack_map_score(env, opp)
            + self._mobility_score(env, root_player)
        )

    def _side_static_score(self, env: JunqiEnv, player: int) -> float:
        board = env.board
        assert board is not None
        score = 0.0
        rows, cols = np.where(board.owner == player)
        for r, c in zip(rows.tolist(), cols.tolist()):
            piece = board.piece_at(r, c)
            score += self._piece_value(piece) + self._piece_square_score(board, player, piece, r, c)
        score += self._flag_shell_score(board, player)
        return score

    def _piece_value(self, piece: Piece) -> float:
        if piece == Piece.FLAG:
            return 300.0
        if piece == Piece.LANDMINE:
            return 55.0
        if piece == Piece.BOMB:
            return 115.0
        return MATERIAL_VALUE.get(piece, 0.0) * 180.0 + RANK.get(piece, 0) * 12.0

    def _piece_square_score(self, board, player: int, piece: Piece, r: int, c: int) -> float:
        cfg = board.cfg
        center_r = (cfg.height - 1) / 2.0
        center_c = (cfg.width - 1) / 2.0
        center_bonus = 8.0 - 1.4 * (abs(r - center_r) + abs(c - center_c))
        score = center_bonus
        if cfg.board_type == "junqi":
            if (r, c) in rail_cells(cfg):
                score += 12.0 if piece == Piece.ENGINEER else 7.0
            if (r, c) in camp_cells(cfg):
                score += 18.0
            if (r, c) in hq_cells(cfg, player):
                score -= 25.0 if is_movable(piece) else 0.0
            if is_movable(piece):
                enemy_flags = self._flag_cells(board, 1 - player)
                if enemy_flags:
                    dist = min(abs(r - fr) + abs(c - fc) for fr, fc in enemy_flags)
                    score += max(0.0, 16.0 - float(dist)) * (2.0 + RANK.get(piece, 0) * 0.5)
            if piece == Piece.ENGINEER:
                enemy_mines = list(zip(*np.where((board.owner == 1 - player) & (board.piece == int(Piece.LANDMINE)))))
                if enemy_mines:
                    dist = min(abs(r - mr) + abs(c - mc) for mr, mc in enemy_mines)
                    score += max(0.0, 12.0 - float(dist)) * 5.0
            if piece in (Piece.FLAG, Piece.LANDMINE):
                own_flags = self._flag_cells(board, player)
                if own_flags:
                    dist = min(abs(r - fr) + abs(c - fc) for fr, fc in own_flags)
                    score += max(0.0, 5.0 - float(dist)) * 12.0
        return score

    def _flag_shell_score(self, board, player: int) -> float:
        flags = self._flag_cells(board, player)
        if not flags:
            return -WIN_SCORE / 2.0
        defenders = [
            (r, c)
            for r, c in zip(*np.where(board.owner == player))
            if board.piece_at(r, c) in (Piece.LANDMINE, Piece.BOMB, Piece.ENGINEER)
        ]
        if not defenders:
            return 0.0
        score = 0.0
        for fr, fc in flags:
            for dr, dc in defenders:
                dist = abs(fr - dr) + abs(fc - dc)
                score += max(0.0, 5.0 - float(dist)) * 10.0
        return score

    def _attack_map_score(self, env: JunqiEnv, player: int) -> float:
        board = env.board
        assert board is not None
        score = 0.0
        for action in env.legal_actions(player):
            r, c, nr, nc = action_to_coords(action, env.cfg)
            if int(board.owner[nr, nc]) != 1 - player:
                continue
            attacker = board.piece_at(r, c)
            target = board.piece_at(nr, nc)
            if target == Piece.FLAG:
                score += 1_000.0
                continue
            outcome = resolve(attacker, target, mine_kills_both=env.cfg.mine_kills_both)
            if outcome == Combat.ATK_WINS:
                score += 60.0 + MATERIAL_VALUE.get(target, 0.0) * 80.0
            elif outcome == Combat.BOTH_DIE:
                score += max(0.0, MATERIAL_VALUE.get(target, 0.0) - MATERIAL_VALUE.get(attacker, 0.0)) * 60.0
            else:
                score -= MATERIAL_VALUE.get(attacker, 0.0) * 25.0
        return score

    def _mobility_score(self, env: JunqiEnv, player: int) -> float:
        return 1.5 * (len(env.legal_actions(player)) - len(env.legal_actions(1 - player)))

    def _progress_to_flag(self, board, player: int, r: int, c: int, nr: int, nc: int) -> float:
        flags = self._flag_cells(board, 1 - player)
        if not flags:
            return 0.0
        before = min(abs(r - fr) + abs(c - fc) for fr, fc in flags)
        after = min(abs(nr - fr) + abs(nc - fc) for fr, fc in flags)
        return float(before - after)

    def _flag_cells(self, board, player: int) -> list[tuple[int, int]]:
        flags = list(zip(*np.where((board.owner == player) & (board.piece == int(Piece.FLAG)))))
        if not flags and board.cfg.board_type == "junqi":
            flags = list(hq_cells(board.cfg, player))
        return [(int(r), int(c)) for r, c in flags]

    def _hash_key(self, env: JunqiEnv, root_player: int) -> tuple:
        board = env.board
        assert board is not None
        return (
            int(root_player),
            int(env.current_player),
            int(env.move_count),
            board.owner.tobytes(),
            board.piece.tobytes(),
        )

    def _tt_store(self, key: tuple, entry: _TTEntry) -> None:
        if self.tt_size <= 0:
            return
        if len(self._tt) >= self.tt_size:
            self._tt.pop(next(iter(self._tt)))
        existing = self._tt.get(key)
        if existing is None or entry.depth >= existing.depth:
            self._tt[key] = entry

    def _timed_out(self) -> bool:
        return self._deadline is not None and time.perf_counter() >= self._deadline

    def _decisive(self, scored: list[tuple[float, int]]) -> bool:
        return bool(scored) and abs(scored[0][0]) >= WIN_SCORE * 0.9
