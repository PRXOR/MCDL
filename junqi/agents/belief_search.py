"""Belief-consistent search teacher.

This teacher avoids directly searching the true hidden opponent pieces.  For a
root player, it samples several full board determinizations from that player's
current belief distribution, searches each sample with ``OracleSearchAgent``,
and emits a label only when the sampled searches agree strongly enough.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np

from ..game.board import Board
from ..game.encoding import _hidden_candidate_probabilities
from ..game.env import JunqiEnv
from ..game.pieces import Piece
from .base import Agent
from .oracle_search import OracleSearchAgent
from .recovered_search import RecoveredSearchAgent


class BeliefConsistentSearchAgent(Agent):
    """Search over sampled belief states and require action consensus."""

    def __init__(
        self,
        *,
        depth: int = 2,
        top_k: int = 4,
        samples: int = 8,
        min_agreement: float = 0.6,
        min_margin: float = 0.25,
        seed: int | None = None,
        search_cls=OracleSearchAgent,
        search_kwargs: dict | None = None,
    ) -> None:
        if depth < 1:
            raise ValueError("BeliefConsistentSearchAgent depth must be >= 1")
        if samples < 1:
            raise ValueError("BeliefConsistentSearchAgent samples must be >= 1")
        self.depth = int(depth)
        self.top_k = int(top_k)
        self.samples = int(samples)
        self.min_agreement = float(min_agreement)
        self.min_margin = float(min_margin)
        self._rng = np.random.default_rng(seed)
        kwargs = dict(search_kwargs or {})
        self._fallback = search_cls(depth=depth, top_k=top_k, seed=seed, **kwargs)
        self.last_consensus_info: dict[str, float | int] = {
            "agreement": 0.0,
            "margin": 0.0,
            "samples": 0,
            "accepted": 0,
        }

    def act(self, env: JunqiEnv, player: int) -> int:
        ranked = self.rank_actions(env, player)
        if ranked:
            return int(ranked[0][1])
        return self.fallback_action(env, player)

    def fallback_action(self, env: JunqiEnv, player: int) -> int:
        """Play a legal fallback action without running belief sampling again."""
        return self._fallback.act(env, player)

    def rank_actions(self, env: JunqiEnv, player: int, *, limit: int | None = None) -> list[tuple[float, int]]:
        assert env.board is not None
        self.last_consensus_info = {
            "agreement": 0.0,
            "margin": 0.0,
            "samples": 0,
            "accepted": 0,
        }
        searched: list[list[tuple[float, int]]] = []
        for _ in range(self.samples):
            sampled_env = self._sample_env(env, player)
            ranked = self._fallback.rank_actions(sampled_env, player, limit=limit or self.top_k)
            if ranked:
                searched.append(ranked)
        if not searched:
            return []

        top_votes = Counter(int(ranked[0][1]) for ranked in searched)
        best_action, best_votes = top_votes.most_common(1)[0]
        agreement = best_votes / len(searched)
        second_votes = top_votes.most_common(2)[1][1] if len(top_votes) > 1 else 0
        margin = (best_votes - second_votes) / len(searched)
        self.last_consensus_info = {
            "agreement": float(agreement),
            "margin": float(margin),
            "samples": int(len(searched)),
            "accepted": 0,
        }
        if agreement + 1e-9 < self.min_agreement or margin + 1e-9 < self.min_margin:
            return []
        self.last_consensus_info["accepted"] = 1

        score_sum: dict[int, float] = defaultdict(float)
        count_sum: dict[int, int] = defaultdict(int)
        for ranked in searched:
            for rank, (score, action) in enumerate(ranked):
                action = int(action)
                # Keep scores finite and reward cross-sample top-rank stability.
                stable_score = float(score) if math.isfinite(float(score)) else 0.0
                score_sum[action] += stable_score - float(rank)
                count_sum[action] += 1

        aggregate: list[tuple[float, int]] = []
        for action, score in score_sum.items():
            vote_bonus = count_sum[action] / len(searched)
            aggregate.append((score / count_sum[action] + 1000.0 * vote_bonus, action))
        aggregate.sort(key=lambda item: item[0], reverse=True)
        if aggregate and aggregate[0][1] != best_action:
            best_idx = next((i for i, (_, action) in enumerate(aggregate) if action == best_action), None)
            if best_idx is not None:
                best = aggregate.pop(best_idx)
                aggregate.insert(0, best)
        if limit is not None and limit > 0:
            aggregate = aggregate[:limit]
        return aggregate

    def _sample_env(self, env: JunqiEnv, player: int) -> JunqiEnv:
        assert env.board is not None
        new = JunqiEnv(env.cfg)
        new.board = self._sample_board(env.board, player)
        new.current_player = env.current_player
        new.move_count = env.move_count
        new.done = env.done
        new.winner = env.winner
        new.last_move = env.last_move
        new._last_shaping = env._last_shaping
        return new

    def _sample_board(self, board: Board, viewer: int) -> Board:
        sampled = board.clone()
        opp = 1 - viewer
        opp_mask = board.owner == opp
        hidden_mask = opp_mask & ~board.revealed
        hidden_probs = _hidden_candidate_probabilities(board, viewer, opp_mask, hidden_mask)
        for (r, c), probs in hidden_probs.items():
            pieces = np.asarray([int(piece) for piece in probs.keys()], dtype=np.int16)
            weights = np.asarray(list(probs.values()), dtype=np.float64)
            total = float(weights.sum())
            if total <= 0.0:
                continue
            chosen = int(self._rng.choice(pieces, p=weights / total))
            sampled.piece[r, c] = chosen
        return sampled

    def sample_hidden_summary(self, env: JunqiEnv, player: int) -> dict[Piece, int]:
        """Small diagnostic helper for tests/debugging."""
        assert env.board is not None
        sampled = self._sample_board(env.board, player)
        opp = 1 - player
        rows, cols = np.where((sampled.owner == opp) & ~sampled.revealed)
        return Counter(Piece(int(sampled.piece[r, c])) for r, c in zip(rows.tolist(), cols.tolist()))


class RecoveredBeliefSearchAgent(BeliefConsistentSearchAgent):
    """Belief-consistent teacher using the recovered-style search core."""

    def __init__(
        self,
        *,
        depth: int = 2,
        top_k: int = 4,
        samples: int = 6,
        min_agreement: float = 0.67,
        min_margin: float = 0.34,
        time_limit_ms: int = 200,
        tt_size: int = 100_000,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            depth=depth,
            top_k=top_k,
            samples=samples,
            min_agreement=min_agreement,
            min_margin=min_margin,
            seed=seed,
            search_cls=RecoveredSearchAgent,
            search_kwargs={
                "time_limit_ms": int(time_limit_ms),
                "tt_size": int(tt_size),
            },
        )
        self.time_limit_ms = int(time_limit_ms)
        self.tt_size = int(tt_size)
