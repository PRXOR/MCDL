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

from ..game.board import Board, PIECE_BIT, initial_belief_mask
from ..game.encoding import _hidden_candidate_probabilities
from ..game.env import JunqiEnv
from ..game.pieces import ALL_PIECES, Piece
from .base import Agent
from .deployment_policy import eagerness_ratio, repetition_filtered_mask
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
        self._last_unfiltered_ranked: list[tuple[float, int]] = []
        self.last_action_votes: list[tuple[int, int]] = []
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
        """Reuse sampled-belief ranking without searching the true hidden board."""
        legal = env.legal_actions(player)
        legal_set = set(legal)
        for _score, action in self._last_unfiltered_ranked:
            if action in legal_set:
                return int(action)
        if not legal:
            raise RuntimeError("BeliefConsistentSearchAgent: no legal actions")
        return int(self._rng.choice(legal))

    def rank_actions(self, env: JunqiEnv, player: int, *, limit: int | None = None) -> list[tuple[float, int]]:
        assert env.board is not None
        self.last_consensus_info = {
            "agreement": 0.0,
            "margin": 0.0,
            "samples": 0,
            "accepted": 0,
        }
        self._last_unfiltered_ranked = []
        self.last_action_votes = []
        searched: list[list[tuple[float, int]]] = []
        for _ in range(self.samples):
            sampled_env = self._sample_env(env, player)
            ranked = self._rank_sample(
                sampled_env, player, limit=limit or self.top_k
            )
            if ranked:
                searched.append(ranked)
        if not searched:
            return []

        top_votes = Counter(int(ranked[0][1]) for ranked in searched)
        self.last_action_votes = [
            (int(action), int(count)) for action, count in top_votes.most_common()
        ]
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
        self._last_unfiltered_ranked = aggregate
        if agreement + 1e-9 < self.min_agreement or margin + 1e-9 < self.min_margin:
            return []
        self.last_consensus_info["accepted"] = 1
        return aggregate

    def _rank_sample(
        self, sampled_env: JunqiEnv, player: int, *, limit: int
    ) -> list[tuple[float, int]]:
        return self._fallback.rank_actions(sampled_env, player, limit=limit)

    def _sample_env(self, env: JunqiEnv, player: int) -> JunqiEnv:
        assert env.board is not None
        new = env.clone()
        new.board = self._sample_board(env.board, player)
        return new

    def sample_information_state(self, env: JunqiEnv, player: int) -> JunqiEnv:
        """Sample one world from ``player``'s information state without true-board search."""
        sampled, _dead = self.sample_information_state_with_dead(env, player)
        return sampled

    def sample_information_state_with_dead(
        self, env: JunqiEnv, player: int
    ) -> tuple[JunqiEnv, tuple[Piece, ...]]:
        """Sample a count-consistent world and its hidden opponent casualties."""
        if env.board is None:
            raise ValueError("information-state sampling requires an initialized board")
        sampled = env.clone()
        sampled_board, dead = self._sample_joint_determinization(env.board, player)
        sampled.board = sampled_board
        return sampled, tuple(dead)

    def _sample_board(self, board: Board, viewer: int) -> Board:
        sampled, _dead = self._sample_joint_determinization(board, viewer)
        return sampled

    def _sample_joint_determinization(
        self, board: Board, viewer: int
    ) -> tuple[Board, list[Piece]]:
        """Sample one globally count-consistent opponent determinization."""
        sampled = board.clone()
        opp = 1 - viewer
        opp_mask = board.owner == opp
        hidden_mask = opp_mask & ~board.revealed
        hidden_probs = _hidden_candidate_probabilities(board, viewer, opp_mask, hidden_mask)
        default_mask = initial_belief_mask(board.cfg)
        hidden_positions = [
            (int(r), int(c)) for r, c in zip(*np.where(hidden_mask))
        ]
        dead_masks = list(board.opponent_dead_belief_masks[viewer])
        slot_masks = [
            int(board.belief_possible[r, c]) or default_mask
            for r, c in hidden_positions
        ] + [int(mask) or default_mask for mask in dead_masks]

        revealed_mask = opp_mask & board.revealed
        remaining = np.asarray(
            [
                max(
                    int(board.cfg.pieces.get(piece, 0))
                    - int(np.count_nonzero(revealed_mask & (board.piece == int(piece)))),
                    0,
                )
                for piece in ALL_PIECES
            ],
            dtype=np.int16,
        )
        if int(remaining.sum()) != len(slot_masks):
            raise RuntimeError(
                "belief state cannot conserve opponent piece counts: "
                f"remaining={int(remaining.sum())} slots={len(slot_masks)}"
            )

        assignments = self._sample_constrained_assignment(
            slot_masks,
            remaining,
            hidden_positions=hidden_positions,
            hidden_probs=hidden_probs,
        )
        hidden_count = len(hidden_positions)
        for (r, c), piece_index in zip(
            hidden_positions, assignments[:hidden_count], strict=True
        ):
            sampled.piece[r, c] = int(ALL_PIECES[piece_index])
        dead_pieces = [ALL_PIECES[index] for index in assignments[hidden_count:]]
        return sampled, dead_pieces

    def _sample_constrained_assignment(
        self,
        slot_masks: list[int],
        remaining: np.ndarray,
        *,
        hidden_positions: list[tuple[int, int]],
        hidden_probs: dict[tuple[int, int], dict[Piece, float]],
    ) -> list[int]:
        assignments = [-1] * len(slot_masks)
        unassigned = list(range(len(slot_masks)))
        failed: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()

        def candidates(slot: int) -> list[int]:
            return [
                index
                for index, piece in enumerate(ALL_PIECES)
                if remaining[index] > 0 and slot_masks[slot] & PIECE_BIT[piece]
            ]

        def feasible(slots: list[int]) -> bool:
            for slot in slots:
                if not candidates(slot):
                    return False
            for piece_index, piece in enumerate(ALL_PIECES):
                if remaining[piece_index] <= 0:
                    continue
                capacity = sum(
                    bool(slot_masks[slot] & PIECE_BIT[piece]) for slot in slots
                )
                if remaining[piece_index] > capacity:
                    return False
            return True

        def solve(slots: list[int]) -> bool:
            if not slots:
                return bool(np.all(remaining == 0))
            key = (
                tuple(sorted(slot_masks[slot] for slot in slots)),
                tuple(int(value) for value in remaining),
            )
            if key in failed:
                return False
            options = [(len(candidates(slot)), slot) for slot in slots]
            option_count, slot = min(options)
            if option_count == 0:
                failed.add(key)
                return False
            choices = candidates(slot)
            weights = np.asarray(
                [float(remaining[index]) for index in choices], dtype=np.float64
            )
            if slot < len(hidden_positions):
                marginal = hidden_probs.get(hidden_positions[slot], {})
                weights *= np.asarray(
                    [max(marginal.get(ALL_PIECES[index], 0.0), 1.0e-6) for index in choices]
                )
            noise = self._rng.random(len(choices))
            order = np.argsort(-np.log(np.maximum(noise, 1.0e-12)) / weights)
            next_slots = [other for other in slots if other != slot]
            for choice_offset in order:
                piece_index = choices[int(choice_offset)]
                assignments[slot] = piece_index
                remaining[piece_index] -= 1
                if feasible(next_slots) and solve(next_slots):
                    return True
                remaining[piece_index] += 1
                assignments[slot] = -1
            failed.add(key)
            return False

        if not solve(unassigned):
            raise RuntimeError("belief masks have no globally count-consistent assignment")
        return assignments

    def sample_hidden_summary(self, env: JunqiEnv, player: int) -> dict[Piece, int]:
        """Small diagnostic helper for tests/debugging."""
        assert env.board is not None
        sampled = self._sample_board(env.board, player)
        opp = 1 - player
        rows, cols = np.where((sampled.owner == opp) & ~sampled.revealed)
        return Counter(Piece(int(sampled.piece[r, c])) for r, c in zip(rows.tolist(), cols.tolist()))

    def sample_total_opponent_summary(
        self, env: JunqiEnv, player: int
    ) -> dict[Piece, int]:
        """Return sampled live plus dead opponent counts for invariant diagnostics."""
        assert env.board is not None
        sampled, dead = self._sample_joint_determinization(env.board, player)
        opp = 1 - player
        rows, cols = np.where(sampled.owner == opp)
        pieces = [
            Piece(int(sampled.piece[r, c])) for r, c in zip(rows.tolist(), cols.tolist())
        ]
        return Counter(pieces + dead)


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


class ExpectedValueRecoveredBeliefSearchAgent(RecoveredBeliefSearchAgent):
    """Aggregate recovered root values over belief determinizations.

    The legacy belief agent elects the most frequent per-sample argmax after
    heuristic root pruning.  This variant evaluates the same public legal root
    actions in every determinization and ranks them by a risk-adjusted mean.
    """

    def __init__(self, *, risk_penalty: float = 0.0, **kwargs) -> None:
        if risk_penalty < 0.0:
            raise ValueError("risk_penalty must be non-negative")
        super().__init__(**kwargs)
        self.risk_penalty = float(risk_penalty)

    def rank_actions(
        self, env: JunqiEnv, player: int, *, limit: int | None = None
    ) -> list[tuple[float, int]]:
        assert env.board is not None
        legal = env.legal_actions(player)
        self.last_consensus_info = {
            "agreement": 0.0,
            "margin": 0.0,
            "samples": 0,
            "accepted": 0,
        }
        self._last_unfiltered_ranked = []
        self.last_action_votes = []
        if not legal:
            return []

        searched: list[list[tuple[float, int]]] = []
        for _ in range(self.samples):
            sampled_env = self._sample_env(env, player)
            ranked = self._fallback.rank_actions(
                sampled_env,
                player,
                root_actions=legal,
            )
            if ranked:
                searched.append(ranked)
        if not searched:
            return []

        score_rows = []
        top_actions = []
        for ranked in searched:
            by_action = {int(action): float(score) for score, action in ranked}
            if any(action not in by_action for action in legal):
                continue
            score_rows.append([by_action[action] for action in legal])
            top_actions.append(int(ranked[0][1]))
        if not score_rows:
            return []

        scores = np.asarray(score_rows, dtype=np.float64)
        means = np.mean(scores, axis=0)
        standard_errors = np.std(scores, axis=0, ddof=0) / math.sqrt(len(scores))
        robust_values = means - self.risk_penalty * standard_errors
        order = np.argsort(-robust_values, kind="stable")
        aggregate = [
            (float(robust_values[index]), int(legal[index])) for index in order
        ]
        self._last_unfiltered_ranked = aggregate

        best_action = aggregate[0][1]
        votes = Counter(top_actions)
        self.last_action_votes = [
            (int(action), int(count)) for action, count in votes.most_common()
        ]
        best_votes = votes.get(best_action, 0)
        second_votes = max(
            (count for action, count in votes.items() if action != best_action),
            default=0,
        )
        agreement = best_votes / len(score_rows)
        margin = (best_votes - second_votes) / len(score_rows)
        best_index = legal.index(best_action)
        self.last_consensus_info = {
            "agreement": float(agreement),
            "margin": float(margin),
            "samples": int(len(score_rows)),
            "accepted": 0,
            "expected_score": float(means[best_index]),
            "score_stderr": float(standard_errors[best_index]),
        }
        if limit is not None and limit > 0:
            aggregate = aggregate[:limit]
        if (
            agreement + 1.0e-9 < self.min_agreement
            or margin + 1.0e-9 < self.min_margin
        ):
            return []
        self.last_consensus_info["accepted"] = 1
        return aggregate


class PolicyGuidedRecoveredBeliefSearchAgent(RecoveredBeliefSearchAgent):
    """Recovered belief search with observation-only policy root candidates."""

    def __init__(
        self,
        probability_fn,
        *,
        prior_top_k: int = 2,
        prior_bonus: float = 2_000_000.0,
        eagerness_alpha: float = 2.0,
        **kwargs,
    ) -> None:
        if prior_top_k < 1:
            raise ValueError("policy-guided search prior_top_k must be positive")
        if prior_bonus <= 0.0:
            raise ValueError("policy-guided search prior_bonus must be positive")
        super().__init__(**kwargs)
        self.probability_fn = probability_fn
        self.prior_top_k = int(prior_top_k)
        self.prior_bonus = float(prior_bonus)
        self.eagerness_alpha = float(eagerness_alpha)

    def _rank_sample(
        self, sampled_env: JunqiEnv, player: int, *, limit: int
    ) -> list[tuple[float, int]]:
        legal = repetition_filtered_mask(sampled_env, player)
        no_combat_limit = (
            sampled_env.cfg.max_no_combat_moves or sampled_env.cfg.max_moves
        )
        eagerness = eagerness_ratio(
            sampled_env._no_combat_count / float(max(no_combat_limit, 1)),
            self.eagerness_alpha,
        )
        probabilities = self.probability_fn(
            sampled_env.observe(player),
            legal,
            player=player,
            eagerness=eagerness,
        )
        candidates = np.flatnonzero(legal)
        order = candidates[np.argsort(-probabilities[candidates], kind="stable")]
        selected = order[: self.prior_top_k]
        root_scores = {
            int(action): self.prior_bonus * float(self.prior_top_k - rank)
            for rank, action in enumerate(selected)
        }
        return self._fallback.rank_actions(
            sampled_env,
            player,
            limit=limit,
            root_action_scores=root_scores,
        )
