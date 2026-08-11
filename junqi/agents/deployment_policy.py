"""Deployment-time policy cleanup for long imperfect-information games."""

from __future__ import annotations

from collections.abc import Callable
import hashlib

import numpy as np

from ..game import encoding
from ..game.env import JunqiEnv
from .base import Agent

ProbabilityFn = Callable[..., np.ndarray]


def normalize_legal_distribution(
    probabilities: np.ndarray, legal_mask: np.ndarray
) -> np.ndarray:
    """Mask, validate, and normalize a flat action distribution."""
    probs = np.asarray(probabilities, dtype=np.float64)
    legal = np.asarray(legal_mask, dtype=bool)
    if probs.shape != legal.shape:
        raise ValueError(f"probability/mask shape mismatch: {probs.shape} != {legal.shape}")
    if not np.any(legal):
        raise ValueError("cannot normalize a distribution with no legal actions")
    if not np.all(np.isfinite(probs)):
        raise ValueError("probabilities must be finite")
    probs = np.where(legal, np.maximum(probs, 0.0), 0.0)
    total = float(probs.sum())
    if total <= 0.0:
        probs = legal.astype(np.float64)
        total = float(probs.sum())
    return probs / total


def threshold_distribution(
    probabilities: np.ndarray, legal_mask: np.ndarray, threshold: float
) -> np.ndarray:
    """Remove low-probability legal actions and renormalize fail-closed."""
    if threshold < 0.0 or threshold >= 1.0:
        raise ValueError("threshold must be in [0, 1)")
    base = normalize_legal_distribution(probabilities, legal_mask)
    kept = base >= threshold
    if not np.any(kept):
        kept[int(np.argmax(base))] = True
    return normalize_legal_distribution(np.where(kept, base, 0.0), kept)


def discretize_distribution(probabilities: np.ndarray, bins: int) -> np.ndarray:
    """Round mass upward on a fixed grid, dropping the remaining low tail.

    Actions are processed in descending probability order. Each receives
    ``ceil(p * bins)`` units until all units are assigned, matching the
    deployment discretization described for DeepNash.
    """
    if bins <= 0:
        raise ValueError("bins must be positive")
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1 or not np.all(np.isfinite(probs)) or np.any(probs < 0.0):
        raise ValueError("probabilities must be a finite non-negative vector")
    total = float(probs.sum())
    if total <= 0.0:
        raise ValueError("probabilities must have positive mass")
    probs = probs / total

    units = np.zeros(probs.shape, dtype=np.int64)
    remaining = int(bins)
    for index in np.argsort(-probs, kind="stable"):
        if remaining <= 0 or probs[index] <= 0.0:
            break
        assigned = min(int(np.ceil(float(probs[index]) * bins)), remaining)
        units[index] = assigned
        remaining -= assigned
    if remaining:
        units[int(np.argmax(probs))] += remaining
    return units.astype(np.float64) / float(bins)


def eagerness_ratio(no_combat_ratio: float, alpha: float = 2.0) -> float:
    """Increase urgency smoothly as a game approaches its no-combat limit."""
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    ratio = min(max(float(no_combat_ratio), 0.0), 1.0)
    return 1.0 - (1.0 - ratio) ** alpha


def repetition_filtered_mask(env: JunqiEnv, player: int) -> np.ndarray:
    """Block an immediate quiet reversal when another legal move exists.

    The rule depends only on public move coordinates, moving player, and public
    occupancy. Attacks are never filtered. If filtering would remove every
    action, the original legal mask is returned.
    """
    legal = env.legal_mask(player)
    own_history = [entry for entry in env._public_move_history if entry[0] == player]
    if not own_history or env.board is None:
        return legal
    _mover, previous_from, previous_to, previous_combat = own_history[-1]
    if previous_combat:
        return legal

    filtered = legal.copy()
    for action in np.flatnonzero(legal):
        fr, fc, tr, tc = encoding.action_to_coords(int(action), env.cfg)
        is_reversal = (fr, fc) == previous_to and (tr, tc) == previous_from
        is_attack = env.board.owner[tr, tc] == 1 - player
        if is_reversal and not is_attack:
            filtered[action] = False
    return filtered if np.any(filtered) else legal


def prepare_deployment_distribution(
    probabilities: np.ndarray,
    legal_mask: np.ndarray,
    *,
    threshold: float = 1.0e-3,
    bins: int = 1000,
) -> np.ndarray:
    thresholded = threshold_distribution(probabilities, legal_mask, threshold)
    return discretize_distribution(thresholded, bins)


def prepare_policy_distribution(
    probabilities: np.ndarray,
    legal_mask: np.ndarray,
    *,
    mode: str = "discrete",
    threshold: float = 1.0e-3,
    bins: int = 1000,
) -> np.ndarray:
    """Return the exact runtime distribution for a declared policy mode."""
    if mode == "continuous":
        return normalize_legal_distribution(probabilities, legal_mask)
    if mode == "thresholded":
        return threshold_distribution(probabilities, legal_mask, threshold)
    if mode == "budgeted":
        base = normalize_legal_distribution(probabilities, legal_mask)
        deployed = prepare_deployment_distribution(
            base, legal_mask, threshold=threshold, bins=bins
        )
        return normalize_legal_distribution(base, deployed > 0.0)
    if mode == "discrete":
        return prepare_deployment_distribution(
            probabilities, legal_mask, threshold=threshold, bins=bins
        )
    raise ValueError(f"unsupported policy distribution mode: {mode}")


def prepare_anchored_budgeted_distribution(
    probabilities: np.ndarray,
    support_probabilities: np.ndarray,
    legal_mask: np.ndarray,
    *,
    threshold: float,
    bins: int,
) -> np.ndarray:
    """Redistribute current mass inside an immutable baseline deployment support."""
    support = prepare_deployment_distribution(
        support_probabilities,
        legal_mask,
        threshold=threshold,
        bins=bins,
    )
    return normalize_legal_distribution(probabilities, support > 0.0)


class DeploymentPolicyAgent(Agent):
    """Sample a cleaned mixed policy from an observation-only probability fn."""

    def __init__(
        self,
        probability_fn: ProbabilityFn,
        *,
        threshold: float = 1.0e-3,
        bins: int = 1000,
        policy_mode: str = "discrete",
        eagerness_alpha: float = 2.0,
        seed: int | None = None,
    ) -> None:
        self.probability_fn = probability_fn
        self.threshold = float(threshold)
        self.bins = int(bins)
        if policy_mode not in {
            "continuous",
            "thresholded",
            "budgeted",
            "discrete",
        }:
            raise ValueError(f"unsupported policy distribution mode: {policy_mode}")
        self.policy_mode = policy_mode
        self.eagerness_alpha = float(eagerness_alpha)
        self._seed = seed
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)

    def distribution(self, env: JunqiEnv, player: int) -> np.ndarray:
        legal = repetition_filtered_mask(env, player)
        no_combat_limit = env.cfg.max_no_combat_moves or env.cfg.max_moves
        no_combat_ratio = float(env._no_combat_count) / float(max(no_combat_limit, 1))
        provider_transforms_eagerness = callable(
            getattr(self.probability_fn, "transform_eagerness", None)
        )
        eagerness = (
            no_combat_ratio
            if provider_transforms_eagerness
            else eagerness_ratio(no_combat_ratio, self.eagerness_alpha)
        )
        probabilities = self.probability_fn(
            env.observe(player), legal.copy(), player=player, eagerness=eagerness
        )
        return prepare_policy_distribution(
            probabilities,
            legal,
            mode=self.policy_mode,
            threshold=self.threshold,
            bins=self.bins,
        )

    def act(self, env: JunqiEnv, player: int) -> int:
        probs = self.distribution(env, player)
        return int(self._rng.choice(len(probs), p=probs))

    def rank_actions(
        self, env: JunqiEnv, player: int, *, limit: int | None = None
    ) -> list[tuple[float, int]]:
        """Rank legal actions by the exact deployed distribution.

        Search code can use a frozen policy as a proposal mechanism without
        treating any scripted evaluator as an action teacher.  Zero-mass legal
        actions are retained at the tail so callers can still request a wider
        exploratory support than the deployed policy itself.
        """
        probabilities = self.distribution(env, player)
        legal = env.legal_mask(player)
        order = np.argsort(-probabilities, kind="stable")
        ranked = [
            (float(probabilities[action]), int(action))
            for action in order
            if legal[action]
        ]
        if limit is not None and limit > 0:
            ranked = ranked[:limit]
        return ranked


class PolicyModeProbabilityProvider:
    """Expose an exact deployment mode as a batched probability provider."""

    def __init__(
        self,
        probability_provider,
        *,
        mode: str,
        threshold: float,
        bins: int,
        eagerness_alpha: float = 2.0,
    ) -> None:
        if mode not in {"continuous", "thresholded", "budgeted", "discrete"}:
            raise ValueError(f"unsupported policy distribution mode: {mode}")
        self.probability_provider = probability_provider
        self.mode = mode
        self.threshold = float(threshold)
        self.bins = int(bins)
        self.eagerness_alpha = float(eagerness_alpha)

    def transform_eagerness(self, value: float) -> float:
        return eagerness_ratio(value, self.eagerness_alpha)

    def __call__(self, observation, legal_mask, *, player: int, eagerness: float):
        return self.batch(
            np.asarray(observation, dtype=np.float32)[None, :],
            np.asarray(legal_mask, dtype=bool)[None, :],
            players=np.asarray([player], dtype=np.int64),
            eagerness=np.asarray([eagerness], dtype=np.float32),
        )[0]

    def batch(self, observations, legal_masks, *, players, eagerness):
        observations = np.asarray(observations, dtype=np.float32)
        legal_masks = np.asarray(legal_masks, dtype=bool)
        players = np.asarray(players, dtype=np.int64)
        transformed_eagerness = np.asarray(
            [self.transform_eagerness(value) for value in eagerness],
            dtype=np.float32,
        )
        batch_method = getattr(self.probability_provider, "batch", None)
        if batch_method is None:
            raw = np.stack(
                [
                    self.probability_provider(
                        observation,
                        legal.copy(),
                        player=int(player),
                        eagerness=float(eager),
                    )
                    for observation, legal, player, eager in zip(
                        observations,
                        legal_masks,
                        players,
                        transformed_eagerness,
                        strict=True,
                    )
                ]
            )
        else:
            raw = batch_method(
                observations,
                legal_masks,
                players=players,
                eagerness=transformed_eagerness,
            )
        return np.stack(
            [
                prepare_policy_distribution(
                    probabilities,
                    legal,
                    mode=self.mode,
                    threshold=self.threshold,
                    bins=self.bins,
                )
                for probabilities, legal in zip(raw, legal_masks, strict=True)
            ]
        )


class ExploratoryPolicyRanker(Agent):
    """Add deterministic legal tail proposals to a frozen policy ranking."""

    def __init__(
        self,
        policy: DeploymentPolicyAgent,
        *,
        exploratory_slots: int = 1,
        seed: int = 0,
    ) -> None:
        if exploratory_slots < 0:
            raise ValueError("exploratory slots cannot be negative")
        self.policy = policy
        self.exploratory_slots = int(exploratory_slots)
        self.seed = int(seed)

    def act(self, env: JunqiEnv, player: int) -> int:
        return self.policy.act(env, player)

    def rank_actions(
        self, env: JunqiEnv, player: int, *, limit: int | None = None
    ) -> list[tuple[float, int]]:
        ranked = self.policy.rank_actions(env, player)
        if limit is None or limit <= 0 or len(ranked) <= limit:
            return ranked if limit is None or limit <= 0 else ranked[:limit]
        exploratory = min(self.exploratory_slots, max(limit - 1, 0))
        exploit_count = limit - exploratory
        selected = ranked[:exploit_count]
        selected_actions = {action for _score, action in selected}
        tail = [item for item in ranked if item[1] not in selected_actions]
        if exploratory and tail:
            observation = np.ascontiguousarray(env.observe(player), dtype=np.float32)
            legal = np.ascontiguousarray(env.legal_mask(player), dtype=np.uint8)
            digest = hashlib.blake2b(digest_size=16)
            digest.update(self.seed.to_bytes(8, "little", signed=True))
            digest.update(bytes([player]))
            digest.update(observation.tobytes())
            digest.update(legal.tobytes())
            state_seed = int.from_bytes(digest.digest()[:8], "little")
            rng = np.random.default_rng(state_seed)
            offsets = rng.choice(
                len(tail), size=min(exploratory, len(tail)), replace=False
            )
            selected.extend(
                tail[int(offset)] for offset in np.asarray(offsets).reshape(-1)
            )
        if len(selected) < limit:
            selected_actions = {action for _score, action in selected}
            selected.extend(
                item for item in ranked if item[1] not in selected_actions
            )
        return selected[:limit]


class InterpolatedProbabilityProvider:
    """Convexly interpolate two observation-only joint policy providers."""

    def __init__(self, previous, current, alpha: float) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("probability interpolation alpha must be in [0, 1]")
        self.previous = previous
        self.current = current
        self.alpha = float(alpha)

    def __call__(self, observation, legal_mask, *, player: int, eagerness: float):
        return self.batch(
            np.asarray(observation, dtype=np.float32)[None, :],
            np.asarray(legal_mask, dtype=bool)[None, :],
            players=np.asarray([player], dtype=np.int64),
            eagerness=np.asarray([eagerness], dtype=np.float32),
        )[0]

    def batch(self, observations, legal_masks, *, players, eagerness):
        previous = self.previous.batch(
            observations, legal_masks, players=players, eagerness=eagerness
        )
        current = self.current.batch(
            observations, legal_masks, players=players, eagerness=eagerness
        )
        mixed = (1.0 - self.alpha) * previous + self.alpha * current
        return np.stack(
            [
                normalize_legal_distribution(row, legal)
                for row, legal in zip(mixed, legal_masks, strict=True)
            ]
        )


class UniformMixtureProbabilityProvider:
    """Mix a policy with uniform legal exploration for data collection."""

    def __init__(self, probability_provider, epsilon: float) -> None:
        if not 0.0 <= epsilon < 1.0:
            raise ValueError("uniform exploration epsilon must be in [0, 1)")
        self.probability_provider = probability_provider
        self.epsilon = float(epsilon)

    def transform_eagerness(self, value: float) -> float:
        transform = getattr(self.probability_provider, "transform_eagerness", None)
        return float(transform(value) if callable(transform) else value)

    def __call__(self, observation, legal_mask, *, player: int, eagerness: float):
        return self.batch(
            np.asarray(observation, dtype=np.float32)[None, :],
            np.asarray(legal_mask, dtype=bool)[None, :],
            players=np.asarray([player], dtype=np.int64),
            eagerness=np.asarray([eagerness], dtype=np.float32),
        )[0]

    def batch(self, observations, legal_masks, *, players, eagerness):
        legal_masks = np.asarray(legal_masks, dtype=bool)
        batch_method = getattr(self.probability_provider, "batch", None)
        if batch_method is None:
            base = np.stack(
                [
                    self.probability_provider(
                        observation,
                        legal.copy(),
                        player=int(player),
                        eagerness=float(eager),
                    )
                    for observation, legal, player, eager in zip(
                        observations,
                        legal_masks,
                        players,
                        eagerness,
                        strict=True,
                    )
                ]
            )
        else:
            base = batch_method(
                observations,
                legal_masks,
                players=players,
                eagerness=eagerness,
            )
        mixed = []
        for probabilities, legal in zip(base, legal_masks, strict=True):
            normalized = normalize_legal_distribution(probabilities, legal)
            uniform = legal.astype(np.float64) / float(legal.sum())
            mixed.append(
                (1.0 - self.epsilon) * normalized + self.epsilon * uniform
            )
        return np.stack(mixed)


class AnchoredBudgetedProbabilityProvider:
    """Deploy current mass inside support selected by a frozen policy provider."""

    def __init__(
        self,
        current,
        support,
        *,
        threshold: float,
        bins: int,
        eagerness_alpha: float = 2.0,
    ) -> None:
        self.current = current
        self.support = support
        self.threshold = float(threshold)
        self.bins = int(bins)
        self.eagerness_alpha = float(eagerness_alpha)

    def transform_eagerness(self, value: float) -> float:
        return eagerness_ratio(value, self.eagerness_alpha)

    def __call__(self, observation, legal_mask, *, player: int, eagerness: float):
        return self.batch(
            np.asarray(observation, dtype=np.float32)[None, :],
            np.asarray(legal_mask, dtype=bool)[None, :],
            players=np.asarray([player], dtype=np.int64),
            eagerness=np.asarray([eagerness], dtype=np.float32),
        )[0]

    def batch(self, observations, legal_masks, *, players, eagerness):
        legal_masks = np.asarray(legal_masks, dtype=bool)
        transformed_eagerness = np.asarray(
            [self.transform_eagerness(value) for value in eagerness],
            dtype=np.float32,
        )
        current = self.current.batch(
            observations,
            legal_masks,
            players=players,
            eagerness=transformed_eagerness,
        )
        support = self.support.batch(
            observations,
            legal_masks,
            players=players,
            eagerness=transformed_eagerness,
        )
        return np.stack(
            [
                prepare_anchored_budgeted_distribution(
                    current_row,
                    support_row,
                    legal,
                    threshold=self.threshold,
                    bins=self.bins,
                )
                for current_row, support_row, legal in zip(
                    current, support, legal_masks, strict=True
                )
            ]
        )
