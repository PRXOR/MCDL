"""Public-belief re-solving with acting-player re-determinization.

The fixed-determinization recovered search lets both later players condition on
one sampled hidden board.  This resolver instead keeps one private truth per
root rollout, but re-samples the opponent pieces seen by every acting policy.
Actions are chosen from that information-set view and resolved on the private
truth branch.  Root candidates share the same truth and rollout random seeds.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math

import numpy as np

from ..game.env import JunqiEnv
from .base import Agent
from .belief_search import RecoveredBeliefSearchAgent
from .recovered_search import RecoveredSearchAgent

LeafValueBatchFn = Callable[[Sequence[JunqiEnv], int], np.ndarray]
RootRegretPriorFn = Callable[
    [JunqiEnv, int, tuple[int, ...], int], np.ndarray
]


@dataclass(frozen=True)
class CFRInformationSetInput:
    """Observation-only input for a learned Deep-CFR regret prior."""

    information_set: bytes
    player: int
    player_role: int
    depth: int
    observation: np.ndarray
    legal_mask: np.ndarray
    actions: tuple[int, ...]
    is_root: bool


InformationRegretPriorBatchFn = Callable[
    [Sequence[CFRInformationSetInput]], Sequence[np.ndarray]
]


@dataclass(frozen=True)
class PublicBeliefBranch:
    sample_index: int
    candidate_index: int
    action: int
    env: JunqiEnv


class RecoveredBeliefLeafEvaluator:
    """Non-leaky recovered static values averaged over actor beliefs."""

    def __init__(
        self,
        *,
        samples: int = 3,
        normalization_scale: float = 3000.0,
        seed: int | None = None,
    ) -> None:
        if samples <= 0 or normalization_scale <= 0.0:
            raise ValueError("leaf belief samples and normalization must be positive")
        self.samples = int(samples)
        self.normalization_scale = float(normalization_scale)
        self._sampler = RecoveredBeliefSearchAgent(
            depth=1,
            top_k=1,
            samples=1,
            min_agreement=0.0,
            min_margin=-1.0,
            time_limit_ms=0,
            tt_size=0,
            seed=seed,
        )
        self._evaluator = RecoveredSearchAgent(
            depth=1,
            top_k=1,
            time_limit_ms=0,
            tt_size=0,
            tie_break="first",
            seed=None if seed is None else seed + 1,
        )

    def __call__(self, envs: Sequence[JunqiEnv], root_player: int) -> np.ndarray:
        values = np.empty(len(envs), dtype=np.float32)
        for index, env in enumerate(envs):
            actor = env.current_player
            samples = []
            for _ in range(self.samples):
                actor_view = self._sampler.sample_information_state(env, actor)
                score = self._evaluator.evaluate(actor_view, actor)
                samples.append(float(np.tanh(score / self.normalization_scale)))
            actor_value = float(np.mean(samples))
            values[index] = actor_value if actor == root_player else -actor_value
        return values


class PublicBeliefResolverAgent(Agent):
    """Depth-limited recovered re-solving over acting-player information sets."""

    def __init__(
        self,
        leaf_value_batch_fn: LeafValueBatchFn,
        *,
        rollout_horizon: int = 4,
        root_samples: int = 3,
        candidate_top_k: int = 4,
        candidate_samples: int = 3,
        search_depth: int = 1,
        search_top_k: int = 4,
        seed: int | None = None,
    ) -> None:
        if rollout_horizon < 1:
            raise ValueError("rollout_horizon must be positive")
        if root_samples < 1 or candidate_samples < 1:
            raise ValueError("belief sample counts must be positive")
        if candidate_top_k < 1 or search_top_k < 1 or search_depth < 1:
            raise ValueError("search dimensions must be positive")
        self.leaf_value_batch_fn = leaf_value_batch_fn
        self.rollout_horizon = int(rollout_horizon)
        self.root_samples = int(root_samples)
        self.candidate_top_k = int(candidate_top_k)
        self.candidate_samples = int(candidate_samples)
        self.search_depth = int(search_depth)
        self.search_top_k = int(search_top_k)
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._candidate_agent = RecoveredBeliefSearchAgent(
            depth=search_depth,
            top_k=search_top_k,
            samples=candidate_samples,
            min_agreement=0.0,
            min_margin=-1.0,
            time_limit_ms=0,
            tt_size=50_000,
            seed=None if seed is None else seed + 1,
        )
        self._rollout_search = RecoveredSearchAgent(
            depth=search_depth,
            top_k=search_top_k,
            time_limit_ms=0,
            tt_size=50_000,
            tie_break="first",
            seed=None if seed is None else seed + 2,
        )
        self.last_search_info: dict[str, float | int] = {
            "candidates": 0,
            "root_samples": 0,
            "terminal_leaves": 0,
            "best_stderr": 0.0,
            "agreement": 0.0,
        }

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)

    def _new_sampler(self, seed: int) -> RecoveredBeliefSearchAgent:
        return RecoveredBeliefSearchAgent(
            depth=1,
            top_k=1,
            samples=1,
            min_agreement=0.0,
            min_margin=-1.0,
            time_limit_ms=0,
            tt_size=0,
            seed=seed,
        )

    def _candidate_actions(self, env: JunqiEnv, player: int) -> list[int]:
        ranked = self._candidate_agent.rank_actions(
            env, player, limit=self.candidate_top_k
        )
        if not ranked:
            ranked = self._candidate_agent._last_unfiltered_ranked[
                : self.candidate_top_k
            ]
        actions = list(dict.fromkeys(int(action) for _score, action in ranked))
        legal = env.legal_actions(player)
        legal_set = set(legal)
        actions = [action for action in actions if action in legal_set]
        if not actions:
            actions = legal[: self.candidate_top_k]
        return actions

    def _rollout_branch(
        self,
        truth: JunqiEnv,
        root_action: int,
        *,
        rollout_seed: int,
    ) -> JunqiEnv:
        branch = truth.clone()
        branch.step(root_action)
        sampler = self._new_sampler(rollout_seed)
        for _ in range(1, self.rollout_horizon):
            if branch.done:
                break
            actor = branch.current_player
            actor_view = sampler.sample_information_state(branch, actor)
            ranked = self._rollout_search.rank_actions(
                actor_view, actor, limit=1
            )
            if ranked:
                action = int(ranked[0][1])
            else:
                legal = actor_view.legal_actions(actor)
                if not legal:
                    break
                action = int(legal[0])
            if action not in branch.legal_actions(actor):
                raise RuntimeError(
                    "information-set rollout produced an action illegal in the truth branch"
                )
            branch.step(action)
        return branch

    def sample_candidate_branches(
        self, env: JunqiEnv, player: int
    ) -> tuple[list[int], list[PublicBeliefBranch]]:
        """Sample the exact common-truth candidate branches used by re-solving."""
        if env.current_player != player:
            raise ValueError("public-belief resolver requires the acting player")
        candidates = self._candidate_actions(env, player)
        branches: list[PublicBeliefBranch] = []
        for sample in range(self.root_samples):
            root_seed = int(self._rng.integers(0, np.iinfo(np.int32).max))
            rollout_seed = int(self._rng.integers(0, np.iinfo(np.int32).max))
            truth = self._new_sampler(root_seed).sample_information_state(
                env, player
            )
            for column, action in enumerate(candidates):
                branches.append(
                    PublicBeliefBranch(
                        sample_index=sample,
                        candidate_index=column,
                        action=action,
                        env=self._rollout_branch(
                            truth, action, rollout_seed=rollout_seed
                        ),
                    )
                )
        return candidates, branches

    def rank_actions(
        self, env: JunqiEnv, player: int, *, limit: int | None = None
    ) -> list[tuple[float, int]]:
        candidates, sampled_branches = self.sample_candidate_branches(env, player)
        if not candidates:
            return []

        branches: list[JunqiEnv] = []
        branch_columns: list[int] = []
        values = np.full(
            (self.root_samples, len(candidates)), np.nan, dtype=np.float64
        )
        terminal_leaves = 0
        for sampled in sampled_branches:
            branch = sampled.env
            sample = sampled.sample_index
            column = sampled.candidate_index
            if branch.done:
                terminal_leaves += 1
                if branch.winner is None:
                    values[sample, column] = 0.0
                else:
                    values[sample, column] = (
                        1.0 if branch.winner == player else -1.0
                    )
            else:
                branches.append(branch)
                branch_columns.append(sample * len(candidates) + column)

        if branches:
            leaf_values = np.asarray(
                self.leaf_value_batch_fn(branches, player), dtype=np.float64
            )
            if leaf_values.shape != (len(branches),):
                raise ValueError("leaf value batch has the wrong shape")
            if not np.all(np.isfinite(leaf_values)):
                raise ValueError("leaf values must be finite")
            flat = values.reshape(-1)
            flat[np.asarray(branch_columns, dtype=np.int64)] = np.clip(
                leaf_values, -1.0, 1.0
            )
        if np.any(~np.isfinite(values)):
            raise RuntimeError("public-belief resolver left an unevaluated branch")

        means = values.mean(axis=0)
        stderrs = values.std(axis=0, ddof=0) / math.sqrt(self.root_samples)
        order = np.argsort(-means, kind="stable")
        ranked = [(float(means[index]), candidates[int(index)]) for index in order]
        sample_winners = np.argmax(values, axis=1)
        best_column = int(order[0])
        agreement = float(np.mean(sample_winners == best_column))
        self.last_search_info = {
            "candidates": len(candidates),
            "root_samples": self.root_samples,
            "terminal_leaves": terminal_leaves,
            "best_stderr": float(stderrs[best_column]),
            "agreement": agreement,
            "distinct_sample_winners": len(Counter(sample_winners.tolist())),
        }
        if limit is not None and limit > 0:
            ranked = ranked[:limit]
        return ranked

    def act(self, env: JunqiEnv, player: int) -> int:
        ranked = self.rank_actions(env, player, limit=1)
        if ranked:
            return int(ranked[0][1])
        legal = env.legal_actions(player)
        if not legal:
            raise RuntimeError("PublicBeliefResolverAgent: no legal actions")
        return int(legal[0])


@dataclass
class SampledCFRNode:
    """One node in a finite sampled imperfect-information subgame."""

    player: int | None
    information_set: bytes | None = None
    actions: tuple[int, ...] = ()
    children: tuple["SampledCFRNode", ...] = ()
    action_baselines: tuple[float, ...] = ()
    utility: float | None = None

    @classmethod
    def terminal(cls, utility: float) -> "SampledCFRNode":
        return cls(player=None, utility=float(utility))


@dataclass(frozen=True)
class SampledCFRRegretSample:
    information_key: tuple[int, bytes]
    actions: tuple[int, ...]
    regrets: np.ndarray
    cumulative_regrets: np.ndarray
    strategy: np.ndarray
    iteration: int
    traverser: int
    chance_sampling_reach: float
    opponent_sampling_reach: float
    external_sample_index: int = 0


@dataclass(frozen=True)
class SampledCFRStrategySample:
    information_key: tuple[int, bytes]
    actions: tuple[int, ...]
    strategy: np.ndarray
    iteration: int
    player: int
    traverser: int
    chance_sampling_reach: float
    opponent_sampling_reach: float
    external_sample_index: int = 0


@dataclass(frozen=True)
class SampledCFRSynchronousRegretSample:
    """One exact synchronous regret-table update before CFR+ clipping."""

    information_key: tuple[int, bytes]
    actions: tuple[int, ...]
    regrets: np.ndarray
    cumulative_regrets: np.ndarray
    strategy: np.ndarray
    iteration: int


@dataclass(frozen=True)
class SampledCFRResult:
    average_strategies: dict[tuple[int, bytes], np.ndarray]
    actions: dict[tuple[int, bytes], tuple[int, ...]]
    cumulative_regrets: dict[tuple[int, bytes], np.ndarray]
    external_regret_samples: tuple[SampledCFRRegretSample, ...]
    external_strategy_samples: tuple[SampledCFRStrategySample, ...]
    synchronous_regret_samples: tuple[SampledCFRSynchronousRegretSample, ...]
    information_sets: int
    decision_nodes: int
    merged_nodes: int
    mean_positive_regret: float


@dataclass(frozen=True)
class CFRInformationSetRecord:
    """Non-leaky training view of one solved sampled-CFR information set."""

    information_set: bytes
    player: int
    player_role: int
    depth: int
    move_count: int
    observation: np.ndarray
    legal_mask: np.ndarray
    actions: tuple[int, ...]
    average_strategy: np.ndarray
    cumulative_regrets: np.ndarray
    occurrences: int
    is_root: bool


@dataclass(frozen=True)
class CFRInstantaneousRegretRecord:
    information_state: CFRInformationSetRecord
    regrets: np.ndarray
    cumulative_regrets: np.ndarray
    strategy: np.ndarray
    iteration: int
    traverser: int
    chance_sampling_reach: float
    opponent_sampling_reach: float
    external_sample_index: int = 0


@dataclass(frozen=True)
class CFRStrategyRecord:
    information_state: CFRInformationSetRecord
    strategy: np.ndarray
    iteration: int
    player_role: int
    traverser: int
    chance_sampling_reach: float
    opponent_sampling_reach: float
    external_sample_index: int = 0


@dataclass
class _CFRInformationSet:
    actions: tuple[int, ...]
    regrets: np.ndarray
    strategy_sum: np.ndarray


def solve_sampled_cfr(
    roots: Sequence[SampledCFRNode],
    *,
    iterations: int,
    chance_probabilities: np.ndarray | None = None,
    external_sampling_rng: np.random.Generator | None = None,
    use_action_baselines: bool = False,
    external_sampling_repeats: int = 1,
    external_enumerate_chance: bool = False,
    initial_regrets: Mapping[tuple[int, bytes], np.ndarray] | None = None,
    synchronous_regret_iterations: Sequence[int] | None = None,
) -> SampledCFRResult:
    """Run synchronous CFR+ on sampled chance roots with shared information sets."""
    if not roots or iterations <= 0:
        raise ValueError("sampled CFR needs roots and positive iterations")
    if external_sampling_repeats <= 0:
        raise ValueError("external sampling repeats must be positive")
    chance = (
        np.full(len(roots), 1.0 / len(roots), dtype=np.float64)
        if chance_probabilities is None
        else np.asarray(chance_probabilities, dtype=np.float64)
    )
    if chance.shape != (len(roots),) or np.any(chance < 0.0):
        raise ValueError("sampled CFR chance probabilities have the wrong shape")
    if not np.isclose(chance.sum(), 1.0) or not np.all(np.isfinite(chance)):
        raise ValueError("sampled CFR chance probabilities must sum to one")

    information_sets: dict[tuple[int, bytes], _CFRInformationSet] = {}
    external_regret_samples: list[SampledCFRRegretSample] = []
    external_strategy_samples: list[SampledCFRStrategySample] = []
    synchronous_regret_samples: list[SampledCFRSynchronousRegretSample] = []
    decision_nodes = 0
    synchronous_iterations = frozenset(
        int(value) for value in (synchronous_regret_iterations or ())
    )
    if any(value < 1 or value > iterations for value in synchronous_iterations):
        raise ValueError("synchronous regret iterations are outside the solve horizon")

    def register(node: SampledCFRNode) -> None:
        nonlocal decision_nodes
        if node.player is None:
            if node.utility is None or not math.isfinite(float(node.utility)):
                raise ValueError("sampled CFR terminal utility must be finite")
            if (
                node.children
                or node.actions
                or node.action_baselines
                or node.information_set is not None
            ):
                raise ValueError("sampled CFR terminal node has decision fields")
            return
        if node.player not in (0, 1) or node.information_set is None:
            raise ValueError("sampled CFR decision node is malformed")
        if not node.actions or len(node.actions) != len(node.children):
            raise ValueError("sampled CFR actions and children do not match")
        if len(set(node.actions)) != len(node.actions):
            raise ValueError("sampled CFR node contains duplicate actions")
        if node.action_baselines and (
            len(node.action_baselines) != len(node.actions)
            or not np.all(np.isfinite(node.action_baselines))
        ):
            raise ValueError("sampled CFR action baselines are invalid")
        decision_nodes += 1
        key = (int(node.player), node.information_set)
        existing = information_sets.get(key)
        if existing is None:
            information_sets[key] = _CFRInformationSet(
                actions=node.actions,
                regrets=np.zeros(len(node.actions), dtype=np.float64),
                strategy_sum=np.zeros(len(node.actions), dtype=np.float64),
            )
        elif existing.actions != node.actions:
            raise ValueError("one sampled CFR information set has inconsistent actions")
        for child in node.children:
            register(child)

    for root in roots:
        register(root)
    if initial_regrets is not None:
        for key, values in initial_regrets.items():
            if key not in information_sets:
                raise ValueError("sampled CFR initial regret key is unknown")
            initial = np.asarray(values, dtype=np.float64)
            expected_shape = information_sets[key].regrets.shape
            if (
                initial.shape != expected_shape
                or not np.all(np.isfinite(initial))
                or np.any(initial < 0.0)
            ):
                raise ValueError("sampled CFR initial regrets are invalid")
            information_sets[key].regrets[:] = initial

    def regret_matching(regrets: np.ndarray) -> np.ndarray:
        positive = np.maximum(regrets, 0.0)
        total = float(positive.sum())
        if total <= 1.0e-12:
            return np.full(len(regrets), 1.0 / len(regrets), dtype=np.float64)
        return positive / total

    for iteration in range(iterations):
        strategies = {
            key: regret_matching(info.regrets)
            for key, info in information_sets.items()
        }
        regret_delta = {
            key: np.zeros_like(info.regrets)
            for key, info in information_sets.items()
        }
        strategy_delta = {
            key: np.zeros_like(info.strategy_sum)
            for key, info in information_sets.items()
        }

        def traverse(
            node: SampledCFRNode,
            reach0: float,
            reach1: float,
            chance_reach: float,
        ) -> float:
            if node.player is None:
                assert node.utility is not None
                return float(node.utility)
            assert node.information_set is not None
            key = (int(node.player), node.information_set)
            strategy = strategies[key]
            child_values = np.empty(len(node.children), dtype=np.float64)
            for index, child in enumerate(node.children):
                child_values[index] = traverse(
                    child,
                    reach0 * (strategy[index] if node.player == 0 else 1.0),
                    reach1 * (strategy[index] if node.player == 1 else 1.0),
                    chance_reach,
                )
            node_value = float(strategy @ child_values)
            if node.player == 0:
                regret_delta[key] += chance_reach * reach1 * (
                    child_values - node_value
                )
                strategy_delta[key] += chance_reach * reach0 * strategy
            else:
                regret_delta[key] += chance_reach * reach0 * (
                    node_value - child_values
                )
                strategy_delta[key] += chance_reach * reach1 * strategy
            return node_value

        for root, probability in zip(roots, chance, strict=True):
            traverse(root, 1.0, 1.0, float(probability))
        if iteration + 1 in synchronous_iterations:
            for key, info in information_sets.items():
                synchronous_regret_samples.append(
                    SampledCFRSynchronousRegretSample(
                        information_key=key,
                        actions=info.actions,
                        regrets=regret_delta[key].copy(),
                        cumulative_regrets=info.regrets.copy(),
                        strategy=strategies[key].copy(),
                        iteration=iteration + 1,
                    )
                )
        if external_sampling_rng is not None:
            for traverser in (0, 1):
                for external_sample_index in range(external_sampling_repeats):
                    root_indices = (
                        range(len(roots))
                        if external_enumerate_chance
                        else (
                            int(
                                external_sampling_rng.choice(
                                    len(roots), p=chance
                                )
                            ),
                        )
                    )
                    root_regret_samples: list[SampledCFRRegretSample] = []
                    root_information_key = (
                        None
                        if traverser != 0
                        else (0, roots[0].information_set)
                    )

                    for root_index in root_indices:
                        local_regret_samples: list[SampledCFRRegretSample] = []

                        def external_traverse(
                            node: SampledCFRNode,
                            opponent_sampling_reach: float,
                        ) -> float:
                            if node.player is None:
                                assert node.utility is not None
                                return float(node.utility)
                            assert node.information_set is not None
                            key = (int(node.player), node.information_set)
                            strategy = strategies[key]
                            if node.player != traverser:
                                external_strategy_samples.append(
                                    SampledCFRStrategySample(
                                        information_key=key,
                                        actions=node.actions,
                                        strategy=strategy.copy(),
                                        iteration=iteration + 1,
                                        player=int(node.player),
                                        traverser=traverser,
                                        chance_sampling_reach=float(
                                            chance[root_index]
                                        ),
                                        opponent_sampling_reach=float(
                                            opponent_sampling_reach
                                        ),
                                        external_sample_index=external_sample_index,
                                    )
                                )
                                action_index = int(
                                    external_sampling_rng.choice(
                                        len(node.children), p=strategy
                                    )
                                )
                                sampled_value = external_traverse(
                                    node.children[action_index],
                                    opponent_sampling_reach
                                    * float(strategy[action_index]),
                                )
                                if use_action_baselines and node.action_baselines:
                                    baselines = np.asarray(
                                        node.action_baselines, dtype=np.float64
                                    )
                                    return float(
                                        strategy @ baselines
                                        + sampled_value
                                        - baselines[action_index]
                                    )
                                return sampled_value
                            child_values = np.asarray(
                                [
                                    external_traverse(
                                        child, opponent_sampling_reach
                                    )
                                    for child in node.children
                                ],
                                dtype=np.float64,
                            )
                            node_value = float(strategy @ child_values)
                            regrets = (
                                child_values - node_value
                                if traverser == 0
                                else node_value - child_values
                            )
                            local_regret_samples.append(
                                SampledCFRRegretSample(
                                    information_key=key,
                                    actions=node.actions,
                                    regrets=regrets.copy(),
                                    cumulative_regrets=information_sets[
                                        key
                                    ].regrets.copy(),
                                    strategy=strategy.copy(),
                                    iteration=iteration + 1,
                                    traverser=traverser,
                                    chance_sampling_reach=float(
                                        chance[root_index]
                                    ),
                                    opponent_sampling_reach=float(
                                        opponent_sampling_reach
                                    ),
                                    external_sample_index=external_sample_index,
                                )
                            )
                            return node_value

                        external_traverse(roots[root_index], 1.0)
                        if external_enumerate_chance and root_information_key is not None:
                            matching = [
                                sample
                                for sample in local_regret_samples
                                if sample.information_key == root_information_key
                            ]
                            if len(matching) != 1:
                                raise RuntimeError(
                                    "chance enumeration did not find one root regret"
                                )
                            root_regret_samples.append(matching[0])
                            local_regret_samples = [
                                sample
                                for sample in local_regret_samples
                                if sample.information_key != root_information_key
                            ]
                        external_regret_samples.extend(local_regret_samples)

                    if external_enumerate_chance and root_regret_samples:
                        reference = root_regret_samples[0]
                        if len(root_regret_samples) != len(roots):
                            raise RuntimeError(
                                "chance enumeration missed a sampled root"
                            )
                        if any(
                            sample.actions != reference.actions
                            or not np.array_equal(sample.strategy, reference.strategy)
                            for sample in root_regret_samples[1:]
                        ):
                            raise RuntimeError(
                                "chance-enumerated root information sets differ"
                            )
                        aggregated_regrets = sum(
                            float(chance[index]) * sample.regrets
                            for index, sample in enumerate(root_regret_samples)
                        )
                        external_regret_samples.append(
                            SampledCFRRegretSample(
                                information_key=reference.information_key,
                                actions=reference.actions,
                                regrets=np.asarray(
                                    aggregated_regrets, dtype=np.float64
                                ),
                                cumulative_regrets=reference.cumulative_regrets,
                                strategy=reference.strategy,
                                iteration=iteration + 1,
                                traverser=traverser,
                                chance_sampling_reach=1.0,
                                opponent_sampling_reach=1.0,
                                external_sample_index=external_sample_index,
                            )
                        )
        for key, info in information_sets.items():
            info.regrets[:] = np.maximum(info.regrets + regret_delta[key], 0.0)
            info.strategy_sum += strategy_delta[key]

    average_strategies = {}
    action_map = {}
    positive_regrets = []
    for key, info in information_sets.items():
        total = float(info.strategy_sum.sum())
        average_strategies[key] = (
            info.strategy_sum / total
            if total > 1.0e-12
            else regret_matching(info.regrets)
        )
        action_map[key] = info.actions
        positive_regrets.extend(np.maximum(info.regrets, 0.0).tolist())
    return SampledCFRResult(
        average_strategies=average_strategies,
        actions=action_map,
        cumulative_regrets={
            key: info.regrets.copy() for key, info in information_sets.items()
        },
        external_regret_samples=tuple(external_regret_samples),
        external_strategy_samples=tuple(external_strategy_samples),
        synchronous_regret_samples=tuple(synchronous_regret_samples),
        information_sets=len(information_sets),
        decision_nodes=decision_nodes,
        merged_nodes=decision_nodes - len(information_sets),
        mean_positive_regret=float(np.mean(positive_regrets)),
    )


def sampled_cfr_root_action_values(
    roots: Sequence[SampledCFRNode],
    result: SampledCFRResult,
    *,
    chance_probabilities: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate root actions under the solved average continuation strategies."""
    if not roots:
        raise ValueError("root action evaluation needs sampled roots")
    chance = (
        np.full(len(roots), 1.0 / len(roots), dtype=np.float64)
        if chance_probabilities is None
        else np.asarray(chance_probabilities, dtype=np.float64)
    )
    if (
        chance.shape != (len(roots),)
        or np.any(chance < 0.0)
        or not np.all(np.isfinite(chance))
        or not np.isclose(chance.sum(), 1.0)
    ):
        raise ValueError("root action chance probabilities are invalid")
    first = roots[0]
    if first.player is None or first.information_set is None:
        raise ValueError("sampled CFR root must be a decision node")
    root_key = (int(first.player), first.information_set)
    root_actions = result.actions[root_key]
    if any(
        root.player != first.player
        or root.information_set != first.information_set
        or root.actions != root_actions
        for root in roots
    ):
        raise ValueError("sampled CFR roots do not share one information set")

    def evaluate(node: SampledCFRNode) -> float:
        if node.player is None:
            if node.utility is None:
                raise ValueError("sampled CFR terminal utility is missing")
            return float(node.utility)
        if node.information_set is None:
            raise ValueError("sampled CFR decision information set is missing")
        key = (int(node.player), node.information_set)
        strategy = result.average_strategies[key]
        child_values = np.asarray(
            [evaluate(child) for child in node.children], dtype=np.float64
        )
        return float(strategy @ child_values)

    sample_values = np.asarray(
        [
            [evaluate(child) for child in root.children]
            for root in roots
        ],
        dtype=np.float64,
    )
    return chance @ sample_values


class PublicBeliefCFRResolverAgent(Agent):
    """Depth-limited public-belief subgame solving with information-set CFR+."""

    def __init__(
        self,
        leaf_value_batch_fn: LeafValueBatchFn,
        *,
        rollout_horizon: int = 2,
        root_samples: int = 3,
        root_top_k: int = 4,
        action_top_k: int = 3,
        candidate_samples: int = 3,
        search_depth: int = 1,
        search_top_k: int = 4,
        cfr_iterations: int = 64,
        candidate_ranker: Agent | None = None,
        candidate_ranker_at_root: bool = True,
        root_candidate_ranker: Agent | None = None,
        root_regret_prior: RootRegretPriorFn | None = None,
        information_regret_prior_batch_fn: InformationRegretPriorBatchFn
        | None = None,
        action_baseline_batch_fn: LeafValueBatchFn | None = None,
        collect_external_regrets: bool = False,
        external_sampling_repeats: int = 1,
        external_enumerate_chance: bool = False,
        collect_synchronous_regrets: bool = False,
        seed: int | None = None,
    ) -> None:
        if (
            rollout_horizon < 1
            or root_samples < 1
            or cfr_iterations < 1
            or external_sampling_repeats < 1
        ):
            raise ValueError("public-belief CFR dimensions must be positive")
        if min(root_top_k, action_top_k, candidate_samples, search_depth, search_top_k) < 1:
            raise ValueError("public-belief CFR search dimensions must be positive")
        if root_regret_prior is not None and information_regret_prior_batch_fn is not None:
            raise ValueError(
                "root and information-set regret priors are mutually exclusive"
            )
        self.leaf_value_batch_fn = leaf_value_batch_fn
        self.rollout_horizon = int(rollout_horizon)
        self.root_samples = int(root_samples)
        self.root_top_k = int(root_top_k)
        self.action_top_k = int(action_top_k)
        self.candidate_samples = int(candidate_samples)
        self.search_depth = int(search_depth)
        self.search_top_k = int(search_top_k)
        self.cfr_iterations = int(cfr_iterations)
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._external_regret_rng = np.random.default_rng(
            None if seed is None else seed + 10_007
        )
        self.collect_external_regrets = bool(collect_external_regrets)
        self.external_sampling_repeats = int(external_sampling_repeats)
        self.external_enumerate_chance = bool(external_enumerate_chance)
        self.collect_synchronous_regrets = bool(collect_synchronous_regrets)
        self._candidate_agent = RecoveredBeliefSearchAgent(
            depth=search_depth,
            top_k=search_top_k,
            samples=candidate_samples,
            min_agreement=0.0,
            min_margin=-1.0,
            time_limit_ms=0,
            tt_size=50_000,
            seed=None if seed is None else seed + 1,
        )
        self._candidate_ranker = candidate_ranker
        self._candidate_ranker_at_root = bool(candidate_ranker_at_root)
        self._root_candidate_ranker = root_candidate_ranker
        self._root_regret_prior = root_regret_prior
        self._information_regret_prior_batch_fn = (
            information_regret_prior_batch_fn
        )
        self._action_baseline_batch_fn = action_baseline_batch_fn
        self.last_search_info: dict[str, float | int] = {
            "candidates": 0,
            "root_samples": 0,
            "information_sets": 0,
            "decision_nodes": 0,
            "merged_nodes": 0,
            "leaf_nodes": 0,
            "terminal_leaves": 0,
            "root_entropy": 0.0,
            "mean_positive_regret": 0.0,
            "action_baseline_nodes": 0,
        }
        self.last_root_strategy: dict[int, float] = {}
        self.last_root_action_values: dict[int, float] = {}
        self.last_root_advantages: dict[int, float] = {}
        self.last_root_regrets: dict[int, float] = {}
        self.last_information_sets: list[CFRInformationSetRecord] = []
        self.last_external_regret_samples: list[
            CFRInstantaneousRegretRecord
        ] = []
        self.last_external_strategy_samples: list[CFRStrategyRecord] = []
        self.last_synchronous_regret_samples: list[
            CFRInstantaneousRegretRecord
        ] = []

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._external_regret_rng = np.random.default_rng(
            None if self._seed is None else self._seed + 10_007
        )
        self.last_information_sets = []
        self.last_external_regret_samples = []
        self.last_external_strategy_samples = []
        self.last_synchronous_regret_samples = []

    def _new_sampler(self, seed: int) -> RecoveredBeliefSearchAgent:
        return RecoveredBeliefSearchAgent(
            depth=1,
            top_k=1,
            samples=1,
            min_agreement=0.0,
            min_margin=-1.0,
            time_limit_ms=0,
            tt_size=0,
            seed=seed,
        )

    @staticmethod
    def _information_set_key(
        env: JunqiEnv, actor: int, root_player: int
    ) -> bytes:
        observation = np.ascontiguousarray(env.observe(actor), dtype=np.float32)
        legal = np.ascontiguousarray(env.legal_mask(actor), dtype=np.uint8)
        digest = hashlib.blake2b(digest_size=20)
        digest.update(bytes([0 if actor == root_player else 1]))
        digest.update(observation.tobytes())
        digest.update(legal.tobytes())
        return digest.digest()

    def _actions_for_information_set(
        self,
        env: JunqiEnv,
        actor: int,
        key: bytes,
        *,
        at_root: bool,
        cache: dict[tuple[bytes, bool], tuple[int, ...]],
    ) -> tuple[int, ...]:
        cache_key = (key, at_root)
        if cache_key in cache:
            return cache[cache_key]
        limit = self.root_top_k if at_root else self.action_top_k
        selected_ranker = (
            self._root_candidate_ranker
            if at_root and self._root_candidate_ranker is not None
            else self._candidate_ranker
        )
        use_candidate_ranker = selected_ranker is not None and (
            at_root and self._root_candidate_ranker is not None
            or self._candidate_ranker_at_root
            or not at_root
        )
        ranking_agent = selected_ranker if use_candidate_ranker else self._candidate_agent
        assert ranking_agent is not None
        ranked = ranking_agent.rank_actions(env, actor, limit=limit)
        if not ranked and not use_candidate_ranker:
            ranked = self._candidate_agent._last_unfiltered_ranked[:limit]
        legal = env.legal_actions(actor)
        legal_set = set(legal)
        actions = tuple(
            dict.fromkeys(
                int(action)
                for _score, action in ranked
                if int(action) in legal_set
            )
        )
        if not actions:
            actions = tuple(int(action) for action in legal[:limit])
        if not actions:
            raise RuntimeError("public-belief CFR information set has no legal action")
        cache[cache_key] = actions
        return actions

    def _build_tree(
        self,
        env: JunqiEnv,
        root_player: int,
        depth: int,
        *,
        action_cache: dict[tuple[bytes, bool], tuple[int, ...]],
        leaf_records: list[tuple[SampledCFRNode, JunqiEnv]],
        action_baseline_records: list[
            tuple[SampledCFRNode, int, JunqiEnv, np.ndarray]
        ],
        action_baseline_nodes: list[tuple[SampledCFRNode, np.ndarray]],
        information_states: dict[tuple[int, bytes], tuple[JunqiEnv, int, int]],
        information_occurrences: Counter,
        counters: dict[str, int],
    ) -> SampledCFRNode:
        if env.done:
            counters["terminal_leaves"] += 1
            utility = (
                0.0
                if env.winner is None
                else (1.0 if env.winner == root_player else -1.0)
            )
            return SampledCFRNode.terminal(utility)
        if depth >= self.rollout_horizon:
            counters["leaf_nodes"] += 1
            node = SampledCFRNode.terminal(0.0)
            leaf_records.append((node, env.clone()))
            return node

        actor = env.current_player
        key = self._information_set_key(env, actor, root_player)
        player_role = 0 if actor == root_player else 1
        result_key = (player_role, key)
        information_occurrences[result_key] += 1
        if result_key not in information_states:
            information_states[result_key] = (env.clone(), actor, depth)
        actions = self._actions_for_information_set(
            env,
            actor,
            key,
            at_root=(depth == 0),
            cache=action_cache,
        )
        children = []
        child_envs = []
        for action in actions:
            child = env.clone()
            if action not in child.legal_actions(actor):
                raise RuntimeError("public-belief CFR cached an illegal information-set action")
            child.step(action)
            child_envs.append(child)
            children.append(
                self._build_tree(
                    child,
                    root_player,
                    depth + 1,
                    action_cache=action_cache,
                    leaf_records=leaf_records,
                    action_baseline_records=action_baseline_records,
                    action_baseline_nodes=action_baseline_nodes,
                    information_states=information_states,
                    information_occurrences=information_occurrences,
                    counters=counters,
                )
            )
        node = SampledCFRNode(
            player=player_role,
            information_set=key,
            actions=actions,
            children=tuple(children),
        )
        if self._action_baseline_batch_fn is not None:
            baselines = np.empty(len(actions), dtype=np.float64)
            for index, child_env in enumerate(child_envs):
                if child_env.done:
                    baselines[index] = (
                        0.0
                        if child_env.winner is None
                        else (1.0 if child_env.winner == root_player else -1.0)
                    )
                else:
                    baselines[index] = np.nan
                    action_baseline_records.append(
                        (node, index, child_env.clone(), baselines)
                    )
            action_baseline_nodes.append((node, baselines))
        return node

    def _solve(
        self, env: JunqiEnv, player: int
    ) -> tuple[tuple[int, ...], np.ndarray]:
        if env.current_player != player:
            raise ValueError("public-belief CFR resolver requires the acting player")
        action_cache: dict[tuple[bytes, bool], tuple[int, ...]] = {}
        leaf_records: list[tuple[SampledCFRNode, JunqiEnv]] = []
        action_baseline_records: list[
            tuple[SampledCFRNode, int, JunqiEnv, np.ndarray]
        ] = []
        action_baseline_nodes: list[tuple[SampledCFRNode, np.ndarray]] = []
        information_states: dict[
            tuple[int, bytes], tuple[JunqiEnv, int, int]
        ] = {}
        information_occurrences: Counter = Counter()
        counters = {"leaf_nodes": 0, "terminal_leaves": 0}
        roots = []
        for _sample in range(self.root_samples):
            root_seed = int(self._rng.integers(0, np.iinfo(np.int32).max))
            truth = self._new_sampler(root_seed).sample_information_state(env, player)
            roots.append(
                self._build_tree(
                    truth,
                    player,
                    0,
                    action_cache=action_cache,
                    leaf_records=leaf_records,
                    action_baseline_records=action_baseline_records,
                    action_baseline_nodes=action_baseline_nodes,
                    information_states=information_states,
                    information_occurrences=information_occurrences,
                    counters=counters,
                )
            )
        if leaf_records:
            leaf_values = np.asarray(
                self.leaf_value_batch_fn(
                    [leaf_env for _node, leaf_env in leaf_records], player
                ),
                dtype=np.float64,
            )
            if leaf_values.shape != (len(leaf_records),) or not np.all(
                np.isfinite(leaf_values)
            ):
                raise ValueError("public-belief CFR leaf evaluator returned invalid values")
            for (node, _leaf_env), value in zip(
                leaf_records, leaf_values, strict=True
            ):
                node.utility = float(np.clip(value, -1.0, 1.0))

        if action_baseline_records:
            baseline_values = np.asarray(
                self._action_baseline_batch_fn(
                    [record[2] for record in action_baseline_records], player
                ),
                dtype=np.float64,
            )
            if baseline_values.shape != (len(action_baseline_records),) or not np.all(
                np.isfinite(baseline_values)
            ):
                raise ValueError(
                    "public-belief CFR action baseline evaluator returned invalid values"
                )
            for (_node, index, _env, buffer), value in zip(
                action_baseline_records, baseline_values, strict=True
            ):
                buffer[index] = float(np.clip(value, -1.0, 1.0))
        for node, baselines in action_baseline_nodes:
            if not np.all(np.isfinite(baselines)):
                raise RuntimeError("public-belief CFR left an action baseline unset")
            node.action_baselines = tuple(float(value) for value in baselines)

        root = roots[0]
        assert root.information_set is not None
        root_key = (0, root.information_set)
        if any(
            other.information_set != root.information_set
            or other.actions != root.actions
            for other in roots[1:]
        ):
            raise RuntimeError("public-belief CFR root samples did not share an information set")
        root_initial_regrets = None
        initial_regrets = None
        if self._root_regret_prior is not None:
            root_initial_regrets = np.asarray(
                self._root_regret_prior(
                    env,
                    player,
                    root.actions,
                    self.cfr_iterations,
                ),
                dtype=np.float64,
            )
            initial_regrets = {root_key: root_initial_regrets}
        elif self._information_regret_prior_batch_fn is not None:
            prior_inputs = []
            prior_keys = []
            for result_key, (representative, actor, depth) in information_states.items():
                role, information_set = result_key
                actions = action_cache[(information_set, depth == 0)]
                observation = representative.observe(actor).astype(
                    np.float32, copy=True
                )
                legal_mask = representative.legal_mask(actor).astype(
                    np.float32, copy=True
                )
                observation.setflags(write=False)
                legal_mask.setflags(write=False)
                prior_inputs.append(
                    CFRInformationSetInput(
                        information_set=information_set,
                        player=int(actor),
                        player_role=int(role),
                        depth=int(depth),
                        observation=observation,
                        legal_mask=legal_mask,
                        actions=actions,
                        is_root=(result_key == root_key),
                    )
                )
                prior_keys.append(result_key)
            prior_values = tuple(
                self._information_regret_prior_batch_fn(tuple(prior_inputs))
            )
            if len(prior_values) != len(prior_inputs):
                raise ValueError(
                    "information-set regret prior returned the wrong row count"
                )
            initial_regrets = {
                key: np.asarray(values, dtype=np.float64)
                for key, values in zip(prior_keys, prior_values, strict=True)
            }
            root_initial_regrets = initial_regrets[root_key]
        result = solve_sampled_cfr(
            roots,
            iterations=self.cfr_iterations,
            external_sampling_rng=(
                self._external_regret_rng
                if self.collect_external_regrets
                else None
            ),
            use_action_baselines=self._action_baseline_batch_fn is not None,
            external_sampling_repeats=self.external_sampling_repeats,
            external_enumerate_chance=self.external_enumerate_chance,
            initial_regrets=initial_regrets,
            synchronous_regret_iterations=(
                (1,) if self.collect_synchronous_regrets else None
            ),
        )
        root_actions = result.actions[root_key]
        root_strategy = result.average_strategies[root_key]
        prior_mass = (
            float(root_initial_regrets.sum())
            if root_initial_regrets is not None
            else 0.0
        )
        prior_strategy = (
            root_initial_regrets / prior_mass
            if prior_mass > 1.0e-12
            else np.full(len(root_actions), 1.0 / len(root_actions))
        )
        prior_final_kl = float(
            np.sum(
                root_strategy
                * (
                    np.log(np.maximum(root_strategy, 1.0e-12))
                    - np.log(np.maximum(prior_strategy, 1.0e-12))
                )
            )
        )
        entropy = float(
            -np.sum(
                root_strategy
                * np.log(np.maximum(root_strategy, 1.0e-12))
            )
        )
        self.last_root_strategy = {
            int(action): float(probability)
            for action, probability in zip(root_actions, root_strategy, strict=True)
        }
        root_action_values = sampled_cfr_root_action_values(roots, result)
        root_value = float(root_strategy @ root_action_values)
        root_advantages = root_action_values - root_value
        root_regrets = result.cumulative_regrets[root_key]
        self.last_information_sets = []
        for result_key, information_actions in result.actions.items():
            representative, actor, depth = information_states[result_key]
            role, information_set = result_key
            observation = representative.observe(actor).astype(np.float32, copy=True)
            legal_mask = representative.legal_mask(actor).astype(np.float32, copy=True)
            if any(not legal_mask[action] for action in information_actions):
                raise RuntimeError(
                    "sampled CFR information-set record contains an illegal action"
                )
            self.last_information_sets.append(
                CFRInformationSetRecord(
                    information_set=information_set,
                    player=int(actor),
                    player_role=int(role),
                    depth=int(depth),
                    move_count=int(representative.move_count),
                    observation=observation,
                    legal_mask=legal_mask,
                    actions=information_actions,
                    average_strategy=result.average_strategies[result_key].astype(
                        np.float32, copy=True
                    ),
                    cumulative_regrets=result.cumulative_regrets[result_key].astype(
                        np.float32, copy=True
                    ),
                    occurrences=int(information_occurrences[result_key]),
                    is_root=(result_key == root_key),
                )
            )
        if len(self.last_information_sets) != result.information_sets:
            raise RuntimeError("sampled CFR information-set reservoir is incomplete")
        if sum(record.occurrences for record in self.last_information_sets) != result.decision_nodes:
            raise RuntimeError("sampled CFR information-set occurrence count is inconsistent")
        states_by_key = {
            (record.player_role, record.information_set): record
            for record in self.last_information_sets
        }
        self.last_external_regret_samples = [
            CFRInstantaneousRegretRecord(
                information_state=states_by_key[sample.information_key],
                regrets=sample.regrets.astype(np.float32, copy=True),
                cumulative_regrets=sample.cumulative_regrets.astype(
                    np.float32, copy=True
                ),
                strategy=sample.strategy.astype(np.float32, copy=True),
                iteration=sample.iteration,
                traverser=sample.traverser,
                chance_sampling_reach=sample.chance_sampling_reach,
                opponent_sampling_reach=sample.opponent_sampling_reach,
                external_sample_index=sample.external_sample_index,
            )
            for sample in result.external_regret_samples
        ]
        self.last_external_strategy_samples = [
            CFRStrategyRecord(
                information_state=states_by_key[sample.information_key],
                strategy=sample.strategy.astype(np.float32, copy=True),
                iteration=sample.iteration,
                player_role=sample.player,
                traverser=sample.traverser,
                chance_sampling_reach=sample.chance_sampling_reach,
                opponent_sampling_reach=sample.opponent_sampling_reach,
                external_sample_index=sample.external_sample_index,
            )
            for sample in result.external_strategy_samples
        ]
        self.last_synchronous_regret_samples = [
            CFRInstantaneousRegretRecord(
                information_state=states_by_key[sample.information_key],
                regrets=sample.regrets.astype(np.float32, copy=True),
                cumulative_regrets=sample.cumulative_regrets.astype(
                    np.float32, copy=True
                ),
                strategy=sample.strategy.astype(np.float32, copy=True),
                iteration=sample.iteration,
                traverser=sample.information_key[0],
                chance_sampling_reach=float("nan"),
                opponent_sampling_reach=float("nan"),
            )
            for sample in result.synchronous_regret_samples
        ]
        self.last_root_action_values = {
            int(action): float(value)
            for action, value in zip(
                root_actions, root_action_values, strict=True
            )
        }
        self.last_root_advantages = {
            int(action): float(value)
            for action, value in zip(root_actions, root_advantages, strict=True)
        }
        self.last_root_regrets = {
            int(action): float(value)
            for action, value in zip(root_actions, root_regrets, strict=True)
        }
        self.last_search_info = {
            "candidates": len(root_actions),
            "root_samples": self.root_samples,
            "information_sets": result.information_sets,
            "decision_nodes": result.decision_nodes,
            "merged_nodes": result.merged_nodes,
            "leaf_nodes": counters["leaf_nodes"],
            "terminal_leaves": counters["terminal_leaves"],
            "root_entropy": entropy,
            "mean_positive_regret": result.mean_positive_regret,
            "action_baseline_nodes": len(action_baseline_nodes),
            "root_value": root_value,
            "root_advantage_max_abs": float(np.max(np.abs(root_advantages))),
            "root_cumulative_regret_sum": float(root_regrets.sum()),
            "root_prior_enabled": int(self._root_regret_prior is not None),
            "root_prior_mass": prior_mass,
            "root_prior_final_kl": prior_final_kl,
            "information_prior_enabled": int(
                self._information_regret_prior_batch_fn is not None
            ),
            "information_prior_sets": (
                len(initial_regrets)
                if self._information_regret_prior_batch_fn is not None
                and initial_regrets is not None
                else 0
            ),
            "external_regret_samples": len(
                self.last_external_regret_samples
            ),
            "external_strategy_samples": len(
                self.last_external_strategy_samples
            ),
            "synchronous_regret_samples": len(
                self.last_synchronous_regret_samples
            ),
        }
        return root_actions, root_strategy

    def rank_actions(
        self, env: JunqiEnv, player: int, *, limit: int | None = None
    ) -> list[tuple[float, int]]:
        actions, strategy = self._solve(env, player)
        order = np.argsort(-strategy, kind="stable")
        ranked = [(float(strategy[index]), int(actions[index])) for index in order]
        if limit is not None and limit > 0:
            ranked = ranked[:limit]
        return ranked

    def act(self, env: JunqiEnv, player: int) -> int:
        actions, strategy = self._solve(env, player)
        return int(self._rng.choice(np.asarray(actions, dtype=np.int64), p=strategy))
