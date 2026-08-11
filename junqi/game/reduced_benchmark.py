"""Exact finite-horizon benchmark for a small imperfect-information Junqi game.

The benchmark deliberately keeps the real observation, movement, combat, and
deployment contracts while restricting material and horizon enough to enumerate
the complete game tree.  It is intended as an algorithm diagnostic, not as a
claim about full-board playing strength.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import permutations, product
from typing import Any

import numpy as np

from ..agents.deployment_policy import repetition_filtered_mask
from . import encoding
from .board import Board, camp_cells, hq_cells, initial_belief_mask
from .config import GameConfig
from .env import JunqiEnv
from .pieces import Piece


REDUCED_ACTION_MODES = ("forced_contact", "forward_lateral")


@dataclass(frozen=True, slots=True)
class ReducedLayout:
    flag_cell: tuple[int, int]
    engineer_cell: tuple[int, int]
    platoon_cell: tuple[int, int]
    company_cell: tuple[int, int] | None = None


@dataclass(slots=True)
class ReducedInfoSet:
    player: int
    depth: int
    actions: tuple[int, ...]
    observation: np.ndarray
    legal_mask: np.ndarray
    eagerness: float
    node_ids: list[int]


@dataclass(frozen=True, slots=True)
class ReducedNode:
    player: int
    infoset: int
    children: tuple[int, ...]
    utility_player0: float

    @property
    def terminal(self) -> bool:
        return self.player < 0


@dataclass(frozen=True)
class ExploitabilityReport:
    profile_value_player0: float
    best_response_player0: float
    best_response_player1: float
    player0_gap: float
    player1_gap: float
    nash_conv: float
    exploitability: float

    def as_dict(self) -> dict[str, float]:
        return {
            "profile_value_player0": self.profile_value_player0,
            "best_response_player0": self.best_response_player0,
            "best_response_player1": self.best_response_player1,
            "player0_gap": self.player0_gap,
            "player1_gap": self.player1_gap,
            "nash_conv": self.nash_conv,
            "exploitability": self.exploitability,
        }


@dataclass(frozen=True)
class CFRResult:
    strategy: dict[int, np.ndarray]
    checkpoints: list[dict[str, float]]


@dataclass(frozen=True)
class CounterfactualRegretReport:
    """One exact full-tree counterfactual-regret evaluation."""

    deltas: tuple[np.ndarray, ...]
    own_reaches: np.ndarray
    profile_value_player0: float


@dataclass(frozen=True)
class ExternalSamplingReport:
    """One external-sampling traversal for a single regret-updating player."""

    traverser: int
    deltas: dict[int, np.ndarray]
    opponent_infosets: tuple[int, ...]
    sampled_profile_utility: float
    sampled_root_index: int
    visited_nodes: int
    visited_terminals: int


@dataclass(frozen=True)
class OutcomeSamplingReport:
    """One single-trajectory outcome-sampling regret estimate."""

    traverser: int
    deltas: dict[int, np.ndarray]
    visited_infosets: tuple[int, ...]
    sampled_profile_utility: float
    sampled_root_index: int
    trajectory_sampling_probability: float
    maximum_absolute_importance_weight: float
    visited_nodes: int


def _dcfr_matching_regret(
    cumulative: np.ndarray,
    previous_instantaneous: np.ndarray,
    discount: float,
    *,
    predictive: bool,
) -> np.ndarray:
    if not predictive:
        return cumulative
    return np.maximum(
        discount * cumulative + previous_instantaneous,
        0.0,
    )


def validate_reduced_config(cfg: GameConfig) -> None:
    if cfg.board_type != "junqi":
        raise ValueError("reduced exact benchmark requires board_type='junqi'")
    if cfg.belief_version < 4:
        raise ValueError("reduced exact benchmark requires belief_version >= 4")
    if cfg.shaping or cfg.draw_penalty != 0.0:
        raise ValueError("reduced exact benchmark requires terminal zero-sum rewards")
    supported = (
        {Piece.FLAG: 1, Piece.ENGINEER: 1, Piece.PLATOON: 1},
        {
            Piece.FLAG: 1,
            Piece.ENGINEER: 1,
            Piece.PLATOON: 1,
            Piece.COMPANY: 1,
        },
    )
    material = {piece: count for piece, count in cfg.pieces.items() if count}
    if material not in supported:
        raise ValueError(
            "reduced exact benchmark requires FLAG/ENGINEER/PLATOON, "
            "optionally with one COMPANY"
        )


def enumerate_reduced_layouts(cfg: GameConfig, player: int) -> list[ReducedLayout]:
    """Enumerate hidden rank swaps over two fixed frontline slots."""
    validate_reduced_config(cfg)
    if player not in (0, 1):
        raise ValueError("player must be 0 or 1")
    rows = (
        range(0, cfg.setup_rows)
        if player == 0
        else range(cfg.height - cfg.setup_rows, cfg.height)
    )
    camps = camp_cells(cfg, player)
    cells = [
        (row, col)
        for row in rows
        for col in range(cfg.width)
        if (row, col) not in camps
    ]
    flags = sorted(hq_cells(cfg, player) & set(cells))
    if not flags:
        raise ValueError("reduced board has no legal headquarters flag cell")
    front_row = cfg.setup_rows - 1 if player == 0 else cfg.height - cfg.setup_rows
    expanded_chance = cfg.pieces.get(Piece.COMPANY, 0) == 1
    mobile_cells = (
        ((front_row, 0), (front_row, cfg.width // 2), (front_row, cfg.width - 1))
        if expanded_chance
        else ((front_row, 0), (front_row, cfg.width - 1))
    )
    if any(cell not in cells for cell in mobile_cells):
        raise ValueError("reduced frontline slots are outside the setup support")
    if expanded_chance:
        return [
            ReducedLayout(flag, engineer, platoon, company)
            for flag in flags
            for engineer, platoon, company in permutations(mobile_cells)
        ]
    return [
        ReducedLayout(flag, engineer, platoon)
        for flag in flags
        for engineer, platoon in permutations(mobile_cells)
    ]


def make_reduced_initial_env(
    cfg: GameConfig,
    layout0: ReducedLayout,
    layout1: ReducedLayout,
) -> JunqiEnv:
    validate_reduced_config(cfg)
    board = Board(cfg)
    possible = initial_belief_mask(cfg)
    for player, layout in ((0, layout0), (1, layout1)):
        placements = [
            (layout.flag_cell, Piece.FLAG),
            (layout.engineer_cell, Piece.ENGINEER),
            (layout.platoon_cell, Piece.PLATOON),
        ]
        if layout.company_cell is not None:
            placements.append((layout.company_cell, Piece.COMPANY))
        for cell, piece in placements:
            row, col = cell
            if int(board.owner[row, col]) != -1:
                raise ValueError("reduced layouts overlap")
            board.owner[row, col] = player
            board.piece[row, col] = int(piece)
            board.belief_possible[row, col] = possible

    env = JunqiEnv(cfg)
    env.board = board
    env.current_player = 0
    env.move_count = 0
    env.done = False
    env.winner = None
    env.last_move = None
    env._last_shaping = (0.0, 0.0)
    env._last_repetition_count = 0
    env._public_move_history = []
    env._no_combat_count = 0
    env._position_visits = {env._position_key(): 1}
    return env


def reduced_benchmark_mask(
    env: JunqiEnv,
    player: int,
    *,
    action_mode: str = "forced_contact",
) -> np.ndarray:
    """Public forced-contact abstraction used by both training and exact play.

    Captures are mandatory.  Without a capture, ``forced_contact`` only permits
    advances, while ``forward_lateral`` also permits sideways moves.  Falling
    back to the runtime repetition mask only handles a trapped edge state.  The
    filter depends on public occupancy and coordinates, never on hidden piece
    identities.
    """
    if action_mode not in REDUCED_ACTION_MODES:
        raise ValueError(f"unknown reduced action mode: {action_mode}")
    legal = repetition_filtered_mask(env, player)
    if env.board is None:
        raise ValueError("reduced benchmark environment is not initialized")
    attacks = legal.copy()
    advances = legal.copy()
    for action in np.flatnonzero(legal):
        from_row, _from_col, to_row, to_col = encoding.action_to_coords(
            int(action), env.cfg
        )
        attacks[action] = env.board.owner[to_row, to_col] == 1 - player
        if action_mode == "forward_lateral":
            advances[action] = (
                to_row >= from_row if player == 0 else to_row <= from_row
            )
        else:
            advances[action] = (
                to_row > from_row if player == 0 else to_row < from_row
            )
    if np.any(attacks):
        return attacks
    if np.any(advances):
        return advances
    return legal


def reduced_benchmark_mask_for_mode(action_mode: str):
    """Bind an action abstraction for collectors that accept a two-arg mask."""
    if action_mode not in REDUCED_ACTION_MODES:
        raise ValueError(f"unknown reduced action mode: {action_mode}")
    return partial(reduced_benchmark_mask, action_mode=action_mode)


class ReducedJunqiTree:
    """Complete game tree with chance over both players' private deployments."""

    def __init__(
        self,
        cfg: GameConfig,
        *,
        action_mode: str = "forced_contact",
    ) -> None:
        validate_reduced_config(cfg)
        if action_mode not in REDUCED_ACTION_MODES:
            raise ValueError(f"unknown reduced action mode: {action_mode}")
        self.cfg = cfg
        self.action_mode = action_mode
        self._legal_mask_fn = reduced_benchmark_mask_for_mode(action_mode)
        self.nodes: list[ReducedNode] = []
        self.infosets: list[ReducedInfoSet] = []
        self._infoset_lookup: dict[tuple[Any, ...], int] = {}
        self.root_nodes: tuple[int, ...] = ()
        self.root_probabilities = np.zeros(0, dtype=np.float64)
        self._build()

    def _build(self) -> None:
        layouts0 = enumerate_reduced_layouts(self.cfg, 0)
        layouts1 = enumerate_reduced_layouts(self.cfg, 1)
        roots = []
        for layout0, layout1 in product(layouts0, layouts1):
            env = make_reduced_initial_env(self.cfg, layout0, layout1)
            roots.append(self._expand(env, ((), ())))
        self.root_nodes = tuple(roots)
        self.root_probabilities = np.full(
            len(roots), 1.0 / float(len(roots)), dtype=np.float64
        )

    def _expand(
        self,
        env: JunqiEnv,
        recall_histories: tuple[
            tuple[tuple[int, int], ...],
            tuple[tuple[int, int], ...],
        ],
    ) -> int:
        if env.done:
            utility = (
                0.0
                if env.winner is None
                else (1.0 if env.winner == 0 else -1.0)
            )
            node_id = len(self.nodes)
            self.nodes.append(ReducedNode(-1, -1, (), utility))
            return node_id

        player = env.current_player
        legal = self._legal_mask_fn(env, player)
        actions = tuple(int(action) for action in np.flatnonzero(legal))
        if not actions:
            raise RuntimeError("non-terminal reduced state has no legal action")
        observation = np.ascontiguousarray(env.observe(player), dtype=np.float32)
        key = (player, recall_histories[player], observation.tobytes())
        infoset_id = self._infoset_lookup.get(key)
        if infoset_id is None:
            infoset_id = len(self.infosets)
            no_combat_limit = env.cfg.max_no_combat_moves or env.cfg.max_moves
            self.infosets.append(
                ReducedInfoSet(
                    player=player,
                    depth=env.move_count,
                    actions=actions,
                    observation=observation,
                    legal_mask=legal.copy(),
                    eagerness=float(env._no_combat_count)
                    / float(max(no_combat_limit, 1)),
                    node_ids=[],
                )
            )
            self._infoset_lookup[key] = infoset_id
        else:
            infoset = self.infosets[infoset_id]
            if infoset.depth != env.move_count or infoset.actions != actions:
                raise RuntimeError("reduced information set violates perfect recall")

        node_id = len(self.nodes)
        self.nodes.append(ReducedNode(player, infoset_id, (), 0.0))
        self.infosets[infoset_id].node_ids.append(node_id)
        children = []
        for action in actions:
            child = env.clone()
            child.step(action)
            updated = [recall_histories[0], recall_histories[1]]
            # Remember the prior information set as well as the action. The
            # action alone can merge histories that contained different past
            # private observations once those observations leave the current
            # board encoding, violating perfect recall.
            updated[player] = updated[player] + ((infoset_id, action),)
            children.append(self._expand(child, (updated[0], updated[1])))
        self.nodes[node_id] = ReducedNode(
            player, infoset_id, tuple(children), 0.0
        )
        return node_id

    def stats(self) -> dict[str, int | str]:
        terminal_nodes = sum(node.terminal for node in self.nodes)
        return {
            "action_mode": self.action_mode,
            "chance_outcomes": len(self.root_nodes),
            "nodes": len(self.nodes),
            "terminal_nodes": int(terminal_nodes),
            "infosets": len(self.infosets),
            "player0_infosets": sum(info.player == 0 for info in self.infosets),
            "player1_infosets": sum(info.player == 1 for info in self.infosets),
            "max_depth": max((info.depth for info in self.infosets), default=0),
        }

    def uniform_strategy(self) -> dict[int, np.ndarray]:
        return {
            index: np.full(len(info.actions), 1.0 / len(info.actions))
            for index, info in enumerate(self.infosets)
        }

    def strategy_from_provider(self, provider, *, batch_size: int = 512) -> dict[int, np.ndarray]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        strategy: dict[int, np.ndarray] = {}
        batch_method = getattr(provider, "batch", None)
        for start in range(0, len(self.infosets), batch_size):
            stop = min(start + batch_size, len(self.infosets))
            records = self.infosets[start:stop]
            observations = np.stack([record.observation for record in records])
            masks = np.stack([record.legal_mask for record in records])
            players = np.asarray([record.player for record in records], dtype=np.int64)
            eagerness = np.asarray(
                [record.eagerness for record in records], dtype=np.float32
            )
            if batch_method is None:
                probabilities = np.stack(
                    [
                        provider(
                            observation,
                            mask.copy(),
                            player=int(player),
                            eagerness=float(urgent),
                        )
                        for observation, mask, player, urgent in zip(
                            observations, masks, players, eagerness, strict=True
                        )
                    ]
                )
            else:
                probabilities = batch_method(
                    observations,
                    masks,
                    players=players,
                    eagerness=eagerness,
                )
            for offset, (record, row) in enumerate(
                zip(records, probabilities, strict=True)
            ):
                selected = np.maximum(
                    np.asarray(row, dtype=np.float64)[list(record.actions)], 0.0
                )
                total = float(selected.sum())
                if not np.isfinite(total) or total <= 0.0:
                    raise ValueError("provider has no finite mass on reduced support")
                strategy[start + offset] = selected / total
        return strategy

    def validate_strategy(self, strategy: dict[int, np.ndarray]) -> None:
        if set(strategy) != set(range(len(self.infosets))):
            raise ValueError("strategy does not cover every reduced information set")
        for index, info in enumerate(self.infosets):
            probabilities = np.asarray(strategy[index], dtype=np.float64)
            if probabilities.shape != (len(info.actions),):
                raise ValueError("reduced strategy action shape mismatch")
            if np.any(~np.isfinite(probabilities)) or np.any(probabilities < 0.0):
                raise ValueError("reduced strategy contains invalid probabilities")
            if not np.isclose(probabilities.sum(), 1.0, atol=1.0e-8):
                raise ValueError("reduced strategy probabilities do not sum to one")

    def expected_value(self, strategy: dict[int, np.ndarray]) -> float:
        self.validate_strategy(strategy)

        @lru_cache(maxsize=None)
        def value(node_id: int) -> float:
            node = self.nodes[node_id]
            if node.terminal:
                return node.utility_player0
            probabilities = strategy[node.infoset]
            return float(
                sum(
                    probability * value(child)
                    for probability, child in zip(
                        probabilities, node.children, strict=True
                    )
                )
            )

        return float(
            sum(
                probability * value(node)
                for probability, node in zip(
                    self.root_probabilities, self.root_nodes, strict=True
                )
            )
        )

    def counterfactual_regret_deltas(
        self, strategy: dict[int, np.ndarray]
    ) -> CounterfactualRegretReport:
        """Return exact instantaneous regrets and own reaches for a profile.

        Deltas use each acting player's utility convention.  Chance and the
        opponent's reach weight regret; ``own_reaches`` excludes both and is
        the standard realization weight for average-strategy accumulation.
        """
        self.validate_strategy(strategy)
        deltas = tuple(
            np.zeros(len(info.actions), dtype=np.float64)
            for info in self.infosets
        )
        own_reaches = np.full(len(self.infosets), np.nan, dtype=np.float64)

        def traverse(
            node_id: int,
            reach0: float,
            reach1: float,
            chance_reach: float,
        ) -> float:
            node = self.nodes[node_id]
            if node.terminal:
                return node.utility_player0
            probabilities = strategy[node.infoset]
            own_reach = reach0 if node.player == 0 else reach1
            previous = own_reaches[node.infoset]
            if np.isnan(previous):
                own_reaches[node.infoset] = own_reach
            elif not np.isclose(previous, own_reach, atol=1.0e-10):
                raise RuntimeError("reduced tree violates perfect-recall own reach")

            child_values = np.empty(len(node.children), dtype=np.float64)
            for action_index, child in enumerate(node.children):
                if node.player == 0:
                    child_values[action_index] = traverse(
                        child,
                        reach0 * probabilities[action_index],
                        reach1,
                        chance_reach,
                    )
                else:
                    child_values[action_index] = traverse(
                        child,
                        reach0,
                        reach1 * probabilities[action_index],
                        chance_reach,
                    )
            node_value = float(np.dot(probabilities, child_values))
            if node.player == 0:
                deltas[node.infoset][...] += (
                    chance_reach * reach1 * (child_values - node_value)
                )
            else:
                deltas[node.infoset][...] += (
                    chance_reach * reach0 * (node_value - child_values)
                )
            return node_value

        profile_value = 0.0
        for probability, root in zip(
            self.root_probabilities, self.root_nodes, strict=True
        ):
            profile_value += float(probability) * traverse(
                root, 1.0, 1.0, float(probability)
            )
        own_reaches[np.isnan(own_reaches)] = 0.0
        return CounterfactualRegretReport(
            deltas=deltas,
            own_reaches=own_reaches,
            profile_value_player0=float(profile_value),
        )

    def sample_external_regrets(
        self,
        strategy: dict[int, np.ndarray],
        traverser: int,
        rng: np.random.Generator,
        *,
        root_index: int | None = None,
    ) -> ExternalSamplingReport:
        """Draw one unbiased external-sampling instantaneous-regret estimate.

        Chance and non-traverser actions are sampled from the profile, while
        every traverser action is expanded. Sampling probabilities therefore
        supply chance and opponent counterfactual reach without an additional
        importance correction.
        """
        self.validate_strategy(strategy)
        if traverser not in (0, 1):
            raise ValueError("external-sampling traverser must be 0 or 1")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy Generator")
        if root_index is None:
            root_index = int(
                rng.choice(len(self.root_nodes), p=self.root_probabilities)
            )
        elif not 0 <= root_index < len(self.root_nodes):
            raise ValueError("external-sampling root index is outside chance support")
        deltas: dict[int, np.ndarray] = {}
        opponent_infosets: list[int] = []
        visited_nodes = 0
        visited_terminals = 0

        def traverse(node_id: int) -> float:
            nonlocal visited_nodes, visited_terminals
            visited_nodes += 1
            node = self.nodes[node_id]
            if node.terminal:
                visited_terminals += 1
                return (
                    node.utility_player0
                    if traverser == 0
                    else -node.utility_player0
                )
            probabilities = strategy[node.infoset]
            if node.player != traverser:
                opponent_infosets.append(node.infoset)
                action_index = int(
                    rng.choice(len(node.children), p=probabilities)
                )
                return traverse(node.children[action_index])

            child_values = np.asarray(
                [traverse(child) for child in node.children],
                dtype=np.float64,
            )
            node_value = float(np.dot(probabilities, child_values))
            sample = deltas.setdefault(
                node.infoset, np.zeros(len(node.children), dtype=np.float64)
            )
            sample += child_values - node_value
            return node_value

        sampled_utility = traverse(self.root_nodes[root_index])
        return ExternalSamplingReport(
            traverser=traverser,
            deltas=deltas,
            opponent_infosets=tuple(opponent_infosets),
            sampled_profile_utility=float(sampled_utility),
            sampled_root_index=root_index,
            visited_nodes=visited_nodes,
            visited_terminals=visited_terminals,
        )

    def sample_outcome_regrets(
        self,
        strategy: dict[int, np.ndarray],
        traverser: int,
        rng: np.random.Generator,
        *,
        exploration: float = 0.1,
        baseline_action_values: dict[int, np.ndarray] | None = None,
    ) -> OutcomeSamplingReport:
        """Draw an unbiased single-trajectory counterfactual-regret estimate.

        The traverser's sampling policy mixes the target strategy with uniform
        exploration. Chance and opponent actions use the target profile. The
        full trajectory likelihood corrects prefix visitation and action
        selection, including target-zero traverser actions.
        """
        self._validate_outcome_sampling_arguments(
            strategy,
            traverser,
            rng,
            exploration,
            baseline_action_values,
        )
        return self._sample_outcome_regrets_validated(
            strategy,
            traverser,
            rng,
            exploration,
            baseline_action_values,
        )

    def sample_outcome_regret_batch(
        self,
        strategy: dict[int, np.ndarray],
        traverser: int,
        rng: np.random.Generator,
        *,
        samples: int,
        exploration: float = 0.1,
        baseline_action_values: dict[int, np.ndarray] | None = None,
    ) -> tuple[OutcomeSamplingReport, ...]:
        """Draw many trajectories after one fail-closed strategy validation."""
        self._validate_outcome_sampling_arguments(
            strategy,
            traverser,
            rng,
            exploration,
            baseline_action_values,
        )
        if samples <= 0:
            raise ValueError("outcome-sampling batch size must be positive")
        return tuple(
            self._sample_outcome_regrets_validated(
                strategy,
                traverser,
                rng,
                exploration,
                baseline_action_values,
            )
            for _ in range(samples)
        )

    def _validate_outcome_sampling_arguments(
        self,
        strategy: dict[int, np.ndarray],
        traverser: int,
        rng: np.random.Generator,
        exploration: float,
        baseline_action_values: dict[int, np.ndarray] | None,
    ) -> None:
        self.validate_strategy(strategy)
        if traverser not in (0, 1):
            raise ValueError("outcome-sampling traverser must be 0 or 1")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy Generator")
        if not 0.0 < exploration <= 1.0:
            raise ValueError("outcome-sampling exploration must be in (0, 1]")
        if baseline_action_values is not None:
            for node_id, values in baseline_action_values.items():
                if node_id < 0 or node_id >= len(self.nodes):
                    raise ValueError("outcome-sampling baseline node is unknown")
                node = self.nodes[node_id]
                array = np.asarray(values, dtype=np.float64)
                if (
                    node.terminal
                    or array.shape != (len(node.children),)
                    or not np.all(np.isfinite(array))
                ):
                    raise ValueError("outcome-sampling baseline is invalid")

    def _sample_outcome_regrets_validated(
        self,
        strategy: dict[int, np.ndarray],
        traverser: int,
        rng: np.random.Generator,
        exploration: float,
        baseline_action_values: dict[int, np.ndarray] | None,
    ) -> OutcomeSamplingReport:
        root_index = int(
            rng.choice(len(self.root_nodes), p=self.root_probabilities)
        )
        root_probability = float(self.root_probabilities[root_index])
        path: list[
            tuple[
                int,
                ReducedNode,
                np.ndarray,
                np.ndarray,
                int,
                float,
                float,
            ]
        ] = []
        node_id = self.root_nodes[root_index]
        sampling_probability = root_probability
        target_reach = [1.0, 1.0]
        while not self.nodes[node_id].terminal:
            node = self.nodes[node_id]
            target = strategy[node.infoset]
            sampling = (
                (1.0 - exploration) * target
                + exploration / len(node.children)
                if node.player == traverser
                else target
            )
            action_index = int(rng.choice(len(node.children), p=sampling))
            counterfactual_reach = (
                root_probability * target_reach[1 - traverser]
            )
            path.append(
                (
                    node_id,
                    node,
                    target,
                    sampling,
                    action_index,
                    sampling_probability,
                    counterfactual_reach,
                )
            )
            sampling_probability *= float(sampling[action_index])
            target_reach[node.player] *= float(target[action_index])
            node_id = node.children[action_index]

        terminal = self.nodes[node_id]
        utility = (
            terminal.utility_player0
            if traverser == 0
            else -terminal.utility_player0
        )
        deltas: dict[int, np.ndarray] = {}
        visited_infosets = [entry[1].infoset for entry in path]
        maximum_weight = 0.0
        continuation_estimate = float(utility)
        for (
            path_node_id,
            node,
            target,
            sampling,
            action_index,
            prefix_sampling_reach,
            counterfactual_reach,
        ) in reversed(path):
            action_values = (
                np.asarray(
                    baseline_action_values[path_node_id], dtype=np.float64
                ).copy()
                if baseline_action_values is not None
                and path_node_id in baseline_action_values
                else np.zeros(len(node.children), dtype=np.float64)
            )
            action_values[action_index] += (
                continuation_estimate - action_values[action_index]
            ) / float(sampling[action_index])
            node_value = float(target @ action_values)
            if node.player == traverser:
                scaled_regrets = (
                    counterfactual_reach
                    / prefix_sampling_reach
                    * (action_values - node_value)
                )
                sample = deltas.setdefault(
                    node.infoset,
                    np.zeros(len(node.children), dtype=np.float64),
                )
                sample += scaled_regrets
                maximum_weight = max(
                    maximum_weight,
                    float(np.max(np.abs(scaled_regrets))),
                )
            continuation_estimate = node_value

        return OutcomeSamplingReport(
            traverser=traverser,
            deltas=deltas,
            visited_infosets=tuple(visited_infosets),
            sampled_profile_utility=float(continuation_estimate),
            sampled_root_index=root_index,
            trajectory_sampling_probability=float(sampling_probability),
            maximum_absolute_importance_weight=float(maximum_weight),
            visited_nodes=len(path) + 1,
        )

    def exact_node_action_values(
        self,
        strategy: dict[int, np.ndarray],
        player: int,
    ) -> dict[int, np.ndarray]:
        """Return perfect per-node baselines for variance-reduction audits."""
        self.validate_strategy(strategy)
        if player not in (0, 1):
            raise ValueError("baseline player must be zero or one")
        action_values: dict[int, np.ndarray] = {}

        @lru_cache(maxsize=None)
        def value(node_id: int) -> float:
            node = self.nodes[node_id]
            if node.terminal:
                return (
                    node.utility_player0
                    if player == 0
                    else -node.utility_player0
                )
            children = np.asarray(
                [value(child) for child in node.children], dtype=np.float64
            )
            action_values[node_id] = children
            return float(strategy[node.infoset] @ children)

        for root in self.root_nodes:
            value(root)
        return action_values

    def exact_infoset_action_baselines(
        self,
        strategy: dict[int, np.ndarray],
        player: int,
    ) -> dict[int, np.ndarray]:
        """Return exact target-reach action baselines shared by information set."""
        node_values = self.exact_node_action_values(strategy, player)
        weighted_values = [
            np.zeros(len(info.actions), dtype=np.float64)
            for info in self.infosets
        ]
        weights = np.zeros(len(self.infosets), dtype=np.float64)

        def accumulate(node_id: int, reach: float) -> None:
            node = self.nodes[node_id]
            if node.terminal:
                return
            weighted_values[node.infoset] += reach * node_values[node_id]
            weights[node.infoset] += reach
            for probability, child in zip(
                strategy[node.infoset], node.children, strict=True
            ):
                accumulate(child, reach * float(probability))

        for probability, root in zip(
            self.root_probabilities, self.root_nodes, strict=True
        ):
            accumulate(root, float(probability))
        infoset_values = [
            weighted_values[index] / weights[index]
            if weights[index] > 0.0
            else np.zeros_like(weighted_values[index])
            for index in range(len(self.infosets))
        ]
        return {
            node_id: infoset_values[node.infoset].copy()
            for node_id, node in enumerate(self.nodes)
            if not node.terminal
        }

    def outcome_probabilities(
        self, strategy: dict[int, np.ndarray]
    ) -> dict[str, float]:
        """Return exact self-play win/loss/draw probabilities for the profile."""
        self.validate_strategy(strategy)

        @lru_cache(maxsize=None)
        def outcomes(node_id: int) -> tuple[float, float, float]:
            node = self.nodes[node_id]
            if node.terminal:
                if node.utility_player0 > 0.0:
                    return (1.0, 0.0, 0.0)
                if node.utility_player0 < 0.0:
                    return (0.0, 1.0, 0.0)
                return (0.0, 0.0, 1.0)
            total = np.zeros(3, dtype=np.float64)
            for probability, child in zip(
                strategy[node.infoset], node.children, strict=True
            ):
                total += float(probability) * np.asarray(outcomes(child))
            return (float(total[0]), float(total[1]), float(total[2]))

        total = np.zeros(3, dtype=np.float64)
        for probability, node in zip(
            self.root_probabilities, self.root_nodes, strict=True
        ):
            total += float(probability) * np.asarray(outcomes(node))
        return {
            "player0_win": float(total[0]),
            "player1_win": float(total[1]),
            "draw": float(total[2]),
        }

    def best_response_value(
        self, strategy: dict[int, np.ndarray], player: int
    ) -> float:
        """Return the exact perfect-recall best-response value for one player."""
        self.validate_strategy(strategy)
        if player not in (0, 1):
            raise ValueError("best-response player must be 0 or 1")
        value, _choices = self._best_response_plan(strategy, player)
        return value

    def _best_response_plan(
        self,
        strategy: dict[int, np.ndarray],
        player: int,
    ) -> tuple[float, dict[int, int]]:
        counterfactual_reach = np.zeros(len(self.nodes), dtype=np.float64)

        def propagate(node_id: int, reach: float) -> None:
            counterfactual_reach[node_id] += reach
            node = self.nodes[node_id]
            if node.terminal:
                return
            if node.player == player:
                for child in node.children:
                    propagate(child, reach)
            else:
                for probability, child in zip(
                    strategy[node.infoset], node.children, strict=True
                ):
                    propagate(child, reach * float(probability))

        for probability, node in zip(
            self.root_probabilities, self.root_nodes, strict=True
        ):
            propagate(node, float(probability))

        choices: dict[int, int] = {}

        @lru_cache(maxsize=None)
        def value(node_id: int) -> float:
            node = self.nodes[node_id]
            if node.terminal:
                return (
                    node.utility_player0
                    if player == 0
                    else -node.utility_player0
                )
            if node.player == player:
                choice = choices.get(node.infoset)
                if choice is None:
                    raise RuntimeError("best-response information sets are not depth ordered")
                return value(node.children[choice])
            return float(
                sum(
                    probability * value(child)
                    for probability, child in zip(
                        strategy[node.infoset], node.children, strict=True
                    )
                )
            )

        order = sorted(
            (
                index
                for index, info in enumerate(self.infosets)
                if info.player == player
            ),
            key=lambda index: self.infosets[index].depth,
            reverse=True,
        )
        for infoset_id in order:
            info = self.infosets[infoset_id]
            action_values = np.zeros(len(info.actions), dtype=np.float64)
            for node_id in info.node_ids:
                reach = counterfactual_reach[node_id]
                if reach == 0.0:
                    continue
                node = self.nodes[node_id]
                for action_index, child in enumerate(node.children):
                    action_values[action_index] += reach * value(child)
            choices[infoset_id] = int(np.argmax(action_values))

        root_value = float(
            sum(
                probability * value(node)
                for probability, node in zip(
                    self.root_probabilities, self.root_nodes, strict=True
                )
            )
        )
        return root_value, choices

    def _infoset_reaches(
        self,
        strategy: dict[int, np.ndarray],
        *,
        best_response_player: int | None = None,
        choices: dict[int, int] | None = None,
    ) -> np.ndarray:
        node_reach = np.zeros(len(self.nodes), dtype=np.float64)

        def propagate(node_id: int, reach: float) -> None:
            node_reach[node_id] += reach
            node = self.nodes[node_id]
            if node.terminal:
                return
            if node.player == best_response_player:
                if choices is None or node.infoset not in choices:
                    raise RuntimeError("missing reduced best-response choice")
                propagate(node.children[choices[node.infoset]], reach)
                return
            for probability, child in zip(
                strategy[node.infoset], node.children, strict=True
            ):
                propagate(child, reach * float(probability))

        for probability, root in zip(
            self.root_probabilities, self.root_nodes, strict=True
        ):
            propagate(root, float(probability))

        infoset_reach = np.zeros(len(self.infosets), dtype=np.float64)
        for infoset_id, info in enumerate(self.infosets):
            infoset_reach[infoset_id] = sum(
                node_reach[node_id] for node_id in info.node_ids
            )
        return infoset_reach

    def best_response_coverage(
        self,
        strategy: dict[int, np.ndarray],
        player: int,
        *,
        top_k: int = 20,
    ) -> dict[str, Any]:
        """Audit whether a best response relies on low self-play-reach states."""
        self.validate_strategy(strategy)
        if player not in (0, 1):
            raise ValueError("best-response player must be 0 or 1")
        if top_k < 0:
            raise ValueError("top_k cannot be negative")
        best_response_value, choices = self._best_response_plan(strategy, player)
        selfplay_reach = self._infoset_reaches(strategy)
        response_reach = self._infoset_reaches(
            strategy,
            best_response_player=player,
            choices=choices,
        )
        player_infosets = np.asarray(
            [info.player == player for info in self.infosets], dtype=bool
        )
        decision_mass = float(response_reach[player_infosets].sum())
        if decision_mass <= 0.0:
            raise RuntimeError("best response has no decision mass")

        cumulative = {}
        edge_cumulative = {}
        for threshold in (1.0e-6, 1.0e-4, 1.0e-3, 1.0e-2):
            selected = player_infosets & (selfplay_reach <= threshold)
            cumulative[f"at_or_below_{threshold:g}"] = float(
                response_reach[selected].sum() / decision_mass
            )

        records = []
        weighted_choice_probability = 0.0
        for infoset_id in np.flatnonzero(player_infosets):
            reach = float(response_reach[infoset_id])
            if reach <= 0.0:
                continue
            choice_index = choices[int(infoset_id)]
            choice_probability = float(strategy[int(infoset_id)][choice_index])
            choice_reach = float(selfplay_reach[infoset_id]) * choice_probability
            weighted_choice_probability += reach * choice_probability
            info = self.infosets[int(infoset_id)]
            records.append(
                {
                    "infoset": int(infoset_id),
                    "depth": int(info.depth),
                    "actions": len(info.actions),
                    "best_response_action": int(info.actions[choice_index]),
                    "best_response_reach": reach,
                    "selfplay_reach": float(selfplay_reach[infoset_id]),
                    "selfplay_choice_reach": choice_reach,
                    "current_choice_probability": choice_probability,
                    "coverage_pressure": reach * (1.0 - choice_probability),
                }
            )
        for threshold in (1.0e-6, 1.0e-4, 1.0e-3, 1.0e-2):
            mass = sum(
                record["best_response_reach"]
                for record in records
                if record["selfplay_choice_reach"] <= threshold
            )
            edge_cumulative[f"at_or_below_{threshold:g}"] = float(
                mass / decision_mass
            )
        records.sort(key=lambda record: record["coverage_pressure"], reverse=True)
        return {
            "player": player,
            "best_response_value": best_response_value,
            "best_response_decision_mass": decision_mass,
            "weighted_current_choice_probability": float(
                weighted_choice_probability / decision_mass
            ),
            "response_mass_by_selfplay_reach": cumulative,
            "response_mass_by_selfplay_choice_reach": edge_cumulative,
            "top_coverage_pressure": records[:top_k],
        }

    def exploitability(self, strategy: dict[int, np.ndarray]) -> ExploitabilityReport:
        profile_value = self.expected_value(strategy)
        br0 = self.best_response_value(strategy, 0)
        br1 = self.best_response_value(strategy, 1)
        gap0 = max(br0 - profile_value, 0.0)
        gap1 = max(br1 + profile_value, 0.0)
        nash_conv = gap0 + gap1
        return ExploitabilityReport(
            profile_value_player0=profile_value,
            best_response_player0=br0,
            best_response_player1=br1,
            player0_gap=gap0,
            player1_gap=gap1,
            nash_conv=nash_conv,
            exploitability=0.5 * nash_conv,
        )

    def solve_cfr_plus(
        self,
        iterations: int,
        *,
        report_every: int = 0,
    ) -> CFRResult:
        """Run full-tree CFR+ with linear average-strategy weighting."""
        if iterations <= 0 or report_every < 0:
            raise ValueError("invalid CFR iteration settings")
        regrets = [np.zeros(len(info.actions)) for info in self.infosets]
        strategy_sums = [np.zeros(len(info.actions)) for info in self.infosets]
        latest = self.uniform_strategy()
        checkpoints: list[dict[str, float]] = []

        for iteration in range(1, iterations + 1):
            current = {}
            for index, regret in enumerate(regrets):
                positive = np.maximum(regret, 0.0)
                current[index] = (
                    positive / positive.sum()
                    if positive.sum() > 0.0
                    else np.full(len(positive), 1.0 / len(positive))
                )
            counterfactual = self.counterfactual_regret_deltas(current)
            for index in range(len(self.infosets)):
                regrets[index] = np.maximum(
                    regrets[index] + counterfactual.deltas[index], 0.0
                )
                own_reach = counterfactual.own_reaches[index]
                strategy_sums[index] += iteration * own_reach * current[index]

            if report_every and (
                iteration % report_every == 0 or iteration == iterations
            ):
                latest = {
                    index: (
                        total / total.sum()
                        if total.sum() > 0.0
                        else current[index].copy()
                    )
                    for index, total in enumerate(strategy_sums)
                }
                report = self.exploitability(latest).as_dict()
                checkpoints.append({"iteration": float(iteration), **report})

        latest = {
            index: (
                total / total.sum()
                if total.sum() > 0.0
                else current[index].copy()
            )
            for index, total in enumerate(strategy_sums)
        }
        if not checkpoints or checkpoints[-1]["iteration"] != float(iterations):
            report = self.exploitability(latest).as_dict()
            checkpoints.append({"iteration": float(iterations), **report})
        return CFRResult(strategy=latest, checkpoints=checkpoints)

    def solve_dcfr_plus(
        self,
        iterations: int,
        *,
        alpha: float,
        gamma: float,
        predictive: bool = False,
        report_every: int = 0,
    ) -> CFRResult:
        """Run exact DCFR+ or one-step predictive DCFR+ on the full tree."""
        if iterations <= 0 or report_every < 0:
            raise ValueError("invalid DCFR+ iteration settings")
        if not np.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("DCFR+ alpha must be finite and positive")
        if not np.isfinite(gamma) or gamma < 0.0:
            raise ValueError("DCFR+ gamma must be finite and nonnegative")

        regrets = [np.zeros(len(info.actions)) for info in self.infosets]
        previous_deltas = [
            np.zeros(len(info.actions)) for info in self.infosets
        ]
        strategy_sums = [np.zeros(len(info.actions)) for info in self.infosets]
        latest = self.uniform_strategy()
        checkpoints: list[dict[str, float]] = []

        for iteration in range(1, iterations + 1):
            prior = float(iteration - 1) ** alpha
            regret_discount = prior / (prior + 1.0)
            current = {}
            for index, regret in enumerate(regrets):
                matching_regret = _dcfr_matching_regret(
                    regret,
                    previous_deltas[index],
                    regret_discount,
                    predictive=predictive,
                )
                positive = np.maximum(matching_regret, 0.0)
                current[index] = (
                    positive / positive.sum()
                    if positive.sum() > 0.0
                    else np.full(len(positive), 1.0 / len(positive))
                )

            counterfactual = self.counterfactual_regret_deltas(current)
            strategy_discount = ((iteration - 1) / iteration) ** gamma
            for index in range(len(self.infosets)):
                delta = counterfactual.deltas[index]
                regrets[index] = np.maximum(
                    regret_discount * regrets[index] + delta,
                    0.0,
                )
                previous_deltas[index] = delta.copy()
                strategy_sums[index] *= strategy_discount
                strategy_sums[index] += (
                    counterfactual.own_reaches[index] * current[index]
                )

            if report_every and (
                iteration % report_every == 0 or iteration == iterations
            ):
                latest = {
                    index: (
                        total / total.sum()
                        if total.sum() > 0.0
                        else current[index].copy()
                    )
                    for index, total in enumerate(strategy_sums)
                }
                report = self.exploitability(latest).as_dict()
                checkpoints.append({"iteration": float(iteration), **report})

        latest = {
            index: (
                total / total.sum()
                if total.sum() > 0.0
                else current[index].copy()
            )
            for index, total in enumerate(strategy_sums)
        }
        if not checkpoints or checkpoints[-1]["iteration"] != float(iterations):
            report = self.exploitability(latest).as_dict()
            checkpoints.append({"iteration": float(iterations), **report})
        return CFRResult(strategy=latest, checkpoints=checkpoints)
