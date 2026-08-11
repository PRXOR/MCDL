"""Gymnasium wrapper for training a single SB3 agent against a fixed opponent."""

from __future__ import annotations

import numpy as np

from ..agents.base import Agent
from ..agents.belief_search import (
    BeliefConsistentSearchAgent,
    ExpectedValueRecoveredBeliefSearchAgent,
    RecoveredBeliefSearchAgent,
)
from ..agents.heuristic_agent import HeuristicAgent
from ..agents.oracle_expert import OracleExpertAgent
from ..agents.oracle_search import OracleSearchAgent
from ..agents.random_agent import RandomAgent
from ..agents.recovered_search import RecoveredSearchAgent
from ..game.config import GameConfig
from ..game.env import JunqiEnv
from .selfplay import terminal_reward

try:  # optional dependency
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    gym = None
    spaces = None

GymEnvBase = gym.Env if gym is not None else object


def _parse_oracle_search_name(name: str) -> tuple[int, int] | None:
    if name == "oracle_search":
        return 2, 8
    prefix = "oracle_search:"
    if not name.startswith(prefix):
        return None
    depth = 2
    top_k = 8
    for part in name[len(prefix):].split(","):
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"invalid oracle_search option: {part!r}")
        if key == "depth":
            depth = int(value)
        elif key in {"top_k", "top-k"}:
            top_k = int(value)
        else:
            raise ValueError(f"unknown oracle_search option: {key!r}")
    return depth, top_k


def _parse_belief_search_name(name: str) -> dict | None:
    if name == "belief_search":
        return {
            "depth": 2,
            "top_k": 4,
            "samples": 8,
            "min_agreement": 0.6,
            "min_margin": 0.25,
        }
    prefix = "belief_search:"
    if not name.startswith(prefix):
        return None
    options = {
        "depth": 2,
        "top_k": 4,
        "samples": 8,
        "min_agreement": 0.6,
        "min_margin": 0.25,
    }
    for part in name[len(prefix):].split(","):
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"invalid belief_search option: {part!r}")
        if key == "depth":
            options["depth"] = int(value)
        elif key in {"top_k", "top-k"}:
            options["top_k"] = int(value)
        elif key == "samples":
            options["samples"] = int(value)
        elif key in {"min_agreement", "min-agreement"}:
            options["min_agreement"] = float(value)
        elif key in {"min_margin", "min-margin"}:
            options["min_margin"] = float(value)
        else:
            raise ValueError(f"unknown belief_search option: {key!r}")
    return options


def _parse_recovered_search_name(name: str) -> dict | None:
    if name == "recovered_search":
        return {
            "depth": 3,
            "top_k": 10,
            "time_limit_ms": 0,
            "tt_size": 200_000,
            "tie_break": "random",
        }
    prefix = "recovered_search:"
    if not name.startswith(prefix):
        return None
    options = {
        "depth": 3,
        "top_k": 10,
        "time_limit_ms": 0,
        "tt_size": 200_000,
        "tie_break": "random",
    }
    for part in name[len(prefix):].split(","):
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"invalid recovered_search option: {part!r}")
        if key == "depth":
            options["depth"] = int(value)
        elif key in {"top_k", "top-k"}:
            options["top_k"] = int(value)
        elif key in {"time_limit_ms", "time-limit-ms"}:
            options["time_limit_ms"] = int(value)
        elif key in {"tt_size", "tt-size"}:
            options["tt_size"] = int(value)
        elif key in {"tie_break", "tie-break"}:
            if value not in {"random", "first"}:
                raise ValueError(f"invalid recovered_search tie_break: {value!r}")
            options["tie_break"] = value
        else:
            raise ValueError(f"unknown recovered_search option: {key!r}")
    return options


def _parse_recovered_belief_search_name(name: str) -> dict | None:
    if name == "recovered_belief_search":
        return {
            "depth": 2,
            "top_k": 4,
            "samples": 6,
            "min_agreement": 0.67,
            "min_margin": 0.34,
            "time_limit_ms": 200,
            "tt_size": 100_000,
        }
    prefix = "recovered_belief_search:"
    if not name.startswith(prefix):
        return None
    options = {
        "depth": 2,
        "top_k": 4,
        "samples": 6,
        "min_agreement": 0.67,
        "min_margin": 0.34,
        "time_limit_ms": 200,
        "tt_size": 100_000,
    }
    for part in name[len(prefix):].split(","):
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"invalid recovered_belief_search option: {part!r}")
        if key == "depth":
            options["depth"] = int(value)
        elif key in {"top_k", "top-k"}:
            options["top_k"] = int(value)
        elif key == "samples":
            options["samples"] = int(value)
        elif key in {"min_agreement", "min-agreement"}:
            options["min_agreement"] = float(value)
        elif key in {"min_margin", "min-margin"}:
            options["min_margin"] = float(value)
        elif key in {"time_limit_ms", "time-limit-ms"}:
            options["time_limit_ms"] = int(value)
        elif key in {"tt_size", "tt-size"}:
            options["tt_size"] = int(value)
        else:
            raise ValueError(f"unknown recovered_belief_search option: {key!r}")
    return options


def _parse_recovered_belief_expected_search_name(name: str) -> dict | None:
    prefix = "recovered_belief_expected_search"
    if name != prefix and not name.startswith(prefix + ":"):
        return None
    options = {
        "depth": 1,
        "top_k": 4,
        "samples": 3,
        "min_agreement": 0.0,
        "min_margin": -1.0,
        "time_limit_ms": 0,
        "tt_size": 50_000,
        "risk_penalty": 0.0,
    }
    suffix = name[len(prefix):]
    if not suffix:
        return options
    for part in suffix[1:].split(","):
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(
                f"invalid recovered_belief_expected_search option: {part!r}"
            )
        if key == "depth":
            options["depth"] = int(value)
        elif key in {"top_k", "top-k"}:
            options["top_k"] = int(value)
        elif key == "samples":
            options["samples"] = int(value)
        elif key in {"min_agreement", "min-agreement"}:
            options["min_agreement"] = float(value)
        elif key in {"min_margin", "min-margin"}:
            options["min_margin"] = float(value)
        elif key in {"time_limit_ms", "time-limit-ms"}:
            options["time_limit_ms"] = int(value)
        elif key in {"tt_size", "tt-size"}:
            options["tt_size"] = int(value)
        elif key in {"risk_penalty", "risk-penalty"}:
            options["risk_penalty"] = float(value)
        else:
            raise ValueError(
                f"unknown recovered_belief_expected_search option: {key!r}"
            )
    return options


def make_fixed_opponent(name: str, *, seed: int) -> Agent:
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "heuristic":
        return HeuristicAgent(seed=seed)
    if name == "oracle":
        return OracleExpertAgent(seed=seed)
    parsed_search = _parse_oracle_search_name(name)
    if parsed_search is not None:
        depth, top_k = parsed_search
        return OracleSearchAgent(depth=depth, top_k=top_k, seed=seed)
    parsed_belief_search = _parse_belief_search_name(name)
    if parsed_belief_search is not None:
        return BeliefConsistentSearchAgent(**parsed_belief_search, seed=seed)
    parsed_recovered_search = _parse_recovered_search_name(name)
    if parsed_recovered_search is not None:
        return RecoveredSearchAgent(**parsed_recovered_search, seed=seed)
    parsed_recovered_expected = _parse_recovered_belief_expected_search_name(name)
    if parsed_recovered_expected is not None:
        return ExpectedValueRecoveredBeliefSearchAgent(
            **parsed_recovered_expected, seed=seed
        )
    parsed_recovered_belief_search = _parse_recovered_belief_search_name(name)
    if parsed_recovered_belief_search is not None:
        return RecoveredBeliefSearchAgent(**parsed_recovered_belief_search, seed=seed)
    raise ValueError(f"unknown SB3 opponent: {name}")


class OpponentPool(Agent):
    def __init__(self, names: list[str], *, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self.agents = [make_fixed_opponent(name, seed=seed + i * 997) for i, name in enumerate(names)]
        self.active = self.agents[0]

    def reset(self) -> None:
        self.active = self.agents[int(self._rng.integers(0, len(self.agents)))]
        reset = getattr(self.active, "reset", None)
        if reset is not None:
            reset()

    def act(self, env: JunqiEnv, player: int) -> int:
        return self.active.act(env, player)


class AgentPool(Agent):
    """Sample one Agent from a fixed pool for each episode."""

    def __init__(
        self,
        agents: list[Agent],
        *,
        probabilities: np.ndarray | list[float] | None = None,
        seed: int = 0,
    ) -> None:
        if not agents:
            raise ValueError("AgentPool requires at least one agent")
        self._rng = np.random.default_rng(seed)
        self.agents = agents
        if probabilities is None:
            self.probabilities = np.full(len(agents), 1.0 / len(agents))
        else:
            self.probabilities = np.asarray(probabilities, dtype=np.float64)
            if self.probabilities.shape != (len(agents),):
                raise ValueError("AgentPool probabilities length must match agents")
            total = float(self.probabilities.sum())
            if total <= 0.0:
                raise ValueError("AgentPool probabilities must have positive sum")
            self.probabilities = self.probabilities / total
        self.active = self.agents[0]

    @property
    def pool_size(self) -> int:
        return len(self.agents)

    def reset(self) -> None:
        idx = int(self._rng.choice(len(self.agents), p=self.probabilities))
        self.active = self.agents[idx]
        reset = getattr(self.active, "reset", None)
        if reset is not None:
            reset()

    def act(self, env: JunqiEnv, player: int) -> int:
        return self.active.act(env, player)


class PSROPool(Agent):
    """PSRO opponent pool with weight-swapping for learned opponents.

    Holds *scripted* agents (heuristic, random, ...) and *learned* agents that
    share one Algorithm via frozen weight snapshots.  On each reset() one entry
    is sampled according to *probabilities*; if the entry is learned, its
    weight snapshot is loaded into the shared Algorithm before play.
    """

    def __init__(
        self,
        *,
        scripted: list[Agent],
        adapter: Agent,
        weight_setters: list,
        probabilities: np.ndarray | None = None,
        seed: int = 0,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self.scripted = scripted
        self.adapter = adapter
        self.weight_setters = weight_setters
        n_total = len(scripted) + len(weight_setters)
        if probabilities is None:
            self.probabilities = np.full(n_total, 1.0 / n_total)
        else:
            self.probabilities = np.asarray(probabilities, dtype=np.float64)
            self.probabilities /= self.probabilities.sum()
        self._active: Agent = scripted[0] if scripted else adapter

    @property
    def pool_size(self) -> int:
        return len(self.scripted) + len(self.weight_setters)

    def add_snapshot(self, weight_setter) -> None:
        """Append a new learned weight snapshot and rebalance to uniform."""
        self.weight_setters.append(weight_setter)
        n = self.pool_size
        self.probabilities = np.full(n, 1.0 / n)

    def reset(self) -> None:
        idx = int(self._rng.choice(self.pool_size, p=self.probabilities))
        if idx < len(self.scripted):
            self._active = self.scripted[idx]
        else:
            snap_idx = idx - len(self.scripted)
            self.weight_setters[snap_idx]()
            self._active = self.adapter
        reset_fn = getattr(self._active, "reset", None)
        if reset_fn is not None:
            reset_fn()

    def act(self, env: JunqiEnv, player: int) -> int:
        return self._active.act(env, player)


def make_sb3_opponent(name: str, *, seed: int) -> Agent:
    if name == "mixed":
        return OpponentPool(["heuristic", "random"], seed=seed)
    if name == "oracle_mix":
        # Mostly visible-information baselines, with occasional full-info oracle
        # pressure.  Repetition is intentional and acts as simple weighting.
        return OpponentPool(["heuristic", "heuristic", "random", "oracle"], seed=seed)
    return make_fixed_opponent(name, seed=seed)


class RecoveredRewardPotential:
    """Bounded full-state potential derived from the recovered evaluator.

    Used only during training.  Taking differences of this value across a
    transition supplies dense credit while preserving the terminal objective
    when ``gamma=1``.
    """

    def __init__(self, *, normalizer: float = 3000.0) -> None:
        if normalizer <= 0.0:
            raise ValueError("RecoveredRewardPotential normalizer must be > 0")
        self.normalizer = float(normalizer)
        self._evaluator = RecoveredSearchAgent(depth=1, top_k=1, tie_break="first", seed=0)

    def __call__(self, env: JunqiEnv, player: int) -> float:
        raw = self._evaluator.evaluate(env, player)
        return float(np.tanh(raw / self.normalizer))


class JunqiSB3Env(GymEnvBase):  # type: ignore[misc]
    metadata = {"render_modes": ["text"]}

    def __init__(
        self,
        cfg: GameConfig,
        *,
        opponent: Agent | None = None,
        opponent_name: str = "heuristic",
        seed: int = 0,
        alternate_player: bool = True,
        reward_potential=None,
        reward_potential_coeff: float = 0.0,
        reward_potential_gamma: float = 1.0,
    ) -> None:
        if gym is None or spaces is None:  # pragma: no cover
            raise ImportError("Install gymnasium and stable-baselines3 to use JunqiSB3Env")
        super().__init__()
        self.cfg = cfg
        self.env = JunqiEnv(cfg)
        self.opponent = opponent or make_sb3_opponent(opponent_name, seed=seed + 17)
        self.alternate_player = bool(alternate_player)
        self.reward_potential = reward_potential
        self.reward_potential_coeff = float(reward_potential_coeff)
        self.reward_potential_gamma = float(reward_potential_gamma)
        self.ppo_player = 0
        self.episode_idx = 0
        self._rng = np.random.default_rng(seed)
        self.action_space = spaces.Discrete(cfg.num_actions)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.env.obs_size,),
            dtype=np.float32,
        )

    def _map_action(self, action: int) -> int:
        legal = self.env.legal_actions(self.ppo_player)
        if not legal:
            return 0
        return legal[int(action) % len(legal)]

    def _reward_potential_value(self) -> float:
        if self.reward_potential is None or self.env.done:
            return 0.0
        return self.reward_potential_coeff * float(self.reward_potential(self.env, self.ppo_player))

    def _opponent_until_agent_turn(self) -> tuple[float, bool]:
        reward = 0.0
        while not self.env.done and self.env.current_player != self.ppo_player:
            p = self.env.current_player
            legal = self.env.legal_actions(p)
            if not legal:
                self.env.done = True
                self.env.winner = 1 - p
                break
            action = self.opponent.act(self.env, p)
            _, _, _, info = self.env.step(action)
            reward += float(info.get("shaping", (0.0, 0.0))[self.ppo_player])
        if self.env.done:
            reward += terminal_reward(self.env.winner, self.ppo_player, self.cfg.draw_penalty)

        return reward, self.env.done
    def _reflect_board_lr(self) -> None:
        """Reflect board arrays horizontally (left-right symmetry augmentation).

        The junqi board is symmetric: camps, HQ, railway and mountain border
        all map to themselves under col → width-1-col.  So flipping the initial
        setup produces an equivalent game from the model's perspective.
        """
        board = self.env.board
        if board is None:
            return
        w = self.cfg.width
        board.owner = board.owner[:, ::-1].copy()
        board.piece = board.piece[:, ::-1].copy()
        board.revealed = board.revealed[:, ::-1].copy()
        board.move_counts = board.move_counts[:, ::-1].copy()
        board.rail_turned = board.rail_turned[:, ::-1].copy()
        board.belief_min_rank = board.belief_min_rank[:, ::-1].copy()
        board.cannot_be_mine_flag = board.cannot_be_mine_flag[:, ::-1].copy()
        board.belief_possible = board.belief_possible[:, ::-1].copy()
        if board.last_move is not None:
            (lr, lc), (tr, tc) = board.last_move
            board.last_move = ((lr, w - 1 - lc), (tr, w - 1 - tc))
        if board.last_combat is not None:
            result = board.last_combat
            (lr, lc), (tr, tc) = result.from_rc, result.to_rc
            result.from_rc = (lr, w - 1 - lc)
            result.to_rc = (tr, w - 1 - tc)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.episode_idx += 1
        if self.alternate_player:
            self.ppo_player = self.episode_idx % 2
        self.env.reset(seed=int(self._rng.integers(0, 2**31 - 1)))
        if self.cfg.board_type == "junqi" and self._rng.random() < 0.5:
            self._reflect_board_lr()
        reset_opponent = getattr(self.opponent, "reset", None)
        if reset_opponent is not None:
            reset_opponent()
        reward, done = self._opponent_until_agent_turn()
        obs = self.env.observe(self.ppo_player).astype(np.float32)
        return obs, {"ppo_player": self.ppo_player, "pre_step_reward": reward, "done": done}

    def step(self, action: int):
        if self.env.done:
            obs = self.env.observe(self.ppo_player).astype(np.float32)
            return obs, 0.0, True, False, {"winner": self.env.winner}

        potential_before = self._reward_potential_value()
        reward = 0.0
        mapped_action = self._map_action(action)
        _, _, _, info = self.env.step(mapped_action)
        reward += float(info.get("shaping", (0.0, 0.0))[self.ppo_player])
        if self.env.done:
            reward += terminal_reward(self.env.winner, self.ppo_player, self.cfg.draw_penalty)
        else:
            opp_reward, _ = self._opponent_until_agent_turn()
            reward += opp_reward
        potential_shaping = self.reward_potential_gamma * self._reward_potential_value() - potential_before
        reward += potential_shaping
        obs = self.env.observe(self.ppo_player).astype(np.float32)
        return obs, float(reward), bool(self.env.done), False, {
            "winner": self.env.winner,
            "reward_potential_shaping": float(potential_shaping),
        }

    def render(self):
        return self.env.render(viewer=self.ppo_player)


class SB3AgentAdapter(Agent):
    def __init__(self, model, *, deterministic: bool = True) -> None:
        self.model = model
        self.deterministic = bool(deterministic)

    def act(self, env: JunqiEnv, player: int) -> int:
        obs = env.observe(player).astype(np.float32)
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        legal = env.legal_actions(player)
        if not legal:
            return 0
        return legal[int(action) % len(legal)]
