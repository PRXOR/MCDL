"""评估：两个智能体对战的胜率统计。

为公平起见交替先后手（各执先手一半），返回被评估方(agent_a)的胜/负/和。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..agents.base import Agent
from ..game.config import GameConfig
from ..game.env import JunqiEnv


@dataclass
class EvalResult:
    wins: int
    losses: int
    draws: int
    games: int

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def score(self) -> float:
        """胜=1 和=0.5 负=0 的平均分。"""
        if not self.games:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games

    def __str__(self) -> str:
        return (
            f"games={self.games} win={self.wins} loss={self.losses} draw={self.draws} "
            f"win_rate={self.win_rate:.3f} score={self.score:.3f}"
        )


def play_game(env: JunqiEnv, agent0: Agent, agent1: Agent, seed: int) -> int | None:
    """让 agent0 执玩家0、agent1 执玩家1 对一局。返回 winner(0/1/None)。"""
    for agent in (agent0, agent1):
        reset_memory = getattr(agent, "reset_memory", None)
        if reset_memory is not None:
            reset_memory()
    env.reset(seed=seed)
    agents = {0: agent0, 1: agent1}
    while not env.done:
        p = env.current_player
        if not env.legal_actions(p):
            return 1 - p  # 当前方困毙
        action = agents[p].act(env, p)
        env.step(action)
    return env.winner


def evaluate(
    agent_a: Agent,
    agent_b: Agent,
    cfg: GameConfig,
    *,
    games: int = 200,
    base_seed: int = 10_000,
    start_index: int = 0,
) -> EvalResult:
    """评估 agent_a vs agent_b，交替先后手。统计以 agent_a 视角。"""
    env = JunqiEnv(cfg)
    wins = losses = draws = 0
    for g in range(start_index, start_index + games):
        seed = base_seed + g
        if g % 2 == 0:
            # agent_a 执先手(玩家0)
            winner = play_game(env, agent_a, agent_b, seed)
            a_player = 0
        else:
            # agent_a 执后手(玩家1)
            winner = play_game(env, agent_b, agent_a, seed)
            a_player = 1
        if winner is None:
            draws += 1
        elif winner == a_player:
            wins += 1
        else:
            losses += 1
    return EvalResult(wins=wins, losses=losses, draws=draws, games=games)
