import pytest

from junqi.agents.base import Agent
from junqi.train.sb3_env import AgentPool


class DummyAgent(Agent):
    def __init__(self, action: int) -> None:
        self.action = action
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def act(self, env, player: int) -> int:
        return self.action


def test_agent_pool_resets_selected_agent():
    first = DummyAgent(1)
    second = DummyAgent(2)
    pool = AgentPool([first, second], probabilities=[0.0, 1.0], seed=0)

    pool.reset()

    assert pool.active is second
    assert first.reset_count == 0
    assert second.reset_count == 1


def test_agent_pool_rejects_bad_probabilities():
    agent = DummyAgent(1)
    with pytest.raises(ValueError):
        AgentPool([agent], probabilities=[0.0], seed=0)
    with pytest.raises(ValueError):
        AgentPool([agent], probabilities=[0.5, 0.5], seed=0)
