"""随机智能体：在合法动作中均匀采样。用作训练对手与评估基线。"""

from __future__ import annotations

import numpy as np

from ..game.env import JunqiEnv
from .base import Agent


class RandomAgent(Agent):
    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, env: JunqiEnv, player: int) -> int:
        moves = env.legal_actions(player)
        if not moves:
            raise RuntimeError("RandomAgent: 无合法动作可选")
        return int(self._rng.choice(moves))
