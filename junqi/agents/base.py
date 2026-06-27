"""Agent 接口。

所有智能体（随机/启发式/DQN/NFSP）实现统一接口，便于在 env 中互换、对战、评估。

约定:
    act(env, player) -> action(int)
        给定环境与当前应行动玩家，返回一个合法动作索引。
        传入整个 env（而非仅 obs）以便智能体按需取观测/掩码/合法动作；
        学习型智能体内部只用观测+掩码，从而保持"非完全信息"约束。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..game.env import JunqiEnv


class Agent(ABC):
    """智能体基类。"""

    @abstractmethod
    def act(self, env: JunqiEnv, player: int) -> int:
        """返回一个合法动作索引。"""
        raise NotImplementedError

    def reset(self) -> None:
        """每局开始时调用（如需清理内部 episode 状态）。默认无操作。"""

    # 便捷工具：子类可复用 ---------------------------------------------------

    @staticmethod
    def observation(env: JunqiEnv, player: int) -> np.ndarray:
        return env.observe(player)

    @staticmethod
    def legal_mask(env: JunqiEnv, player: int) -> np.ndarray:
        return env.legal_mask(player)

    @staticmethod
    def legal_actions(env: JunqiEnv, player: int) -> list[int]:
        return env.legal_actions(player)
