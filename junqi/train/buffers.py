"""经验缓冲区：环形回放（DQN）与 reservoir（NFSP 监督学习）。

ReplayBuffer    : 固定容量环形覆盖，均匀采样近期经验（最近 N 条）。
ReservoirBuffer : 容量满后按 Algorithm R 做"水库抽样"，使得任意时刻缓冲内的样本
                  近似为"全部历史样本的均匀子集"——这是 NFSP 学习平均策略的关键。

两者都用 numpy 预分配数组存储，避免 Python list 开销；采样返回 numpy 批。
"""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    """DQN 环形回放。存 (obs, action, reward, next_obs, next_mask, done)。"""

    def __init__(self, capacity: int, obs_dim: int, num_actions: int) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_mask = np.zeros((self.capacity, num_actions), dtype=bool)
        self.action = np.zeros(self.capacity, dtype=np.int64)
        self.reward = np.zeros(self.capacity, dtype=np.float32)
        self.discount = np.ones(self.capacity, dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=np.float32)
        self._size = 0
        self._next = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
        discount: float = 1.0,
    ) -> None:
        i = self._next
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i] = reward
        self.discount[i] = discount
        self.next_obs[i] = next_obs
        self.next_mask[i] = next_mask
        self.done[i] = 1.0 if done else 0.0
        self._next = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self._size, size=batch_size)
        return {
            "obs": self.obs[idx],
            "action": self.action[idx],
            "reward": self.reward[idx],
            "discount": self.discount[idx],
            "next_obs": self.next_obs[idx],
            "next_mask": self.next_mask[idx],
            "done": self.done[idx],
        }


class ReservoirBuffer:
    """NFSP 监督学习的水库抽样缓冲。存 (obs, action)。

    Algorithm R：见到第 n 个样本（n 从 1 计），
        若未满则直接加入；否则以 capacity/n 概率替换一个随机已存位置。
    保证任意时刻缓冲是历史全部样本的均匀随机子集。
    """

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros(self.capacity, dtype=np.int64)
        self._size = 0
        self._seen = 0   # 历史累计见到的样本数 n
        self._expert_size = 0

    def __len__(self) -> int:
        return self._size

    @property
    def total_seen(self) -> int:
        return self._seen

    @property
    def expert_size(self) -> int:
        return min(self._expert_size, self._size)

    def add(self, obs: np.ndarray, action: int, rng: np.random.Generator) -> None:
        self._seen += 1
        if self._size < self.capacity:
            i = self._size
            self.obs[i] = obs
            self.action[i] = action
            self._size += 1
            return
        # 已满：以 capacity/seen 概率替换
        j = int(rng.integers(0, self._seen))
        if j < self.capacity:
            self.obs[j] = obs
            self.action[j] = action

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self._size, size=batch_size)
        return {"obs": self.obs[idx], "action": self.action[idx]}

    def sample_mixed(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        expert_fraction: float,
    ) -> dict[str, np.ndarray]:
        expert_n = int(round(batch_size * expert_fraction))
        expert_n = min(max(expert_n, 0), batch_size)
        if self.expert_size <= 0 or expert_n <= 0:
            return self.sample(batch_size, rng)
        regular_n = batch_size - expert_n
        expert_idx = rng.integers(0, self.expert_size, size=expert_n)
        if regular_n > 0:
            regular_idx = rng.integers(0, self._size, size=regular_n)
            idx = np.concatenate([expert_idx, regular_idx])
            rng.shuffle(idx)
        else:
            idx = expert_idx
        return {"obs": self.obs[idx], "action": self.action[idx]}

    def mark_existing_as_expert(self) -> None:
        self._expert_size = self._size

    def state_dict(self) -> dict:
        """只保存已使用部分，避免 checkpoint 写入未初始化容量。"""
        return {
            "capacity": self.capacity,
            "obs": torch.as_tensor(self.obs[: self._size].copy()),
            "action": torch.as_tensor(self.action[: self._size].copy()),
            "size": self._size,
            "seen": self._seen,
            "expert_size": self.expert_size,
        }

    def load_state_dict(self, sd: dict) -> None:
        size = int(sd.get("size", len(sd["action"])))
        if size > self.capacity:
            raise ValueError(
                f"reservoir checkpoint size {size} exceeds capacity {self.capacity}"
            )
        obs = sd["obs"][:size]
        action = sd["action"][:size]
        if hasattr(obs, "detach"):
            obs = obs.detach().cpu().numpy()
        if hasattr(action, "detach"):
            action = action.detach().cpu().numpy()
        self.obs[:size] = obs
        self.action[:size] = action
        self._size = size
        self._seen = int(sd.get("seen", size))
        self._expert_size = min(int(sd.get("expert_size", 0)), self._size)
