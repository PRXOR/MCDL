"""DQN 最佳响应学习器。

作为独立可用的 RL 智能体，同时充当 NFSP 的 RL 组件（最佳响应）。
特性：ε-greedy 探索、target 网络、Huber loss、合法动作掩码。

注意（非完全信息 / 自博弈设定）：
    经验从"单个玩家视角"收集——obs 是该玩家观测，reward 是其终局回报，
    next_obs 是其下一次轮到自己时的观测。由 selfplay 负责把每个玩家的转移正确配对。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..game.config import GameConfig
from ..game import encoding
from ..game.env import JunqiEnv
from ..train.buffers import ReplayBuffer
from .base import Agent
from .networks import build_q_network, masked_argmax


class DQNAgent(Agent):
    def __init__(
        self,
        cfg: GameConfig,
        net_cfg: dict,
        *,
        lr: float = 1e-3,
        gamma: float = 1.0,
        buffer_size: int = 100_000,
        batch_size: int = 128,
        target_update_every: int = 1000,
        epsilon_start: float = 0.1,
        epsilon_end: float = 0.01,
        epsilon_decay_steps: int = 100_000,
        min_buffer_to_learn: int = 1000,
        double_dqn: bool = False,
        dueling_dqn: bool = False,
        canonical_view: bool = False,
        device: str = "cpu",
        seed: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_every = target_update_every
        self.eps_start = epsilon_start
        self.eps_end = epsilon_end
        self.eps_decay = epsilon_decay_steps
        self.min_buffer = min_buffer_to_learn
        self.double_dqn = double_dqn
        self.dueling_dqn = dueling_dqn
        self.canonical_view = canonical_view

        self.q = build_q_network(cfg, net_cfg, dueling=dueling_dqn).to(self.device)
        self.target = build_q_network(cfg, net_cfg, dueling=dueling_dqn).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

        self.buffer = ReplayBuffer(buffer_size, self._obs_dim(), cfg.num_actions)
        self._rng = np.random.default_rng(seed)
        self._torch_gen = torch.Generator(device="cpu")
        if seed is not None:
            self._torch_gen.manual_seed(seed)
        self.learn_steps = 0

    def _obs_dim(self) -> int:
        from ..game.encoding import obs_size
        return obs_size(self.cfg)

    # ---------------------------------------------------------------- 策略

    def epsilon(self) -> float:
        frac = min(1.0, self.learn_steps / max(1, self.eps_decay))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    @torch.no_grad()
    def greedy_action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        q = self.q(obs_t)
        return int(masked_argmax(q, mask_t).item())

    def act(self, env: JunqiEnv, player: int) -> int:
        """ε-greedy（探索用于训练）。评估时用 greedy_action。"""
        obs = env.observe(player)
        mask = env.legal_mask(player)
        if self.canonical_view:
            obs = encoding.canonicalize_observation(obs, self.cfg, player)
            mask = encoding.canonicalize_mask(mask, self.cfg, player)
        legal = np.where(mask)[0]
        if len(legal) == 0:
            raise RuntimeError("DQNAgent: 无合法动作")
        if self._rng.random() < self.epsilon():
            action = int(self._rng.choice(legal))
        else:
            action = self.greedy_action(obs, mask)
        if self.canonical_view:
            return encoding.decanonicalize_action(action, self.cfg, player)
        return action

    def greedy_env_action(self, env: JunqiEnv, player: int) -> int:
        """评估用 greedy 动作，支持 canonical_view。"""
        obs = env.observe(player)
        mask = env.legal_mask(player)
        if self.canonical_view:
            obs = encoding.canonicalize_observation(obs, self.cfg, player)
            mask = encoding.canonicalize_mask(mask, self.cfg, player)
        action = self.greedy_action(obs, mask)
        if self.canonical_view:
            return encoding.decanonicalize_action(action, self.cfg, player)
        return action

    # ---------------------------------------------------------------- 学习

    def learn(self) -> float | None:
        if len(self.buffer) < max(self.batch_size, self.min_buffer):
            return None
        batch = self.buffer.sample(self.batch_size, self._rng)
        obs = torch.as_tensor(batch["obs"], device=self.device)
        action = torch.as_tensor(batch["action"], device=self.device)
        reward = torch.as_tensor(batch["reward"], device=self.device)
        discount = torch.as_tensor(batch["discount"], device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], device=self.device)
        next_mask = torch.as_tensor(batch["next_mask"], device=self.device)
        done = torch.as_tensor(batch["done"], device=self.device)

        q = self.q(obs).gather(1, action.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(next_obs)
            neg_inf = torch.finfo(next_q.dtype).min
            if self.double_dqn:
                # Double DQN：online net 选动作，target net 估值，降低 max overestimation。
                next_q_online = self.q(next_obs)
                next_q_online = torch.where(
                    next_mask, next_q_online, torch.full_like(next_q_online, neg_inf)
                )
                next_action = next_q_online.argmax(dim=1, keepdim=True)
                best_next = next_q.gather(1, next_action).squeeze(1)
            else:
                next_q = torch.where(next_mask, next_q, torch.full_like(next_q, neg_inf))
                best_next = next_q.max(dim=1).values
            # 若某行无合法动作（终局），max 会取到 -inf；用 done 屏蔽，置 0。
            best_next = torch.where(
                done > 0.5, torch.zeros_like(best_next), best_next
            )
            target = reward + discount * (1.0 - done) * best_next

        loss = self.loss_fn(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_update_every == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    # ---------------------------------------------------------------- 存取

    def state_dict(self) -> dict:
        return {
            "q": self.q.state_dict(),
            "learn_steps": self.learn_steps,
            "double_dqn": self.double_dqn,
            "dueling_dqn": self.dueling_dqn,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.q.load_state_dict(sd["q"])
        self.target.load_state_dict(self.q.state_dict())
        self.learn_steps = sd.get("learn_steps", 0)
