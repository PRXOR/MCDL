"""NFSP：Neural Fictitious Self-Play（Heinrich & Silver, 2016）。

一个 NFSP 智能体内部持有两套学习器：
    RL（DQN）        ：对【对手平均策略】学最佳响应（best response, BR）。
    SL（平均策略网络）：监督模仿【自身历史最佳响应行为】，得到平均策略 Π。

行为采样（anticipatory dynamics）：
    每局开始为该 episode 抽一次模式——以概率 η 用 BR(RL)，否则用平均策略 Π(SL)。
    （论文按 episode 固定模式；也可逐步抽样。这里逐步抽样以增加数据多样性，
      并在"走 BR 的那些步"把 (obs, action) 存入 SL reservoir 作为模仿目标。）

自博弈中由【同一个 NFSP 智能体】执双方棋（参数共享，对称博弈常用做法）。
selfplay 负责把双方转移分别喂回本智能体的 RL 回放。

最终对弈/评估应使用平均策略网络 Π —— NFSP 理论上 Π 收敛到近似纳什均衡。
"""

from __future__ import annotations

import copy
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..game.config import GameConfig
from ..game import encoding
from ..game.encoding import obs_size
from ..game.env import JunqiEnv
from .base import Agent
from .dqn import DQNAgent
from .networks import build_network, masked_argmax, masked_softmax
from ..train.buffers import ReservoirBuffer


class NFSPAgent(Agent):
    def __init__(
        self,
        cfg: GameConfig,
        net_cfg: dict,
        nfsp_cfg: dict,
        *,
        device: str = "cpu",
        seed: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.eta = float(nfsp_cfg.get("anticipatory_eta", 0.1))
        self.batch_size = int(nfsp_cfg.get("batch_size", 128))
        self.min_buffer = int(nfsp_cfg.get("min_buffer_to_learn", 1000))
        self.rl_only_br_transitions = bool(
            nfsp_cfg.get("rl_only_br_transitions", False)
        )
        self.canonical_view = bool(nfsp_cfg.get("canonical_view", False))
        self.n_step_return = max(1, int(nfsp_cfg.get("n_step_return", 1)))
        self._rng = np.random.default_rng(seed)

        # RL 最佳响应（复用 DQNAgent）
        self.rl = DQNAgent(
            cfg,
            net_cfg,
            lr=float(nfsp_cfg.get("rl_lr", 1e-3)),
            gamma=float(nfsp_cfg.get("gamma", 1.0)),
            buffer_size=int(nfsp_cfg.get("rl_buffer_size", 100_000)),
            batch_size=self.batch_size,
            target_update_every=int(nfsp_cfg.get("target_update_every", 1000)),
            epsilon_start=float(nfsp_cfg.get("epsilon_start", 0.1)),
            epsilon_end=float(nfsp_cfg.get("epsilon_end", 0.01)),
            epsilon_decay_steps=int(nfsp_cfg.get("epsilon_decay_steps", 100_000)),
            min_buffer_to_learn=self.min_buffer,
            double_dqn=bool(nfsp_cfg.get("double_dqn", False)),
            dueling_dqn=bool(nfsp_cfg.get("dueling_dqn", False)),
            canonical_view=self.canonical_view,
            device=device,
            seed=seed,
        )

        # SL 平均策略网络
        self.policy = build_network(cfg, net_cfg).to(self.device)
        self.sl_opt = torch.optim.Adam(
            self.policy.parameters(), lr=float(nfsp_cfg.get("sl_lr", 1e-3))
        )
        self.sl_buffer = ReservoirBuffer(
            int(nfsp_cfg.get("sl_buffer_size", 200_000)), obs_size(cfg)
        )
        self.sl_loss_fn = nn.CrossEntropyLoss()
        self.expert_reg_weight = float(nfsp_cfg.get("expert_reg_weight", 0.0))
        self.expert_reg_steps = int(nfsp_cfg.get("expert_reg_steps", 0))
        self.expert_reg_temperature = float(nfsp_cfg.get("expert_reg_temperature", 1.0))
        self.expert_policy: nn.Module | None = None
        self.expert_sl_fraction = float(nfsp_cfg.get("expert_sl_fraction", 0.0))

        self.learn_every = int(nfsp_cfg.get("learn_every", 1))
        self.sl_freeze_steps = int(nfsp_cfg.get("sl_freeze_steps", 0))
        self._step_counter = 0
        self.sl_learn_steps = 0
        # 每个玩家本 episode 的行为模式：True=最佳响应(BR/RL)，False=平均策略(SL)
        self._use_br: dict[int, bool] = {0: True, 1: True}
        self._last_action_was_br: dict[int, bool] = {0: True, 1: True}
        self._nstep: dict[int, deque] = {0: deque(), 1: deque()}

    # ---------------------------------------------------------------- episode

    def begin_episode(self) -> None:
        # 为双方各抽一次本局模式（anticipatory）
        self._use_br = {
            0: self._rng.random() < self.eta,
            1: self._rng.random() < self.eta,
        }
        self._nstep = {0: deque(), 1: deque()}

    # ---------------------------------------------------------------- 行为

    @torch.no_grad()
    def average_action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """按平均策略 Π 采样一个合法动作。"""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        probs = masked_softmax(self.policy(obs_t), mask_t).squeeze(0).cpu().numpy()
        s = probs.sum()
        if s <= 0:  # 兜底：均匀
            legal = np.where(mask)[0]
            return int(self._rng.choice(legal))
        probs = probs / s
        return int(self._rng.choice(len(probs), p=probs))

    @torch.no_grad()
    def greedy_average_action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """平均策略的贪婪动作（评估/对弈用，确定性更强）。"""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        logits = self.policy(obs_t)
        return int(masked_argmax(logits, mask_t).item())

    def act(self, env: JunqiEnv, player: int) -> int:
        """训练期行为：按本局模式走 BR 或 Π；走 BR 时把样本存入 SL reservoir。"""
        obs = env.observe(player)
        mask = env.legal_mask(player)
        policy_obs = self._canonical_obs(obs, player)
        policy_mask = self._canonical_mask(mask, player)
        if self._use_br.get(player, True):
            action = self.rl.act(env, player)          # ε-greedy 最佳响应
            # 仅"最佳响应行为"作为平均策略的模仿目标
            policy_action = self._canonical_action(action, player)
            self.sl_buffer.add(policy_obs, policy_action, self._rng)
            self._last_action_was_br[player] = True
        else:
            policy_action = self.average_action(policy_obs, policy_mask)
            action = self._decanonical_action(policy_action, player)
            self._last_action_was_br[player] = False
        return action

    def act_average_policy(self, env: JunqiEnv, player: int, *, stochastic: bool) -> int:
        obs = env.observe(player)
        mask = env.legal_mask(player)
        obs = self._canonical_obs(obs, player)
        mask = self._canonical_mask(mask, player)
        if stochastic:
            action = self.average_action(obs, mask)
        else:
            action = self.greedy_average_action(obs, mask)
        return self._decanonical_action(action, player)

    def last_action_was_br(self, player: int) -> bool:
        """返回该玩家最近一次 act() 是否使用 BR/RL 模式。供 selfplay 归档 transition。"""
        return self._last_action_was_br.get(player, True)

    # ---------------------------------------------------------------- 学习

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
        *,
        was_br: bool = True,
        player: int = 0,
    ) -> None:
        obs = self._canonical_obs(obs, player)
        action = self._canonical_action(action, player)
        next_obs = self._canonical_obs(next_obs, player)
        next_mask = self._canonical_mask(next_mask, player)
        # RL 最佳响应经验。默认保留旧行为；开启 rl_only_br_transitions 后，只让
        # BR 行为进入 DQN replay，避免 average-policy 行为污染 best-response 目标。
        if was_br or not self.rl_only_br_transitions:
            self._observe_rl_transition(player, obs, action, reward, next_obs, next_mask, done)
        self._step_counter += 1
        if self._step_counter % self.learn_every == 0:
            self.rl.learn()
            self._sl_learn()

    def _observe_rl_transition(
        self,
        player: int,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
    ) -> None:
        if self.n_step_return <= 1:
            self.rl.buffer.add(
                obs, action, reward, next_obs, next_mask, done, discount=self.rl.gamma
            )
            return
        q = self._nstep[player]
        q.append((obs, action, reward, next_obs, next_mask, done))
        if len(q) >= self.n_step_return:
            self._flush_one_nstep(player)
        if done:
            while q:
                self._flush_one_nstep(player)

    def _flush_one_nstep(self, player: int) -> None:
        q = self._nstep[player]
        reward = 0.0
        discount = 1.0
        last_next_obs = q[0][3]
        last_next_mask = q[0][4]
        last_done = q[0][5]
        steps = min(len(q), self.n_step_return)
        for i in range(steps):
            _, _, r, nobs, nmask, done = q[i]
            reward += discount * float(r)
            last_next_obs = nobs
            last_next_mask = nmask
            last_done = bool(done)
            if last_done:
                discount = 0.0
                break
            discount *= self.rl.gamma
        obs, action, *_ = q.popleft()
        self.rl.buffer.add(
            obs,
            action,
            reward,
            last_next_obs,
            last_next_mask,
            last_done,
            discount=discount,
        )

    def _sl_learn(self) -> float | None:
        if self._step_counter < self.sl_freeze_steps:
            return None
        if len(self.sl_buffer) < max(self.batch_size, self.min_buffer):
            return None
        if self.expert_sl_fraction > 0.0:
            batch = self.sl_buffer.sample_mixed(
                self.batch_size,
                self._rng,
                expert_fraction=self.expert_sl_fraction,
            )
        else:
            batch = self.sl_buffer.sample(self.batch_size, self._rng)
        obs = torch.as_tensor(batch["obs"], device=self.device)
        target = torch.as_tensor(batch["action"], device=self.device)
        logits = self.policy(obs)
        loss = self.sl_loss_fn(logits, target)
        if self._use_expert_regularization():
            temperature = max(self.expert_reg_temperature, 1e-6)
            assert self.expert_policy is not None
            with torch.no_grad():
                expert_logits = self.expert_policy(obs) / temperature
                expert_probs = F.softmax(expert_logits, dim=1)
            log_probs = F.log_softmax(logits / temperature, dim=1)
            kl_loss = F.kl_div(log_probs, expert_probs, reduction="batchmean") * (temperature ** 2)
            loss = loss + self.expert_reg_weight * kl_loss
        self.sl_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
        self.sl_opt.step()
        self.sl_learn_steps += 1
        return float(loss.item())

    def set_expert_policy_anchor_from_current(self) -> None:
        """冻结当前 average policy，作为后续 SL 更新的教师约束。"""
        self.expert_policy = copy.deepcopy(self.policy).to(self.device)
        self.expert_policy.eval()
        for p in self.expert_policy.parameters():
            p.requires_grad_(False)

    def _use_expert_regularization(self) -> bool:
        if self.expert_policy is None or self.expert_reg_weight <= 0.0:
            return False
        if self.expert_reg_steps <= 0:
            return True
        return self._step_counter <= self.expert_reg_steps

    # ---------------------------------------------------------------- canonical view

    def _canonical_obs(self, obs: np.ndarray, player: int) -> np.ndarray:
        if not self.canonical_view:
            return obs
        return encoding.canonicalize_observation(obs, self.cfg, player)

    def _canonical_mask(self, mask: np.ndarray, player: int) -> np.ndarray:
        if not self.canonical_view:
            return mask
        return encoding.canonicalize_mask(mask, self.cfg, player)

    def _canonical_action(self, action: int, player: int) -> int:
        if not self.canonical_view:
            return action
        return encoding.canonicalize_action(action, self.cfg, player)

    def _decanonical_action(self, action: int, player: int) -> int:
        if not self.canonical_view:
            return action
        return encoding.decanonicalize_action(action, self.cfg, player)

    # ---------------------------------------------------------------- 存取

    def state_dict(self, *, include_buffers: bool = False) -> dict:
        sd = {
            "rl": self.rl.state_dict(),
            "policy": self.policy.state_dict(),
            "sl_learn_steps": self.sl_learn_steps,
            "step_counter": self._step_counter,
            "sl_freeze_steps": self.sl_freeze_steps,
        }
        if include_buffers:
            sd["sl_buffer"] = self.sl_buffer.state_dict()
        if self.expert_policy is not None:
            sd["expert_policy"] = self.expert_policy.state_dict()
            sd["expert_reg_weight"] = self.expert_reg_weight
            sd["expert_reg_steps"] = self.expert_reg_steps
            sd["expert_reg_temperature"] = self.expert_reg_temperature
        return sd

    def load_state_dict(self, sd: dict) -> None:
        self.rl.load_state_dict(sd["rl"])
        self.policy.load_state_dict(sd["policy"])
        self.sl_learn_steps = sd.get("sl_learn_steps", 0)
        self._step_counter = sd.get("step_counter", self._step_counter)
        if "expert_policy" in sd:
            self.set_expert_policy_anchor_from_current()
            assert self.expert_policy is not None
            self.expert_policy.load_state_dict(sd["expert_policy"])
            self.expert_reg_weight = sd.get("expert_reg_weight", self.expert_reg_weight)
            self.expert_reg_steps = sd.get("expert_reg_steps", self.expert_reg_steps)
            self.expert_reg_temperature = sd.get("expert_reg_temperature", self.expert_reg_temperature)
        if "sl_buffer" in sd:
            self.sl_buffer.load_state_dict(sd["sl_buffer"])


class AveragePolicyAgent(Agent):
    """只用平均策略网络对弈的轻量包装（评估 / CLI 用）。

    可从 NFSPAgent 直接构造，或从 checkpoint 加载。默认贪婪；可设 stochastic=True。
    """

    def __init__(self, nfsp: NFSPAgent, *, stochastic: bool = False) -> None:
        self._nfsp = nfsp
        self.stochastic = stochastic

    def act(self, env: JunqiEnv, player: int) -> int:
        return self._nfsp.act_average_policy(env, player, stochastic=self.stochastic)


class DualAveragePolicyAgent(Agent):
    """双 NFSP agent 的评估包装器：玩家0用 agent0，玩家1用 agent1。

    当前观测编码没有做上下翻转归一化，因此双 agent 训练后每个网络只熟悉自己的
    棋盘朝向。交替先后手评估时必须按实际 player 选择对应网络，不能用单个网络
    同时执两边。
    """

    def __init__(
        self,
        agent0: NFSPAgent,
        agent1: NFSPAgent,
        *,
        stochastic: bool = False,
    ) -> None:
        self._agents = {
            0: AveragePolicyAgent(agent0, stochastic=stochastic),
            1: AveragePolicyAgent(agent1, stochastic=stochastic),
        }

    def act(self, env: JunqiEnv, player: int) -> int:
        return self._agents[player].act(env, player)


class BestResponsePolicyAgent(Agent):
    """评估 NFSP 的 RL/Q-network 贪婪策略，用于诊断 BR 与 average policy 的差距。"""

    def __init__(self, nfsp: NFSPAgent) -> None:
        self._nfsp = nfsp

    def act(self, env: JunqiEnv, player: int) -> int:
        return self._nfsp.rl.greedy_env_action(env, player)
