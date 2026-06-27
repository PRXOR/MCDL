"""轻量 PPO / actor-critic baseline。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..game.config import GameConfig
from ..game.env import JunqiEnv
from .base import Agent
from .value_network import PolicyValueNet, build_policy_value_net


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    neg_inf = torch.finfo(logits.dtype).min
    return torch.where(mask, logits, torch.full_like(logits, neg_inf))


@dataclass
class PPOTrajectory:
    obs: list[np.ndarray]
    mask: list[np.ndarray]
    action: list[int]
    old_logp: list[float]
    value: list[float]
    reward: list[float]
    done: list[bool]


class PPOAgent(Agent):
    def __init__(
        self,
        cfg: GameConfig,
        net_cfg: dict,
        *,
        lr: float = 3e-4,
        gamma: float = 1.0,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        device: str = "cpu",
        seed: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.clip_eps = float(clip_eps)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.net = build_policy_value_net(cfg, net_cfg).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self._rng = np.random.default_rng(seed)
        self._hidden: dict[int, torch.Tensor] = {}

    @property
    def is_recurrent(self) -> bool:
        return hasattr(self.net, "forward_step")

    def reset_memory(self, player: int | None = None) -> None:
        if player is None:
            self._hidden.clear()
        else:
            self._hidden.pop(player, None)

    @torch.no_grad()
    def act_with_info(
        self,
        env: JunqiEnv,
        player: int,
        *,
        stochastic: bool = True,
        temperature: float = 1.0,
    ) -> tuple[int, float, float]:
        obs = env.observe(player)
        mask = env.legal_mask(player)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        if self.is_recurrent:
            hidden = self._hidden.get(player)
            if hidden is None:
                hidden = self.net.initial_hidden(1, self.device)  # type: ignore[attr-defined]
            logits, value, next_hidden = self.net.forward_step(obs_t, hidden)  # type: ignore[attr-defined]
            self._hidden[player] = next_hidden.detach()
        else:
            logits, value = self.net(obs_t)
        logits = _masked_logits(logits, mask_t)
        sample_logits = logits / max(float(temperature), 1e-6)
        dist = torch.distributions.Categorical(logits=sample_logits)
        if stochastic:
            action_t = dist.sample()
        else:
            action_t = logits.argmax(dim=1)
        logp = dist.log_prob(action_t)
        return int(action_t.item()), float(logp.item()), float(value.item())

    def act(self, env: JunqiEnv, player: int) -> int:
        action, _, _ = self.act_with_info(env, player, stochastic=True)
        return action

    def sample_act(self, env: JunqiEnv, player: int, *, temperature: float = 1.0) -> int:
        action, _, _ = self.act_with_info(env, player, stochastic=True, temperature=temperature)
        return action

    def greedy_act(self, env: JunqiEnv, player: int) -> int:
        action, _, _ = self.act_with_info(env, player, stochastic=False)
        return action

    def update(
        self,
        obs: np.ndarray,
        masks: np.ndarray,
        actions: np.ndarray,
        old_logp: np.ndarray,
        returns: np.ndarray,
        advantages: np.ndarray,
        *,
        epochs: int,
        batch_size: int,
        seed: int,
        sequences: list[dict[str, np.ndarray]] | None = None,
    ) -> dict[str, float]:
        if self.is_recurrent:
            if sequences is None:
                raise ValueError("recurrent PPO update requires rollout sequences")
            return self.update_sequences(sequences, epochs=epochs, seed=seed)
        rng = np.random.default_rng(seed)
        adv = advantages.astype(np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(obs)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "updates": 0.0}
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                o = torch.as_tensor(obs[idx], dtype=torch.float32, device=self.device)
                m = torch.as_tensor(masks[idx], dtype=torch.bool, device=self.device)
                a = torch.as_tensor(actions[idx], dtype=torch.int64, device=self.device)
                old = torch.as_tensor(old_logp[idx], dtype=torch.float32, device=self.device)
                ret = torch.as_tensor(returns[idx], dtype=torch.float32, device=self.device)
                advantage = torch.as_tensor(adv[idx], dtype=torch.float32, device=self.device)

                logits, value = self.net(o)
                logits = _masked_logits(logits, m)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(a)
                ratio = torch.exp(logp - old)
                clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
                policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
                value_loss = F.mse_loss(value, ret)
                entropy = dist.entropy().mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
                self.opt.step()

                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(entropy.item())
                stats["updates"] += 1.0
        denom = max(stats["updates"], 1.0)
        return {k: (v / denom if k != "updates" else v) for k, v in stats.items()}

    def update_sequences(
        self,
        sequences: list[dict[str, np.ndarray]],
        *,
        epochs: int,
        seed: int,
    ) -> dict[str, float]:
        rng = np.random.default_rng(seed)
        all_adv = np.concatenate([s["advantage"] for s in sequences if len(s["advantage"]) > 0], axis=0).astype(np.float32)
        adv_mean = float(all_adv.mean()) if len(all_adv) else 0.0
        adv_std = float(all_adv.std()) if len(all_adv) else 1.0
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "updates": 0.0}
        seqs = [s for s in sequences if len(s["obs"]) > 0]
        for _ in range(epochs):
            for idx in rng.permutation(len(seqs)):
                seq = seqs[int(idx)]
                obs = torch.as_tensor(seq["obs"], dtype=torch.float32, device=self.device)
                masks = torch.as_tensor(seq["mask"], dtype=torch.bool, device=self.device)
                actions = torch.as_tensor(seq["action"], dtype=torch.int64, device=self.device)
                old_logp = torch.as_tensor(seq["old_logp"], dtype=torch.float32, device=self.device)
                returns = torch.as_tensor(seq["return"], dtype=torch.float32, device=self.device)
                advantages = (seq["advantage"].astype(np.float32) - adv_mean) / (adv_std + 1e-8)
                advantage_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)

                logits, value = self.net.forward_sequence(obs)  # type: ignore[attr-defined]
                logits = _masked_logits(logits, masks)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(actions)
                ratio = torch.exp(logp - old_logp)
                clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
                policy_loss = -torch.min(ratio * advantage_t, clipped * advantage_t).mean()
                value_loss = F.mse_loss(value, returns)
                entropy = dist.entropy().mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
                self.opt.step()

                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(entropy.item())
                stats["updates"] += 1.0
        denom = max(stats["updates"], 1.0)
        return {k: (v / denom if k != "updates" else v) for k, v in stats.items()}

    def state_dict(self) -> dict:
        return {"net": self.net.state_dict(), "gamma": self.gamma}

    def load_state_dict(self, sd: dict) -> None:
        self.net.load_state_dict(sd["net"])
        self.gamma = float(sd.get("gamma", self.gamma))


class PPOGreedyAgent(Agent):
    def __init__(self, agent: PPOAgent) -> None:
        self.agent = agent

    def act(self, env: JunqiEnv, player: int) -> int:
        return self.agent.greedy_act(env, player)

    def reset_memory(self) -> None:
        self.agent.reset_memory()


class PPOStochasticAgent(Agent):
    def __init__(self, agent: PPOAgent, *, temperature: float = 1.0) -> None:
        self.agent = agent
        self.temperature = float(temperature)

    def act(self, env: JunqiEnv, player: int) -> int:
        return self.agent.sample_act(env, player, temperature=self.temperature)

    def reset_memory(self) -> None:
        self.agent.reset_memory()


class PPOAnnealedStochasticAgent(Agent):
    def __init__(self, agent: PPOAgent, *, start: float = 1.0, end: float = 0.25, power: float = 1.0) -> None:
        self.agent = agent
        self.start = float(start)
        self.end = float(end)
        self.power = float(power)

    def temperature(self, env: JunqiEnv) -> float:
        progress = min(max(env.move_count / max(env.cfg.max_moves, 1), 0.0), 1.0)
        return self.end + (self.start - self.end) * ((1.0 - progress) ** max(self.power, 1e-6))

    def act(self, env: JunqiEnv, player: int) -> int:
        return self.agent.sample_act(env, player, temperature=self.temperature(env))

    def reset_memory(self) -> None:
        self.agent.reset_memory()


def copy_nfsp_policy_to_ppo(policy: nn.Module, ppo_net: PolicyValueNet) -> None:
    """把 CNN NFSP average policy 权重拷贝到 PPO policy 路径。"""
    if not hasattr(policy, "conv") or not hasattr(policy, "head"):
        raise ValueError("只支持从 CNN NFSP policy 初始化 PPO")
    ppo_net.trunk.load_state_dict(policy.conv.state_dict())
    for src, dst in zip(policy.head[:-1], ppo_net.head):
        if hasattr(src, "state_dict") and src.state_dict():
            dst.load_state_dict(src.state_dict())
    ppo_net.policy.load_state_dict(policy.head[-1].state_dict())
