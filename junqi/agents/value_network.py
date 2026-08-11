"""Policy-value 网络：给专家搜索提供 NN 启发式函数。

输入为展平观测，输出：
    policy_logits: 每个动作一个 logit，用于 imitation / move ordering。
    value: 当前 viewer 视角局面价值，范围约 [-1, 1]。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from ..game.config import GameConfig
from ..game.encoding import num_obs_channels


class PolicyValueNet(nn.Module):
    def __init__(
        self,
        cfg: GameConfig,
        *,
        channels: int = 64,
        hidden: Sequence[int] = (128,),
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.c = num_obs_channels(cfg)
        self.h = cfg.height
        self.w = cfg.width
        self.trunk = nn.Sequential(
            nn.Conv2d(self.c, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        layers: list[nn.Module] = []
        prev = channels * self.h * self.w
        for hsz in hidden:
            layers += [nn.Linear(prev, hsz), nn.ReLU()]
            prev = hsz
        self.head = nn.Sequential(*layers)
        self.policy = nn.Linear(prev, cfg.num_actions)
        self.value = nn.Linear(prev, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = obs.shape[0]
        x = obs.view(b, self.c, self.h, self.w)
        x = self.trunk(x).reshape(b, -1)
        x = self.head(x)
        logits = self.policy(x)
        value = torch.tanh(self.value(x)).squeeze(-1)
        return logits, value


class RecurrentPolicyValueNet(nn.Module):
    def __init__(
        self,
        cfg: GameConfig,
        *,
        channels: int = 64,
        hidden: Sequence[int] = (128,),
        recurrent_size: int = 128,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.c = num_obs_channels(cfg)
        self.h = cfg.height
        self.w = cfg.width
        self.recurrent_size = int(recurrent_size)
        self.trunk = nn.Sequential(
            nn.Conv2d(self.c, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        layers: list[nn.Module] = []
        prev = channels * self.h * self.w
        for hsz in hidden:
            layers += [nn.Linear(prev, hsz), nn.ReLU()]
            prev = hsz
        self.head = nn.Sequential(*layers)
        self.feature_size = prev
        self.rnn = nn.GRUCell(prev, self.recurrent_size)
        self.memory_proj = nn.Linear(self.recurrent_size, self.feature_size)
        nn.init.zeros_(self.memory_proj.weight)
        nn.init.zeros_(self.memory_proj.bias)
        self.policy = nn.Linear(self.feature_size, cfg.num_actions)
        self.value = nn.Linear(self.feature_size, 1)

    def initial_hidden(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.zeros(batch_size, self.recurrent_size, device=device)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        x = obs.view(b, self.c, self.h, self.w)
        x = self.trunk(x).reshape(b, -1)
        return self.head(x)

    def forward_step(self, obs: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.encode(obs)
        next_hidden = self.rnn(x, hidden)
        x = x + self.memory_proj(next_hidden)
        logits = self.policy(x)
        value = torch.tanh(self.value(x)).squeeze(-1)
        return logits, value, next_hidden

    def forward_sequence(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.initial_hidden(1, obs.device)
        logits_out: list[torch.Tensor] = []
        values_out: list[torch.Tensor] = []
        for t in range(obs.shape[0]):
            logits, value, hidden = self.forward_step(obs[t : t + 1], hidden)
            logits_out.append(logits.squeeze(0))
            values_out.append(value.squeeze(0))
        return torch.stack(logits_out, dim=0), torch.stack(values_out, dim=0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.initial_hidden(obs.shape[0], obs.device)
        logits, value, _ = self.forward_step(obs, hidden)
        return logits, value


def build_policy_value_net(cfg: GameConfig, net_cfg: dict | None = None) -> PolicyValueNet | RecurrentPolicyValueNet:
    net_cfg = net_cfg or {}
    if net_cfg.get("type") in {"recurrent_cnn", "cnn_gru"}:
        return RecurrentPolicyValueNet(
            cfg,
            channels=int(net_cfg.get("channels", 64)),
            hidden=net_cfg.get("hidden_sizes", [128]),
            recurrent_size=int(net_cfg.get("recurrent_size", 128)),
        )
    return PolicyValueNet(
        cfg,
        channels=int(net_cfg.get("channels", 64)),
        hidden=net_cfg.get("hidden_sizes", [128]),
    )
