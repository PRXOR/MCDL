"""神经网络：用于 DQN 的 Q 网络与 NFSP 的平均策略网络。

两者结构相同（输入展平观测，输出每个动作一个标量），区别在于语义：
    - Q 网络输出动作价值，配合掩码取 argmax。
    - 策略网络输出 logits，配合掩码做 softmax 得到平均策略分布。

提供 MLP（默认）与简单 CNN 两种主干，按 config.network.type 选择。
掩码统一在外部应用（见 utils.masked_*），保持网络纯粹。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from ..game.config import GameConfig
from ..game.encoding import num_obs_channels, obs_size


class MLP(nn.Module):
    """多层感知机：flat_obs -> [num_actions]。"""

    def __init__(self, in_dim: int, out_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvNet(nn.Module):
    """简单卷积网：[C,H,W] -> [num_actions]。

    输入是展平观测，内部 reshape 回 [C,H,W]。小棋盘用 2 个 conv + MLP 头足够。
    """

    def __init__(
        self,
        cfg: GameConfig,
        out_dim: int,
        channels: int = 64,
        hidden: Sequence[int] = (256,),
    ) -> None:
        super().__init__()
        self.c = num_obs_channels()
        self.h = cfg.height
        self.w = cfg.width
        self.conv = nn.Sequential(
            nn.Conv2d(self.c, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        flat = channels * self.h * self.w
        head: list[nn.Module] = []
        prev = flat
        for hsz in hidden:
            head += [nn.Linear(prev, hsz), nn.ReLU()]
            prev = hsz
        head.append(nn.Linear(prev, out_dim))
        self.head = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.view(b, self.c, self.h, self.w)
        x = self.conv(x)
        x = x.reshape(b, -1)
        return self.head(x)


class DuelingMLP(nn.Module):
    """Dueling Q 网络：Q(s,a)=V(s)+A(s,a)-mean_a A(s,a)。"""

    def __init__(self, in_dim: int, out_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        trunk: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            trunk += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.trunk = nn.Sequential(*trunk)
        self.value = nn.Linear(prev, 1)
        self.advantage = nn.Linear(prev, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        v = self.value(h)
        a = self.advantage(h)
        return v + a - a.mean(dim=1, keepdim=True)


class DuelingConvNet(nn.Module):
    """CNN trunk + dueling Q head。"""

    def __init__(
        self,
        cfg: GameConfig,
        out_dim: int,
        channels: int = 64,
        hidden: Sequence[int] = (256,),
    ) -> None:
        super().__init__()
        self.c = num_obs_channels()
        self.h = cfg.height
        self.w = cfg.width
        self.conv = nn.Sequential(
            nn.Conv2d(self.c, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        flat = channels * self.h * self.w
        trunk: list[nn.Module] = []
        prev = flat
        for hsz in hidden:
            trunk += [nn.Linear(prev, hsz), nn.ReLU()]
            prev = hsz
        self.trunk = nn.Sequential(*trunk)
        self.value = nn.Linear(prev, 1)
        self.advantage = nn.Linear(prev, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.view(b, self.c, self.h, self.w)
        x = self.conv(x)
        h = self.trunk(x.reshape(b, -1))
        v = self.value(h)
        a = self.advantage(h)
        return v + a - a.mean(dim=1, keepdim=True)


def build_network(cfg: GameConfig, net_cfg: dict) -> nn.Module:
    """按配置构造网络。net_cfg 取自 config 的 `network` 子树。"""
    out_dim = cfg.num_actions
    kind = str(net_cfg.get("type", "mlp")).lower()
    hidden = net_cfg.get("hidden_sizes", [256, 256])
    if kind == "cnn":
        return ConvNet(cfg, out_dim, hidden=hidden)
    return MLP(obs_size(cfg), out_dim, hidden)


def build_q_network(cfg: GameConfig, net_cfg: dict, *, dueling: bool = False) -> nn.Module:
    """构造 Q 网络。dueling 只用于 DQN，不用于 average policy logits。"""
    if not dueling:
        return build_network(cfg, net_cfg)
    out_dim = cfg.num_actions
    kind = str(net_cfg.get("type", "mlp")).lower()
    hidden = net_cfg.get("hidden_sizes", [256, 256])
    if kind == "cnn":
        return DuelingConvNet(cfg, out_dim, hidden=hidden)
    return DuelingMLP(obs_size(cfg), out_dim, hidden)


# ----------------------------------------------------------------- 掩码工具


def masked_argmax(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """在合法动作中取最大值索引。

    values/mask: [B, A]，mask 为 bool（True=合法）。非法位置置 -inf。
    返回 [B] 的 long 索引。
    """
    neg_inf = torch.finfo(values.dtype).min
    masked = torch.where(mask, values, torch.full_like(values, neg_inf))
    return masked.argmax(dim=-1)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """对合法动作做 softmax，非法动作概率为 0。返回 [B, A] 概率分布。"""
    neg_inf = torch.finfo(logits.dtype).min
    masked = torch.where(mask, logits, torch.full_like(logits, neg_inf))
    # 数值稳定：减去每行最大值
    masked = masked - masked.max(dim=-1, keepdim=True).values
    exp = torch.exp(masked) * mask.to(logits.dtype)
    denom = exp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return exp / denom
