"""Position-sensitive residual value leaf on a frozen R-NaD torso."""

from __future__ import annotations

import torch
import torch.nn as nn

from .rnad_network import RNaDPolicyValueNet


class SpatialResidualValueHead(nn.Module):
    """Preserve fixed-board geometry instead of globally averaging it away."""

    def __init__(
        self,
        input_channels: int,
        height: int,
        width: int,
        *,
        hidden_channels: int = 16,
        mlp_hidden: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if min(input_channels, height, width, hidden_channels, mlp_hidden) <= 0:
            raise ValueError("spatial value dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("spatial value dropout must be in [0, 1)")
        self.projection = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
        )
        self.readout = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_channels * height * width, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )
        final = self.readout[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.readout(self.projection(features)).squeeze(-1)


class SpatialResidualValueLeaf(nn.Module):
    """Add a trainable spatial residual to a frozen incumbent raw value."""

    def __init__(
        self,
        base_network: RNaDPolicyValueNet,
        *,
        hidden_channels: int = 16,
        mlp_hidden: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not isinstance(base_network, RNaDPolicyValueNet):
            raise TypeError("spatial value leaf requires a plain R-NaD network")
        self.base_network = base_network
        for parameter in self.base_network.parameters():
            parameter.requires_grad_(False)
        feature_channels = int(self.base_network.source_head.in_channels)
        self.spatial_head = SpatialResidualValueHead(
            feature_channels,
            base_network.cfg.height,
            base_network.cfg.width,
            hidden_channels=hidden_channels,
            mlp_hidden=mlp_hidden,
            dropout=dropout,
        )
        self.base_network.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_network.eval()
        return self

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.base_network.encode(observations)
            base_value = self.base_network.value_head(features).squeeze(-1)
        residual = self.spatial_head(features.detach())
        return base_value + residual

