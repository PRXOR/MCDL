"""Checkpoint loading for plain and spatial R-NaD value leaves."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ..agents.spatial_value_leaf import SpatialResidualValueLeaf
from ..game.config import GameConfig
from .rnad_learner import load_rnad_network_checkpoint


class PlainRNaDValueLeaf(nn.Module):
    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(observations).value


def load_value_leaf_model(
    checkpoint: str | Path,
    cfg: GameConfig,
    *,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Load a raw-value model with a common tensor-to-vector interface."""
    path = Path(checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint_format = payload.get("format")
    if checkpoint_format in {
        "rnad-v4-stage2",
        "rnad-v4-value-leaf-v1",
        "rnad-v4-residual-policy-adapter-v1",
    }:
        network = load_rnad_network_checkpoint(path, cfg, device=device)
        return PlainRNaDValueLeaf(network).to(device).eval()
    if checkpoint_format != "rnad-v4-spatial-value-leaf-v1":
        raise ValueError(f"unsupported value-leaf checkpoint: {checkpoint_format}")
    architecture = dict(payload.get("architecture") or {})
    base_checkpoint = Path(str(payload["base_checkpoint"]))
    base_network = load_rnad_network_checkpoint(
        base_checkpoint, cfg, device=device
    )
    model = SpatialResidualValueLeaf(
        base_network,
        hidden_channels=int(architecture["hidden_channels"]),
        mlp_hidden=int(architecture["mlp_hidden"]),
        dropout=float(architecture["dropout"]),
    ).to(device)
    model.spatial_head.load_state_dict(payload["spatial_head"])
    return model.eval()
