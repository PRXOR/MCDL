"""Spatial hierarchical policy/value network for R-NaD Junqi."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..game import encoding
from ..game.config import GameConfig


class V5SplitInputConv(nn.Module):
    """Preserve the v4 convolution path and learn the inserted v5 channel separately."""

    def __init__(self, out_channels: int) -> None:
        super().__init__()
        legacy_channels = (
            3 * encoding.NUM_PIECE_TYPES
            + 12
            + encoding.PUBLIC_MOVE_HISTORY_LENGTH
        )
        self.out_channels = int(out_channels)
        self.insertion = 2 * encoding.NUM_PIECE_TYPES
        self.legacy = nn.Conv2d(
            legacy_channels, out_channels, 3, padding=1, bias=False
        )
        self.added = nn.Conv2d(1, out_channels, 3, padding=1, bias=False)
        nn.init.zeros_(self.added.weight)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[1] != self.legacy.in_channels + 1:
            raise ValueError("belief-v5 split stem received the wrong channel count")
        legacy = torch.cat(
            [
                observation[:, : self.insertion],
                observation[:, self.insertion + 1 :],
            ],
            dim=1,
        )
        inserted = observation[:, self.insertion : self.insertion + 1]
        return self.legacy(legacy) + self.added(inserted)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.layers(x))


class SpatialPyramidTorso(nn.Module):
    """Two-scale residual encoder/decoder with symmetric skip connections."""

    def __init__(self, in_channels: int, channels: int, blocks_per_level: int) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
        )
        self.high = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(blocks_per_level)]
        )
        self.down = nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
        )
        self.low = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(blocks_per_level)]
        )
        self.up_projection = nn.Conv2d(channels, channels, 1, bias=False)
        self.output = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(blocks_per_level)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        high = self.high(self.stem(x))
        low = self.low(self.down(high))
        up = F.interpolate(low, size=high.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(high + self.up_projection(up))


class SpatialTransformerTorso(nn.Module):
    """Global 60-cell attention torso with local residual refinement."""

    def __init__(
        self,
        in_channels: int,
        channels: int,
        blocks_per_level: int,
        *,
        height: int,
        width: int,
        layers: int,
        heads: int,
        ff_multiplier: int,
    ) -> None:
        super().__init__()
        if layers <= 0 or heads <= 0 or ff_multiplier <= 0:
            raise ValueError("transformer torso dimensions must be positive")
        if channels % heads != 0:
            raise ValueError("transformer channels must be divisible by heads")
        groups = 8 if channels % 8 == 0 else 1
        self.height = int(height)
        self.width = int(width)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
        )
        self.local_input = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(blocks_per_level)]
        )
        self.position = nn.Parameter(torch.empty(1, height * width, channels))
        layer = nn.TransformerEncoderLayer(
            d_model=channels,
            nhead=heads,
            dim_feedforward=channels * ff_multiplier,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(channels)
        self.local_output = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(blocks_per_level)]
        )
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial = self.local_input(self.stem(x))
        tokens = spatial.flatten(2).transpose(1, 2) + self.position
        tokens = self.final_norm(self.encoder(tokens))
        attended = tokens.transpose(1, 2).reshape(
            len(x), -1, self.height, self.width
        )
        return self.local_output(attended)


@dataclass
class RNaDNetworkOutput:
    source_logits: torch.Tensor
    destination_logits: torch.Tensor
    value: torch.Tensor
    destination_values: torch.Tensor


class RNaDPolicyValueNet(nn.Module):
    """Pyramid torso with source, source-conditioned destination, and value heads."""

    def __init__(
        self,
        cfg: GameConfig,
        *,
        channels: int = 128,
        blocks_per_level: int = 2,
        policy_embedding: int = 64,
        torso_type: str = "pyramid",
        transformer_layers: int = 4,
        transformer_heads: int = 8,
        transformer_ff_multiplier: int = 4,
    ) -> None:
        super().__init__()
        if cfg.board_type != "junqi":
            raise ValueError("RNaDPolicyValueNet requires board_type='junqi'")
        if cfg.belief_version < 4:
            raise ValueError("RNaDPolicyValueNet requires belief_version >= 4")
        self.cfg = cfg
        self.channels = encoding.num_obs_channels(cfg)
        self.num_cells = cfg.num_cells
        if torso_type == "pyramid":
            self.torso = SpatialPyramidTorso(
                self.channels, int(channels), int(blocks_per_level)
            )
        elif torso_type == "transformer":
            self.torso = SpatialTransformerTorso(
                self.channels,
                int(channels),
                int(blocks_per_level),
                height=cfg.height,
                width=cfg.width,
                layers=int(transformer_layers),
                heads=int(transformer_heads),
                ff_multiplier=int(transformer_ff_multiplier),
            )
        else:
            raise ValueError(f"unsupported R-NaD torso type: {torso_type}")
        if cfg.belief_version >= 5:
            self.torso.stem[0] = V5SplitInputConv(int(channels))
        self.source_head = nn.Conv2d(channels, 1, 1)
        self.source_embedding = nn.Conv2d(channels, policy_embedding, 1)
        self.destination_embedding = nn.Conv2d(channels, policy_embedding, 1)
        self.destination_bias = nn.Conv2d(channels, 1, 1)
        self.value_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, 1),
        )
        self.destination_value_head = nn.Sequential(
            nn.Linear(channels + policy_embedding, channels),
            nn.GELU(),
            nn.Linear(channels, 1),
        )
        self._policy_scale = sqrt(float(policy_embedding))

    def encode(self, observation: torch.Tensor) -> torch.Tensor:
        batch = observation.shape[0]
        planes = observation.view(
            batch, self.channels, self.cfg.height, self.cfg.width
        )
        return self.torso(planes)

    def heads_from_features(self, features: torch.Tensor) -> RNaDNetworkOutput:
        batch = features.shape[0]
        source_logits = self.source_head(features).reshape(batch, self.num_cells)
        source = self.source_embedding(features).flatten(2).transpose(1, 2)
        destination = self.destination_embedding(features).flatten(2).transpose(1, 2)
        destination_logits = torch.einsum("bnd,bmd->bnm", source, destination)
        destination_logits = destination_logits / self._policy_scale
        destination_logits = destination_logits + self.destination_bias(features).flatten(2)
        pooled = features.mean(dim=(2, 3))
        value = self.value_head(features).squeeze(-1)
        destination_value_input = torch.cat(
            [
                pooled.unsqueeze(1).expand(-1, self.num_cells, -1),
                source,
            ],
            dim=-1,
        )
        destination_values = self.destination_value_head(
            destination_value_input
        ).squeeze(-1)
        return RNaDNetworkOutput(
            source_logits, destination_logits, value, destination_values
        )

    def forward(self, observation: torch.Tensor) -> RNaDNetworkOutput:
        return self.heads_from_features(self.encode(observation))


def migrate_v4_network_state_to_v5(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Insert the missing revealed-COMMANDER input while preserving v4 outputs."""
    stem_key = "torso.stem.0.weight"
    if stem_key not in state:
        raise ValueError("R-NaD state has no recognized observation stem")
    stem = state[stem_key]
    old_channels = 3 * encoding.NUM_PIECE_TYPES + 12 + encoding.PUBLIC_MOVE_HISTORY_LENGTH
    if stem.ndim != 4 or stem.shape[1] != old_channels:
        raise ValueError("R-NaD state is not a belief-v4 observation stem")
    migrated = {
        name: value.detach().clone()
        for name, value in state.items()
        if name != stem_key
    }
    migrated["torso.stem.0.legacy.weight"] = stem.detach().clone()
    migrated["torso.stem.0.added.weight"] = torch.zeros_like(stem[:, :1])
    return migrated


class RNaDResidualPolicyAdapter(nn.Module):
    """Zero-initialized nonlinear policy residual around a frozen backbone."""

    def __init__(
        self,
        base_network: RNaDPolicyValueNet,
        *,
        hidden_channels: int = 64,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        if hidden_channels <= 0 or blocks <= 0:
            raise ValueError("residual adapter dimensions must be positive")
        self.base_network = base_network.eval().requires_grad_(False)
        self.cfg = base_network.cfg
        channels = int(base_network.torso.stem[0].out_channels)
        layers: list[nn.Module] = [
            nn.Conv2d(channels, hidden_channels, 1),
            nn.GELU(),
        ]
        layers.extend(ResidualBlock(hidden_channels) for _ in range(blocks))
        projection = nn.Conv2d(hidden_channels, channels, 1)
        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)
        layers.append(projection)
        self.residual = nn.Sequential(*layers)
        self.adapter_kwargs = {
            "hidden_channels": int(hidden_channels),
            "blocks": int(blocks),
        }

    def outputs_with_reference(
        self, observation: torch.Tensor
    ) -> tuple[RNaDNetworkOutput, RNaDNetworkOutput]:
        with torch.no_grad():
            features = self.base_network.encode(observation)
            base = self.base_network.heads_from_features(features)
        adapted = self.base_network.heads_from_features(
            features + self.residual(features)
        )
        output = RNaDNetworkOutput(
            source_logits=adapted.source_logits,
            destination_logits=adapted.destination_logits,
            value=base.value,
            destination_values=base.destination_values,
        )
        return output, base

    def forward(self, observation: torch.Tensor) -> RNaDNetworkOutput:
        return self.outputs_with_reference(observation)[0]

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return self.residual.state_dict()

    def load_adapter_state_dict(self, state_dict) -> None:
        self.residual.load_state_dict(state_dict)


class RNaDRevealedCommanderAdapter(nn.Module):
    """Policy residual that is exactly inactive without a revealed enemy commander."""

    def __init__(
        self,
        base_network: RNaDPolicyValueNet,
        *,
        hidden_channels: int = 16,
        blocks: int = 1,
    ) -> None:
        super().__init__()
        if base_network.cfg.belief_version < 5:
            raise ValueError("revealed-commander adapter requires belief version 5")
        if hidden_channels <= 0 or blocks <= 0:
            raise ValueError("revealed-commander adapter dimensions must be positive")
        self.base_network = base_network.eval().requires_grad_(False)
        self.cfg = base_network.cfg
        self.commander_channel = 2 * encoding.NUM_PIECE_TYPES
        feature_channels = int(base_network.source_head.in_channels)
        layers: list[nn.Module] = [
            nn.Conv2d(feature_channels + 1, hidden_channels, 1),
            nn.GELU(),
        ]
        layers.extend(ResidualBlock(hidden_channels) for _ in range(blocks))
        projection = nn.Conv2d(hidden_channels, feature_channels, 1)
        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)
        layers.append(projection)
        self.residual = nn.Sequential(*layers)
        self.adapter_kwargs = {
            "hidden_channels": int(hidden_channels),
            "blocks": int(blocks),
        }

    def outputs_with_reference(
        self, observation: torch.Tensor
    ) -> tuple[RNaDNetworkOutput, RNaDNetworkOutput]:
        batch = len(observation)
        planes = observation.view(
            batch,
            encoding.num_obs_channels(self.cfg),
            self.cfg.height,
            self.cfg.width,
        )
        commander = planes[:, self.commander_channel : self.commander_channel + 1]
        active = (commander.sum(dim=(1, 2, 3), keepdim=True) > 0.0).to(
            observation.dtype
        )
        with torch.no_grad():
            features = self.base_network.encode(observation)
            base = self.base_network.heads_from_features(features)
        delta = self.residual(torch.cat([features, commander], dim=1)) * active
        adapted = self.base_network.heads_from_features(features + delta)
        output = RNaDNetworkOutput(
            source_logits=adapted.source_logits,
            destination_logits=adapted.destination_logits,
            value=base.value,
            destination_values=base.destination_values,
        )
        return output, base

    def forward(self, observation: torch.Tensor) -> RNaDNetworkOutput:
        return self.outputs_with_reference(observation)[0]

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return self.residual.state_dict()

    def load_adapter_state_dict(self, state_dict) -> None:
        self.residual.load_state_dict(state_dict)


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=torch.bool)
    masked = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    probabilities = torch.softmax(masked, dim=-1) * mask.to(logits.dtype)
    return probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)


def factorized_policy_components(
    output: RNaDNetworkOutput, conditional_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return source, conditional destination, and flattened joint policies."""
    conditional = conditional_mask.to(dtype=torch.bool)
    source_mask = conditional.any(dim=-1)
    if not torch.all(source_mask.any(dim=-1)):
        raise ValueError("every policy row must have at least one legal source")
    source_prob = _masked_softmax(output.source_logits, source_mask)
    destination_prob = _masked_softmax(output.destination_logits, conditional)
    destination_prob = destination_prob * source_mask.unsqueeze(-1).to(
        destination_prob.dtype
    )
    joint = source_prob.unsqueeze(-1) * destination_prob
    return source_prob, destination_prob, joint.flatten(1)


class RNaDProbabilityProvider:
    """Observation-only adapter returning absolute-orientation action probabilities."""

    def __init__(
        self, network: RNaDPolicyValueNet, cfg: GameConfig, *, device: str = "cpu"
    ) -> None:
        self.network = network
        self.network.eval()
        self.cfg = cfg
        self.device = torch.device(device)
        self._canonical_to_absolute = {
            player: np.asarray(
                [
                    encoding.decanonicalize_action(action, cfg, player)
                    for action in range(cfg.num_actions)
                ],
                dtype=np.int64,
            )
            for player in (0, 1)
        }

    @torch.no_grad()
    def __call__(
        self,
        observation: np.ndarray,
        legal_mask: np.ndarray,
        *,
        player: int,
        eagerness: float,
    ) -> np.ndarray:
        return self.batch(
            np.asarray(observation, dtype=np.float32)[None, :],
            np.asarray(legal_mask, dtype=bool)[None, :],
            players=np.asarray([player], dtype=np.int64),
            eagerness=np.asarray([eagerness], dtype=np.float32),
        )[0]

    @torch.no_grad()
    def batch(
        self,
        observations: np.ndarray,
        legal_masks: np.ndarray,
        *,
        players: np.ndarray,
        eagerness: np.ndarray,
    ) -> np.ndarray:
        """Evaluate multiple independent games in one accelerator call."""
        observations = np.asarray(observations, dtype=np.float32)
        legal_masks = np.asarray(legal_masks, dtype=bool)
        players = np.asarray(players, dtype=np.int64)
        eagerness = np.asarray(eagerness, dtype=np.float32)
        batch = observations.shape[0]
        if observations.shape != (batch, encoding.obs_size(self.cfg)):
            raise ValueError("batched observation shape mismatch")
        if legal_masks.shape != (batch, self.cfg.num_actions):
            raise ValueError("batched legal-mask shape mismatch")
        if players.shape != (batch,) or eagerness.shape != (batch,):
            raise ValueError("players/eagerness batch shape mismatch")

        canonical_observations = np.empty_like(observations)
        canonical_masks = np.empty_like(legal_masks)
        for row in range(batch):
            observation = observations[row].copy()
            if self.cfg.belief_version >= 4:
                planes = observation.reshape(encoding.obs_shape(self.cfg))
                no_combat_plane = encoding.no_combat_progress_plane(self.cfg)
                planes[no_combat_plane, :, :] = float(eagerness[row])
            player = int(players[row])
            canonical_observations[row] = encoding.canonicalize_observation(
                observation, self.cfg, player
            )
            canonical_masks[row] = encoding.canonicalize_mask(
                legal_masks[row], self.cfg, player
            )
        obs_tensor = torch.as_tensor(
            canonical_observations, dtype=torch.float32, device=self.device
        )
        mask_tensor = torch.as_tensor(
            canonical_masks.reshape(
                batch, self.cfg.num_cells, self.cfg.num_cells
            ),
            dtype=torch.bool,
            device=self.device,
        )
        output = self.network(obs_tensor)
        _source, _destination, canonical_prob = factorized_policy_components(
            output, mask_tensor
        )
        canonical_np = canonical_prob.cpu().numpy()
        absolute = np.zeros_like(canonical_np)
        for row in range(batch):
            absolute[row, self._canonical_to_absolute[int(players[row])]] = canonical_np[
                row
            ]
        return absolute
