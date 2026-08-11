"""Permutation-equivariant value models over sampled public-belief truths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..agents.rnad_network import ResidualBlock, RNaDPolicyValueNet
from ..game import encoding
from ..game.config import GameConfig
from ..game.env import JunqiEnv
from ..game.pieces import ALL_PIECES


def truth_particle_channels() -> int:
    return 2 * len(ALL_PIECES)


def encode_truth_particle(env: JunqiEnv, viewer: int) -> np.ndarray:
    """Encode one hypothetical full board in canonical viewer-relative planes."""
    if viewer not in (0, 1) or env.board is None:
        raise ValueError("truth-particle encoding needs a board and valid viewer")
    return encode_truth_board(
        env.board.owner,
        env.board.piece,
        env.cfg,
        viewer,
    )


def encode_truth_board(
    owner: np.ndarray,
    piece: np.ndarray,
    cfg: GameConfig,
    viewer: int,
) -> np.ndarray:
    """Encode an audited discrete truth board without reconstructing an environment."""
    if viewer not in (0, 1):
        raise ValueError("truth-board encoding needs a valid viewer")
    owner = np.asarray(owner)
    piece = np.asarray(piece)
    expected_shape = (cfg.height, cfg.width)
    if owner.shape != expected_shape or piece.shape != expected_shape:
        raise ValueError("truth board has the wrong shape")
    piece_count = len(ALL_PIECES)
    planes = np.zeros(
        (2 * piece_count, cfg.height, cfg.width), dtype=np.float32
    )
    for relative_owner, absolute_owner in enumerate((viewer, 1 - viewer)):
        owner_mask = owner == absolute_owner
        for piece_index, piece_type in enumerate(ALL_PIECES):
            planes[relative_owner * piece_count + piece_index][
                owner_mask & (piece == int(piece_type))
            ] = 1.0
    if viewer == 1:
        planes = np.flip(planes, axis=(1, 2)).copy()
    return planes


def privileged_particle_observations(
    public_observations: np.ndarray,
    truth_particles: np.ndarray,
    cfg: GameConfig,
) -> np.ndarray:
    """Project sampled truths into v4 belief planes without changing public state."""
    if cfg.belief_version < 3:
        raise ValueError("privileged posterior projection requires belief v3 or newer")
    observations = np.asarray(public_observations, dtype=np.float32)
    truths = np.asarray(truth_particles, dtype=np.float32)
    if observations.ndim != 2 or observations.shape[1] != encoding.obs_size(cfg):
        raise ValueError("privileged projection observation shape mismatch")
    piece_count = len(ALL_PIECES)
    if (
        truths.ndim != 5
        or truths.shape[0] != len(observations)
        or truths.shape[1] < 1
        or truths.shape[2:] != (
            2 * piece_count,
            cfg.height,
            cfg.width,
        )
    ):
        raise ValueError("privileged projection truth-particle shape mismatch")
    rows, particles = truths.shape[:2]
    planes = observations.reshape(rows, *encoding.obs_shape(cfg))
    projected = np.repeat(planes[:, None], particles, axis=1)
    belief_base = encoding.belief_probability_base(cfg)
    # v3/v4 historically overlap the final revealed-piece plane with turn.
    # Candidate probability mass is therefore the reliable hidden-cell marker.
    hidden = (
        planes[:, belief_base : belief_base + piece_count].sum(axis=1) > 1.0e-7
    )
    truth_opponent = truths[:, :, piece_count:]
    projected_beliefs = projected[
        :, :, belief_base : belief_base + piece_count
    ]
    projected_beliefs[:] = np.where(
        hidden[:, None, None], truth_opponent, projected_beliefs
    )
    return projected.reshape(rows, particles, -1)


@dataclass(frozen=True)
class ParticleRangeValueOutput:
    particle_values: torch.Tensor
    range_value: torch.Tensor


class ParticleRangeValueHead(nn.Module):
    """Predict one value per truth while conditioning on the whole public range."""

    def __init__(
        self,
        *,
        public_channels: int,
        hidden_channels: int = 64,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        if public_channels <= 0 or hidden_channels <= 0 or blocks <= 0:
            raise ValueError("particle range value dimensions must be positive")
        self.public_channels = int(public_channels)
        self.hidden_channels = int(hidden_channels)
        self.blocks = int(blocks)
        self.public_projection = nn.Conv2d(public_channels, hidden_channels, 1)
        self.particle_encoder = nn.Sequential(
            nn.Conv2d(truth_particle_channels(), hidden_channels, 1),
            nn.GELU(),
            *[ResidualBlock(hidden_channels) for _ in range(blocks)],
        )
        self.combiner = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            ResidualBlock(hidden_channels),
        )
        self.value = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(
        self,
        public_features: torch.Tensor,
        truth_particles: torch.Tensor,
        particle_weights: torch.Tensor | None = None,
    ) -> ParticleRangeValueOutput:
        if (
            public_features.ndim != 4
            or public_features.shape[1] != self.public_channels
        ):
            raise ValueError("public range features have the wrong shape")
        if (
            truth_particles.ndim != 5
            or truth_particles.shape[0] != len(public_features)
            or truth_particles.shape[1] < 1
            or truth_particles.shape[2] != truth_particle_channels()
            or truth_particles.shape[-2:] != public_features.shape[-2:]
        ):
            raise ValueError("truth particles have the wrong shape")
        batch, particles = truth_particles.shape[:2]
        if particle_weights is None:
            weights = torch.full(
                (batch, particles),
                1.0 / particles,
                dtype=public_features.dtype,
                device=public_features.device,
            )
        else:
            if particle_weights.shape != (batch, particles):
                raise ValueError("particle range weights have the wrong shape")
            if bool(
                (~torch.isfinite(particle_weights) | (particle_weights < 0.0)).any()
            ):
                raise ValueError("particle range weights must be finite and non-negative")
            totals = particle_weights.sum(dim=1, keepdim=True)
            if bool((totals <= 0.0).any()):
                raise ValueError("each particle range needs positive probability mass")
            weights = particle_weights / totals

        public = self.public_projection(public_features)
        encoded = self.particle_encoder(
            truth_particles.reshape(
                batch * particles,
                truth_particle_channels(),
                *truth_particles.shape[-2:],
            )
        ).reshape(
            batch,
            particles,
            self.hidden_channels,
            *truth_particles.shape[-2:],
        )
        range_context = (
            weights[:, :, None, None, None] * encoded
        ).sum(dim=1)
        combined = (
            encoded
            + public[:, None]
            + range_context[:, None]
        )
        combined = self.combiner(
            combined.reshape(
                batch * particles,
                self.hidden_channels,
                *truth_particles.shape[-2:],
            )
        )
        pooled = torch.cat(
            [combined.mean(dim=(2, 3)), combined.amax(dim=(2, 3))], dim=1
        )
        particle_values = torch.tanh(
            self.value(pooled).reshape(batch, particles)
        )
        range_value = (weights * particle_values).sum(dim=1)
        return ParticleRangeValueOutput(particle_values, range_value)


class PublicScalarValueHead(nn.Module):
    """Public-observation-only control for particle-value experiments."""

    def __init__(
        self,
        *,
        public_channels: int,
        hidden_channels: int = 64,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        if public_channels <= 0 or hidden_channels <= 0 or blocks <= 0:
            raise ValueError("public scalar value dimensions must be positive")
        self.encoder = nn.Sequential(
            nn.Conv2d(public_channels, hidden_channels, 1),
            nn.GELU(),
            *[ResidualBlock(hidden_channels) for _ in range(blocks)],
        )
        self.value = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, public_features: torch.Tensor) -> torch.Tensor:
        if public_features.ndim != 4:
            raise ValueError("public scalar features have the wrong shape")
        encoded = self.encoder(public_features)
        pooled = torch.cat(
            [encoded.mean(dim=(2, 3)), encoded.amax(dim=(2, 3))], dim=1
        )
        return torch.tanh(self.value(pooled).squeeze(-1))


class ParticleRangeValueModel(nn.Module):
    """Attach a particle-range head to an R-NaD public observation torso."""

    def __init__(
        self,
        backbone: RNaDPolicyValueNet,
        *,
        hidden_channels: int = 64,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        public_channels = int(backbone.source_head.in_channels)
        self.range_head = ParticleRangeValueHead(
            public_channels=public_channels,
            hidden_channels=hidden_channels,
            blocks=blocks,
        )

    def forward(
        self,
        observations: torch.Tensor,
        truth_particles: torch.Tensor,
        particle_weights: torch.Tensor | None = None,
    ) -> ParticleRangeValueOutput:
        return self.range_head(
            self.backbone.encode(observations),
            truth_particles,
            particle_weights,
        )
