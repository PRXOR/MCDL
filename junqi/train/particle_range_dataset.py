"""Audited datasets for public-belief particle-range value learning."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..game import encoding
from ..game.config import GameConfig
from ..game.pieces import ALL_PIECES, Piece
from .particle_range_value import encode_truth_board


PARTICLE_RANGE_SCHEMA = "terminal_selfplay_particle_range_value_v1"


def _scalar(data: Mapping[str, np.ndarray], name: str):
    value = np.asarray(data[name])
    if value.shape != ():
        raise ValueError(f"particle-range metadata {name} must be scalar")
    return value.item()


def canonicalize_particle_range_dataset(
    data: Mapping[str, np.ndarray], cfg: GameConfig
) -> dict[str, np.ndarray]:
    """Validate array shapes and encode discrete truths in root-player orientation."""
    required = {
        "public_obs",
        "truth_owner",
        "truth_piece",
        "opponent_dead_counts",
        "particle_outcomes",
        "continuation_lengths",
        "particle_targets",
        "particle_target_std",
        "particle_weights",
        "root_player",
        "root_id",
        "game_id",
        "root_move_id",
        "leaky",
    }
    missing = required.difference(data)
    if missing:
        raise ValueError(
            f"particle-range dataset is missing arrays: {sorted(missing)}"
        )
    observations = np.asarray(data["public_obs"], dtype=np.float32)
    rows = len(observations)
    if rows == 0 or observations.shape != (rows, encoding.obs_size(cfg)):
        raise ValueError("particle-range public observation shape mismatch")
    owners = np.asarray(data["truth_owner"], dtype=np.int8)
    pieces = np.asarray(data["truth_piece"], dtype=np.int8)
    if owners.ndim != 4 or owners.shape != pieces.shape or owners.shape[0] != rows:
        raise ValueError("particle-range truth-board shape mismatch")
    if owners.shape[1] < 2 or owners.shape[2:] != (cfg.height, cfg.width):
        raise ValueError("particle-range truth-board dimensions are invalid")
    particles = owners.shape[1]
    outcomes = np.asarray(data["particle_outcomes"], dtype=np.float32)
    lengths = np.asarray(data["continuation_lengths"], dtype=np.int32)
    if outcomes.ndim != 3 or outcomes.shape[:2] != (rows, particles):
        raise ValueError("particle-range outcome shape mismatch")
    if outcomes.shape != lengths.shape or outcomes.shape[2] < 1:
        raise ValueError("particle-range continuation shape mismatch")
    dead_counts = np.asarray(data["opponent_dead_counts"], dtype=np.int16)
    if dead_counts.shape != (rows, particles, len(ALL_PIECES)):
        raise ValueError("particle-range dead-count shape mismatch")
    vectors = {
        "particle_targets": np.asarray(data["particle_targets"], dtype=np.float32),
        "particle_target_std": np.asarray(
            data["particle_target_std"], dtype=np.float32
        ),
        "particle_weights": np.asarray(data["particle_weights"], dtype=np.float32),
    }
    for name, values in vectors.items():
        if values.shape != (rows, particles):
            raise ValueError(f"particle-range {name} shape mismatch")
    row_vectors = {
        "root_players": np.asarray(data["root_player"], dtype=np.int64),
        "root_ids": np.asarray(data["root_id"], dtype=np.int64),
        "game_ids": np.asarray(data["game_id"], dtype=np.int64),
        "root_move_ids": np.asarray(data["root_move_id"], dtype=np.int64),
        "leaky": np.asarray(data["leaky"], dtype=bool),
    }
    for name, values in row_vectors.items():
        if values.shape != (rows,):
            raise ValueError(f"particle-range {name} shape mismatch")

    encoded = np.empty(
        (
            rows,
            particles,
            2 * len(ALL_PIECES),
            cfg.height,
            cfg.width,
        ),
        dtype=np.float32,
    )
    for row in range(rows):
        for particle in range(particles):
            encoded[row, particle] = encode_truth_board(
                owners[row, particle],
                pieces[row, particle],
                cfg,
                int(row_vectors["root_players"][row]),
            )
    return {
        "observations": observations,
        "truth_owners": owners,
        "truth_pieces": pieces,
        "truth_particles": encoded,
        "opponent_dead_counts": dead_counts,
        "particle_outcomes": outcomes,
        "continuation_lengths": lengths,
        **vectors,
        **row_vectors,
    }


def audit_particle_range_dataset(
    data: Mapping[str, np.ndarray], cfg: GameConfig
) -> dict[str, float | int | str]:
    """Enforce provenance, count conservation, and exact terminal labels."""
    metadata = {
        "target_schema",
        "continuation_checkpoint",
        "continuation_policy_mode",
        "continuation_repeats",
        "particles_per_root",
        "sampler_contract",
        "selection_contract",
        "observation_orientation",
        "generated_games",
        "requested_roots",
        "roots_collected",
        "root_collection_rate",
        "raw_wins",
        "raw_losses",
        "raw_draws",
        "raw_draw_rate",
        "seed",
    }
    missing = metadata.difference(data)
    if missing:
        raise ValueError(
            f"particle-range dataset is missing metadata: {sorted(missing)}"
        )
    arrays = canonicalize_particle_range_dataset(data, cfg)
    rows, particles, repeats = arrays["particle_outcomes"].shape
    if bool(arrays["leaky"].any()):
        raise ValueError("particle-range dataset is marked leaky")
    if not np.all(np.isfinite(arrays["observations"])):
        raise ValueError("particle-range observations are non-finite")
    if not np.all(np.isin(arrays["root_players"], (0, 1))):
        raise ValueError("particle-range root player must be 0 or 1")
    if len(np.unique(arrays["root_ids"])) != rows:
        raise ValueError("particle-range root ids must be unique")
    if np.any(arrays["game_ids"] < 0) or np.any(arrays["root_move_ids"] < 0):
        raise ValueError("particle-range provenance ids must be non-negative")

    owners = arrays["truth_owners"]
    pieces = arrays["truth_pieces"]
    if not np.all(np.isin(owners, (-1, 0, 1))):
        raise ValueError("particle-range truth owner is invalid")
    if np.any((pieces < int(Piece.EMPTY)) | (pieces > max(map(int, ALL_PIECES)))):
        raise ValueError("particle-range truth piece is invalid")
    occupied = owners >= 0
    if np.any((~occupied) != (pieces == int(Piece.EMPTY))):
        raise ValueError("particle-range owner/piece occupancy is inconsistent")
    if np.any(occupied & (pieces == int(Piece.EMPTY))):
        raise ValueError("particle-range occupied cell has an empty piece")

    initial_counts = np.asarray(
        [int(cfg.pieces.get(piece, 0)) for piece in ALL_PIECES], dtype=np.int16
    )
    for row in range(rows):
        viewer = int(arrays["root_players"][row])
        own = owners[row, :, :, :] == viewer
        if not np.all(own == own[0:1]):
            raise ValueError("particle range changes root-player piece locations")
        own_piece = np.where(own, pieces[row], 0)
        if not np.all(own_piece == own_piece[0:1]):
            raise ValueError("particle range changes root-player piece identities")
        opponent = 1 - viewer
        for particle in range(particles):
            live_counts = np.asarray(
                [
                    np.count_nonzero(
                        (owners[row, particle] == opponent)
                        & (pieces[row, particle] == int(piece))
                    )
                    for piece in ALL_PIECES
                ],
                dtype=np.int16,
            )
            if not np.array_equal(
                live_counts + arrays["opponent_dead_counts"][row, particle],
                initial_counts,
            ):
                raise ValueError("particle range violates opponent count conservation")
            for piece_index, piece in enumerate(ALL_PIECES):
                own_live = np.count_nonzero(
                    (owners[row, particle] == viewer)
                    & (pieces[row, particle] == int(piece))
                )
                if own_live > int(cfg.pieces.get(piece, 0)):
                    raise ValueError("particle range exceeds root-player piece counts")

    outcomes = arrays["particle_outcomes"]
    targets = arrays["particle_targets"]
    target_std = arrays["particle_target_std"]
    weights = arrays["particle_weights"]
    if not np.all(np.isin(outcomes, (-1.0, 0.0, 1.0))):
        raise ValueError("particle-range outcomes must be exact terminal payoffs")
    if np.any(arrays["continuation_lengths"] < 0):
        raise ValueError("particle-range continuation length is negative")
    if not np.allclose(targets, outcomes.mean(axis=2), atol=1.0e-7):
        raise ValueError("particle-range target is not the rollout mean")
    if not np.allclose(target_std, outcomes.std(axis=2), atol=1.0e-7):
        raise ValueError("particle-range target std is inconsistent")
    if np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("particle-range weights must be finite and non-negative")
    if not np.allclose(weights.sum(axis=1), 1.0, atol=1.0e-6):
        raise ValueError("particle-range weights must sum to one")

    schema = str(_scalar(data, "target_schema"))
    checkpoint = str(_scalar(data, "continuation_checkpoint"))
    policy_mode = str(_scalar(data, "continuation_policy_mode"))
    if schema != PARTICLE_RANGE_SCHEMA or not checkpoint:
        raise ValueError("particle-range target provenance is invalid")
    if policy_mode not in {"continuous", "thresholded", "budgeted", "discrete"}:
        raise ValueError("particle-range continuation policy mode is invalid")
    if str(_scalar(data, "sampler_contract")) != "recovered_count_consistent_v1":
        raise ValueError("particle-range sampler contract is invalid")
    if str(_scalar(data, "selection_contract")) != "all_reachable_roots_v1":
        raise ValueError("particle-range selection contract is invalid")
    if str(_scalar(data, "observation_orientation")) != "canonical_root_player_v1":
        raise ValueError("particle-range observation orientation is invalid")
    if int(_scalar(data, "particles_per_root")) != particles:
        raise ValueError("particle-range particle count metadata is inconsistent")
    if int(_scalar(data, "continuation_repeats")) != repeats:
        raise ValueError("particle-range repeat metadata is inconsistent")

    generated_games = int(_scalar(data, "generated_games"))
    requested_roots = int(_scalar(data, "requested_roots"))
    roots_collected = int(_scalar(data, "roots_collected"))
    if generated_games <= 0 or requested_roots <= 0 or roots_collected != rows:
        raise ValueError("particle-range coverage counts are inconsistent")
    if roots_collected > requested_roots:
        raise ValueError("particle range collected more roots than requested")
    root_rate = float(_scalar(data, "root_collection_rate"))
    if not np.isclose(root_rate, roots_collected / requested_roots, atol=1.0e-12):
        raise ValueError("particle-range root collection rate is inconsistent")

    wins = int(np.sum(outcomes > 0.0))
    losses = int(np.sum(outcomes < 0.0))
    draws = int(np.sum(outcomes == 0.0))
    total = outcomes.size
    stored = (
        int(_scalar(data, "raw_wins")),
        int(_scalar(data, "raw_losses")),
        int(_scalar(data, "raw_draws")),
    )
    if stored != (wins, losses, draws):
        raise ValueError("particle-range outcome metadata is inconsistent")
    draw_rate = float(_scalar(data, "raw_draw_rate"))
    if not np.isclose(draw_rate, draws / total, atol=1.0e-12):
        raise ValueError("particle-range draw rate is inconsistent")

    unique_ratios = []
    for row in range(rows):
        flattened = np.concatenate(
            [
                owners[row].reshape(particles, -1),
                pieces[row].reshape(particles, -1),
            ],
            axis=1,
        )
        unique_ratios.append(len(np.unique(flattened, axis=0)) / particles)
    within_root_std = np.sqrt(
        np.sum(weights * (targets - np.sum(weights * targets, axis=1)[:, None]) ** 2, axis=1)
    )
    return {
        "format": "particle-range-dataset-audit-v1",
        "status": "accepted",
        "target_schema": schema,
        "continuation_policy_mode": policy_mode,
        "rows": rows,
        "games": int(len(np.unique(arrays["game_ids"]))),
        "particles_per_root": particles,
        "continuation_repeats": repeats,
        "requested_roots": requested_roots,
        "root_collection_rate": root_rate,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "draw_rate": draw_rate,
        "mean_continuation_length": float(np.mean(arrays["continuation_lengths"])),
        "mean_unique_particle_fraction": float(np.mean(unique_ratios)),
        "mean_within_root_target_std": float(np.mean(within_root_std)),
        "nonzero_within_root_fraction": float(np.mean(within_root_std > 1.0e-6)),
    }


def game_disjoint_split(
    game_ids: np.ndarray,
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return row indices for a deterministic game-disjoint train/validation split."""
    game_ids = np.asarray(game_ids, dtype=np.int64)
    if game_ids.ndim != 1 or len(game_ids) < 2:
        raise ValueError("game split needs at least two rows")
    unique_games = np.unique(game_ids)
    if len(unique_games) < 2 or not 0.0 < validation_fraction < 1.0:
        raise ValueError("game split needs multiple games and a proper fraction")
    shuffled = np.random.default_rng(seed).permutation(unique_games)
    validation_games = int(round(len(shuffled) * validation_fraction))
    validation_games = min(max(validation_games, 1), len(shuffled) - 1)
    validation_set = shuffled[:validation_games]
    validation = np.flatnonzero(np.isin(game_ids, validation_set))
    train = np.flatnonzero(~np.isin(game_ids, validation_set))
    if not len(train) or not len(validation):
        raise RuntimeError("game-disjoint split produced an empty partition")
    return train, validation
