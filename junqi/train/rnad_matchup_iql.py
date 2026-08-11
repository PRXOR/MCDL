"""Offline matchup transitions and IQL critics for R-NaD Junqi."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..agents.deployment_policy import DeploymentPolicyAgent
from ..agents.residual_gate import (
    ResidualGateAgent,
    load_residual_gate_checkpoint,
)
from ..agents.rnad_network import RNaDProbabilityProvider, ResidualBlock
from ..game import encoding
from ..game.config import game_config_from_dict
from ..game.env import JunqiEnv
from .rnad_learner import load_rnad_network_checkpoint
from .rnad_teacher_ppo import _canonical_deployment_state
from .sb3_env import make_sb3_opponent


MATCHUP_ARRAY_KEYS = (
    "observations",
    "legal_masks",
    "actions",
    "behavior_log_probs",
    "behavior_probabilities",
    "rewards",
    "dones",
    "next_indices",
    "outcomes",
    "game_ids",
    "timesteps",
    "model_players",
    "teacher_overrides",
    "action_in_deployment_support",
)

TREATMENT_ACTION_CONTEXT_KEYS = (
    "student_candidate_actions",
    "teacher_proposal_actions",
    "teacher_available",
    "student_candidate_probabilities",
)


@dataclass(frozen=True)
class MatchupDataset:
    observations: np.ndarray
    legal_masks: np.ndarray
    actions: np.ndarray
    behavior_log_probs: np.ndarray
    behavior_probabilities: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    next_indices: np.ndarray
    outcomes: np.ndarray
    game_ids: np.ndarray
    timesteps: np.ndarray
    model_players: np.ndarray
    teacher_overrides: np.ndarray
    action_in_deployment_support: np.ndarray

    def __len__(self) -> int:
        return int(len(self.actions))

    def as_dict(self) -> dict[str, np.ndarray]:
        return {key: np.asarray(getattr(self, key)) for key in MATCHUP_ARRAY_KEYS}


def _empty_matchup_arrays(cfg) -> dict[str, np.ndarray]:
    return {
        "observations": np.zeros((0, encoding.obs_size(cfg)), dtype=np.float32),
        "legal_masks": np.zeros((0, cfg.num_actions), dtype=bool),
        "actions": np.zeros(0, dtype=np.int64),
        "behavior_log_probs": np.zeros(0, dtype=np.float32),
        "behavior_probabilities": np.zeros(0, dtype=np.float32),
        "rewards": np.zeros(0, dtype=np.float32),
        "dones": np.zeros(0, dtype=bool),
        "next_indices": np.zeros(0, dtype=np.int64),
        "outcomes": np.zeros(0, dtype=np.float32),
        "game_ids": np.zeros(0, dtype=np.int64),
        "timesteps": np.zeros(0, dtype=np.int32),
        "model_players": np.zeros(0, dtype=np.int8),
        "teacher_overrides": np.zeros(0, dtype=bool),
        "action_in_deployment_support": np.zeros(0, dtype=bool),
    }


def validate_matchup_arrays(arrays: dict[str, np.ndarray], cfg) -> None:
    """Fail closed on malformed or cross-game semi-MDP transitions."""
    missing = [key for key in MATCHUP_ARRAY_KEYS if key not in arrays]
    if missing:
        raise ValueError(f"matchup dataset is missing arrays: {missing}")
    count = int(len(np.asarray(arrays["actions"])))
    if count <= 0:
        raise ValueError("matchup dataset must contain at least one transition")
    for key in MATCHUP_ARRAY_KEYS:
        if len(np.asarray(arrays[key])) != count:
            raise ValueError(f"matchup array length mismatch for {key}")

    observations = np.asarray(arrays["observations"])
    legal_masks = np.asarray(arrays["legal_masks"], dtype=bool)
    actions = np.asarray(arrays["actions"], dtype=np.int64)
    probabilities = np.asarray(arrays["behavior_probabilities"], dtype=np.float64)
    log_probs = np.asarray(arrays["behavior_log_probs"], dtype=np.float64)
    rewards = np.asarray(arrays["rewards"], dtype=np.float64)
    dones = np.asarray(arrays["dones"], dtype=bool)
    next_indices = np.asarray(arrays["next_indices"], dtype=np.int64)
    outcomes = np.asarray(arrays["outcomes"], dtype=np.float64)
    game_ids = np.asarray(arrays["game_ids"], dtype=np.int64)
    timesteps = np.asarray(arrays["timesteps"], dtype=np.int64)
    model_players = np.asarray(arrays["model_players"], dtype=np.int64)
    overrides = np.asarray(arrays["teacher_overrides"], dtype=bool)
    support = np.asarray(arrays["action_in_deployment_support"], dtype=bool)

    if observations.shape != (count, encoding.obs_size(cfg)):
        raise ValueError("matchup observation shape mismatch")
    if legal_masks.shape != (count, cfg.num_actions):
        raise ValueError("matchup legal-mask shape mismatch")
    finite_arrays = (observations, probabilities, log_probs, rewards, outcomes)
    if not all(np.all(np.isfinite(values)) for values in finite_arrays):
        raise ValueError("matchup dataset contains non-finite values")
    if np.any((actions < 0) | (actions >= cfg.num_actions)):
        raise ValueError("matchup dataset contains out-of-range actions")
    if np.any((probabilities <= 0.0) | (probabilities > 1.0 + 1.0e-7)):
        raise ValueError("behavior probabilities must be in (0, 1]")
    if not np.allclose(np.log(probabilities), log_probs, atol=2.0e-6, rtol=2.0e-6):
        raise ValueError("behavior probability and log probability disagree")
    if np.any(~np.isin(model_players, (0, 1))):
        raise ValueError("model players must be 0 or 1")
    if np.any(~np.isin(outcomes, (-1.0, 0.0, 1.0))):
        raise ValueError("matchup outcomes must be -1, 0, or 1")
    rows = np.arange(count)
    actual_support = legal_masks[rows, actions]
    if not np.array_equal(actual_support, support):
        raise ValueError("action support flags disagree with legal masks")
    if np.any(~support & ~overrides):
        raise ValueError("only explicit teacher overrides may leave deployment support")

    seen: set[int] = set()
    previous_game: int | None = None
    for game_id in game_ids:
        current = int(game_id)
        if current != previous_game:
            if current in seen:
                raise ValueError("each game's transitions must be contiguous")
            seen.add(current)
            previous_game = current
    for game_id in seen:
        indices = np.flatnonzero(game_ids == game_id)
        if not np.array_equal(timesteps[indices], np.arange(len(indices))):
            raise ValueError(f"game {game_id} has non-contiguous timesteps")
        if not np.all(model_players[indices] == model_players[indices[0]]):
            raise ValueError(f"game {game_id} changes model player")
        if not np.all(outcomes[indices] == outcomes[indices[0]]):
            raise ValueError(f"game {game_id} changes terminal outcome")
        if len(indices) > 1:
            if not np.array_equal(next_indices[indices[:-1]], indices[1:]):
                raise ValueError(f"game {game_id} has invalid next-state indices")
            if np.any(dones[indices[:-1]]) or np.any(rewards[indices[:-1]] != 0.0):
                raise ValueError(f"game {game_id} terminates before its final transition")
        final = int(indices[-1])
        if not dones[final] or next_indices[final] != -1:
            raise ValueError(f"game {game_id} lacks one terminal transition")
        if rewards[final] != outcomes[final]:
            raise ValueError(f"game {game_id} terminal reward/outcome mismatch")


def matchup_dataset_from_arrays(
    arrays: dict[str, np.ndarray], cfg, *, validate: bool = True
) -> MatchupDataset:
    cast = {
        "observations": np.float32,
        "legal_masks": bool,
        "actions": np.int64,
        "behavior_log_probs": np.float32,
        "behavior_probabilities": np.float32,
        "rewards": np.float32,
        "dones": bool,
        "next_indices": np.int64,
        "outcomes": np.float32,
        "game_ids": np.int64,
        "timesteps": np.int32,
        "model_players": np.int8,
        "teacher_overrides": bool,
        "action_in_deployment_support": bool,
    }
    normalized = {
        key: np.asarray(arrays[key], dtype=cast[key]) for key in MATCHUP_ARRAY_KEYS
    }
    if validate:
        validate_matchup_arrays(normalized, cfg)
    return MatchupDataset(**normalized)


def load_matchup_dataset(path: str | Path, cfg) -> MatchupDataset:
    """Load one NPZ or concatenate manifest shards with corrected next indices."""
    source = Path(path)
    if source.is_file():
        with np.load(source, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key]) for key in MATCHUP_ARRAY_KEYS}
        return matchup_dataset_from_arrays(arrays, cfg)

    import json

    manifest_path = source / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing matchup manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "rnad-v4-matchup-iql-v1":
        raise ValueError(f"unsupported matchup manifest: {manifest.get('format')}")
    chunks: dict[str, list[np.ndarray]] = {key: [] for key in MATCHUP_ARRAY_KEYS}
    offset = 0
    for item in manifest["shards"]:
        shard_path = source / item["file"]
        with np.load(shard_path, allow_pickle=False) as data:
            shard = {key: np.asarray(data[key]) for key in MATCHUP_ARRAY_KEYS}
        local_next = np.asarray(shard["next_indices"], dtype=np.int64).copy()
        local_next[local_next >= 0] += offset
        shard["next_indices"] = local_next
        for key in MATCHUP_ARRAY_KEYS:
            chunks[key].append(shard[key])
        offset += len(local_next)
    if not chunks["actions"]:
        raise ValueError("matchup manifest contains no shards")
    arrays = {key: np.concatenate(values, axis=0) for key, values in chunks.items()}
    return matchup_dataset_from_arrays(arrays, cfg)


def load_treatment_action_context(
    path: str | Path, cfg, *, expected_rows: int | None = None
) -> dict[str, np.ndarray]:
    """Load optional randomized-treatment action pairs from one NPZ or shards."""
    source = Path(path)
    arrays: dict[str, np.ndarray]
    if source.is_file():
        with np.load(source, allow_pickle=False) as data:
            arrays = {
                key: np.asarray(data[key]) for key in TREATMENT_ACTION_CONTEXT_KEYS
            }
    else:
        import json

        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        if not manifest.get("treatment_action_context", False):
            raise ValueError("matchup manifest lacks treatment action context")
        chunks = {key: [] for key in TREATMENT_ACTION_CONTEXT_KEYS}
        for item in manifest["shards"]:
            with np.load(source / item["file"], allow_pickle=False) as data:
                for key in TREATMENT_ACTION_CONTEXT_KEYS:
                    chunks[key].append(np.asarray(data[key]))
        arrays = {key: np.concatenate(values) for key, values in chunks.items()}
    count = len(arrays["student_candidate_actions"])
    if expected_rows is not None and count != expected_rows:
        raise ValueError("treatment action context row count mismatch")
    for key in TREATMENT_ACTION_CONTEXT_KEYS:
        if len(arrays[key]) != count:
            raise ValueError(f"treatment context length mismatch for {key}")
    student = np.asarray(arrays["student_candidate_actions"], dtype=np.int64)
    teacher = np.asarray(arrays["teacher_proposal_actions"], dtype=np.int64)
    available = np.asarray(arrays["teacher_available"], dtype=bool)
    probabilities = np.asarray(
        arrays["student_candidate_probabilities"], dtype=np.float32
    )
    if np.any((student < 0) | (student >= cfg.num_actions)):
        raise ValueError("student candidate action out of range")
    if np.any((teacher < 0) | (teacher >= cfg.num_actions)):
        raise ValueError("teacher proposal action out of range")
    if np.any(~np.isfinite(probabilities)) or np.any(
        (probabilities <= 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("student candidate probabilities must be in (0, 1]")
    return {
        "student_candidate_actions": student,
        "teacher_proposal_actions": teacher,
        "teacher_available": available,
        "student_candidate_probabilities": probabilities,
    }


def action_context_scalars(
    timesteps: np.ndarray,
    model_players: np.ndarray,
    student_probabilities: np.ndarray,
    *,
    timestep_scale: float,
) -> np.ndarray:
    """Encode deployment scalars shared by offline training and runtime gating."""
    if timestep_scale <= 0.0:
        raise ValueError("timestep scale must be positive")
    timesteps = np.asarray(timesteps, dtype=np.float32)
    model_players = np.asarray(model_players, dtype=np.float32)
    probabilities = np.asarray(student_probabilities, dtype=np.float32)
    if timesteps.shape != model_players.shape or timesteps.shape != probabilities.shape:
        raise ValueError("action-context scalar arrays must have matching shapes")
    if np.any(~np.isfinite(probabilities)) or np.any(
        (probabilities <= 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("student probabilities must be in (0, 1]")
    normalized_log_probability = np.clip(np.log(probabilities), -12.0, 0.0) / 12.0
    return np.stack(
        [timesteps / timestep_scale, model_players, normalized_log_probability],
        axis=-1,
    ).astype(np.float32)


def _append_game(
    lists: dict[str, list[Any]],
    *,
    cfg,
    env: JunqiEnv,
    model_player: int,
    game_id: int,
    model_agent: DeploymentPolicyAgent,
    opponent,
    rng: np.random.Generator,
    eagerness_alpha: float,
    gate_agent: ResidualGateAgent | None,
    proposal_teacher,
    teacher_mixture_probability: float,
) -> dict[str, int]:
    first_row = len(lists["actions"])
    combats = 0
    overrides = 0
    support_escapes = 0
    while not env.done:
        if env.current_player != model_player:
            action = int(opponent.act(env, env.current_player))
            env.step(action)
            combats += int(env.last_move is not None and env.last_move.combat is not None)
            continue

        player = env.current_player
        canonical_observation, canonical_legal = _canonical_deployment_state(
            env, player, eagerness_alpha
        )
        teacher_override = False
        if gate_agent is None:
            student_distribution = model_agent.distribution(env, player)
            student_candidate = int(
                rng.choice(cfg.num_actions, p=student_distribution)
            )
            distribution = student_distribution
            teacher_action = None
            if proposal_teacher is not None:
                ranked = proposal_teacher.rank_actions(env, player, limit=1)
                candidate = (
                    int(ranked[0][1])
                    if ranked
                    else int(proposal_teacher.fallback_action(env, player))
                )
                canonical_candidate = encoding.canonicalize_action(
                    candidate, cfg, player
                )
                if canonical_legal[canonical_candidate]:
                    teacher_action = candidate
            if teacher_action is None:
                action = student_candidate
            else:
                distribution = (
                    (1.0 - teacher_mixture_probability) * student_distribution
                )
                distribution = distribution.copy()
                distribution[teacher_action] += teacher_mixture_probability
                teacher_override = bool(rng.random() < teacher_mixture_probability)
                if teacher_override:
                    action = teacher_action
                    overrides += 1
                else:
                    action = student_candidate
        else:
            info = gate_agent.analyze(env, player)
            if info.decision is not None and info.decision.use_teacher:
                assert info.teacher_action is not None
                action = int(info.teacher_action)
                distribution = np.zeros(cfg.num_actions, dtype=np.float64)
                distribution[action] = 1.0
                teacher_override = True
                overrides += 1
            else:
                distribution = info.deployed_distribution
                action = int(rng.choice(cfg.num_actions, p=distribution))
        canonical_action = encoding.canonicalize_action(action, cfg, player)
        action_supported = bool(canonical_legal[canonical_action])
        support_escapes += int(not action_supported)
        probability = float(distribution[action])
        if probability <= 0.0:
            raise RuntimeError("sampled matchup action has zero behavior probability")

        row = len(lists["actions"])
        if row > first_row:
            lists["next_indices"][-1] = row
        lists["observations"].append(canonical_observation)
        lists["legal_masks"].append(canonical_legal)
        lists["actions"].append(canonical_action)
        lists["behavior_log_probs"].append(np.log(probability))
        lists["behavior_probabilities"].append(probability)
        lists["rewards"].append(0.0)
        lists["dones"].append(False)
        lists["next_indices"].append(-1)
        lists["outcomes"].append(0.0)
        lists["game_ids"].append(game_id)
        lists["timesteps"].append(row - first_row)
        lists["model_players"].append(model_player)
        lists["teacher_overrides"].append(teacher_override)
        lists["action_in_deployment_support"].append(action_supported)
        if "student_candidate_actions" in lists:
            canonical_student = encoding.canonicalize_action(
                student_candidate, cfg, player
            )
            canonical_teacher = encoding.canonicalize_action(
                teacher_action if teacher_action is not None else student_candidate,
                cfg,
                player,
            )
            lists["student_candidate_actions"].append(canonical_student)
            lists["teacher_proposal_actions"].append(canonical_teacher)
            lists["teacher_available"].append(teacher_action is not None)
            lists["student_candidate_probabilities"].append(
                float(student_distribution[student_candidate])
            )

        env.step(action)
        combats += int(env.last_move is not None and env.last_move.combat is not None)

    if len(lists["actions"]) == first_row:
        return {"decisions": 0, "combats": combats, "overrides": 0, "support_escapes": 0}
    outcome = 0.0 if env.winner is None else (1.0 if env.winner == model_player else -1.0)
    lists["rewards"][-1] = outcome
    lists["dones"][-1] = True
    for row in range(first_row, len(lists["actions"])):
        lists["outcomes"][row] = outcome
    return {
        "decisions": len(lists["actions"]) - first_row,
        "combats": combats,
        "overrides": overrides,
        "support_escapes": support_escapes,
    }


def collect_matchup_shard(
    cfg_dict: dict,
    behavior_checkpoint: str,
    gate_checkpoint: str | None,
    opponent_name: str,
    game_indices: list[int],
    output_path: str,
    *,
    base_seed: int,
    threshold: float,
    bins: int,
    eagerness_alpha: float,
    teacher_mixture_probability: float = 0.0,
) -> dict[str, Any]:
    """Collect and atomically write one deterministic worker-independent shard."""
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    if not 0.0 <= teacher_mixture_probability < 1.0:
        raise ValueError("teacher mixture probability must be in [0, 1)")
    if gate_checkpoint is not None and teacher_mixture_probability > 0.0:
        raise ValueError("residual gate and teacher mixture modes are mutually exclusive")
    network = load_rnad_network_checkpoint(behavior_checkpoint, cfg, device="cpu")
    provider = RNaDProbabilityProvider(network, cfg, device="cpu")
    model_agent = DeploymentPolicyAgent(
        provider,
        threshold=threshold,
        bins=bins,
        eagerness_alpha=eagerness_alpha,
        seed=0,
    )
    gate = None
    gate_metadata = None
    if gate_checkpoint is not None:
        gate, gate_metadata = load_residual_gate_checkpoint(gate_checkpoint, device="cpu")
        expected = str(Path(behavior_checkpoint).resolve())
        actual = str(Path(gate_metadata["active_checkpoint"]).resolve())
        if expected != actual:
            raise ValueError("residual gate was trained against a different behavior checkpoint")

    list_keys = list(MATCHUP_ARRAY_KEYS)
    if teacher_mixture_probability > 0.0:
        list_keys.extend(TREATMENT_ACTION_CONTEXT_KEYS)
    lists: dict[str, list[Any]] = {key: [] for key in list_keys}
    totals = {
        "games": 0,
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "decisions": 0,
        "steps": 0,
        "combats": 0,
        "teacher_overrides": 0,
        "support_escapes": 0,
    }
    for game_index in game_indices:
        game_seed = int(base_seed + game_index)
        env = JunqiEnv(cfg)
        env.reset(seed=game_seed)
        model_player = int(game_index % 2)
        opponent = make_sb3_opponent(
            opponent_name, seed=base_seed * 1009 + game_index * 10_007 + 7
        )
        gate_agent = None
        proposal_teacher = None
        if gate is not None:
            gate_teacher = make_sb3_opponent(
                opponent_name, seed=base_seed * 1013 + game_index * 10_009 + 3
            )
            gate_agent = ResidualGateAgent(
                network,
                cfg,
                gate_teacher,
                gate,
                threshold=threshold,
                bins=bins,
                eagerness_alpha=eagerness_alpha,
                seed=base_seed * 1019 + game_index,
            )
        elif teacher_mixture_probability > 0.0:
            proposal_teacher = make_sb3_opponent(
                opponent_name, seed=base_seed * 1013 + game_index * 10_009 + 3
            )
        rng = np.random.default_rng(base_seed * 1021 + game_index * 17 + 31)
        stats = _append_game(
            lists,
            cfg=cfg,
            env=env,
            model_player=model_player,
            game_id=game_index,
            model_agent=model_agent,
            opponent=opponent,
            rng=rng,
            eagerness_alpha=eagerness_alpha,
            gate_agent=gate_agent,
            proposal_teacher=proposal_teacher,
            teacher_mixture_probability=teacher_mixture_probability,
        )
        totals["games"] += 1
        totals["wins"] += int(env.winner == model_player)
        totals["losses"] += int(env.winner is not None and env.winner != model_player)
        totals["draws"] += int(env.winner is None)
        totals["steps"] += env.move_count
        totals["decisions"] += stats["decisions"]
        totals["combats"] += stats["combats"]
        totals["teacher_overrides"] += stats["overrides"]
        totals["support_escapes"] += stats["support_escapes"]

    if not lists["actions"]:
        arrays = _empty_matchup_arrays(cfg)
    else:
        arrays = matchup_dataset_from_arrays(
            {key: np.asarray(lists[key]) for key in MATCHUP_ARRAY_KEYS},
            cfg,
        ).as_dict()
    if teacher_mixture_probability > 0.0:
        context_dtypes = {
            "student_candidate_actions": np.int64,
            "teacher_proposal_actions": np.int64,
            "teacher_available": bool,
            "student_candidate_probabilities": np.float32,
        }
        for key in TREATMENT_ACTION_CONTEXT_KEYS:
            arrays[key] = np.asarray(lists[key], dtype=context_dtypes[key])
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(destination)
    return {
        **totals,
        "file": destination.name,
        "first_game": min(game_indices) if game_indices else None,
        "last_game": max(game_indices) if game_indices else None,
        "behavior": (
            "residual_gate"
            if gate_checkpoint is not None
            else (
                "teacher_mixture"
                if teacher_mixture_probability > 0.0
                else "backbone"
            )
        ),
        "teacher_mixture_probability": teacher_mixture_probability,
    }


class IQLFeatureCritic(nn.Module):
    """Twin-Q/expectile-V critic over frozen information-state features."""

    def __init__(
        self,
        cfg,
        *,
        input_channels: int,
        hidden_channels: int = 64,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        if hidden_channels <= 0 or blocks <= 0:
            raise ValueError("IQL critic dimensions must be positive")
        self.cfg = cfg
        self.hidden_channels = int(hidden_channels)
        self.blocks = int(blocks)
        self.trunk = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 1),
            nn.GELU(),
            *[ResidualBlock(hidden_channels) for _ in range(blocks)],
        )
        action_dim = 5 * hidden_channels + 6
        self.q1 = self._action_head(action_dim, hidden_channels)
        self.q2 = self._action_head(action_dim, hidden_channels)
        self.v = nn.Sequential(
            nn.Linear(2 * hidden_channels, 2 * hidden_channels),
            nn.GELU(),
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 1),
        )

    @staticmethod
    def _action_head(input_dim: int, hidden: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, 2 * hidden),
            nn.GELU(),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def _state_features(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spatial = self.trunk(features)
        pooled = torch.cat(
            [spatial.mean(dim=(2, 3)), spatial.amax(dim=(2, 3))], dim=-1
        )
        return spatial.flatten(2).transpose(1, 2), pooled

    def _action_features(
        self, spatial: torch.Tensor, pooled: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        cells = self.cfg.num_cells
        source = actions // cells
        destination = actions % cells
        rows = torch.arange(len(actions), device=actions.device)
        source_features = spatial[rows, source]
        destination_features = spatial[rows, destination]
        source_row = source // self.cfg.width
        source_col = source % self.cfg.width
        destination_row = destination // self.cfg.width
        destination_col = destination % self.cfg.width
        coordinates = torch.stack(
            [
                source_row / max(self.cfg.height - 1, 1),
                source_col / max(self.cfg.width - 1, 1),
                destination_row / max(self.cfg.height - 1, 1),
                destination_col / max(self.cfg.width - 1, 1),
                (destination_row - source_row) / max(self.cfg.height - 1, 1),
                (destination_col - source_col) / max(self.cfg.width - 1, 1),
            ],
            dim=-1,
        ).to(dtype=spatial.dtype)
        return torch.cat(
            [
                pooled,
                source_features,
                destination_features,
                destination_features - source_features,
                coordinates,
            ],
            dim=-1,
        )

    def forward(
        self, features: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spatial, pooled = self._state_features(features)
        action_features = self._action_features(spatial, pooled, actions)
        return (
            torch.tanh(self.q1(action_features).squeeze(-1)),
            torch.tanh(self.q2(action_features).squeeze(-1)),
            torch.tanh(self.v(pooled).squeeze(-1)),
        )

    def values(self, features: torch.Tensor) -> torch.Tensor:
        _spatial, pooled = self._state_features(features)
        return torch.tanh(self.v(pooled).squeeze(-1))


def expectile_loss(difference: torch.Tensor, expectile: float) -> torch.Tensor:
    if not 0.5 <= expectile < 1.0:
        raise ValueError("IQL expectile must be in [0.5, 1)")
    weight = torch.where(
        difference >= 0.0,
        torch.as_tensor(expectile, device=difference.device),
        torch.as_tensor(1.0 - expectile, device=difference.device),
    )
    return weight * difference.square()


def game_balanced_weights(game_ids: np.ndarray) -> np.ndarray:
    game_ids = np.asarray(game_ids, dtype=np.int64)
    if game_ids.ndim != 1 or len(game_ids) == 0:
        raise ValueError("game ids must be a non-empty vector")
    unique, inverse, counts = np.unique(game_ids, return_inverse=True, return_counts=True)
    del unique
    weights = 1.0 / counts[inverse].astype(np.float64)
    return (weights / weights.mean()).astype(np.float32)


def game_folds(game_ids: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    unique = np.unique(np.asarray(game_ids, dtype=np.int64))
    if folds < 2 or len(unique) < folds:
        raise ValueError("game-level folds require at least one game per fold")
    rng = np.random.default_rng(seed)
    shuffled = unique.copy()
    rng.shuffle(shuffled)
    return [np.asarray(part, dtype=np.int64) for part in np.array_split(shuffled, folds)]


class BinaryTreatmentQNet(nn.Module):
    """Twin Q network over the student/recovered treatment decision."""

    def __init__(
        self,
        cfg,
        *,
        input_channels: int,
        hidden_channels: int = 64,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        if hidden_channels <= 0 or blocks <= 0:
            raise ValueError("binary treatment Q dimensions must be positive")
        self.cfg = cfg
        self.hidden_channels = int(hidden_channels)
        self.blocks = int(blocks)
        self.trunk = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 1),
            nn.GELU(),
            *[ResidualBlock(hidden_channels) for _ in range(blocks)],
        )
        state_dim = 2 * hidden_channels + 2
        self.q1 = self._head(state_dim, hidden_channels)
        self.q2 = self._head(state_dim, hidden_channels)
        nn.init.zeros_(self.q1[-1].weight)
        nn.init.zeros_(self.q1[-1].bias)
        nn.init.zeros_(self.q2[-1].weight)
        nn.init.zeros_(self.q2[-1].bias)

    @staticmethod
    def _head(input_dim: int, hidden: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, 2 * hidden),
            nn.GELU(),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    def forward(
        self, features: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if context.ndim != 2 or context.shape != (len(features), 2):
            raise ValueError("binary treatment context must be [batch, 2]")
        spatial = self.trunk(features)
        pooled = torch.cat(
            [spatial.mean(dim=(2, 3)), spatial.amax(dim=(2, 3)), context], dim=-1
        )
        return torch.tanh(self.q1(pooled)), torch.tanh(self.q2(pooled))


class ActionContextBinaryQNet(nn.Module):
    """Twin Q network conditioned on both deployable treatment actions."""

    def __init__(
        self,
        cfg,
        *,
        input_channels: int,
        hidden_channels: int = 64,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        if hidden_channels <= 0 or blocks <= 0:
            raise ValueError("action-context Q dimensions must be positive")
        self.cfg = cfg
        self.hidden_channels = int(hidden_channels)
        self.blocks = int(blocks)
        self.trunk = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 1),
            nn.GELU(),
            *[ResidualBlock(hidden_channels) for _ in range(blocks)],
        )
        # Mean/max state pooling, source/destination features for both candidates,
        # twelve action coordinates, and three deployment context scalars.
        pair_dim = 6 * hidden_channels + 15
        self.q1 = self._head(pair_dim, hidden_channels)
        self.q2 = self._head(pair_dim, hidden_channels)
        nn.init.zeros_(self.q1[-1].weight)
        nn.init.zeros_(self.q1[-1].bias)
        nn.init.zeros_(self.q2[-1].weight)
        nn.init.zeros_(self.q2[-1].bias)

    @staticmethod
    def _head(input_dim: int, hidden: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, 2 * hidden),
            nn.GELU(),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    def _candidate_features(
        self, spatial: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cells = self.cfg.num_cells
        source = actions // cells
        destination = actions % cells
        rows = torch.arange(len(actions), device=actions.device)
        source_features = spatial[rows, source]
        destination_features = spatial[rows, destination]
        source_row = source // self.cfg.width
        source_col = source % self.cfg.width
        destination_row = destination // self.cfg.width
        destination_col = destination % self.cfg.width
        coordinates = torch.stack(
            [
                source_row / max(self.cfg.height - 1, 1),
                source_col / max(self.cfg.width - 1, 1),
                destination_row / max(self.cfg.height - 1, 1),
                destination_col / max(self.cfg.width - 1, 1),
                (destination_row - source_row) / max(self.cfg.height - 1, 1),
                (destination_col - source_col) / max(self.cfg.width - 1, 1),
            ],
            dim=-1,
        ).to(dtype=spatial.dtype)
        return source_features, destination_features, coordinates

    def forward(
        self,
        features: torch.Tensor,
        student_actions: torch.Tensor,
        teacher_actions: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if context.ndim != 2 or context.shape != (len(features), 3):
            raise ValueError("action-context treatment context must be [batch, 3]")
        if student_actions.shape != (len(features),) or teacher_actions.shape != (
            len(features),
        ):
            raise ValueError("candidate actions must be [batch]")
        spatial_map = self.trunk(features)
        pooled = torch.cat(
            [
                spatial_map.mean(dim=(2, 3)),
                spatial_map.amax(dim=(2, 3)),
            ],
            dim=-1,
        )
        spatial = spatial_map.flatten(2).transpose(1, 2)
        student_source, student_destination, student_coordinates = (
            self._candidate_features(spatial, student_actions)
        )
        teacher_source, teacher_destination, teacher_coordinates = (
            self._candidate_features(spatial, teacher_actions)
        )
        pair = torch.cat(
            [
                pooled,
                student_source,
                student_destination,
                teacher_source,
                teacher_destination,
                student_coordinates,
                teacher_coordinates,
                context,
            ],
            dim=-1,
        )
        return torch.tanh(self.q1(pair)), torch.tanh(self.q2(pair))


def n_step_transition_links(
    next_indices: np.ndarray,
    dones: np.ndarray,
    rewards: np.ndarray,
    n_step: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return n-step bootstrap links without crossing terminal game boundaries."""
    if n_step <= 0:
        raise ValueError("n-step horizon must be positive")
    next_indices = np.asarray(next_indices, dtype=np.int64)
    dones = np.asarray(dones, dtype=bool)
    rewards = np.asarray(rewards, dtype=np.float32)
    if next_indices.shape != dones.shape or dones.shape != rewards.shape:
        raise ValueError("n-step transition array shape mismatch")
    count = len(next_indices)
    bootstrap = np.full(count, -1, dtype=np.int64)
    terminal_rewards = np.zeros(count, dtype=np.float32)
    terminal = np.zeros(count, dtype=bool)
    steps = np.zeros(count, dtype=np.int32)
    for row in range(count):
        current = row
        for offset in range(1, n_step + 1):
            steps[row] = offset
            if dones[current]:
                terminal[row] = True
                terminal_rewards[row] = rewards[current]
                break
            current = int(next_indices[current])
            if current < 0 or current >= count:
                raise ValueError("non-terminal transition has invalid next index")
        if not terminal[row]:
            bootstrap[row] = current
    return bootstrap, terminal_rewards, terminal, steps
