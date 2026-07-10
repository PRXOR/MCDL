"""Utilities for importing external expert game records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any

import numpy as np

from junqi.game.board import Board, initial_belief_mask
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece


@dataclass(frozen=True)
class ImportedExpertDataset:
    obs: np.ndarray
    action_mask: np.ndarray
    action: np.ndarray
    topk_actions: np.ndarray
    topk_scores: np.ndarray
    leaky: np.ndarray
    player: np.ndarray
    game_id: np.ndarray
    move_id: np.ndarray
    winner: np.ndarray
    source_game_id: np.ndarray


def load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: each JSONL row must be an object")
            records.append(record)
    return records


def import_expert_records(
    records: list[dict[str, Any]],
    cfg: GameConfig,
    *,
    allow_leaky: bool = False,
    max_samples: int | None = None,
) -> ImportedExpertDataset:
    obs_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    actions: list[int] = []
    players: list[int] = []
    game_ids: list[int] = []
    move_ids: list[int] = []
    winners: list[int] = []
    source_game_ids: list[str] = []
    leaky_rows: list[bool] = []

    for game_idx, record in enumerate(records):
        env = _env_from_record(record, cfg)
        source_id = str(record.get("id", game_idx))
        moves = record.get("moves")
        if not isinstance(moves, list):
            raise ValueError(f"record {source_id}: moves must be a list")

        for move_idx, move in enumerate(moves):
            if max_samples is not None and len(actions) >= max_samples:
                break
            if env.done:
                break
            player = _move_player(move, env.current_player, source_id, move_idx)
            if player != env.current_player:
                raise ValueError(
                    f"record {source_id} move {move_idx}: player={player} but current_player={env.current_player}"
                )
            action = _move_action(move, cfg, source_id, move_idx)
            legal = env.legal_actions(player)
            if action not in legal:
                raise ValueError(
                    f"record {source_id} move {move_idx}: illegal action={action} player={player}"
                )

            obs_rows.append(env.observe(player).astype(np.float32))
            mask_rows.append(env.legal_mask(player).astype(np.float32))
            actions.append(int(action))
            players.append(player)
            game_ids.append(game_idx)
            move_ids.append(move_idx)
            source_game_ids.append(source_id)
            leaky_rows.append(_move_leaky(move, allow_leaky))
            env.step(action)

        winner = _record_winner(record, env.winner)
        while len(winners) < len(actions):
            winners.append(winner)
        if max_samples is not None and len(actions) >= max_samples:
            break

    n = len(actions)
    topk_actions = np.asarray(actions, dtype=np.int64).reshape(n, 1) if n else np.zeros((0, 1), dtype=np.int64)
    topk_scores = np.zeros((n, 1), dtype=np.float32)
    return ImportedExpertDataset(
        obs=np.asarray(obs_rows, dtype=np.float32),
        action_mask=np.asarray(mask_rows, dtype=np.float32),
        action=np.asarray(actions, dtype=np.int64),
        topk_actions=topk_actions,
        topk_scores=topk_scores,
        leaky=np.asarray(leaky_rows, dtype=bool),
        player=np.asarray(players, dtype=np.int8),
        game_id=np.asarray(game_ids, dtype=np.int32),
        move_id=np.asarray(move_ids, dtype=np.int32),
        winner=np.asarray(winners, dtype=np.int8),
        source_game_id=np.asarray(source_game_ids),
    )


def save_expert_dataset_npz(dataset: ImportedExpertDataset, path: str | Path, *, config_path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        obs=dataset.obs,
        action_mask=dataset.action_mask,
        action=dataset.action,
        topk_actions=dataset.topk_actions,
        topk_scores=dataset.topk_scores,
        leaky=dataset.leaky,
        player=dataset.player,
        game_id=dataset.game_id,
        move_id=dataset.move_id,
        winner=dataset.winner,
        source_game_id=dataset.source_game_id,
        config_path=np.asarray(config_path),
        teacher_checkpoint=np.asarray("external_expert_records"),
        opponent=np.asarray("record_replay"),
    )


def _env_from_record(record: dict[str, Any], cfg: GameConfig) -> JunqiEnv:
    if "initial_owner" not in record or "initial_piece" not in record:
        raise ValueError(
            f"record {record.get('id', '?')}: initial_owner and initial_piece are required for strict replay"
        )
    env = JunqiEnv(cfg)
    env.reset(seed=int(record.get("seed", 0)))
    board = Board(cfg)
    board.owner = _array_from_grid(record["initial_owner"], cfg, dtype=np.int8, name="initial_owner")
    board.piece = _piece_grid(record["initial_piece"], cfg)
    board.revealed = _optional_bool_grid(record.get("revealed"), cfg)
    board.belief_possible.fill(initial_belief_mask(cfg))
    board.belief_possible[board.owner < 0] = 0
    env.board = board
    env.current_player = int(record.get("current_player", 0))
    env.move_count = int(record.get("move_count", 0))
    env.done = False
    env.winner = None
    return env


def _array_from_grid(grid: Any, cfg: GameConfig, *, dtype, name: str) -> np.ndarray:
    arr = np.asarray(grid, dtype=dtype)
    if arr.shape != (cfg.height, cfg.width):
        raise ValueError(f"{name} must have shape {(cfg.height, cfg.width)}, got {arr.shape}")
    return arr.copy()


def _piece_grid(grid: Any, cfg: GameConfig) -> np.ndarray:
    rows = []
    for row in grid:
        rows.append([_piece_value(cell) for cell in row])
    return _array_from_grid(rows, cfg, dtype=np.int8, name="initial_piece")


def _optional_bool_grid(grid: Any, cfg: GameConfig) -> np.ndarray:
    if grid is None:
        return np.zeros((cfg.height, cfg.width), dtype=bool)
    return _array_from_grid(grid, cfg, dtype=bool, name="revealed")


def _piece_value(value: Any) -> int:
    if isinstance(value, str):
        key = value.strip().upper()
        if key in {"", ".", "EMPTY"}:
            return int(Piece.EMPTY)
        try:
            return int(Piece[key])
        except KeyError as exc:
            raise ValueError(f"unknown piece name: {value}") from exc
    return int(value)


def _move_player(move: Any, current_player: int, source_id: str, move_idx: int) -> int:
    if not isinstance(move, dict):
        raise ValueError(f"record {source_id} move {move_idx}: move must be an object")
    return int(move.get("player", current_player))


def _move_action(move: dict[str, Any], cfg: GameConfig, source_id: str, move_idx: int) -> int:
    if "action" in move:
        return int(move["action"])
    if "from" not in move or "to" not in move:
        raise ValueError(f"record {source_id} move {move_idx}: requires action or from/to coordinates")
    fr, fc = _coord(move["from"], source_id, move_idx, "from")
    tr, tc = _coord(move["to"], source_id, move_idx, "to")
    if cfg.board_type == "junqi":
        return (fr * cfg.width + fc) * cfg.num_cells + (tr * cfg.width + tc)
    dr, dc = tr - fr, tc - fc
    from junqi.game.board import DIRECTIONS, NUM_DIRS

    if (dr, dc) not in DIRECTIONS:
        raise ValueError(f"record {source_id} move {move_idx}: non-junqi action must be one step")
    return (fr * cfg.width + fc) * NUM_DIRS + DIRECTIONS.index((dr, dc))


def _coord(value: Any, source_id: str, move_idx: int, field: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"record {source_id} move {move_idx}: {field} must be [row, col]")
    return int(value[0]), int(value[1])


def _move_leaky(move: dict[str, Any], allow_leaky: bool) -> bool:
    leaky = bool(move.get("leaky", False))
    if leaky and not allow_leaky:
        raise ValueError("record contains leaky move labels; pass --allow-leaky to import them")
    return leaky


def _record_winner(record: dict[str, Any], env_winner: int | None) -> int:
    if "winner" in record:
        value = record["winner"]
        return -1 if value is None else int(value)
    return -1 if env_winner is None else int(env_winner)
