"""Split a monolithic CFR NPZ into game-disjoint, self-describing shards."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, ".")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _outcomes(game_ids: np.ndarray, winners: np.ndarray) -> tuple[int, int, int]:
    wins = losses = draws = 0
    for game_id in np.unique(game_ids):
        game_winners = np.unique(winners[game_ids == game_id])
        if len(game_winners) != 1:
            raise ValueError(f"game {game_id} has inconsistent winner labels")
        winner = int(game_winners[0])
        if winner < 0:
            draws += 1
        elif winner == int(game_id) % 2:
            wins += 1
        else:
            losses += 1
    return wins, losses, draws


def main() -> None:
    parser = argparse.ArgumentParser(description="Shard CFR data by complete games")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--games-per-shard", type=int, default=5)
    parser.add_argument("--manifest")
    args = parser.parse_args()
    if args.games_per_shard <= 0:
        raise ValueError("games per shard must be positive")

    source = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not source.is_file() or source.suffix.lower() != ".npz":
        raise ValueError(f"CFR source dataset does not exist: {source}")
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob("part-*.npz"))
    if existing:
        raise ValueError(
            f"output directory already contains CFR shards: {output_dir}"
        )

    with np.load(source, allow_pickle=False) as data:
        if "game_id" not in data or "winner" not in data:
            raise ValueError("CFR dataset needs game_id and winner arrays")
        game_ids = np.asarray(data["game_id"], dtype=np.int64)
        if game_ids.ndim != 1 or len(game_ids) == 0:
            raise ValueError("CFR game ids must be a non-empty vector")
        unique_games = np.unique(game_ids)
        game_groups = [
            unique_games[start : start + args.games_per_shard]
            for start in range(0, len(unique_games), args.games_per_shard)
        ]
        selections = [np.flatnonzero(np.isin(game_ids, group)) for group in game_groups]
        metadata: dict[str, np.ndarray] = {}
        with TemporaryDirectory(prefix=".shard-build-", dir=output_dir) as temp:
            temp_root = Path(temp)
            part_dirs = []
            for index in range(len(game_groups)):
                part_dir = temp_root / f"part-{index:03d}"
                part_dir.mkdir()
                part_dirs.append(part_dir)

            for key in data.files:
                values = game_ids if key == "game_id" else np.asarray(data[key])
                if values.ndim >= 1 and len(values) == len(game_ids):
                    for part_dir, selected in zip(part_dirs, selections, strict=True):
                        np.save(
                            part_dir / f"{key}.npy",
                            values[selected],
                            allow_pickle=False,
                        )
                else:
                    metadata[key] = np.asarray(values).copy()
                del values
                print(f"staged={key}", flush=True)

            shard_records = []
            for index, (part_dir, group, selected) in enumerate(
                zip(part_dirs, game_groups, selections, strict=True)
            ):
                payload = {
                    path.stem: np.load(path, mmap_mode="r", allow_pickle=False)
                    for path in sorted(part_dir.glob("*.npy"))
                }
                shard_game_ids = np.asarray(payload["game_id"])
                shard_winners = np.asarray(payload["winner"])
                wins, losses, draws = _outcomes(shard_game_ids, shard_winners)
                shard_metadata = {key: value for key, value in metadata.items()}
                for source_key in ("games", "wins", "losses", "draws", "steps", "combats"):
                    if source_key in metadata:
                        shard_metadata[f"source_{source_key}"] = metadata[source_key]
                shard_metadata.update(
                    {
                        "games": np.asarray(len(group), dtype=np.int32),
                        "wins": np.asarray(wins, dtype=np.int32),
                        "losses": np.asarray(losses, dtype=np.int32),
                        "draws": np.asarray(draws, dtype=np.int32),
                        "steps": np.asarray(-1, dtype=np.int32),
                        "combats": np.asarray(-1, dtype=np.int32),
                        "shard_index": np.asarray(index, dtype=np.int16),
                        "shard_count": np.asarray(len(game_groups), dtype=np.int16),
                        "source_dataset": np.asarray(str(source)),
                    }
                )
                output = output_dir / f"part-{index:03d}.npz"
                np.savez_compressed(output, **payload, **shard_metadata)
                shard_records.append(
                    {
                        "path": output.name,
                        "rows": int(len(selected)),
                        "games": int(len(group)),
                        "wins": wins,
                        "losses": losses,
                        "draws": draws,
                        "bytes": output.stat().st_size,
                        "sha256": _sha256(output),
                    }
                )
                print(
                    f"saved={output} rows={len(selected)} games={len(group)}",
                    flush=True,
                )
                del shard_game_ids, shard_winners
                for values in payload.values():
                    mmap = getattr(values, "_mmap", None)
                    if mmap is not None:
                        mmap.close()
                del payload
                gc.collect()

    manifest = {
        "format": "public-belief-cfr-shards-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "source_sha256": _sha256(source),
        "game_disjoint": True,
        "games_per_shard": args.games_per_shard,
        "rows": int(sum(record["rows"] for record in shard_records)),
        "games": int(sum(record["games"] for record in shard_records)),
        "shards": shard_records,
    }
    manifest_path = (
        Path(args.manifest).resolve()
        if args.manifest
        else output_dir / "manifest.json"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
