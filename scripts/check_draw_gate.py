"""Fail-closed promotion gate for mirror self-play draw rate."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class DrawGateResult:
    passed: bool
    name: str
    seeds: tuple[int, ...]
    games: int
    draws: int
    draw_rate: float
    reasons: tuple[str, ...]


def load_rows(paths: Iterable[str | Path]) -> list[dict]:
    rows: list[dict] = []
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: expected a JSON object")
                rows.append(row)
    return rows


def evaluate_draw_gate(
    rows: Iterable[dict],
    *,
    name: str,
    required_seeds: tuple[int, ...] = (0, 50, 100),
    games_per_seed: int = 100,
    max_draw_rate: float = 0.30,
) -> DrawGateResult:
    selected = [row for row in rows if row.get("name") == name]
    reasons: list[str] = []
    by_seed: dict[int, list[dict]] = {}
    for row in selected:
        mode = str(row.get("mode", ""))
        if row.get("opponent") != name or "mirror_selfplay" not in mode:
            continue
        try:
            seed = int(row["seed"])
        except (KeyError, TypeError, ValueError):
            reasons.append("mirror row has no valid integer seed")
            continue
        by_seed.setdefault(seed, []).append(row)

    games = 0
    draws = 0
    accepted_seeds: list[int] = []
    for seed in required_seeds:
        seed_rows = by_seed.get(seed, [])
        if len(seed_rows) != 1:
            reasons.append(
                f"seed {seed} requires exactly one mirror row, found {len(seed_rows)}"
            )
            continue
        row = seed_rows[0]
        try:
            row_games = int(row["games"])
            row_draws = int(row["draw"])
        except (KeyError, TypeError, ValueError):
            reasons.append(f"seed {seed} has invalid games/draw fields")
            continue
        if row_games < games_per_seed:
            reasons.append(
                f"seed {seed} has {row_games} games; requires at least {games_per_seed}"
            )
        if row_draws < 0 or row_draws > row_games:
            reasons.append(f"seed {seed} has impossible draw count {row_draws}/{row_games}")
            continue
        if int(row.get("illegal_action_fallbacks", 0)) != 0:
            reasons.append(f"seed {seed} used illegal-action fallbacks")
        row_rate = row_draws / row_games if row_games else 1.0
        if row_rate >= max_draw_rate:
            reasons.append(
                f"seed {seed} draw rate {row_rate:.3f} is not below {max_draw_rate:.3f}"
            )
        games += row_games
        draws += row_draws
        accepted_seeds.append(seed)

    aggregate_rate = draws / games if games else 1.0
    if games and aggregate_rate >= max_draw_rate:
        reasons.append(
            f"aggregate draw rate {aggregate_rate:.3f} is not below {max_draw_rate:.3f}"
        )
    return DrawGateResult(
        passed=not reasons and tuple(accepted_seeds) == required_seeds,
        name=name,
        seeds=tuple(accepted_seeds),
        games=games,
        draws=draws,
        draw_rate=aggregate_rate,
        reasons=tuple(reasons),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the mandatory mirror draw-rate gate")
    parser.add_argument("--input", nargs="+", required=True, help="mirror evaluation JSONL files")
    parser.add_argument("--name", required=True, help="candidate name in the JSONL rows")
    parser.add_argument("--required-seeds", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--games-per-seed", type=int, default=100)
    parser.add_argument("--max-draw-rate", type=float, default=0.30)
    args = parser.parse_args()

    result = evaluate_draw_gate(
        load_rows(args.input),
        name=args.name,
        required_seeds=tuple(args.required_seeds),
        games_per_seed=args.games_per_seed,
        max_draw_rate=args.max_draw_rate,
    )
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    raise SystemExit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
