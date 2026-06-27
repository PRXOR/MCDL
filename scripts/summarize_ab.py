"""汇总 `scripts/ab_nfsp_replay.py` 产生的 JSONL 结果。

示例：
    python scripts/summarize_ab.py runs/ab_nfsp_replay/results.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def load_records(paths: list[Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("type") == "meta":
                    continue
                records.append(rec)
    return records


def fmt(vals: list[float]) -> str:
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{mean(vals):.3f}+/-{pstdev(vals):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总 NFSP replay A/B JSONL 结果")
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument(
        "--episode",
        type=int,
        default=None,
        help="只汇总指定 episode；默认使用每个 condition/seed 的最大 episode",
    )
    args = parser.parse_args()

    records = load_records(args.paths)
    if not records:
        raise SystemExit(f"no records found in {args.paths}")

    if args.episode is None:
        max_ep: dict[tuple[str, int], int] = {}
        for r in records:
            key = (r["condition"], int(r["seed"]))
            max_ep[key] = max(max_ep.get(key, -1), int(r["episode"]))
        records = [
            r for r in records
            if int(r["episode"]) == max_ep[(r["condition"], int(r["seed"]))]
        ]
        episode_label = "final"
    else:
        records = [r for r in records if int(r["episode"]) == args.episode]
        episode_label = str(args.episode)

    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["condition"], r["mode"], r["opponent"])].append(r)

    sources = ",".join(str(p) for p in args.paths)
    print(f"source={sources} episode={episode_label} records={len(records)}")
    print("condition  mode        opponent   seeds  win_rate       score          draws")
    print("---------  ----------  ---------  -----  -------------  -------------  -----")
    for key in sorted(groups):
        condition, mode, opponent = key
        rows = groups[key]
        seeds = sorted({int(r["seed"]) for r in rows})
        win_rates = [float(r["win_rate"]) for r in rows]
        scores = [float(r["score"]) for r in rows]
        draws = [float(r["draws"]) / float(r["games"]) for r in rows]
        print(
            f"{condition:<9}  {mode:<10}  {opponent:<9}  "
            f"{','.join(map(str, seeds)):<5}  {fmt(win_rates):<13}  {fmt(scores):<13}  {fmt(draws)}"
        )


if __name__ == "__main__":
    main()
