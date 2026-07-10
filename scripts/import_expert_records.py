"""Import strict-replay expert records into the BC/distillation .npz format."""

from __future__ import annotations

import argparse
import sys

import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.expert_records import (
    import_expert_records,
    load_jsonl_records,
    save_expert_dataset_npz,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import external expert Junqi records")
    parser.add_argument("--config", default="configs/junqi_full_belief_v3.yaml")
    parser.add_argument("--records", required=True, nargs="+", help="JSONL game-record files")
    parser.add_argument("--out", default="runs/expert_records/expert_records.npz")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--allow-leaky", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    cfg = game_config_from_dict(cfg_dict.get("game", {}))

    records = []
    for path in args.records:
        records.extend(load_jsonl_records(path))
    dataset = import_expert_records(
        records,
        cfg,
        allow_leaky=args.allow_leaky,
        max_samples=args.max_samples if args.max_samples > 0 else None,
    )
    save_expert_dataset_npz(dataset, args.out, config_path=args.config)
    print(
        f"saved={args.out} records={len(records)} samples={len(dataset.action)} "
        f"leak_rate={float(dataset.leaky.mean()) if len(dataset.leaky) else 0.0:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
