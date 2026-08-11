"""Filter search labels by an R-NaD student's probability of the teacher action."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.rnad_network import factorized_policy_components
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_distill import canonicalize_search_dataset
from junqi.train.rnad_learner import load_rnad_network_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter R-NaD search-policy rows")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--min-teacher-probability", type=float, default=0.0)
    parser.add_argument("--max-teacher-probability", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 0.0 <= args.min_teacher_probability <= args.max_teacher_probability <= 1.0:
        raise ValueError("teacher-probability bounds must satisfy 0 <= min <= max <= 1")
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = game_config_from_dict(yaml.safe_load(handle)["game"])
    with np.load(args.dataset, allow_pickle=False) as source:
        raw = {key: source[key] for key in source.files}
    arrays = canonicalize_search_dataset(raw, cfg)
    network = load_rnad_network_checkpoint(
        args.checkpoint, cfg, device=args.device
    )
    teacher_probability = np.empty(len(arrays["observations"]), dtype=np.float32)
    for start in range(0, len(teacher_probability), args.batch_size):
        stop = min(start + args.batch_size, len(teacher_probability))
        observation = torch.as_tensor(
            arrays["observations"][start:stop], device=args.device
        )
        mask = torch.as_tensor(
            arrays["legal_masks"][start:stop].reshape(
                -1, cfg.num_cells, cfg.num_cells
            ),
            dtype=torch.bool,
            device=args.device,
        )
        target = torch.as_tensor(
            arrays["policy_targets"][start:stop], device=args.device
        )
        with torch.no_grad():
            _source, _destination, joint = factorized_policy_components(
                network(observation), mask
            )
        top_action = target.argmax(dim=-1)
        teacher_probability[start:stop] = (
            joint.gather(1, top_action.unsqueeze(-1)).squeeze(-1).cpu().numpy()
        )

    keep = (
        (teacher_probability >= args.min_teacher_probability)
        & (teacher_probability <= args.max_teacher_probability)
    )
    rows = len(teacher_probability)
    output_data = {}
    for key, value in raw.items():
        array = np.asarray(value)
        if array.ndim > 0 and array.shape[0] == rows:
            output_data[key] = array[keep]
        else:
            output_data[key] = array
    output_data["student_teacher_probability"] = teacher_probability[keep]
    output_data["filter_min_teacher_probability"] = np.asarray(
        args.min_teacher_probability, dtype=np.float32
    )
    output_data["filter_max_teacher_probability"] = np.asarray(
        args.max_teacher_probability, dtype=np.float32
    )
    output_data["filter_source_rows"] = np.asarray(rows, dtype=np.int32)
    output_data["filter_kept_rows"] = np.asarray(int(keep.sum()), dtype=np.int32)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **output_data)
    selected = teacher_probability[keep]
    print(
        f"saved={output} kept={int(keep.sum())}/{rows} "
        f"rate={float(keep.mean()):.3f} "
        f"mean_teacher_probability={float(selected.mean()) if len(selected) else 0.0:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
