"""Recover strict accepted preferences from a soft paired-rollout dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from junqi.train.counterfactual_preferences import (
    PairedRolloutResult,
    classify_counterfactual_preference,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter soft paired preferences")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-agreement", type=float, default=0.66)
    parser.add_argument("--min-advantage", type=float, default=0.34)
    parser.add_argument("--min-decisive-samples", type=int, default=5)
    args = parser.parse_args()
    if not 0.0 <= args.min_agreement <= 1.0:
        raise ValueError("minimum agreement must be in [0, 1]")
    if args.min_advantage < 0.0 or args.min_decisive_samples <= 0:
        raise ValueError("advantage must be non-negative and samples positive")

    with np.load(args.input, allow_pickle=False) as source:
        data = {name: np.asarray(source[name]) for name in source.files}
    required = {
        "teacher_action",
        "student_action",
        "teacher_outcomes",
        "student_outcomes",
        "teacher_utilities",
        "student_utilities",
        "teacher_rollout_lengths",
        "student_rollout_lengths",
    }
    missing = sorted(required - data.keys())
    if missing:
        raise ValueError(f"soft dataset is missing arrays: {missing}")
    rows = len(data["teacher_action"])
    retained: list[int] = []
    preferences = []
    for row in range(rows):
        result = PairedRolloutResult(
            teacher_outcomes=data["teacher_outcomes"][row],
            student_outcomes=data["student_outcomes"][row],
            teacher_utilities=data["teacher_utilities"][row],
            student_utilities=data["student_utilities"][row],
            teacher_lengths=data["teacher_rollout_lengths"][row],
            student_lengths=data["student_rollout_lengths"][row],
        )
        preference = classify_counterfactual_preference(
            result,
            teacher_action=int(data["teacher_action"][row]),
            student_action=int(data["student_action"][row]),
            min_agreement=args.min_agreement,
            min_advantage=args.min_advantage,
            min_decisive_samples=args.min_decisive_samples,
        )
        if preference is not None:
            retained.append(row)
            preferences.append(preference)
    if not retained:
        raise ValueError("strict filter retained no counterfactual rows")
    indices = np.asarray(retained, dtype=np.int64)
    output = {
        name: value[indices]
        if value.ndim > 0 and value.shape[0] == rows
        else value
        for name, value in data.items()
    }
    output["action"] = np.asarray(
        [preference.preferred_action for preference in preferences], dtype=np.int64
    )
    output["topk_actions"] = np.asarray(
        [
            [preference.preferred_action, preference.rejected_action]
            for preference in preferences
        ],
        dtype=np.int64,
    )
    output["topk_scores"] = np.asarray(
        [
            [abs(preference.teacher_advantage), 0.0]
            for preference in preferences
        ],
        dtype=np.float32,
    )
    output["teacher_advantage"] = np.asarray(
        [preference.teacher_advantage for preference in preferences],
        dtype=np.float32,
    )
    output["label_agreement"] = np.asarray(
        [preference.agreement for preference in preferences], dtype=np.float32
    )
    output["label_margin"] = np.minimum(
        1.0, np.abs(output["teacher_advantage"]) / 2.0
    ).astype(np.float32)
    output["sample_weight"] = np.asarray(
        [preference.sample_weight for preference in preferences], dtype=np.float32
    )
    output["preferred_source"] = np.asarray(
        [preference.preferred_source == "teacher" for preference in preferences],
        dtype=np.int8,
    )
    output["label_mode"] = np.asarray("accepted_filtered")
    output["source_soft_dataset"] = np.asarray(str(Path(args.input).resolve()))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **output)
    teacher_preferred = int(output["preferred_source"].sum())
    print(
        f"saved={destination} retained={len(indices)}/{rows} "
        f"teacher_preferred={teacher_preferred} "
        f"student_preferred={len(indices) - teacher_preferred} "
        f"weight_sum={float(output['sample_weight'].sum()):.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
