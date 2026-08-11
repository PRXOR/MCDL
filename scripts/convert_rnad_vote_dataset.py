"""Convert belief-vote search data to confidence-weighted plurality targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from junqi.train.rnad_distill import (
    confidence_weight_vote_search_dataset,
    harden_vote_search_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Harden R-NaD belief vote targets")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--target-mode", choices=("hard", "ranked"), default="hard"
    )
    args = parser.parse_args()

    source = Path(args.input)
    output = Path(args.output)
    data = dict(np.load(source, allow_pickle=False))
    converted = (
        harden_vote_search_dataset(data)
        if args.target_mode == "hard"
        else confidence_weight_vote_search_dataset(data)
    )
    if args.target_mode == "ranked":
        converted["target_mode"] = np.asarray("ranked_vote")
    converted["source_dataset"] = np.asarray(str(source.resolve()))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **converted)
    weights = np.asarray(converted["sample_weight"])
    print(
        f"saved={output} rows={len(weights)} effective_weight={weights.sum():.3f} "
        f"mean_weight={weights.mean():.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
