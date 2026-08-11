"""Calibrate conservative regret-policy mixing on a frozen held-out model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.cfr_advantage import CFRContextRegretNetwork
from junqi.agents.support_action_ranker import SupportActionRanker
from junqi.game.config import game_config_from_dict
from scripts.train_cfr_advantage import _evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate CFR regret blend")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--feature-cache", required=True)
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = game_config_from_dict(yaml.safe_load(handle)["game"])
    checkpoint = torch.load(
        args.checkpoint, map_location=args.device, weights_only=False
    )
    if checkpoint.get("format") == "rnad-v4-cfr-context-regret-v2":
        ranker_class = CFRContextRegretNetwork
        conditioned = True
    elif checkpoint.get("format") == "rnad-v4-cfr-advantage-v1":
        ranker_class = SupportActionRanker
        conditioned = False
    else:
        raise ValueError("unsupported CFR checkpoint format")
    ranker = ranker_class(cfg, **checkpoint["network_kwargs"]).to(args.device)
    ranker.load_state_dict(checkpoint["ranker"])
    ranker.eval()

    cache = Path(args.feature_cache)
    prepared = {
        name: np.load(cache / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ("features", "base_probabilities")
    }
    arrays = {
        name: np.load(cache / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in (
            "actions",
            "candidate_mask",
            "targets",
            "sample_weights",
            "game_ids",
            "solver_strategies",
            "solver_iteration_fractions",
            "preupdate_cumulative_regrets",
        )
    }
    rng = np.random.default_rng(args.seed)
    games = np.unique(arrays["game_ids"])
    rng.shuffle(games)
    validation_games = games[
        : max(1, int(round(len(games) * args.validation_fraction)))
    ]
    validation = np.flatnonzero(np.isin(arrays["game_ids"], validation_games))
    training = np.flatnonzero(~np.isin(arrays["game_ids"], validation_games))

    common = {
        "device": args.device,
        "batch_size": args.batch_size,
        "target_scale": float(checkpoint["target_scale"]),
        "pairwise_coefficient": 1.0,
        "center_regression": bool(checkpoint["center_regression"]),
        "condition_on_solver_context": conditioned,
        "sign_coefficient": float(checkpoint.get("sign_coefficient", 0.0)),
        "regret_policy_coefficient": float(
            checkpoint.get("regret_policy_coefficient", 0.0)
        ),
        "regret_policy_temperature": float(
            checkpoint.get("regret_policy_temperature", 1.0)
        ),
    }
    baseline = _evaluate(
        ranker,
        prepared,
        arrays,
        validation,
        **common,
        use_base_scores=not conditioned,
        use_zero_scores=conditioned,
    )
    policy_metric = "regret_update_kl" if conditioned else "regret_matching_kl"
    calibration = []
    for blend in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        metrics = _evaluate(
            ranker,
            prepared,
            arrays,
            training,
            **common,
            regret_policy_blend=blend,
        )
        calibration.append(
            {"blend": blend, f"training_{policy_metric}": metrics[policy_metric]}
        )
    best = min(calibration, key=lambda row: row[f"training_{policy_metric}"])
    heldout = _evaluate(
        ranker,
        prepared,
        arrays,
        validation,
        **common,
        regret_policy_blend=best["blend"],
    )
    report = {
        "format": "cfr-regret-blend-calibration-v2",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "feature_cache": str(cache.resolve()),
        "seed": args.seed,
        "training_rows": len(training),
        "validation_rows": len(validation),
        "baseline": baseline,
        "calibration": calibration,
        "policy_metric": policy_metric,
        "selected_blend": best["blend"],
        "heldout": heldout,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
