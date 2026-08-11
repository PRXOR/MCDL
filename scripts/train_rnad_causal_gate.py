"""Cross-fit a causal recovered-search gate from randomized matchup data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch  # Load torch's Windows runtime before sklearn's OpenMP runtime.
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import yaml

from junqi.agents.causal_gate import causal_gate_features
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_matchup_iql import (
    game_balanced_weights,
    load_matchup_dataset,
)


def _cluster_interval(
    scores: np.ndarray,
    weights: np.ndarray,
    game_ids: np.ndarray,
    selected: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    games = np.unique(game_ids[selected])
    numerators = np.zeros(len(games), dtype=np.float64)
    denominators = np.zeros(len(games), dtype=np.float64)
    for index, game in enumerate(games):
        rows = selected & (game_ids == game)
        numerators[index] = float(np.sum(weights[rows] * scores[rows]))
        denominators[index] = float(np.sum(weights[rows]))
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled = rng.integers(0, len(games), size=len(games))
        estimates[index] = numerators[sampled].sum() / denominators[sampled].sum()
    lower, upper = np.quantile(estimates, (0.025, 0.975))
    return float(lower), float(upper)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-fitted causal recovered gate")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--feature-cache", required=True)
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--teacher-probability", type=float, default=0.3)
    parser.add_argument("--gate-fraction", type=float, default=0.2)
    parser.add_argument("--minimum-votes", type=int, default=4)
    parser.add_argument("--timestep-scale", type=float, default=75.0)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-leaf-nodes", type=int, default=15)
    parser.add_argument("--min-samples-leaf", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=2.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=950)
    args = parser.parse_args()
    if args.folds < 2 or not 0.0 < args.teacher_probability < 1.0:
        raise ValueError("invalid folds or treatment probability")
    if not 0.0 < args.gate_fraction < 1.0:
        raise ValueError("gate fraction must be in (0, 1)")
    if not 1 <= args.minimum_votes <= args.folds:
        raise ValueError("minimum votes must be in [1, folds]")

    output_dir = Path(args.out_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    dataset = load_matchup_dataset(args.dataset, cfg)
    frozen = np.load(Path(args.feature_cache) / "frozen_features.npy", mmap_mode="r")
    if frozen.shape[0] != len(dataset):
        raise ValueError("frozen feature cache belongs to a different dataset")
    summary = json.loads(
        (Path(args.feature_cache) / "summary.json").read_text(encoding="utf-8")
    )
    if Path(summary["dataset"]).resolve() != Path(args.dataset).resolve():
        raise ValueError("feature cache summary belongs to a different dataset")
    fold_map = {
        int(game): int(record["fold"])
        for record in summary["fold_records"]
        for game in record["validation_games"]
    }
    fold_ids = np.asarray([fold_map[int(game)] for game in dataset.game_ids])
    if len(np.unique(fold_ids)) != args.folds:
        raise ValueError("feature cache fold count mismatch")

    features = causal_gate_features(
        np.asarray(frozen, dtype=np.float32),
        dataset.timesteps,
        dataset.model_players,
        timestep_scale=args.timestep_scale,
    )
    outcomes = dataset.outcomes.astype(np.float64)
    treatment = dataset.teacher_overrides.astype(bool)
    weights = game_balanced_weights(dataset.game_ids).astype(np.float64)
    mu_control = np.zeros(len(dataset), dtype=np.float64)
    mu_teacher = np.zeros(len(dataset), dtype=np.float64)
    models = []
    for fold in range(args.folds):
        training = fold_ids != fold
        validation = fold_ids == fold
        fold_models = []
        for treated, predictions, label in (
            (False, mu_control, "control"),
            (True, mu_teacher, "teacher"),
        ):
            rows = training & (treatment == treated)
            model = HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=args.learning_rate,
                max_iter=args.max_iter,
                max_leaf_nodes=args.max_leaf_nodes,
                min_samples_leaf=args.min_samples_leaf,
                l2_regularization=args.l2,
                random_state=args.seed + fold,
            )
            model.fit(features[rows], outcomes[rows], sample_weight=weights[rows])
            predictions[validation] = model.predict(features[validation])
            filename = f"fold_{fold}_{label}.joblib"
            joblib.dump(model, output_dir / filename)
            fold_models.append(filename)
        models.append(fold_models)

    tau = mu_teacher - mu_control
    propensity = args.teacher_probability
    dr_scores = (
        tau
        + treatment * (outcomes - mu_teacher) / propensity
        - (~treatment) * (outcomes - mu_control) / (1.0 - propensity)
    )
    order = np.argsort(tau, kind="stable")
    fraction_records = []
    for fraction in (1.0, 0.5, 0.3, 0.2, 0.1, 0.05):
        count = max(1, int(round(len(dataset) * fraction)))
        selected = np.zeros(len(dataset), dtype=bool)
        selected[order[-count:]] = True
        effect = float(np.average(dr_scores[selected], weights=weights[selected]))
        lower, upper = _cluster_interval(
            dr_scores,
            weights,
            dataset.game_ids,
            selected,
            samples=args.bootstrap_samples,
            seed=args.seed + int(fraction * 10_000),
        )
        fraction_records.append(
            {
                "fraction": fraction,
                "rows": count,
                "games": int(len(np.unique(dataset.game_ids[selected]))),
                "treated_rows": int(treatment[selected].sum()),
                "predicted_effect": float(np.average(tau[selected], weights=weights[selected])),
                "doubly_robust_effect": effect,
                "cluster_bootstrap_lower95": lower,
                "cluster_bootstrap_upper95": upper,
            }
        )
    selected_record = next(
        record
        for record in fraction_records
        if np.isclose(record["fraction"], args.gate_fraction)
    )
    member_records = []
    for fold, (control_file, teacher_file) in enumerate(models):
        validation = fold_ids == fold
        threshold = float(np.quantile(tau[validation], 1.0 - args.gate_fraction))
        member_records.append(
            {
                "fold": fold,
                "control_model": control_file,
                "teacher_model": teacher_file,
                "threshold": threshold,
                "validation_games": int(len(np.unique(dataset.game_ids[validation]))),
                "validation_rows": int(validation.sum()),
            }
        )
    qualified = bool(
        selected_record["games"] >= 100
        and selected_record["treated_rows"] >= 100
        and selected_record["cluster_bootstrap_lower95"] > 0.0
    )
    manifest = {
        "format": "rnad-v4-causal-recovered-gate-v1",
        "status": "qualified_for_gameplay_screen" if qualified else "rejected_offline",
        "config": str(Path(args.config).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "feature_cache": str(Path(args.feature_cache).resolve()),
        "backbone_checkpoint": str(Path(args.backbone_checkpoint).resolve()),
        "teacher_probability": args.teacher_probability,
        "gate_fraction": args.gate_fraction,
        "minimum_votes": args.minimum_votes,
        "members": member_records,
        "feature_contract": {
            "pooling": "channel_mean_and_max",
            "include_timestep": True,
            "include_absolute_player": True,
            "timestep_scale": args.timestep_scale,
            "feature_dim": int(features.shape[1]),
        },
        "learner": {
            "type": "cross_fitted_hist_gradient_boosting_t_learner",
            "max_iter": args.max_iter,
            "max_leaf_nodes": args.max_leaf_nodes,
            "min_samples_leaf": args.min_samples_leaf,
            "learning_rate": args.learning_rate,
            "l2": args.l2,
        },
        "oof": {
            "rows": len(dataset),
            "games": int(len(np.unique(dataset.game_ids))),
            "mean_doubly_robust_effect": float(np.average(dr_scores, weights=weights)),
            "fractions": fraction_records,
        },
        "seed": args.seed,
    }
    np.savez_compressed(
        output_dir / "oof_predictions.npz",
        mu_control=mu_control.astype(np.float32),
        mu_teacher=mu_teacher.astype(np.float32),
        tau=tau.astype(np.float32),
        dr_scores=dr_scores.astype(np.float32),
        game_ids=dataset.game_ids,
        fold_ids=fold_ids,
        treatment=treatment,
        outcomes=dataset.outcomes,
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

