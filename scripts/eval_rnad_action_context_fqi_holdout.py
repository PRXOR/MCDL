"""Evaluate a frozen action-context FQI gate on randomized holdout trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.game.config import game_config_from_dict
from junqi.train.rnad_matchup_iql import (
    ActionContextBinaryQNet,
    action_context_scalars,
    game_balanced_weights,
    load_matchup_dataset,
    load_treatment_action_context,
)


@torch.no_grad()
def _member_delta(
    network,
    cache,
    student,
    teacher,
    scalars,
    *,
    device,
    batch_size,
) -> np.ndarray:
    network.eval()
    chunks = []
    for start in range(0, len(student), batch_size):
        rows = np.arange(start, min(start + batch_size, len(student)))
        features = torch.as_tensor(
            np.asarray(cache[rows], dtype=np.float32), device=device
        )
        q1, q2 = network(
            features,
            torch.as_tensor(student[rows], dtype=torch.long, device=device),
            torch.as_tensor(teacher[rows], dtype=torch.long, device=device),
            torch.as_tensor(scalars[rows], dtype=torch.float32, device=device),
        )
        q = torch.minimum(q1, q2)
        chunks.append((q[:, 1] - q[:, 0]).cpu().numpy())
    return np.concatenate(chunks)


def _effect_and_interval(
    scores,
    weights,
    game_ids,
    selected,
    *,
    samples,
    seed,
) -> tuple[float, float, float]:
    games = np.unique(game_ids[selected])
    if len(games) == 0:
        raise ValueError("holdout gate selected no games")
    numerators = np.zeros(len(games), dtype=np.float64)
    denominators = np.zeros(len(games), dtype=np.float64)
    for index, game in enumerate(games):
        rows = selected & (game_ids == game)
        numerators[index] = np.sum(weights[rows] * scores[rows])
        denominators[index] = np.sum(weights[rows])
    effect = float(numerators.sum() / denominators.sum())
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled = rng.integers(0, len(games), size=len(games))
        estimates[index] = numerators[sampled].sum() / denominators[sampled].sum()
    lower, upper = np.quantile(estimates, (0.025, 0.975))
    return effect, float(lower), float(upper)


def main() -> None:
    parser = argparse.ArgumentParser(description="Action-context FQI holdout test")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--feature-cache", required=True)
    parser.add_argument("--gate-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--teacher-probability", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=968)
    args = parser.parse_args()
    if not 0.0 < args.teacher_probability < 1.0:
        raise ValueError("teacher probability must be in (0, 1)")
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    dataset = load_matchup_dataset(args.dataset, cfg)
    context = load_treatment_action_context(
        args.dataset, cfg, expected_rows=len(dataset)
    )
    student = context["student_candidate_actions"]
    teacher = context["teacher_proposal_actions"]
    available = context["teacher_available"]
    treatment = dataset.teacher_overrides.astype(np.int64)
    expected_actions = np.where(treatment == 1, teacher, student)
    if not np.array_equal(expected_actions, dataset.actions):
        raise ValueError("holdout executed actions disagree with treatment candidates")
    if np.any((treatment == 1) & ~available):
        raise ValueError("holdout assigns unavailable teacher treatment")

    checkpoint_path = Path(args.gate_checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "rnad-v4-action-context-fqi-v1":
        raise ValueError("unsupported action-context gate checkpoint")
    if checkpoint.get("status") != "requires_independent_holdout":
        raise ValueError("gate checkpoint is not frozen for independent holdout")
    minimum_timestep = int(checkpoint["minimum_timestep"])
    minimum_votes = int(checkpoint["minimum_votes"])
    cache_dir = Path(args.feature_cache)
    cache_summary = json.loads(
        (cache_dir / "summary.json").read_text(encoding="utf-8")
    )
    if Path(cache_summary["dataset"]).resolve() != Path(args.dataset).resolve():
        raise ValueError("feature cache belongs to a different holdout dataset")
    if Path(cache_summary["backbone_checkpoint"]).resolve() != Path(
        checkpoint["backbone_checkpoint"]
    ).resolve():
        raise ValueError("feature cache and gate backbone disagree")
    cache = np.load(cache_dir / "frozen_features.npy", mmap_mode="r")
    if cache.shape[0] != len(dataset):
        raise ValueError("holdout feature row count mismatch")
    scalars = action_context_scalars(
        dataset.timesteps,
        dataset.model_players,
        context["student_candidate_probabilities"],
        timestep_scale=float(checkpoint["timestep_scale"]),
    )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    thresholds = np.asarray(
        [float(record["threshold"]) for record in checkpoint["members"]],
        dtype=np.float32,
    )
    member_deltas = []
    for state in checkpoint["member_states"]:
        network = ActionContextBinaryQNet(cfg, **checkpoint["network_kwargs"]).to(device)
        network.load_state_dict(state)
        member_deltas.append(
            _member_delta(
                network,
                cache,
                student,
                teacher,
                scalars,
                device=device,
                batch_size=args.batch_size,
            )
        )
    member_deltas = np.stack(member_deltas)
    eligible = available & (student != teacher)
    phase_eligible = eligible & (dataset.timesteps >= minimum_timestep)
    votes = (member_deltas >= thresholds[:, None]).sum(axis=0)
    selected = phase_eligible & (votes >= minimum_votes)
    propensity = args.teacher_probability
    scores = (
        treatment * dataset.outcomes / propensity
        - (1 - treatment) * dataset.outcomes / (1.0 - propensity)
    ).astype(np.float64)
    weights = game_balanced_weights(dataset.game_ids).astype(np.float64)
    effect, lower, upper = _effect_and_interval(
        scores,
        weights,
        dataset.game_ids,
        selected,
        samples=args.bootstrap_samples,
        seed=args.seed,
    )
    base_effect, base_lower, base_upper = _effect_and_interval(
        scores,
        weights,
        dataset.game_ids,
        phase_eligible,
        samples=args.bootstrap_samples,
        seed=args.seed + 1,
    )
    time_records = []
    for lower_time, upper_time in ((5, 10), (10, 20), (20, 30), (30, 10_000)):
        rows = selected & (dataset.timesteps >= lower_time) & (
            dataset.timesteps < upper_time
        )
        if not np.any(rows):
            continue
        time_records.append(
            {
                "minimum_timestep": lower_time,
                "maximum_timestep_exclusive": upper_time,
                "rows": int(rows.sum()),
                "games": int(len(np.unique(dataset.game_ids[rows]))),
                "ipw_treatment_effect": float(
                    np.average(scores[rows], weights=weights[rows])
                ),
            }
        )
    checks = {
        "at_least_100_selected_games": len(np.unique(dataset.game_ids[selected])) >= 100,
        "at_least_100_treated_rows": int(treatment[selected].sum()) >= 100,
        "positive_game_cluster_lower95": lower > 0.0,
    }
    summary = {
        "format": "rnad-v4-action-context-fqi-holdout-v1",
        "status": "confirmed" if all(checks.values()) else "rejected",
        "gate_checkpoint": str(checkpoint_path.resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "feature_cache": str(cache_dir.resolve()),
        "rows": len(dataset),
        "games": int(len(np.unique(dataset.game_ids))),
        "minimum_timestep": minimum_timestep,
        "minimum_votes": minimum_votes,
        "gate_fraction": float(checkpoint["gate_fraction"]),
        "teacher_probability": propensity,
        "observed_teacher_propensity_given_available": float(
            treatment[available].mean()
        ),
        "phase_eligible_rows": int(phase_eligible.sum()),
        "selected_rows": int(selected.sum()),
        "selected_games": int(len(np.unique(dataset.game_ids[selected]))),
        "selected_treated_rows": int(treatment[selected].sum()),
        "selection_fraction_of_phase_eligible": float(
            selected.sum() / max(phase_eligible.sum(), 1)
        ),
        "ipw_treatment_effect": effect,
        "cluster_bootstrap_lower95": lower,
        "cluster_bootstrap_upper95": upper,
        "phase_eligible_baseline_effect": base_effect,
        "phase_eligible_baseline_lower95": base_lower,
        "phase_eligible_baseline_upper95": base_upper,
        "mean_member_delta_selected": float(member_deltas[:, selected].mean()),
        "mean_votes_selected": float(votes[selected].mean()),
        "time_bins": time_records,
        "checks": checks,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
    }
    np.savez_compressed(
        output / "holdout_predictions.npz",
        member_deltas=member_deltas,
        votes=votes,
        eligible=eligible,
        phase_eligible=phase_eligible,
        selected=selected,
        treatment=treatment,
        outcomes=dataset.outcomes,
        game_ids=dataset.game_ids,
        timesteps=dataset.timesteps,
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
