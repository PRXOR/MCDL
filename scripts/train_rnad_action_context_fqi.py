"""Cross-fitted FQI over explicit student and recovered action candidates."""

from __future__ import annotations

import argparse
import copy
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
    n_step_transition_links,
)


def _features(cache: np.ndarray, rows: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(cache[rows], dtype=np.float32), device=device)


def _actions(values: np.ndarray, rows: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(values[rows], dtype=torch.long, device=device)


def _context(
    scalars: np.ndarray, rows: np.ndarray, device: torch.device
) -> torch.Tensor:
    return torch.as_tensor(scalars[rows], dtype=torch.float32, device=device)


def _forward(network, cache, student, teacher, scalars, rows, device):
    return network(
        _features(cache, rows, device),
        _actions(student, rows, device),
        _actions(teacher, rows, device),
        _context(scalars, rows, device),
    )


@torch.no_grad()
def _predict(
    network,
    cache,
    student,
    teacher,
    scalars,
    rows,
    *,
    device,
    batch_size,
) -> tuple[np.ndarray, np.ndarray]:
    network.eval()
    q1_values = []
    q2_values = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        q1, q2 = _forward(
            network, cache, student, teacher, scalars, batch, device
        )
        q1_values.append(q1.cpu().numpy())
        q2_values.append(q2.cpu().numpy())
    return np.concatenate(q1_values), np.concatenate(q2_values)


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
    if len(games) == 0:
        raise ValueError("cluster interval requires selected games")
    numerators = np.zeros(len(games), dtype=np.float64)
    denominators = np.zeros(len(games), dtype=np.float64)
    for index, game in enumerate(games):
        rows = selected & (game_ids == game)
        numerators[index] = np.sum(weights[rows] * scores[rows])
        denominators[index] = np.sum(weights[rows])
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled = rng.integers(0, len(games), size=len(games))
        estimates[index] = numerators[sampled].sum() / denominators[sampled].sum()
    return tuple(float(value) for value in np.quantile(estimates, (0.025, 0.975)))


def _weighted_correlation(
    left: np.ndarray, right: np.ndarray, weights: np.ndarray
) -> float:
    left_centered = left - np.average(left, weights=weights)
    right_centered = right - np.average(right, weights=weights)
    denominator = float(
        np.sqrt(
            np.average(left_centered**2, weights=weights)
            * np.average(right_centered**2, weights=weights)
        )
    )
    if denominator <= 1.0e-12:
        return 0.0
    return float(
        np.average(left_centered * right_centered, weights=weights) / denominator
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Action-context binary FQI")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--feature-cache", required=True)
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--n-step", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--teacher-probability", type=float, default=0.3)
    parser.add_argument("--cql-coefficient", type=float, default=0.001)
    parser.add_argument("--equality-coefficient", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--timestep-scale", type=float, default=75.0)
    parser.add_argument("--gate-fraction", type=float, default=0.2)
    parser.add_argument("--minimum-votes", type=int, default=3)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=959)
    args = parser.parse_args()
    if args.folds < 2 or args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("folds, epochs, and batch size are invalid")
    if not 0.0 < args.teacher_probability < 1.0:
        raise ValueError("teacher probability must be in (0, 1)")
    if not 0.0 < args.gate_fraction < 1.0:
        raise ValueError("gate fraction must be in (0, 1)")
    if not 1 <= args.minimum_votes <= args.folds:
        raise ValueError("minimum votes must be in [1, folds]")
    if args.equality_coefficient < 0.0 or args.cql_coefficient < 0.0:
        raise ValueError("regularization coefficients must be non-negative")

    output_dir = Path(args.out_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    dataset = load_matchup_dataset(args.dataset, cfg)
    action_context = load_treatment_action_context(
        args.dataset, cfg, expected_rows=len(dataset)
    )
    student = action_context["student_candidate_actions"]
    teacher = action_context["teacher_proposal_actions"]
    available = action_context["teacher_available"]
    student_probabilities = action_context["student_candidate_probabilities"]
    treatment = dataset.teacher_overrides.astype(np.int64)
    expected_actions = np.where(treatment == 1, teacher, student)
    if not np.array_equal(dataset.actions, expected_actions):
        raise ValueError("executed actions disagree with randomized candidate assignment")
    if np.any((treatment == 1) & ~available):
        raise ValueError("teacher treatment was assigned while teacher was unavailable")
    if np.any(~available & (student != teacher)):
        raise ValueError("unavailable teacher rows must reuse the student candidate")
    eligible = available & (student != teacher)
    if int(eligible.sum()) < 100:
        raise ValueError("action-context FQI requires at least 100 distinct candidate rows")
    observed_propensity = float(treatment[available].mean())
    if abs(observed_propensity - args.teacher_probability) > 0.03:
        raise ValueError("observed teacher propensity disagrees with configured propensity")

    cache_dir = Path(args.feature_cache)
    cache_summary = json.loads(
        (cache_dir / "summary.json").read_text(encoding="utf-8")
    )
    if Path(cache_summary["dataset"]).resolve() != Path(args.dataset).resolve():
        raise ValueError("feature cache belongs to a different dataset")
    if Path(cache_summary["backbone_checkpoint"]).resolve() != Path(
        args.backbone_checkpoint
    ).resolve():
        raise ValueError("feature cache belongs to a different backbone")
    cache = np.load(cache_dir / "frozen_features.npy", mmap_mode="r")
    if cache.shape[0] != len(dataset):
        raise ValueError("feature cache row count mismatch")
    fold_map = {
        int(game): int(record["fold"])
        for record in cache_summary["fold_records"]
        for game in record["validation_games"]
    }
    fold_ids = np.asarray([fold_map[int(game)] for game in dataset.game_ids])
    if len(np.unique(fold_ids)) != args.folds:
        raise ValueError("feature cache fold count mismatch")
    scalars = action_context_scalars(
        dataset.timesteps,
        dataset.model_players,
        student_probabilities,
        timestep_scale=args.timestep_scale,
    )
    bootstrap_indices, terminal_rewards, terminal, n_steps = n_step_transition_links(
        dataset.next_indices, dataset.dones, dataset.rewards, args.n_step
    )
    base_weights = game_balanced_weights(dataset.game_ids).astype(np.float32)
    treatment_balance = np.ones(len(dataset), dtype=np.float32)
    treatment_balance[available & (treatment == 1)] = (
        0.5 / args.teacher_probability
    )
    treatment_balance[available & (treatment == 0)] = (
        0.5 / (1.0 - args.teacher_probability)
    )
    row_weights = base_weights * treatment_balance
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    oof_q = np.full((len(dataset), 2), np.nan, dtype=np.float32)
    member_records = []
    member_states = []
    metrics_path = output_dir / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for fold in range(args.folds):
            training_rows = np.flatnonzero(fold_ids != fold)
            validation_rows = np.flatnonzero(fold_ids == fold)
            if not np.any(eligible[validation_rows]):
                raise ValueError(f"fold {fold} has no eligible validation rows")
            torch.manual_seed(args.seed + fold * 10_007)
            network = ActionContextBinaryQNet(
                cfg,
                input_channels=int(cache.shape[1]),
                hidden_channels=args.hidden_channels,
                blocks=args.blocks,
            ).to(device)
            target = copy.deepcopy(network).eval().requires_grad_(False)
            optimizer = torch.optim.AdamW(
                network.parameters(),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
            )
            rng = np.random.default_rng(args.seed + fold * 1009)
            epoch_records = []
            for epoch in range(1, args.epochs + 1):
                order = rng.permutation(training_rows)
                sums = {"q": 0.0, "cql": 0.0, "equality": 0.0, "weight": 0.0}
                network.train()
                for start in range(0, len(order), args.batch_size):
                    rows = order[start : start + args.batch_size]
                    q1, q2 = _forward(
                        network, cache, student, teacher, scalars, rows, device
                    )
                    actions = torch.as_tensor(treatment[rows], device=device)
                    row_tensor = torch.arange(len(rows), device=device)
                    with torch.no_grad():
                        targets = torch.as_tensor(
                            terminal_rewards[rows], dtype=torch.float32, device=device
                        )
                        live = ~torch.as_tensor(terminal[rows], device=device)
                        if torch.any(live):
                            live_rows = rows[live.cpu().numpy()]
                            next_rows = bootstrap_indices[live_rows]
                            next_q1, next_q2 = _forward(
                                target,
                                cache,
                                student,
                                teacher,
                                scalars,
                                next_rows,
                                device,
                            )
                            conservative_next = torch.minimum(next_q1, next_q2)
                            can_choose = torch.as_tensor(
                                eligible[next_rows], dtype=torch.bool, device=device
                            )
                            next_values = torch.where(
                                can_choose,
                                conservative_next.max(dim=-1).values,
                                conservative_next[:, 0],
                            )
                            discounts = torch.as_tensor(
                                np.power(args.gamma, n_steps[live_rows]),
                                dtype=torch.float32,
                                device=device,
                            )
                            targets[live] = discounts * next_values
                    selected_q1 = q1[row_tensor, actions]
                    selected_q2 = q2[row_tensor, actions]
                    per_q = 0.5 * (
                        (selected_q1 - targets).square()
                        + (selected_q2 - targets).square()
                    )
                    weights = torch.as_tensor(row_weights[rows], device=device)
                    denominator = weights.sum().clamp_min(1.0e-12)
                    q_loss = (weights * per_q).sum() / denominator

                    choice_mask = torch.as_tensor(
                        eligible[rows], dtype=torch.bool, device=device
                    )
                    if torch.any(choice_mask):
                        per_cql = 0.5 * (
                            torch.logsumexp(q1, dim=-1)
                            - selected_q1
                            + torch.logsumexp(q2, dim=-1)
                            - selected_q2
                        )
                        choice_weights = weights * choice_mask
                        cql_loss = (choice_weights * per_cql).sum() / choice_weights.sum()
                    else:
                        cql_loss = q1.sum() * 0.0

                    equality_mask = ~choice_mask
                    if torch.any(equality_mask):
                        per_equality = 0.5 * (
                            (q1[:, 1] - q1[:, 0]).square()
                            + (q2[:, 1] - q2[:, 0]).square()
                        )
                        equality_weights = weights * equality_mask
                        equality_loss = (
                            equality_weights * per_equality
                        ).sum() / equality_weights.sum()
                    else:
                        equality_loss = q1.sum() * 0.0
                    loss = (
                        q_loss
                        + args.cql_coefficient * cql_loss
                        + args.equality_coefficient * equality_loss
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        network.parameters(), args.gradient_clip
                    )
                    optimizer.step()
                    batch_weight = float(denominator.detach().cpu())
                    sums["q"] += float(q_loss.detach().cpu()) * batch_weight
                    sums["cql"] += float(cql_loss.detach().cpu()) * batch_weight
                    sums["equality"] += (
                        float(equality_loss.detach().cpu()) * batch_weight
                    )
                    sums["weight"] += batch_weight
                target.load_state_dict(network.state_dict())
                record = {
                    "fold": fold,
                    "epoch": epoch,
                    "q_loss": sums["q"] / sums["weight"],
                    "cql_loss": sums["cql"] / sums["weight"],
                    "equality_loss": sums["equality"] / sums["weight"],
                }
                epoch_records.append(record)
                metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
                metrics_file.flush()
                print(json.dumps(record, sort_keys=True), flush=True)

            q1, q2 = _predict(
                network,
                cache,
                student,
                teacher,
                scalars,
                validation_rows,
                device=device,
                batch_size=args.batch_size,
            )
            q_values = np.minimum(q1, q2)
            oof_q[validation_rows] = q_values
            eligible_validation = eligible[validation_rows]
            validation_delta = q_values[:, 1] - q_values[:, 0]
            threshold = float(
                np.quantile(
                    validation_delta[eligible_validation], 1.0 - args.gate_fraction
                )
            )
            member_records.append(
                {
                    "fold": fold,
                    "threshold": threshold,
                    "training_games": int(
                        len(np.unique(dataset.game_ids[training_rows]))
                    ),
                    "validation_games": int(
                        len(np.unique(dataset.game_ids[validation_rows]))
                    ),
                    "validation_rows": int(len(validation_rows)),
                    "eligible_validation_rows": int(eligible_validation.sum()),
                    "final_training": epoch_records[-1],
                }
            )
            member_states.append(copy.deepcopy(network.state_dict()))

    if not np.all(np.isfinite(oof_q)):
        raise RuntimeError("action-context FQI did not produce all OOF predictions")
    delta = oof_q[:, 1] - oof_q[:, 0]
    propensity = args.teacher_probability
    ipw_scores = (
        treatment * dataset.outcomes / propensity
        - (1 - treatment) * dataset.outcomes / (1.0 - propensity)
    ).astype(np.float64)
    eligible_rows = np.flatnonzero(eligible)
    ranked_eligible = eligible_rows[
        np.argsort(delta[eligible_rows], kind="stable")
    ]
    fractions = sorted(
        {1.0, 0.5, 0.3, 0.2, 0.1, 0.05, float(args.gate_fraction)},
        reverse=True,
    )
    fraction_records = []
    for fraction in fractions:
        count = max(1, int(round(len(eligible_rows) * fraction)))
        selected = np.zeros(len(dataset), dtype=bool)
        selected[ranked_eligible[-count:]] = True
        effect = float(np.average(ipw_scores[selected], weights=base_weights[selected]))
        lower, upper = _cluster_interval(
            ipw_scores,
            base_weights,
            dataset.game_ids,
            selected,
            samples=args.bootstrap_samples,
            seed=args.seed + int(fraction * 10_000),
        )
        fraction_records.append(
            {
                "fraction_of_eligible": fraction,
                "rows": count,
                "games": int(len(np.unique(dataset.game_ids[selected]))),
                "treated_rows": int(treatment[selected].sum()),
                "control_rows": int(count - treatment[selected].sum()),
                "mean_q_delta": float(
                    np.average(delta[selected], weights=base_weights[selected])
                ),
                "ipw_treatment_effect": effect,
                "cluster_bootstrap_lower95": lower,
                "cluster_bootstrap_upper95": upper,
            }
        )
    selected_record = next(
        record
        for record in fraction_records
        if np.isclose(record["fraction_of_eligible"], args.gate_fraction)
    )

    selected_q = oof_q[np.arange(len(dataset)), treatment]
    bellman_targets = terminal_rewards.astype(np.float32).copy()
    live_rows = np.flatnonzero(~terminal)
    next_q = oof_q[bootstrap_indices[live_rows]]
    next_eligible = eligible[bootstrap_indices[live_rows]]
    next_values = np.where(next_eligible, next_q.max(axis=-1), next_q[:, 0])
    bellman_targets[live_rows] = (
        np.power(args.gamma, n_steps[live_rows]) * next_values
    )
    bellman_mae = float(
        np.average(np.abs(selected_q - bellman_targets), weights=base_weights)
    )
    q_outcome_correlation = _weighted_correlation(
        selected_q, dataset.outcomes, base_weights
    )
    inactive = ~eligible
    offline_checks = {
        "at_least_100_oof_games": selected_record["games"] >= 100,
        "at_least_100_treated_rows": selected_record["treated_rows"] >= 100,
        "positive_game_cluster_lower95": selected_record[
            "cluster_bootstrap_lower95"
        ]
        > 0.0,
    }
    summary = {
        "format": "rnad-v4-action-context-fqi-v1",
        "status": (
            "qualified_for_gameplay_screen"
            if all(offline_checks.values())
            else "rejected_offline"
        ),
        "config": str(Path(args.config).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "feature_cache": str(cache_dir.resolve()),
        "backbone_checkpoint": str(Path(args.backbone_checkpoint).resolve()),
        "rows": len(dataset),
        "games": int(len(np.unique(dataset.game_ids))),
        "eligible_rows": int(eligible.sum()),
        "eligible_fraction": float(eligible.mean()),
        "teacher_available_fraction": float(available.mean()),
        "same_candidate_fraction": float((student == teacher).mean()),
        "observed_teacher_propensity_given_available": observed_propensity,
        "folds": args.folds,
        "epochs": args.epochs,
        "n_step": args.n_step,
        "gamma": args.gamma,
        "teacher_probability": args.teacher_probability,
        "cql_coefficient": args.cql_coefficient,
        "equality_coefficient": args.equality_coefficient,
        "gate_fraction": args.gate_fraction,
        "minimum_votes": args.minimum_votes,
        "timestep_scale": args.timestep_scale,
        "network_kwargs": {
            "input_channels": int(cache.shape[1]),
            "hidden_channels": args.hidden_channels,
            "blocks": args.blocks,
        },
        "members": member_records,
        "offline_checks": offline_checks,
        "oof": {
            "bellman_mae": bellman_mae,
            "executed_q_outcome_correlation": q_outcome_correlation,
            "teacher_policy_fraction_on_eligible": float(
                np.mean(delta[eligible] > 0.0)
            ),
            "mean_q_delta_on_eligible": float(
                np.average(delta[eligible], weights=base_weights[eligible])
            ),
            "inactive_mean_abs_q_delta": float(
                np.average(np.abs(delta[inactive]), weights=base_weights[inactive])
            ),
            "fractions": fraction_records,
        },
        "seed": args.seed,
    }
    torch.save({**summary, "member_states": member_states}, output_dir / "gate.pt")
    np.savez_compressed(
        output_dir / "oof_predictions.npz",
        q_values=oof_q,
        delta=delta,
        treatment=treatment,
        outcomes=dataset.outcomes,
        game_ids=dataset.game_ids,
        fold_ids=fold_ids,
        timesteps=dataset.timesteps,
        eligible=eligible,
        student_candidate_actions=student,
        teacher_proposal_actions=teacher,
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
