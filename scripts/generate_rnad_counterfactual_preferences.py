"""Generate paired terminal-outcome preferences on active-policy disagreements."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.deployment_policy import (
    DeploymentPolicyAgent,
    eagerness_ratio,
    prepare_deployment_distribution,
    repetition_filtered_mask,
)
from junqi.agents.rnad_network import RNaDProbabilityProvider
from junqi.agents.residual_gate import (
    extract_residual_gate_features,
    load_residual_gate_checkpoint,
)
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.train.counterfactual_preferences import (
    classify_counterfactual_preference,
    concatenate_paired_rollout_results,
    paired_counterfactual_rollouts,
    paired_policy_matchup_rollouts,
    summarize_soft_counterfactual_target,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.sb3_env import make_sb3_opponent


DEFAULT_TEACHER = (
    "recovered_belief_search:depth=1,top_k=4,samples=3,"
    "min_agreement=0.67,min_margin=0.34,time_limit_ms=0,tt_size=50000"
)


def _empty_result(cfg, samples: int) -> dict[str, np.ndarray]:
    return {
        "obs": np.zeros((0, JunqiEnv(cfg).obs_size), dtype=np.float32),
        "action_mask": np.zeros((0, cfg.num_actions), dtype=np.float32),
        "action": np.zeros(0, dtype=np.int64),
        "topk_actions": np.zeros((0, 2), dtype=np.int64),
        "topk_scores": np.zeros((0, 2), dtype=np.float32),
        "player": np.zeros(0, dtype=np.int8),
        "game_id": np.zeros(0, dtype=np.int32),
        "move_id": np.zeros(0, dtype=np.int32),
        "winner": np.zeros(0, dtype=np.int8),
        "label_agreement": np.zeros(0, dtype=np.float32),
        "label_margin": np.zeros(0, dtype=np.float32),
        "label_samples": np.zeros(0, dtype=np.int16),
        "sample_weight": np.zeros(0, dtype=np.float32),
        "teacher_action": np.zeros(0, dtype=np.int64),
        "student_action": np.zeros(0, dtype=np.int64),
        "teacher_advantage": np.zeros(0, dtype=np.float32),
        "teacher_advantage_std": np.zeros(0, dtype=np.float32),
        "teacher_advantage_standard_error": np.zeros(0, dtype=np.float32),
        "teacher_positive_fraction": np.zeros(0, dtype=np.float32),
        "teacher_decisive_fraction": np.zeros(0, dtype=np.float32),
        "preferred_source": np.zeros(0, dtype=np.int8),
        "gate_mean": np.zeros(0, dtype=np.float32),
        "gate_uncertainty": np.zeros(0, dtype=np.float32),
        "gate_positive_fraction": np.zeros(0, dtype=np.float32),
        "gate_would_override": np.zeros(0, dtype=bool),
        "teacher_outcomes": np.zeros((0, samples), dtype=np.float32),
        "student_outcomes": np.zeros((0, samples), dtype=np.float32),
        "teacher_utilities": np.zeros((0, samples), dtype=np.float32),
        "student_utilities": np.zeros((0, samples), dtype=np.float32),
        "teacher_rollout_lengths": np.zeros((0, samples), dtype=np.int32),
        "student_rollout_lengths": np.zeros((0, samples), dtype=np.int32),
        "candidates": np.zeros(1, dtype=np.int32),
        "skipped_same_action": np.zeros(1, dtype=np.int32),
        "skipped_unranked": np.zeros(1, dtype=np.int32),
        "rejected_low_confidence": np.zeros(1, dtype=np.int32),
        "confirmation_rejected": np.zeros(1, dtype=np.int32),
        "gate_selected_candidates": np.zeros(1, dtype=np.int32),
        "gate_unselected_disagreements": np.zeros(1, dtype=np.int32),
        "gate_trajectory_overrides": np.zeros(1, dtype=np.int32),
        "candidate_teacher_better": np.zeros(1, dtype=np.int32),
        "candidate_student_better": np.zeros(1, dtype=np.int32),
        "candidate_equal_mean": np.zeros(1, dtype=np.int32),
        "candidate_sum_abs_advantage": np.zeros(1, dtype=np.float64),
        "candidate_sum_agreement": np.zeros(1, dtype=np.float64),
        "candidate_sum_decisive_fraction": np.zeros(1, dtype=np.float64),
    }


def _select_gate_candidate(
    *,
    mode: str,
    mean: float,
    uncertainty: float,
    positive_fraction: float,
    decision_margin: float,
    max_uncertainty: float,
    would_override: bool,
    boundary_width: float,
) -> bool:
    if mode == "all":
        return True
    if mode != "override_or_boundary":
        raise ValueError(f"unknown gate candidate selection mode: {mode}")
    member_disagreement = 0.0 < positive_fraction < 1.0
    near_boundary = abs(mean - decision_margin) <= boundary_width
    high_uncertainty = uncertainty >= max_uncertainty
    return bool(
        would_override or member_disagreement or near_boundary or high_uncertainty
    )


@torch.no_grad()
def _predict_gate(
    gate,
    network,
    env,
    player: int,
    teacher_action: int,
    student_action: int,
) -> tuple[float, float, float, bool]:
    cfg = env.cfg
    observation = encoding.canonicalize_observation(
        env.observe(player).copy(), cfg, player
    )
    legal = encoding.canonicalize_mask(env.legal_mask(player), cfg, player)
    teacher = encoding.canonicalize_action(teacher_action, cfg, player)
    student = encoding.canonicalize_action(student_action, cfg, player)
    features = extract_residual_gate_features(
        network,
        torch.as_tensor(observation).unsqueeze(0),
        torch.as_tensor(
            legal.reshape(1, cfg.num_cells, cfg.num_cells), dtype=torch.bool
        ),
        torch.as_tensor([teacher], dtype=torch.long),
        torch.as_tensor([student], dtype=torch.long),
    )
    mean, uncertainty, positive_fraction = gate.predict(features)
    mean_value = float(mean[0])
    uncertainty_value = float(uncertainty[0])
    positive_value = float(positive_fraction[0])
    would_override = bool(
        mean_value >= gate.decision_margin
        and uncertainty_value <= gate.max_uncertainty
        and positive_value >= gate.min_positive_fraction
    )
    return mean_value, uncertainty_value, positive_value, would_override


def _generate_chunk(
    cfg_dict: dict,
    checkpoint: str,
    gate_checkpoint: str | None,
    teacher_name: str,
    games: int,
    *,
    seed: int,
    game_offset: int,
    max_candidates: int | None,
    min_move_id: int,
    samples: int,
    confirmation_samples: int,
    continuation_depth: int,
    continuation_top_k: int,
    tiebreak_scale: float,
    min_agreement: float,
    min_advantage: float,
    min_decisive_samples: int,
    confirmation_min_decisive_samples: int,
    threshold: float,
    bins: int,
    eagerness_alpha: float,
    gate_candidate_selection: str,
    gate_boundary_width: float,
    label_mode: str,
    uncertainty_floor: float,
    continuation_mode: str,
) -> dict[str, np.ndarray]:
    torch.set_num_threads(1)
    cfg = game_config_from_dict(cfg_dict)
    network = load_rnad_network_checkpoint(checkpoint, cfg, device="cpu")
    provider = RNaDProbabilityProvider(network, cfg, device="cpu")
    gate = None
    if gate_checkpoint is not None:
        gate, gate_metadata = load_residual_gate_checkpoint(
            gate_checkpoint, device="cpu"
        )
        if str(Path(gate_metadata["active_checkpoint"]).resolve()) != str(
            Path(checkpoint).resolve()
        ):
            raise ValueError("residual gate was trained against another checkpoint")
    teacher = make_sb3_opponent(teacher_name, seed=seed + 19)
    if not hasattr(teacher, "rank_actions") or not hasattr(teacher, "_sample_env"):
        raise TypeError("counterfactual teacher must support belief ranking and sampling")
    rng = np.random.default_rng(seed)
    env = JunqiEnv(cfg)
    records = _empty_result(cfg, samples + confirmation_samples)
    lists = {key: [] for key, value in records.items() if value.shape[0] == 0}
    candidates = 0
    skipped_same = 0
    skipped_unranked = 0
    rejected = 0
    confirmation_rejected = 0
    gate_selected_candidates = 0
    gate_unselected_disagreements = 0
    gate_trajectory_overrides = 0
    candidate_teacher_better = 0
    candidate_student_better = 0
    candidate_equal_mean = 0
    candidate_sum_abs_advantage = 0.0
    candidate_sum_agreement = 0.0
    candidate_sum_decisive_fraction = 0.0

    def collect_paired(sample_count: int, paired_seed: int):
        if continuation_mode == "recovered_selfplay":
            return paired_counterfactual_rollouts(
                env,
                player=player,
                teacher_action=teacher_action,
                student_action=student_action,
                belief_agent=teacher,
                samples=sample_count,
                continuation_depth=continuation_depth,
                continuation_top_k=continuation_top_k,
                tiebreak_scale=tiebreak_scale,
                seed=paired_seed,
            )
        if continuation_mode != "deployment_matchup":
            raise ValueError(f"unknown continuation mode: {continuation_mode}")
        return paired_policy_matchup_rollouts(
            env,
            player=player,
            teacher_action=teacher_action,
            student_action=student_action,
            belief_agent=teacher,
            samples=sample_count,
            model_agent_factory=lambda agent_seed: DeploymentPolicyAgent(
                provider,
                threshold=threshold,
                bins=bins,
                eagerness_alpha=eagerness_alpha,
                seed=agent_seed,
            ),
            opponent_agent_factory=lambda agent_seed: make_sb3_opponent(
                teacher_name, seed=agent_seed
            ),
            tiebreak_scale=tiebreak_scale,
            seed=paired_seed,
        )

    stop = False
    for local_game in range(games):
        if stop:
            break
        env.reset(seed=seed * 100_000 + local_game)
        while not env.done:
            trajectory_override_action = None
            player = env.current_player
            mask = repetition_filtered_mask(env, player)
            no_combat_limit = env.cfg.max_no_combat_moves or env.cfg.max_moves
            eagerness = eagerness_ratio(
                env._no_combat_count / float(max(no_combat_limit, 1)),
                eagerness_alpha,
            )
            raw = provider(
                env.observe(player), mask, player=player, eagerness=eagerness
            )
            deployed = prepare_deployment_distribution(
                raw, mask, threshold=threshold, bins=bins
            )
            student_action = int(np.argmax(deployed))
            if env.move_count < min_move_id:
                env.step(int(rng.choice(cfg.num_actions, p=deployed)))
                continue
            ranked = teacher.rank_actions(
                env, player, limit=int(getattr(teacher, "top_k", 4))
            )
            if not ranked:
                skipped_unranked += 1
            else:
                teacher_action = int(ranked[0][1])
                if teacher_action == student_action:
                    skipped_same += 1
                else:
                    gate_mean = float("nan")
                    gate_uncertainty = float("nan")
                    gate_positive_fraction = float("nan")
                    gate_would_override = False
                    if gate is not None:
                        (
                            gate_mean,
                            gate_uncertainty,
                            gate_positive_fraction,
                            gate_would_override,
                        ) = _predict_gate(
                            gate,
                            network,
                            env,
                            player,
                            teacher_action,
                            student_action,
                        )
                        if gate_would_override:
                            trajectory_override_action = teacher_action
                            gate_trajectory_overrides += 1
                    selected = _select_gate_candidate(
                        mode=gate_candidate_selection,
                        mean=gate_mean,
                        uncertainty=gate_uncertainty,
                        positive_fraction=gate_positive_fraction,
                        decision_margin=(gate.decision_margin if gate is not None else 0.0),
                        max_uncertainty=(gate.max_uncertainty if gate is not None else float("inf")),
                        would_override=gate_would_override,
                        boundary_width=gate_boundary_width,
                    )
                    if not selected:
                        gate_unselected_disagreements += 1
                    else:
                        gate_selected_candidates += 1
                    if not selected:
                        action = (
                            trajectory_override_action
                            if trajectory_override_action is not None
                            else int(rng.choice(cfg.num_actions, p=deployed))
                        )
                        env.step(int(action))
                        continue
                    candidates += 1
                    result = collect_paired(
                        samples,
                        seed * 1_000_000 + local_game * 10_000 + env.move_count,
                    )
                    candidate_advantage = float(result.differences.mean())
                    decisive = np.abs(result.differences) > 1.0e-9
                    decisive_fraction = float(np.mean(decisive))
                    if candidate_advantage > 0.0:
                        candidate_teacher_better += 1
                        candidate_agreement = float(
                            np.mean(result.differences[decisive] > 0.0)
                        )
                    elif candidate_advantage < 0.0:
                        candidate_student_better += 1
                        candidate_agreement = float(
                            np.mean(result.differences[decisive] < 0.0)
                        )
                    else:
                        candidate_equal_mean += 1
                        candidate_agreement = 0.0
                    candidate_sum_abs_advantage += abs(candidate_advantage)
                    candidate_sum_agreement += candidate_agreement
                    candidate_sum_decisive_fraction += decisive_fraction
                    preference = classify_counterfactual_preference(
                        result,
                        teacher_action=teacher_action,
                        student_action=student_action,
                        min_agreement=min_agreement,
                        min_advantage=min_advantage,
                        min_decisive_samples=min_decisive_samples,
                    )
                    initial_preference = preference
                    if confirmation_samples and (
                        label_mode == "soft_all" or preference is not None
                    ):
                        confirmation = collect_paired(
                            confirmation_samples,
                            (
                                seed * 1_000_000
                                + local_game * 10_000
                                + env.move_count
                                + 500_000_003
                            ),
                        )
                        result = concatenate_paired_rollout_results(
                            result, confirmation
                        )
                        preference = classify_counterfactual_preference(
                            result,
                            teacher_action=teacher_action,
                            student_action=student_action,
                            min_agreement=min_agreement,
                            min_advantage=min_advantage,
                            min_decisive_samples=(
                                confirmation_min_decisive_samples
                            ),
                        )
                        if initial_preference is not None and preference is None:
                            confirmation_rejected += 1
                    if preference is None:
                        rejected += 1
                    if preference is not None or label_mode == "soft_all":
                        soft_target = summarize_soft_counterfactual_target(
                            result,
                            teacher_action=teacher_action,
                            student_action=student_action,
                            uncertainty_floor=uncertainty_floor,
                        )
                        target = (
                            preference
                            if preference is not None and label_mode == "accepted"
                            else soft_target
                        )
                        lists["obs"].append(env.observe(player).astype(np.float32))
                        lists["action_mask"].append(env.legal_mask(player).astype(np.float32))
                        lists["action"].append(target.preferred_action)
                        lists["topk_actions"].append(
                            np.asarray(
                                [target.preferred_action, target.rejected_action],
                                dtype=np.int64,
                            )
                        )
                        lists["topk_scores"].append(
                            np.asarray(
                                [abs(target.teacher_advantage), 0.0],
                                dtype=np.float32,
                            )
                        )
                        lists["player"].append(player)
                        lists["game_id"].append(2_000_000 + game_offset + local_game)
                        lists["move_id"].append(env.move_count)
                        lists["winner"].append(-1)
                        lists["label_agreement"].append(target.agreement)
                        lists["label_margin"].append(
                            min(1.0, abs(target.teacher_advantage) / 2.0)
                        )
                        lists["label_samples"].append(len(result.differences))
                        lists["sample_weight"].append(target.sample_weight)
                        lists["teacher_action"].append(teacher_action)
                        lists["student_action"].append(student_action)
                        lists["teacher_advantage"].append(
                            target.teacher_advantage
                        )
                        lists["teacher_advantage_std"].append(
                            soft_target.standard_deviation
                        )
                        lists["teacher_advantage_standard_error"].append(
                            soft_target.standard_error
                        )
                        lists["teacher_positive_fraction"].append(
                            float(np.mean(result.differences > 0.0))
                        )
                        lists["teacher_decisive_fraction"].append(
                            soft_target.decisive_fraction
                        )
                        lists["preferred_source"].append(
                            1 if target.preferred_source == "teacher" else 0
                        )
                        lists["gate_mean"].append(gate_mean)
                        lists["gate_uncertainty"].append(gate_uncertainty)
                        lists["gate_positive_fraction"].append(
                            gate_positive_fraction
                        )
                        lists["gate_would_override"].append(
                            gate_would_override
                        )
                        lists["teacher_outcomes"].append(result.teacher_outcomes)
                        lists["student_outcomes"].append(result.student_outcomes)
                        lists["teacher_utilities"].append(result.teacher_utilities)
                        lists["student_utilities"].append(result.student_utilities)
                        lists["teacher_rollout_lengths"].append(result.teacher_lengths)
                        lists["student_rollout_lengths"].append(result.student_lengths)
                    if max_candidates is not None and candidates >= max_candidates:
                        stop = True

            action = (
                trajectory_override_action
                if trajectory_override_action is not None
                else int(rng.choice(cfg.num_actions, p=deployed))
            )
            env.step(action)
            if stop:
                break

    rows = len(lists["action"])
    if rows:
        for key, values in lists.items():
            records[key] = np.asarray(values, dtype=records[key].dtype)
    records["candidates"] = np.asarray([candidates], dtype=np.int32)
    records["skipped_same_action"] = np.asarray([skipped_same], dtype=np.int32)
    records["skipped_unranked"] = np.asarray([skipped_unranked], dtype=np.int32)
    records["rejected_low_confidence"] = np.asarray([rejected], dtype=np.int32)
    records["confirmation_rejected"] = np.asarray(
        [confirmation_rejected], dtype=np.int32
    )
    records["gate_selected_candidates"] = np.asarray(
        [gate_selected_candidates], dtype=np.int32
    )
    records["gate_unselected_disagreements"] = np.asarray(
        [gate_unselected_disagreements], dtype=np.int32
    )
    records["gate_trajectory_overrides"] = np.asarray(
        [gate_trajectory_overrides], dtype=np.int32
    )
    records["candidate_teacher_better"] = np.asarray(
        [candidate_teacher_better], dtype=np.int32
    )
    records["candidate_student_better"] = np.asarray(
        [candidate_student_better], dtype=np.int32
    )
    records["candidate_equal_mean"] = np.asarray(
        [candidate_equal_mean], dtype=np.int32
    )
    records["candidate_sum_abs_advantage"] = np.asarray(
        [candidate_sum_abs_advantage], dtype=np.float64
    )
    records["candidate_sum_agreement"] = np.asarray(
        [candidate_sum_agreement], dtype=np.float64
    )
    records["candidate_sum_decisive_fraction"] = np.asarray(
        [candidate_sum_decisive_fraction], dtype=np.float64
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired R-NaD counterfactual labels")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gate-checkpoint", default=None)
    parser.add_argument("--teacher", default=DEFAULT_TEACHER)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-candidates", type=int, default=0)
    parser.add_argument("--min-move-id", type=int, default=0)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--confirmation-samples", type=int, default=0)
    parser.add_argument("--continuation-depth", type=int, default=1)
    parser.add_argument("--continuation-top-k", type=int, default=4)
    parser.add_argument(
        "--continuation-mode",
        choices=("recovered_selfplay", "deployment_matchup"),
        default="recovered_selfplay",
    )
    parser.add_argument("--tiebreak-scale", type=float, default=0.1)
    parser.add_argument("--min-agreement", type=float, default=0.66)
    parser.add_argument("--min-advantage", type=float, default=0.34)
    parser.add_argument("--min-decisive-samples", type=int, default=2)
    parser.add_argument("--confirmation-min-decisive-samples", type=int, default=5)
    parser.add_argument(
        "--gate-candidate-selection",
        choices=["all", "override_or_boundary"],
        default="all",
    )
    parser.add_argument("--gate-boundary-width", type=float, default=0.1)
    parser.add_argument(
        "--label-mode", choices=("accepted", "soft_all"), default="accepted"
    )
    parser.add_argument("--uncertainty-floor", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if (
        args.games <= 0
        or args.workers <= 0
        or args.samples <= 0
        or args.confirmation_samples < 0
    ):
        raise ValueError("games, workers, and samples must be positive")
    if args.max_candidates < 0 or args.min_move_id < 0:
        raise ValueError("max candidates and min move id cannot be negative")
    if args.gate_boundary_width < 0.0:
        raise ValueError("gate boundary width cannot be negative")
    if args.uncertainty_floor <= 0.0:
        raise ValueError("uncertainty floor must be positive")
    if args.gate_candidate_selection != "all" and args.gate_checkpoint is None:
        raise ValueError("gate candidate selection requires --gate-checkpoint")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    eagerness_alpha = float(deployment.get("eagerness_alpha", 2.0))
    worker_count = min(args.workers, args.games)
    games_per_worker = [
        (args.games + index) // worker_count for index in range(worker_count)
    ]
    if args.max_candidates:
        candidate_caps = [
            (args.max_candidates + index) // worker_count
            for index in range(worker_count)
        ]
    else:
        candidate_caps = [None] * worker_count

    chunks = []
    offset = 0
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = []
        for worker_index, games in enumerate(games_per_worker):
            if not games or candidate_caps[worker_index] == 0:
                offset += games
                continue
            futures.append(
                executor.submit(
                    _generate_chunk,
                    config_dict["game"],
                    str(Path(args.checkpoint).resolve()),
                    (
                        None
                        if args.gate_checkpoint is None
                        else str(Path(args.gate_checkpoint).resolve())
                    ),
                    args.teacher,
                    games,
                    seed=args.seed + worker_index * 10_000,
                    game_offset=offset,
                    max_candidates=candidate_caps[worker_index],
                    min_move_id=args.min_move_id,
                    samples=args.samples,
                    confirmation_samples=args.confirmation_samples,
                    continuation_depth=args.continuation_depth,
                    continuation_top_k=args.continuation_top_k,
                    tiebreak_scale=args.tiebreak_scale,
                    min_agreement=args.min_agreement,
                    min_advantage=args.min_advantage,
                    min_decisive_samples=args.min_decisive_samples,
                    confirmation_min_decisive_samples=(
                        args.confirmation_min_decisive_samples
                    ),
                    threshold=threshold,
                    bins=bins,
                    eagerness_alpha=eagerness_alpha,
                    gate_candidate_selection=args.gate_candidate_selection,
                    gate_boundary_width=args.gate_boundary_width,
                    label_mode=args.label_mode,
                    uncertainty_floor=args.uncertainty_floor,
                    continuation_mode=args.continuation_mode,
                )
            )
            offset += games
        for future in as_completed(futures):
            chunks.append(future.result())
    if not chunks:
        raise ValueError("no counterfactual worker received any candidates")

    scalar_keys = {
        "candidates",
        "skipped_same_action",
        "skipped_unranked",
        "rejected_low_confidence",
        "confirmation_rejected",
        "gate_selected_candidates",
        "gate_unselected_disagreements",
        "gate_trajectory_overrides",
        "candidate_teacher_better",
        "candidate_student_better",
        "candidate_equal_mean",
    }
    float_scalar_keys = {
        "candidate_sum_abs_advantage",
        "candidate_sum_agreement",
        "candidate_sum_decisive_fraction",
    }
    data = {
        key: (
            np.asarray([sum(int(chunk[key][0]) for chunk in chunks)], dtype=np.int32)
            if key in scalar_keys
            else np.asarray(
                [sum(float(chunk[key][0]) for chunk in chunks)], dtype=np.float64
            )
            if key in float_scalar_keys
            else np.concatenate([chunk[key] for chunk in chunks], axis=0)
        )
        for key in chunks[0]
    }
    rows = len(data["action"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **data,
        leaky=np.zeros(rows, dtype=bool),
        config_path=np.asarray(args.config),
        teacher_checkpoint=np.asarray(args.teacher),
        opponent=np.asarray(str(Path(args.checkpoint).resolve())),
        continuation=np.asarray(
            (
                f"recovered_search:depth={args.continuation_depth},"
                f"top_k={args.continuation_top_k},tie_break=first"
                if args.continuation_mode == "recovered_selfplay"
                else "deployment_policy_vs_recovered_belief_search"
            )
        ),
        continuation_mode=np.asarray(args.continuation_mode),
        initial_samples=np.asarray(args.samples, dtype=np.int16),
        confirmation_samples=np.asarray(
            args.confirmation_samples, dtype=np.int16
        ),
        min_move_id=np.asarray(args.min_move_id, dtype=np.int32),
        gate_checkpoint=np.asarray(
            ""
            if args.gate_checkpoint is None
            else str(Path(args.gate_checkpoint).resolve())
        ),
        gate_candidate_selection=np.asarray(args.gate_candidate_selection),
        gate_boundary_width=np.asarray(args.gate_boundary_width, dtype=np.float32),
        label_mode=np.asarray(args.label_mode),
        uncertainty_floor=np.asarray(args.uncertainty_floor, dtype=np.float32),
    )
    teacher_preferred = int(data["preferred_source"].sum()) if rows else 0
    candidates = int(data["candidates"][0])
    print(
        f"saved={output} retained={rows} candidates={candidates} "
        f"label_mode={args.label_mode} "
        f"rejected={int(data['rejected_low_confidence'][0])} "
        f"confirmation_rejected={int(data['confirmation_rejected'][0])} "
        f"gate_selected={int(data['gate_selected_candidates'][0])} "
        f"gate_unselected={int(data['gate_unselected_disagreements'][0])} "
        f"gate_trajectory_overrides={int(data['gate_trajectory_overrides'][0])} "
        f"teacher_preferred={teacher_preferred} student_preferred={rows-teacher_preferred} "
        f"mean_weight={float(data['sample_weight'].mean()) if rows else 0.0:.3f} "
        f"candidate_teacher_better={int(data['candidate_teacher_better'][0])} "
        f"candidate_student_better={int(data['candidate_student_better'][0])} "
        f"candidate_equal={int(data['candidate_equal_mean'][0])} "
        f"mean_abs_advantage={float(data['candidate_sum_abs_advantage'][0]) / max(candidates, 1):.3f} "
        f"mean_agreement={float(data['candidate_sum_agreement'][0]) / max(candidates, 1):.3f} "
        f"mean_decisive_fraction={float(data['candidate_sum_decisive_fraction'][0]) / max(candidates, 1):.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
