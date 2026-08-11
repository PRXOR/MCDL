"""Conservative phase-restricted AWR from cross-fitted matchup IQL values."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.rnad_network import (
    RNaDPolicyValueNet,
    RNaDResidualPolicyAdapter,
    factorized_policy_components,
)
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.rnad_matchup_iql import (
    game_balanced_weights,
    load_matchup_dataset,
)
from junqi.train.rnad_teacher_ppo import (
    _deployed_policy_straight_through,
    _runtime_policy_straight_through,
)


def _save_adapter(path: Path, adapter, base_checkpoint: str) -> None:
    torch.save(
        {
            "format": "rnad-v4-residual-policy-adapter-v1",
            "base_checkpoint": str(Path(base_checkpoint).resolve()),
            "adapter_kwargs": adapter.adapter_kwargs,
            "adapter": adapter.adapter_state_dict(),
        },
        path,
    )


def _fold_ids(game_ids: np.ndarray, critic_summary: dict) -> np.ndarray:
    mapping = {}
    for record in critic_summary["fold_records"]:
        for game_id in record["validation_games"]:
            if int(game_id) in mapping:
                raise ValueError("critic summary assigns a game to multiple folds")
            mapping[int(game_id)] = int(record["fold"])
    try:
        return np.asarray([mapping[int(game)] for game in game_ids], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"critic summary lacks game {error.args[0]}") from error


def _awr_weights(
    advantages: np.ndarray,
    fold_ids: np.ndarray,
    eligible: np.ndarray,
    *,
    temperature: float,
    maximum: float,
    minimum_normalized_advantage: float,
) -> tuple[np.ndarray, dict]:
    weights = np.zeros(len(advantages), dtype=np.float32)
    scales = {}
    for fold in np.unique(fold_ids):
        rows = (fold_ids == fold) & eligible
        positive = advantages[rows & (advantages > 0.0)]
        if len(positive) == 0:
            raise ValueError(f"IQL fold {fold} has no eligible positive advantages")
        scale = max(float(np.quantile(positive, 0.75)), 1.0e-3)
        scales[int(fold)] = scale
        selected = rows & (advantages > 0.0)
        normalized = advantages[selected] / scale
        kept = normalized >= minimum_normalized_advantage
        selected_indices = np.flatnonzero(selected)[kept]
        weights[selected_indices] = np.minimum(
            np.exp(normalized[kept] / temperature), maximum
        ).astype(np.float32)
    return weights, {"fold_positive_q75_scales": scales}


def _batch_probabilities(
    adapter,
    dataset,
    rows: np.ndarray,
    *,
    cfg,
    device: torch.device,
    threshold: float,
    bins: int,
    policy_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    observations = torch.as_tensor(
        dataset.observations[rows], dtype=torch.float32, device=device
    )
    masks = torch.as_tensor(
        dataset.legal_masks[rows].reshape(-1, cfg.num_cells, cfg.num_cells),
        dtype=torch.bool,
        device=device,
    )
    output, reference = adapter.outputs_with_reference(observations)
    _source, _destination, adapted_raw = factorized_policy_components(output, masks)
    _source, _destination, base_raw = factorized_policy_components(reference, masks)
    players = dataset.model_players[rows]
    if policy_mode == "anchored_budgeted":
        adapted = _runtime_policy_straight_through(
            adapted_raw,
            masks,
            players,
            cfg=cfg,
            mode=policy_mode,
            threshold=threshold,
            bins=bins,
            support_raw_joint=base_raw,
        )
        base = _runtime_policy_straight_through(
            base_raw,
            masks,
            players,
            cfg=cfg,
            mode=policy_mode,
            threshold=threshold,
            bins=bins,
            support_raw_joint=base_raw,
        )
    elif policy_mode == "discrete":
        adapted = _deployed_policy_straight_through(
            adapted_raw,
            masks,
            players,
            cfg=cfg,
            threshold=threshold,
            bins=bins,
        )
        base = _deployed_policy_straight_through(
            base_raw,
            masks,
            players,
            cfg=cfg,
            threshold=threshold,
            bins=bins,
        )
    else:
        raise ValueError(f"unsupported IQL AWR policy mode: {policy_mode}")
    return adapted, base


@torch.no_grad()
def _deployment_diagnostics(
    adapter,
    dataset,
    actor_weights: np.ndarray,
    game_weights: np.ndarray,
    *,
    cfg,
    device: torch.device,
    threshold: float,
    bins: int,
    batch_size: int,
    policy_mode: str,
) -> dict[str, float]:
    adapter.eval()
    kl_values = []
    support_changes = []
    top1_changes = []
    selected_before = 0.0
    selected_after = 0.0
    selected_weight = 0.0
    for start in range(0, len(dataset), batch_size):
        rows = np.arange(start, min(start + batch_size, len(dataset)))
        adapted, base = _batch_probabilities(
            adapter,
            dataset,
            rows,
            cfg=cfg,
            device=device,
            threshold=threshold,
            bins=bins,
            policy_mode=policy_mode,
        )
        base_safe = base.clamp_min(1.0e-12)
        adapted_safe = adapted.clamp_min(1.0e-12)
        kl = (base * (base_safe.log() - adapted_safe.log())).sum(dim=-1)
        kl_values.append(kl.cpu().numpy())
        support_changes.append(
            ((base > 0.0) != (adapted > 0.0)).any(dim=-1).cpu().numpy()
        )
        top1_changes.append((base.argmax(dim=-1) != adapted.argmax(dim=-1)).cpu().numpy())
        actions = torch.as_tensor(
            dataset.actions[rows], dtype=torch.long, device=device
        )
        row_tensor = torch.arange(len(rows), device=device)
        weights = actor_weights[rows].astype(np.float64)
        selected_before += float(np.sum(weights * base[row_tensor, actions].cpu().numpy()))
        selected_after += float(np.sum(weights * adapted[row_tensor, actions].cpu().numpy()))
        selected_weight += float(np.sum(weights))
    kl_values_np = np.concatenate(kl_values)
    support_np = np.concatenate(support_changes)
    top1_np = np.concatenate(top1_changes)
    normalized_game_weights = game_weights / game_weights.sum()
    return {
        "deployment_kl_mean": float(np.sum(kl_values_np * normalized_game_weights)),
        "deployment_kl_p99": float(np.quantile(kl_values_np, 0.99)),
        "deployment_kl_max": float(np.max(kl_values_np)),
        "deployment_support_change": float(
            np.sum(support_np.astype(np.float64) * normalized_game_weights)
        ),
        "deployment_top1_change": float(
            np.sum(top1_np.astype(np.float64) * normalized_game_weights)
        ),
        "selected_action_probability_before": selected_before / selected_weight,
        "selected_action_probability_after": selected_after / selected_weight,
        "selected_action_probability_gain": (
            selected_after - selected_before
        ) / selected_weight,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase-restricted OOF-IQL AWR")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--critic-summary", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--min-timestep", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-awr-weight", type=float, default=10.0)
    parser.add_argument("--min-normalized-advantage", type=float, default=0.0)
    parser.add_argument("--teacher-actions-only", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw")
    parser.add_argument("--anchor-kl-coefficient", type=float, default=1.0)
    parser.add_argument(
        "--policy-mode",
        choices=("discrete", "anchored_budgeted"),
        default="discrete",
    )
    parser.add_argument("--target-deployment-kl", type=float, default=0.001)
    parser.add_argument("--max-support-change", type=float, default=0.005)
    parser.add_argument("--min-selected-probability-gain", type=float, default=1.0e-6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=940)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.min_timestep < 0 or args.temperature <= 0.0 or args.max_awr_weight < 1.0:
        raise ValueError("invalid phase or AWR weighting parameters")
    if args.min_normalized_advantage < 0.0:
        raise ValueError("minimum normalized advantage must be non-negative")
    if args.learning_rate <= 0.0 or args.anchor_kl_coefficient < 0.0:
        raise ValueError("invalid optimizer parameters")
    if args.target_deployment_kl <= 0.0:
        raise ValueError("target deployment KL must be positive")
    if not 0.0 <= args.max_support_change <= 1.0:
        raise ValueError("max support change must be in [0, 1]")
    if args.min_selected_probability_gain < 0.0:
        raise ValueError("minimum selected probability gain must be non-negative")

    output_dir = Path(args.out_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    deployment = config_dict.get("deployment", {})
    threshold = float(deployment.get("probability_threshold", 0.03))
    bins = int(deployment.get("probability_bins", 16))
    dataset = load_matchup_dataset(args.dataset, cfg)
    predictions = dict(np.load(args.predictions, allow_pickle=False))
    advantages = np.asarray(predictions["advantages"], dtype=np.float32)
    if len(advantages) != len(dataset) or not np.all(np.isfinite(advantages)):
        raise ValueError("OOF advantage array does not match the matchup dataset")
    if not np.array_equal(predictions["game_ids"], dataset.game_ids):
        raise ValueError("OOF predictions belong to a different matchup dataset")
    critic_summary = json.loads(Path(args.critic_summary).read_text(encoding="utf-8"))
    if Path(critic_summary["dataset"]).resolve() != Path(args.dataset).resolve():
        raise ValueError("critic summary belongs to a different matchup dataset")
    fold_ids = _fold_ids(dataset.game_ids, critic_summary)
    eligible = (
        (dataset.timesteps >= args.min_timestep)
        & dataset.action_in_deployment_support
    )
    if args.teacher_actions_only:
        eligible &= dataset.teacher_overrides
    actor_weights, weighting_metadata = _awr_weights(
        advantages,
        fold_ids,
        eligible,
        temperature=args.temperature,
        maximum=args.max_awr_weight,
        minimum_normalized_advantage=args.min_normalized_advantage,
    )
    selected = actor_weights > 0.0
    if int(selected.sum()) < 100:
        raise ValueError("phase-restricted AWR requires at least 100 selected rows")
    game_weights = game_balanced_weights(dataset.game_ids)
    actor_weights *= game_weights

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    base = load_rnad_network_checkpoint(args.base_checkpoint, cfg, device=args.device)
    if not isinstance(base, RNaDPolicyValueNet):
        raise ValueError("IQL AWR requires a plain R-NaD backbone")
    adapter = RNaDResidualPolicyAdapter(
        base,
        hidden_channels=args.hidden_channels,
        blocks=args.blocks,
    ).to(device)
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            adapter.residual.parameters(), lr=args.learning_rate, weight_decay=1.0e-5
        )
    else:
        optimizer = torch.optim.SGD(
            adapter.residual.parameters(), lr=args.learning_rate
        )
    total_actor_weight = float(actor_weights.sum())
    total_anchor_weight = float(game_weights.sum())
    initial_state = copy.deepcopy(adapter.adapter_state_dict())
    optimizer.zero_grad(set_to_none=True)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(dataset))
    accumulated_loss = 0.0
    for start in range(0, len(order), args.batch_size):
        rows = order[start : start + args.batch_size]
        adapted, reference = _batch_probabilities(
            adapter,
            dataset,
            rows,
            cfg=cfg,
            device=device,
            threshold=threshold,
            bins=bins,
            policy_mode=args.policy_mode,
        )
        actions = torch.as_tensor(dataset.actions[rows], dtype=torch.long, device=device)
        row_tensor = torch.arange(len(rows), device=device)
        action_weight = torch.as_tensor(actor_weights[rows], device=device)
        anchor_weight = torch.as_tensor(game_weights[rows], device=device)
        log_action = adapted[row_tensor, actions].clamp_min(1.0e-12).log()
        actor_loss = -(action_weight * log_action).sum() / total_actor_weight
        reference_safe = reference.clamp_min(1.0e-12)
        adapted_safe = adapted.clamp_min(1.0e-12)
        per_row_kl = (
            reference * (reference_safe.log() - adapted_safe.log())
        ).sum(dim=-1)
        anchor_loss = (anchor_weight * per_row_kl).sum() / total_anchor_weight
        loss = actor_loss + args.anchor_kl_coefficient * anchor_loss
        loss.backward()
        accumulated_loss += float(loss.detach().cpu())
    gradient_norm = float(
        torch.nn.utils.clip_grad_norm_(adapter.residual.parameters(), args.gradient_clip)
    )
    optimizer.step()
    proposed_state = copy.deepcopy(adapter.adapter_state_dict())

    accepted_scale = None
    diagnostics = None
    backtracking_records = []
    for scale in (
        1.0,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.03125,
        0.015625,
        0.0078125,
        0.00390625,
        0.001953125,
    ):
        interpolated = {
            key: initial_state[key] + scale * (proposed_state[key] - initial_state[key])
            for key in initial_state
        }
        adapter.load_adapter_state_dict(interpolated)
        diagnostics = _deployment_diagnostics(
            adapter,
            dataset,
            actor_weights,
            game_weights,
            cfg=cfg,
            device=device,
            threshold=threshold,
            bins=bins,
            batch_size=args.batch_size,
            policy_mode=args.policy_mode,
        )
        backtracking_records.append({"scale": scale, **diagnostics})
        if (
            diagnostics["deployment_kl_mean"] <= args.target_deployment_kl
            and diagnostics["deployment_support_change"] <= args.max_support_change
            and diagnostics["selected_action_probability_gain"]
            >= args.min_selected_probability_gain
        ):
            accepted_scale = scale
            break
    if accepted_scale is None:
        adapter.load_adapter_state_dict(initial_state)
    assert diagnostics is not None
    record = {
        "format": "rnad-v4-iql-awr-phase-v1",
        "status": "accepted_trust_region" if accepted_scale is not None else "rejected_trust_region",
        "research_status": "exploratory_phase_only",
        "dataset": str(Path(args.dataset).resolve()),
        "predictions": str(Path(args.predictions).resolve()),
        "critic_summary": str(Path(args.critic_summary).resolve()),
        "base_checkpoint": str(Path(args.base_checkpoint).resolve()),
        "rows": len(dataset),
        "eligible_rows": int(eligible.sum()),
        "selected_rows": int(selected.sum()),
        "selected_games": int(len(np.unique(dataset.game_ids[selected]))),
        "selected_overrides": int(np.sum(selected & dataset.teacher_overrides)),
        "min_timestep": args.min_timestep,
        "temperature": args.temperature,
        "max_awr_weight": args.max_awr_weight,
        "min_normalized_advantage": args.min_normalized_advantage,
        "teacher_actions_only": args.teacher_actions_only,
        "actor_weight_sum": total_actor_weight,
        "learning_rate": args.learning_rate,
        "optimizer": args.optimizer,
        "anchor_kl_coefficient": args.anchor_kl_coefficient,
        "policy_mode": args.policy_mode,
        "target_deployment_kl": args.target_deployment_kl,
        "max_support_change": args.max_support_change,
        "min_selected_probability_gain": args.min_selected_probability_gain,
        "gradient_norm": gradient_norm,
        "accumulated_loss": accumulated_loss,
        "accepted_scale": accepted_scale,
        "diagnostics": diagnostics,
        "backtracking_records": backtracking_records,
        "weighting": weighting_metadata,
        "seed": args.seed,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
    )
    if accepted_scale is not None:
        _save_adapter(output_dir / "candidate.pt", adapter, args.base_checkpoint)
    else:
        _save_adapter(output_dir / "rejected.pt", adapter, args.base_checkpoint)
    print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
