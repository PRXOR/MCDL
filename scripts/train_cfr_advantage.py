"""Train a frozen-backbone action model on sampled-CFR advantages."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.agents.cfr_advantage import CFRContextRegretNetwork
from junqi.agents.support_action_ranker import SupportActionRanker
from junqi.agents.rnad_network import factorized_policy_components
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.train.cfr_advantage import (
    audit_instantaneous_regret_dataset,
    canonicalize_cfr_advantage_dataset,
    cfr_advantage_loss,
    resolve_cfr_dataset_paths,
)
from junqi.train.rnad_learner import load_rnad_network_checkpoint


_RAW_TARGET_KEYS = {
    "advantages": "cfr_action_advantages",
    "cumulative_regrets": "cfr_cumulative_regrets",
    "instantaneous_regrets": "cfr_instantaneous_regrets",
}


@torch.no_grad()
def _prepare_frozen_arrays(network, arrays, *, cfg, device, batch_size):
    features = []
    probabilities = []
    network.eval()
    for start in range(0, len(arrays["observations"]), batch_size):
        end = min(start + batch_size, len(arrays["observations"]))
        observation = torch.as_tensor(
            arrays["observations"][start:end], dtype=torch.float32, device=device
        )
        legal = torch.as_tensor(
            arrays["legal_masks"][start:end].reshape(
                -1, cfg.num_cells, cfg.num_cells
            ),
            dtype=torch.bool,
            device=device,
        )
        feature = network.encode(observation)
        output = network.heads_from_features(feature)
        _source, _destination, raw_joint = factorized_policy_components(output, legal)
        actions = torch.as_tensor(arrays["actions"][start:end], device=device)
        safe_actions = actions.clamp_min(0)
        candidate_probabilities = raw_joint.gather(1, safe_actions)
        candidate_probabilities = torch.where(
            torch.as_tensor(arrays["candidate_mask"][start:end], device=device),
            candidate_probabilities,
            torch.zeros_like(candidate_probabilities),
        )
        features.append(feature.cpu().to(torch.float16).numpy())
        probabilities.append(candidate_probabilities.cpu().numpy())
    return {
        "features": np.concatenate(features),
        "base_probabilities": np.concatenate(probabilities).astype(np.float32),
    }


def _raw_target_selection(
    data, *, target: str, information_role: str, iteration_scope: str = "all"
):
    actions = np.asarray(data["cfr_actions"], dtype=np.int64)
    targets = np.asarray(data[_RAW_TARGET_KEYS[target]], dtype=np.float32)
    if actions.ndim != 2 or targets.shape != actions.shape:
        raise ValueError("CFR target scan found inconsistent candidate arrays")
    candidate_mask = actions >= 0
    selected = np.all(~candidate_mask | np.isfinite(targets), axis=1)
    if information_role != "all":
        if "cfr_player_role" not in data:
            raise ValueError("information-role filtering requires cfr_player_role")
        expected_role = 0 if information_role == "root" else 1
        roles = np.asarray(data["cfr_player_role"], dtype=np.int8)
        if roles.shape != (len(actions),):
            raise ValueError("CFR player roles have the wrong shape")
        selected &= roles == expected_role
    if iteration_scope == "first":
        iteration_key = (
            "cfr_iteration" if "cfr_iteration" in data else "solver_iterations"
        )
        if iteration_key not in data:
            raise ValueError("first-iteration filtering requires CFR iterations")
        iterations = np.asarray(data[iteration_key], dtype=np.int64)
        if iterations.shape != (len(actions),):
            raise ValueError("CFR iterations have the wrong shape")
        selected &= iterations == 1
    elif iteration_scope != "all":
        raise ValueError(f"unsupported CFR iteration scope: {iteration_scope}")
    return selected


def _open_cache_array(cache_dir, name, dtype, shape):
    return np.lib.format.open_memmap(
        cache_dir / f"{name}.npy", mode="w+", dtype=dtype, shape=shape
    )


def _build_frozen_feature_cache(
    network,
    paths,
    *,
    cfg,
    eagerness_alpha,
    target,
    information_role,
    cache_dir,
    device,
    batch_size,
    require_preupdate_regrets,
    iteration_scope="all",
):
    specs = []
    total_rows = 0
    game_offset = 0
    candidate_width = None
    instantaneous_regret_target = None
    instantaneous_regret_schemas: set[str | None] = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            audit = (
                audit_instantaneous_regret_dataset(data)
                if target == "instantaneous_regrets"
                else None
            )
            if require_preupdate_regrets and not bool(
                audit and audit["has_preupdate_cumulative_regrets"]
            ):
                raise ValueError(
                    "solver-context regret training requires pre-update cumulative regrets"
                )
            if audit is not None:
                shard_target = str(audit["regret_target"])
                if instantaneous_regret_target is None:
                    instantaneous_regret_target = shard_target
                elif instantaneous_regret_target != shard_target:
                    raise ValueError(
                        "CFR training must not mix external and synchronous regret shards"
                    )
                shard_schema = audit["instantaneous_regret_schema"]
                instantaneous_regret_schemas.add(shard_schema)
                if len(instantaneous_regret_schemas) > 1:
                    raise ValueError(
                        "CFR training must not mix instantaneous regret schemas"
                    )
            selected = _raw_target_selection(
                data,
                target=target,
                information_role=information_role,
                iteration_scope=iteration_scope,
            )
            game_ids = np.asarray(data["game_id"], dtype=np.int64)
            if game_ids.shape != (len(selected),):
                raise ValueError("CFR game ids have the wrong shape")
            unique_games = np.unique(game_ids)
            width = int(np.asarray(data["cfr_actions"]).shape[1])
            if candidate_width is None:
                candidate_width = width
            elif candidate_width != width:
                raise ValueError("CFR shards have inconsistent candidate widths")
            selected_rows = int(selected.sum())
            specs.append(
                {
                    "path": path,
                    "rows": selected_rows,
                    "game_offset": game_offset,
                    "games": len(unique_games),
                    "audit": audit,
                }
            )
            total_rows += selected_rows
            game_offset += len(unique_games)
    if total_rows == 0 or candidate_width is None:
        raise ValueError(f"CFR dataset has no finite {target} targets")

    network.eval()
    with torch.no_grad():
        dummy = torch.zeros(
            (1, encoding.obs_size(cfg)), dtype=torch.float32, device=device
        )
        feature_shape = tuple(int(value) for value in network.encode(dummy).shape[1:])
    cache_dir.mkdir(parents=True, exist_ok=True)
    projected_bytes = total_rows * (
        2 * int(np.prod(feature_shape))
        + 4 * candidate_width
        + 8 * candidate_width
        + candidate_width
        + 4 * candidate_width
        + 4
        + 4 * candidate_width
        + 8
        + 4 * candidate_width
        + 4
    )
    free_bytes = shutil.disk_usage(cache_dir).free
    if free_bytes < int(projected_bytes * 1.2):
        raise ValueError(
            f"frozen feature cache needs about {projected_bytes / 2**30:.2f} GiB, "
            f"only {free_bytes / 2**30:.2f} GiB is free"
        )

    prepared = {
        "features": _open_cache_array(
            cache_dir, "features", np.float16, (total_rows, *feature_shape)
        ),
        "base_probabilities": _open_cache_array(
            cache_dir,
            "base_probabilities",
            np.float32,
            (total_rows, candidate_width),
        ),
    }
    arrays = {
        "actions": _open_cache_array(
            cache_dir, "actions", np.int64, (total_rows, candidate_width)
        ),
        "candidate_mask": _open_cache_array(
            cache_dir, "candidate_mask", bool, (total_rows, candidate_width)
        ),
        "targets": _open_cache_array(
            cache_dir, "targets", np.float32, (total_rows, candidate_width)
        ),
        "sample_weights": _open_cache_array(
            cache_dir, "sample_weights", np.float32, (total_rows,)
        ),
        "game_ids": _open_cache_array(
            cache_dir, "game_ids", np.int64, (total_rows,)
        ),
        "solver_strategies": _open_cache_array(
            cache_dir,
            "solver_strategies",
            np.float32,
            (total_rows, candidate_width),
        ),
        "solver_iteration_fractions": _open_cache_array(
            cache_dir, "solver_iteration_fractions", np.float32, (total_rows,)
        ),
        "preupdate_cumulative_regrets": _open_cache_array(
            cache_dir,
            "preupdate_cumulative_regrets",
            np.float32,
            (total_rows, candidate_width),
        ),
    }

    cursor = 0
    for shard_index, spec in enumerate(specs, start=1):
        with np.load(spec["path"], allow_pickle=False) as data:
            canonical = canonicalize_cfr_advantage_dataset(
                data, cfg, eagerness_alpha=eagerness_alpha
            )
        selected = _raw_target_selection(
            {
                "cfr_actions": canonical["actions"],
                _RAW_TARGET_KEYS[target]: canonical[target],
                "cfr_player_role": canonical["player_roles"],
                "solver_iterations": canonical["solver_iterations"],
            },
            target=target,
            information_role=information_role,
            iteration_scope=iteration_scope,
        )
        local_games, local_game_ids = np.unique(
            canonical["game_ids"], return_inverse=True
        )
        if len(local_games) != spec["games"] or int(selected.sum()) != spec["rows"]:
            raise RuntimeError("CFR shard changed between scan and feature extraction")
        selected_arrays = {
            "observations": canonical["observations"][selected],
            "legal_masks": canonical["legal_masks"][selected],
            "actions": canonical["actions"][selected],
            "candidate_mask": canonical["candidate_mask"][selected],
        }
        selected_targets = canonical[target][selected]
        selected_weights = canonical["sample_weights"][selected]
        selected_strategies = canonical["solver_strategies"][selected]
        selected_iteration_fractions = canonical[
            "solver_iteration_fractions"
        ][selected]
        selected_preupdate_regrets = canonical[
            "preupdate_cumulative_regrets"
        ][selected]
        selected_games = (
            local_game_ids[selected].astype(np.int64) + spec["game_offset"]
        )
        del canonical
        frozen = _prepare_frozen_arrays(
            network,
            selected_arrays,
            cfg=cfg,
            device=device,
            batch_size=batch_size,
        )
        end = cursor + spec["rows"]
        prepared["features"][cursor:end] = frozen["features"]
        prepared["base_probabilities"][cursor:end] = frozen["base_probabilities"]
        arrays["actions"][cursor:end] = selected_arrays["actions"]
        arrays["candidate_mask"][cursor:end] = selected_arrays["candidate_mask"]
        arrays["targets"][cursor:end] = selected_targets
        arrays["sample_weights"][cursor:end] = selected_weights
        arrays["game_ids"][cursor:end] = selected_games
        arrays["solver_strategies"][cursor:end] = selected_strategies
        arrays["solver_iteration_fractions"][cursor:end] = (
            selected_iteration_fractions
        )
        arrays["preupdate_cumulative_regrets"][cursor:end] = (
            selected_preupdate_regrets
        )
        cursor = end
        print(
            f"feature_cache={shard_index}/{len(specs)} rows={cursor}/{total_rows}",
            flush=True,
        )
        del (
            selected_arrays,
            selected_targets,
            selected_weights,
            selected_games,
            selected_strategies,
            selected_iteration_fractions,
            selected_preupdate_regrets,
            frozen,
        )
    if cursor != total_rows:
        raise RuntimeError("frozen feature cache row count is inconsistent")
    for values in (*prepared.values(), *arrays.values()):
        values.flush()

    manifest = {
        "format": "cfr-frozen-feature-cache-v1",
        "rows": total_rows,
        "feature_shape": feature_shape,
        "candidate_width": candidate_width,
        "target": target,
        "information_role": information_role,
        "iteration_scope": iteration_scope,
        "instantaneous_regret_target": instantaneous_regret_target,
        "instantaneous_regret_schema": (
            next(iter(instantaneous_regret_schemas))
            if instantaneous_regret_schemas
            else None
        ),
        "projected_bytes": projected_bytes,
        "sources": [
            {
                "path": str(spec["path"]),
                "bytes": spec["path"].stat().st_size,
                "selected_rows": spec["rows"],
                "games": spec["games"],
                "audit": spec["audit"],
            }
            for spec in specs
        ],
    }
    (cache_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return prepared, arrays, manifest


def _batch(prepared, arrays, rows, device, target_scale):
    return (
        torch.as_tensor(
            prepared["features"][rows], dtype=torch.float32, device=device
        ),
        torch.as_tensor(arrays["actions"][rows], device=device),
        torch.as_tensor(
            prepared["base_probabilities"][rows],
            dtype=torch.float32,
            device=device,
        ),
        torch.as_tensor(arrays["candidate_mask"][rows], device=device),
        torch.as_tensor(
            arrays["targets"][rows] / target_scale,
            dtype=torch.float32,
            device=device,
        ),
        torch.as_tensor(
            arrays["sample_weights"][rows], dtype=torch.float32, device=device
        ),
        torch.as_tensor(
            arrays["solver_strategies"][rows],
            dtype=torch.float32,
            device=device,
        ),
        torch.as_tensor(
            arrays["solver_iteration_fractions"][rows],
            dtype=torch.float32,
            device=device,
        ),
        torch.as_tensor(
            arrays["preupdate_cumulative_regrets"][rows] / target_scale,
            dtype=torch.float32,
            device=device,
        ),
    )


def _model_scores(
    ranker,
    features,
    actions,
    probabilities,
    mask,
    solver_strategy,
    iteration_fraction,
    preupdate_cumulative_regrets,
    *,
    condition_on_solver_context,
):
    if condition_on_solver_context:
        return ranker(
            features,
            actions,
            probabilities,
            solver_strategy,
            preupdate_cumulative_regrets,
            iteration_fraction,
            mask,
        )
    return ranker(features, actions, probabilities, mask)


@torch.no_grad()
def _evaluate(
    ranker,
    prepared,
    arrays,
    rows,
    *,
    device,
    batch_size,
    target_scale,
    pairwise_coefficient,
    center_regression,
    condition_on_solver_context,
    sign_coefficient,
    regret_policy_coefficient,
    regret_policy_temperature,
    regret_policy_blend=1.0,
    use_base_scores=False,
    use_zero_scores=False,
):
    if not len(rows):
        raise ValueError("CFR evaluation needs at least one row")
    numerators: dict[str, float] = {}
    denominators: dict[str, float] = {}

    def accumulate(key: str, value: torch.Tensor, denominator: float) -> None:
        numerators[key] = numerators.get(key, 0.0) + float(value) * denominator
        denominators[key] = denominators.get(key, 0.0) + denominator

    ranker.eval()
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        (
            features,
            actions,
            probabilities,
            mask,
            targets,
            weights,
            solver_strategy,
            iteration_fraction,
            preupdate_cumulative_regrets,
        ) = _batch(prepared, arrays, batch_rows, device, target_scale)
        if use_base_scores and use_zero_scores:
            raise ValueError("CFR evaluation cannot use two baselines")
        if use_base_scores:
            scores = torch.log(probabilities.clamp_min(1.0e-12))
        elif use_zero_scores:
            scores = torch.zeros_like(probabilities)
        else:
            scores = _model_scores(
                ranker,
                features,
                actions,
                probabilities,
                mask,
                solver_strategy,
                iteration_fraction,
                preupdate_cumulative_regrets,
                condition_on_solver_context=condition_on_solver_context,
            )
        loss, stats = cfr_advantage_loss(
            scores,
            targets,
            mask,
            weights,
            pairwise_coefficient=pairwise_coefficient,
            center_regression=center_regression,
            sign_coefficient=sign_coefficient,
            regret_policy_coefficient=regret_policy_coefficient,
            regret_policy_temperature=regret_policy_temperature,
            regret_policy_blend=regret_policy_blend,
            preupdate_cumulative_regrets=preupdate_cumulative_regrets,
        )
        if not bool(torch.isfinite(loss)) or any(
            not bool(torch.isfinite(value)) for value in stats.values()
        ):
            raise FloatingPointError("non-finite CFR evaluation metric")
        row_weight = float(stats["_row_weight_sum"])
        pair_weight = float(stats["_pair_weight_sum"])
        row_count = float(stats["_row_count"])
        for key in (
            "regression_loss",
            "top1_accuracy",
            "regret_policy_loss",
            "regret_matching_kl",
            "regret_update_kl",
            "no_update_regret_kl",
        ):
            if key in stats:
                accumulate(key, stats[key], row_weight)
        for key in ("pairwise_loss", "pair_accuracy"):
            accumulate(key, stats[key], pair_weight)
        accumulate("eligible_row_rate", stats["eligible_row_rate"], row_count)
        if "_positive_sign_count" in stats:
            positive_count = float(stats["_positive_sign_count"])
            negative_count = float(stats["_negative_sign_count"])
            accumulate(
                "positive_sign_accuracy",
                stats["positive_sign_accuracy"],
                positive_count,
            )
            accumulate(
                "negative_sign_accuracy",
                stats["negative_sign_accuracy"],
                negative_count,
            )
            accumulate(
                "positive_sign_loss",
                stats["_positive_sign_loss"],
                positive_count,
            )
            accumulate(
                "negative_sign_loss",
                stats["_negative_sign_loss"],
                negative_count,
            )

    metrics = {
        key: numerators[key] / max(denominators[key], 1.0e-12)
        for key in numerators
    }
    if "positive_sign_accuracy" in metrics:
        metrics["balanced_sign_accuracy"] = 0.5 * (
            metrics["positive_sign_accuracy"]
            + metrics["negative_sign_accuracy"]
        )
        metrics["sign_loss"] = 0.5 * (
            metrics.pop("positive_sign_loss")
            + metrics.pop("negative_sign_loss")
        )
    else:
        metrics["sign_loss"] = 0.0
    metrics["loss"] = (
        metrics["regression_loss"]
        + float(pairwise_coefficient) * metrics["pairwise_loss"]
        + float(sign_coefficient) * metrics["sign_loss"]
        + float(regret_policy_coefficient) * metrics["regret_policy_loss"]
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Sampled-CFR advantage training")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True, nargs="+")
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--score-l2", type=float, default=1.0e-4)
    parser.add_argument("--pairwise-coefficient", type=float, default=1.0)
    parser.add_argument("--sign-coefficient", type=float, default=0.0)
    parser.add_argument("--regret-policy-coefficient", type=float, default=0.0)
    parser.add_argument("--regret-policy-temperature", type=float, default=1.0)
    parser.add_argument(
        "--target",
        choices=("advantages", "cumulative_regrets", "instantaneous_regrets"),
        default="advantages",
    )
    parser.add_argument(
        "--information-role", choices=("all", "root", "opponent"), default="all"
    )
    parser.add_argument(
        "--iteration-scope", choices=("all", "first"), default="all"
    )
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--min-pair-accuracy-gain", type=float, default=0.02)
    parser.add_argument("--min-pair-accuracy", type=float, default=0.55)
    parser.add_argument("--min-balanced-sign-accuracy", type=float, default=0.55)
    parser.add_argument("--min-regret-matching-kl-gain", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--feature-cache-dir",
        help="Disk-backed cache directory (defaults to OUT_DIR/frozen_feature_cache)",
    )
    parser.add_argument(
        "--condition-on-solver-context",
        action="store_true",
        help="Condition instantaneous regret on live CFR strategy and iteration",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("pair_accuracy", "loss", "regret_update_kl"),
        default="pair_accuracy",
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden_channels, args.blocks) <= 0:
        raise ValueError("advantage training dimensions must be positive")
    if args.learning_rate <= 0.0 or min(
        args.pairwise_coefficient,
        args.sign_coefficient,
        args.regret_policy_coefficient,
    ) < 0.0:
        raise ValueError("advantage optimization settings are invalid")
    if args.regret_policy_temperature <= 0.0:
        raise ValueError("regret policy temperature must be positive")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation fraction must be in (0, 1)")
    if args.condition_on_solver_context and args.target != "instantaneous_regrets":
        raise ValueError("solver context is only defined for instantaneous regrets")
    if (
        args.selection_metric == "regret_update_kl"
        and not args.condition_on_solver_context
    ):
        raise ValueError(
            "regret-update KL selection requires solver-context training"
        )

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    eagerness_alpha = float(
        config_dict.get("deployment", {}).get("eagerness_alpha", 1.0)
    )
    dataset_paths = resolve_cfr_dataset_paths(args.dataset)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (
        Path(args.feature_cache_dir)
        if args.feature_cache_dir
        else output_dir / "frozen_feature_cache"
    ).resolve()
    backbone = load_rnad_network_checkpoint(
        args.backbone_checkpoint, cfg, device=args.device
    )
    prepared, arrays, cache_manifest = _build_frozen_feature_cache(
        backbone,
        dataset_paths,
        cfg=cfg,
        eagerness_alpha=eagerness_alpha,
        target=args.target,
        information_role=args.information_role,
        cache_dir=cache_dir,
        device=args.device,
        batch_size=args.batch_size,
        require_preupdate_regrets=args.condition_on_solver_context,
        iteration_scope=args.iteration_scope,
    )
    rng = np.random.default_rng(args.seed)
    game_ids = np.unique(arrays["game_ids"])
    rng.shuffle(game_ids)
    validation_games = set(
        game_ids[: max(1, int(round(len(game_ids) * args.validation_fraction)))].tolist()
    )
    validation_rows = np.asarray(
        [i for i, game in enumerate(arrays["game_ids"]) if int(game) in validation_games],
        dtype=np.int64,
    )
    training_rows = np.asarray(
        [i for i, game in enumerate(arrays["game_ids"]) if int(game) not in validation_games],
        dtype=np.int64,
    )
    if not len(training_rows) or not len(validation_rows):
        raise ValueError("advantage dataset needs at least two games")
    center_regression = args.target != "instantaneous_regrets"
    training_targets = np.asarray(arrays["targets"][training_rows]).copy()
    training_mask = np.asarray(arrays["candidate_mask"][training_rows])
    if center_regression:
        counts = training_mask.sum(axis=1, keepdims=True).clip(min=1)
        training_targets[~training_mask] = 0.0
        training_targets -= training_targets.sum(axis=1, keepdims=True) / counts
    valid_training_targets = np.abs(training_targets[training_mask])
    target_scale = float(max(np.quantile(valid_training_targets, 0.9), 1.0e-3))
    del training_targets, training_mask, valid_training_targets

    input_channels = int(prepared["features"].shape[1])
    ranker_class = (
        CFRContextRegretNetwork
        if args.condition_on_solver_context
        else SupportActionRanker
    )
    ranker = ranker_class(
        cfg,
        input_channels=input_channels,
        hidden_channels=args.hidden_channels,
        blocks=args.blocks,
    ).to(args.device)
    optimizer = torch.optim.AdamW(
        ranker.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    baseline = _evaluate(
        ranker,
        prepared,
        arrays,
        validation_rows,
        device=args.device,
        batch_size=args.batch_size,
        target_scale=target_scale,
        pairwise_coefficient=args.pairwise_coefficient,
        center_regression=center_regression,
        condition_on_solver_context=args.condition_on_solver_context,
        sign_coefficient=args.sign_coefficient,
        regret_policy_coefficient=args.regret_policy_coefficient,
        regret_policy_temperature=args.regret_policy_temperature,
        use_base_scores=not args.condition_on_solver_context,
        use_zero_scores=args.condition_on_solver_context,
    )
    best_accuracy = -1.0
    best_loss = float("inf")
    best_regret_update_kl = float("inf")
    best_state = None
    best_metrics = None
    with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(training_rows)
            ranker.train()
            for start in range(0, len(training_rows), args.batch_size):
                rows = training_rows[start : start + args.batch_size]
                (
                    features,
                    actions,
                    probabilities,
                    mask,
                    targets,
                    weights,
                    solver_strategy,
                    iteration_fraction,
                    preupdate_cumulative_regrets,
                ) = _batch(prepared, arrays, rows, args.device, target_scale)
                scores = _model_scores(
                    ranker,
                    features,
                    actions,
                    probabilities,
                    mask,
                    solver_strategy,
                    iteration_fraction,
                    preupdate_cumulative_regrets,
                    condition_on_solver_context=args.condition_on_solver_context,
                )
                loss, _stats = cfr_advantage_loss(
                    scores,
                    targets,
                    mask,
                    weights,
                    pairwise_coefficient=args.pairwise_coefficient,
                    center_regression=center_regression,
                    sign_coefficient=args.sign_coefficient,
                    regret_policy_coefficient=args.regret_policy_coefficient,
                    regret_policy_temperature=args.regret_policy_temperature,
                    preupdate_cumulative_regrets=preupdate_cumulative_regrets,
                )
                loss = loss + args.score_l2 * (
                    scores.square() * mask
                ).sum() / mask.sum().clamp_min(1)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("non-finite CFR training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    ranker.parameters(), 10.0
                )
                if not bool(torch.isfinite(gradient_norm)):
                    raise FloatingPointError("non-finite CFR training gradient")
                optimizer.step()
            training = _evaluate(
                ranker,
                prepared,
                arrays,
                training_rows,
                device=args.device,
                batch_size=args.batch_size,
                target_scale=target_scale,
                pairwise_coefficient=args.pairwise_coefficient,
                center_regression=center_regression,
                condition_on_solver_context=args.condition_on_solver_context,
                sign_coefficient=args.sign_coefficient,
                regret_policy_coefficient=args.regret_policy_coefficient,
                regret_policy_temperature=args.regret_policy_temperature,
            )
            validation = _evaluate(
                ranker,
                prepared,
                arrays,
                validation_rows,
                device=args.device,
                batch_size=args.batch_size,
                target_scale=target_scale,
                pairwise_coefficient=args.pairwise_coefficient,
                center_regression=center_regression,
                condition_on_solver_context=args.condition_on_solver_context,
                sign_coefficient=args.sign_coefficient,
                regret_policy_coefficient=args.regret_policy_coefficient,
                regret_policy_temperature=args.regret_policy_temperature,
            )
            record = {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in training.items()},
                **{f"validation_{key}": value for key, value in validation.items()},
            }
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            accuracy = validation["pair_accuracy"]
            if args.selection_metric == "pair_accuracy":
                improved = accuracy > best_accuracy or (
                    np.isclose(accuracy, best_accuracy)
                    and validation["loss"] < best_loss
                )
            elif args.selection_metric == "regret_update_kl":
                improved = (
                    validation["regret_update_kl"] < best_regret_update_kl
                )
            else:
                improved = validation["loss"] < best_loss
            if improved:
                best_accuracy = accuracy
                best_loss = validation["loss"]
                best_regret_update_kl = validation.get(
                    "regret_update_kl", float("inf")
                )
                best_state = copy.deepcopy(ranker.state_dict())
                best_metrics = validation
    assert best_state is not None and best_metrics is not None
    ranker.load_state_dict(best_state)
    uncalibrated_metrics = best_metrics
    regret_policy_blend = 1.0
    blend_calibration = []
    regret_policy_metric = (
        "regret_update_kl"
        if args.condition_on_solver_context
        else "regret_matching_kl"
    )
    if args.target == "instantaneous_regrets":
        for blend in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
            metrics = _evaluate(
                ranker,
                prepared,
                arrays,
                training_rows,
                device=args.device,
                batch_size=args.batch_size,
                target_scale=target_scale,
                pairwise_coefficient=args.pairwise_coefficient,
                center_regression=center_regression,
                condition_on_solver_context=args.condition_on_solver_context,
                sign_coefficient=args.sign_coefficient,
                regret_policy_coefficient=args.regret_policy_coefficient,
                regret_policy_temperature=args.regret_policy_temperature,
                regret_policy_blend=blend,
            )
            blend_calibration.append(
                {
                    "blend": blend,
                    f"training_{regret_policy_metric}": metrics[regret_policy_metric],
                }
            )
        regret_policy_blend = min(
            blend_calibration,
            key=lambda record: record[f"training_{regret_policy_metric}"],
        )["blend"]
        best_metrics = _evaluate(
            ranker,
            prepared,
            arrays,
            validation_rows,
            device=args.device,
            batch_size=args.batch_size,
            target_scale=target_scale,
            pairwise_coefficient=args.pairwise_coefficient,
            center_regression=center_regression,
            condition_on_solver_context=args.condition_on_solver_context,
            sign_coefficient=args.sign_coefficient,
            regret_policy_coefficient=args.regret_policy_coefficient,
            regret_policy_temperature=args.regret_policy_temperature,
            regret_policy_blend=regret_policy_blend,
        )
    validation_by_iteration = {}
    if args.condition_on_solver_context:
        validation_fractions = np.asarray(
            arrays["solver_iteration_fractions"][validation_rows]
        )
        first_iteration = float(np.min(validation_fractions))
        iteration_scopes = (
            ("iteration_1", 0.0, first_iteration + 1.0e-7),
            ("q1", 0.0, 0.25),
            ("q2", 0.25, 0.5),
            ("q3", 0.5, 0.75),
            ("q4", 0.75, 1.0),
        )
        for label, lower, upper in iteration_scopes:
            in_scope = (validation_fractions > lower) & (
                validation_fractions <= upper
            )
            scoped_rows = validation_rows[in_scope]
            if not len(scoped_rows):
                continue
            scope_common = {
                "device": args.device,
                "batch_size": args.batch_size,
                "target_scale": target_scale,
                "pairwise_coefficient": args.pairwise_coefficient,
                "center_regression": center_regression,
                "condition_on_solver_context": True,
                "sign_coefficient": args.sign_coefficient,
                "regret_policy_coefficient": args.regret_policy_coefficient,
                "regret_policy_temperature": args.regret_policy_temperature,
            }
            scope_baseline = _evaluate(
                ranker,
                prepared,
                arrays,
                scoped_rows,
                **scope_common,
                use_zero_scores=True,
            )
            scope_model = _evaluate(
                ranker,
                prepared,
                arrays,
                scoped_rows,
                **scope_common,
                regret_policy_blend=regret_policy_blend,
            )
            validation_by_iteration[label] = {
                "fraction_range": [lower, upper],
                "rows": int(len(scoped_rows)),
                "baseline_regret_update_kl": scope_baseline[
                    "regret_update_kl"
                ],
                "model": scope_model,
            }
    accepted = (
        best_metrics["pair_accuracy"] >= args.min_pair_accuracy
        and best_metrics["pair_accuracy"]
        >= baseline["pair_accuracy"] + args.min_pair_accuracy_gain
    )
    if args.target == "instantaneous_regrets":
        accepted = (
            accepted
            and best_metrics["balanced_sign_accuracy"]
            >= args.min_balanced_sign_accuracy
            and best_metrics[regret_policy_metric]
            <= baseline[regret_policy_metric]
            - args.min_regret_matching_kl_gain
        )
    checkpoint = {
        "format": (
            "rnad-v4-cfr-context-regret-v2"
            if args.condition_on_solver_context
            else "rnad-v4-cfr-advantage-v1"
        ),
        "status": (
            "development_heldout"
            if accepted and args.condition_on_solver_context
            else ("heldout_calibrated" if accepted else "rejected")
        ),
        "ranker": ranker.state_dict(),
        "network_kwargs": {
            "input_channels": input_channels,
            "hidden_channels": args.hidden_channels,
            "blocks": args.blocks,
        },
        "backbone_checkpoint": str(Path(args.backbone_checkpoint).resolve()),
        "target_scale": target_scale,
        "target": args.target,
        "information_role": args.information_role,
        "iteration_scope": args.iteration_scope,
        "instantaneous_regret_target": cache_manifest[
            "instantaneous_regret_target"
        ],
        "instantaneous_regret_schema": cache_manifest[
            "instantaneous_regret_schema"
        ],
        "condition_on_solver_context": args.condition_on_solver_context,
        "center_regression": center_regression,
        "selection_metric": args.selection_metric,
        "sign_coefficient": args.sign_coefficient,
        "regret_policy_coefficient": args.regret_policy_coefficient,
        "regret_policy_temperature": args.regret_policy_temperature,
        "regret_policy_blend": regret_policy_blend,
        "regret_policy_metric": regret_policy_metric,
        "blend_calibration": blend_calibration,
        "validation_by_iteration": validation_by_iteration,
        "uncalibrated_validation_metrics": uncalibrated_metrics,
        "eagerness_alpha": eagerness_alpha,
        "baseline_metrics": baseline,
        "validation_metrics": best_metrics,
    }
    checkpoint_name = "best.pt" if accepted else "rejected.pt"
    torch.save(checkpoint, output_dir / checkpoint_name)
    summary = {
        "format": checkpoint["format"],
        "accepted": accepted,
        "checkpoint": str((output_dir / checkpoint_name).resolve()),
        "datasets": [str(path) for path in dataset_paths],
        "backbone_checkpoint": checkpoint["backbone_checkpoint"],
        "feature_cache": str(cache_dir),
        "feature_cache_format": cache_manifest["format"],
        "rows": len(arrays["actions"]),
        "training_rows": len(training_rows),
        "validation_rows": len(validation_rows),
        "target_scale": target_scale,
        "target": args.target,
        "information_role": args.information_role,
        "iteration_scope": args.iteration_scope,
        "instantaneous_regret_target": checkpoint[
            "instantaneous_regret_target"
        ],
        "instantaneous_regret_schema": checkpoint[
            "instantaneous_regret_schema"
        ],
        "condition_on_solver_context": args.condition_on_solver_context,
        "baseline": baseline,
        "validation": best_metrics,
        "uncalibrated_validation": uncalibrated_metrics,
        "regret_policy_blend": regret_policy_blend,
        "regret_policy_metric": regret_policy_metric,
        "blend_calibration": blend_calibration,
        "validation_by_iteration": validation_by_iteration,
        "seed": args.seed,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
