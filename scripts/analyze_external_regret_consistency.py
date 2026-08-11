"""Measure whether local CFR iterations admit a static regret target."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, ".")

from junqi.train.cfr_advantage import (
    audit_external_regret_dataset,
    resolve_cfr_dataset_paths,
)


def _strategy_from_rows(actions, top_actions, top_scores):
    strategy = np.zeros_like(actions, dtype=np.float64)
    for row in range(len(actions)):
        for column in np.flatnonzero(top_actions[row] >= 0):
            matches = np.flatnonzero(actions[row] == top_actions[row, column])
            if len(matches) != 1:
                raise ValueError("CFR strategy action does not match its candidates")
            strategy[row, matches[0]] = np.exp(top_scores[row, column])
    return strategy


def _regret_policy(regrets, valid):
    positive = np.maximum(regrets, 0.0) * valid
    totals = positive.sum(axis=1, keepdims=True)
    uniform = valid / valid.sum(axis=1, keepdims=True).clip(min=1)
    return np.where(totals > 1.0e-12, positive / totals.clip(min=1.0e-12), uniform)


def _evaluate_static_group_oracle(groups, arrays, selected):
    selected_set = set(np.flatnonzero(selected).tolist())
    row_weight_total = 0.0
    pair_weight_total = 0.0
    pair_correct_total = 0.0
    top1_correct_total = 0.0
    kl_total = 0.0
    positive_total = positive_correct = 0
    negative_total = negative_correct = 0
    evaluated_rows = 0
    repeated_rows = 0
    repeated_groups = 0
    sign_flip_actions = 0
    variable_sign_actions = 0
    rows_per_group = []

    for indices in groups.values():
        scoped = np.asarray(
            [index for index in indices if index in selected_set], dtype=np.int64
        )
        if len(scoped) == 0:
            continue
        rows_per_group.append(len(scoped))
        if len(scoped) >= 2:
            repeated_groups += 1
            repeated_rows += len(scoped)
        valid = arrays["valid"][scoped]
        if not bool(np.all(valid == valid[0])):
            raise ValueError("one information-state group changed candidate support")
        weights = arrays["weights"][scoped]
        targets = arrays["targets"][scoped]
        group_target = np.zeros(targets.shape[1], dtype=np.float64)
        for column in np.flatnonzero(valid[0]):
            group_target[column] = np.average(
                targets[:, column], weights=weights
            )
            signs = np.sign(targets[:, column])
            nonzero = signs[signs != 0]
            if len(nonzero) >= 2:
                variable_sign_actions += 1
                sign_flip_actions += int(nonzero.min() < 0 < nonzero.max())

        target_policy = _regret_policy(targets, valid)
        predicted_policy = _regret_policy(
            np.broadcast_to(group_target, targets.shape), valid
        )
        row_kl = (
            target_policy
            * (
                np.log(np.maximum(target_policy, 1.0e-12))
                - np.log(np.maximum(predicted_policy, 1.0e-12))
            )
        ).sum(axis=1)
        kl_total += float(weights @ row_kl)
        row_weight_total += float(weights.sum())

        for local_row, row in enumerate(scoped):
            mask = valid[local_row]
            target = targets[local_row]
            target_margin = target[:, None] - target[None, :]
            ordered = mask[:, None] & mask[None, :] & (target_margin > 1.0e-6)
            pair_weights = np.maximum(target_margin, 0.0) * ordered
            pair_sum = float(pair_weights.sum())
            if pair_sum > 0.0:
                predicted_margin = group_target[:, None] - group_target[None, :]
                pair_accuracy = float(
                    (pair_weights * (predicted_margin > 0.0)).sum() / pair_sum
                )
                pair_correct_total += float(weights[local_row]) * pair_accuracy
                pair_weight_total += float(weights[local_row])
            top1_correct_total += float(weights[local_row]) * float(
                np.argmax(np.where(mask, group_target, -np.inf))
                == np.argmax(np.where(mask, target, -np.inf))
            )
            positive = mask & (target > 1.0e-6)
            negative = mask & (target < -1.0e-6)
            positive_total += int(positive.sum())
            negative_total += int(negative.sum())
            positive_correct += int(((group_target > 0.0) & positive).sum())
            negative_correct += int(((group_target < 0.0) & negative).sum())
        evaluated_rows += len(scoped)

    positive_accuracy = positive_correct / max(positive_total, 1)
    negative_accuracy = negative_correct / max(negative_total, 1)
    return {
        "rows": evaluated_rows,
        "groups": len(rows_per_group),
        "repeated_groups": repeated_groups,
        "repeated_rows": repeated_rows,
        "mean_rows_per_group": float(np.mean(rows_per_group)),
        "max_rows_per_group": int(max(rows_per_group)),
        "pair_accuracy_upper_bound": pair_correct_total / max(pair_weight_total, 1.0e-12),
        "top1_accuracy_upper_bound": top1_correct_total / max(row_weight_total, 1.0e-12),
        "positive_sign_accuracy_upper_bound": positive_accuracy,
        "negative_sign_accuracy_upper_bound": negative_accuracy,
        "balanced_sign_accuracy_upper_bound": 0.5
        * (positive_accuracy + negative_accuracy),
        "regret_matching_kl_lower_bound": kl_total / max(row_weight_total, 1.0e-12),
        "sign_flip_fraction": sign_flip_actions / max(variable_sign_actions, 1),
        "variable_sign_actions": variable_sign_actions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze external regret consistency")
    parser.add_argument("--dataset", required=True, nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    paths = resolve_cfr_dataset_paths(args.dataset)

    chunks = defaultdict(list)
    groups: dict[tuple, list[int]] = defaultdict(list)
    cursor = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            audit_external_regret_dataset(data)
            observations = np.asarray(data["obs"], dtype=np.float32)
            actions = np.asarray(data["cfr_actions"], dtype=np.int64)
            top_actions = np.asarray(data["topk_actions"], dtype=np.int64)
            top_scores = np.asarray(data["topk_scores"], dtype=np.float64)
            count = len(actions)
            for row in range(count):
                digest = hashlib.blake2b(
                    np.ascontiguousarray(observations[row]).view(np.uint8),
                    digest_size=16,
                ).digest()
                key = (
                    int(data["game_id"][row]),
                    int(data["source_move_id"][row]),
                    int(data["player"][row]),
                    int(data["cfr_player_role"][row]),
                    int(data["cfr_depth"][row]),
                    digest,
                    actions[row].tobytes(),
                )
                groups[key].append(cursor + row)
            chunks["targets"].append(
                np.asarray(data["cfr_instantaneous_regrets"], dtype=np.float64)
            )
            chunks["actions"].append(actions)
            chunks["strategy"].append(
                _strategy_from_rows(actions, top_actions, top_scores)
            )
            for source, destination, dtype in (
                ("sample_weight", "weights", np.float64),
                ("cfr_iteration", "iterations", np.int16),
                ("cfr_player_role", "roles", np.int8),
            ):
                chunks[destination].append(np.asarray(data[source], dtype=dtype))
            cursor += count

    arrays = {key: np.concatenate(values) for key, values in chunks.items()}
    arrays["valid"] = arrays["actions"] >= 0
    phases = {
        "all": np.ones(cursor, dtype=bool),
        "early_1_16": arrays["iterations"] <= 16,
        "middle_17_48": (arrays["iterations"] >= 17)
        & (arrays["iterations"] <= 48),
        "late_49_64": arrays["iterations"] >= 49,
    }
    scopes = {}
    for phase_name, phase_rows in phases.items():
        scopes[phase_name] = {
            "all_roles": _evaluate_static_group_oracle(groups, arrays, phase_rows),
            "root": _evaluate_static_group_oracle(
                groups, arrays, phase_rows & (arrays["roles"] == 0)
            ),
            "response": _evaluate_static_group_oracle(
                groups, arrays, phase_rows & (arrays["roles"] == 1)
            ),
        }

    report = {
        "format": "external-regret-consistency-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": [str(path) for path in paths],
        "rows": cursor,
        "information_state_groups": len(groups),
        "scopes": scopes,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
