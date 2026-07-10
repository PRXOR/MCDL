"""Offline KL/agreement diagnostics between two RLlib action-mask policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.rllib_mask import make_action_mask_model_obs, register_action_mask_model
from scripts.eval_rllib_policy import make_env_creator


MASK_LOGIT_MIN = -1.0e9


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def masked_log_probs(logits: np.ndarray, masks: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    temp = max(float(temperature), 1.0e-6)
    scaled = logits.astype(np.float64) / temp
    masked = np.where(masks > 0.0, scaled, MASK_LOGIT_MIN)
    max_logits = np.max(masked, axis=1, keepdims=True)
    shifted = masked - max_logits
    exp = np.exp(shifted) * (masks > 0.0)
    denom = np.sum(exp, axis=1, keepdims=True)
    probs = np.divide(exp, denom, out=np.zeros_like(exp), where=denom > 0.0)
    return np.log(np.clip(probs, 1.0e-12, 1.0))


def topk_actions(logits: np.ndarray, masks: np.ndarray, *, k: int) -> np.ndarray:
    k = max(int(k), 1)
    out = np.full((len(logits), k), -1, dtype=np.int64)
    for row, (row_logits, row_mask) in enumerate(zip(logits, masks)):
        legal = np.flatnonzero(row_mask > 0.0)
        if len(legal) == 0:
            continue
        order = legal[np.argsort(row_logits[legal])[::-1]][:k]
        out[row, : len(order)] = order.astype(np.int64)
    return out


def policy_kl_stats(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    masks: np.ndarray,
    *,
    temperature: float = 1.0,
    top_k: int = 5,
    actions: np.ndarray | None = None,
) -> dict[str, float]:
    legal_rows = np.sum(masks > 0.0, axis=1) > 0
    if not np.any(legal_rows):
        raise ValueError("no rows with legal actions")
    t_logits = teacher_logits[legal_rows]
    s_logits = student_logits[legal_rows]
    legal_masks = masks[legal_rows]

    t_logp = masked_log_probs(t_logits, legal_masks, temperature=temperature)
    s_logp = masked_log_probs(s_logits, legal_masks, temperature=temperature)
    t_probs = np.exp(t_logp)
    s_probs = np.exp(s_logp)
    mix_probs = 0.5 * (t_probs + s_probs)
    mix_logp = np.log(np.clip(mix_probs, 1.0e-12, 1.0))

    kl_teacher_student = np.sum(t_probs * (t_logp - s_logp), axis=1)
    kl_student_teacher = np.sum(s_probs * (s_logp - t_logp), axis=1)
    js = 0.5 * np.sum(t_probs * (t_logp - mix_logp), axis=1) + 0.5 * np.sum(
        s_probs * (s_logp - mix_logp),
        axis=1,
    )

    t_top = topk_actions(t_logits, legal_masks, k=max(top_k, 1))
    s_top = topk_actions(s_logits, legal_masks, k=max(top_k, 1))
    teacher_top1 = t_top[:, 0]
    student_top1 = s_top[:, 0]

    stats: dict[str, float] = {
        "rows": float(len(t_logits)),
        "temperature": float(temperature),
        "kl_teacher_student": float(np.mean(kl_teacher_student)),
        "kl_student_teacher": float(np.mean(kl_student_teacher)),
        "js_divergence": float(np.mean(js)),
        "teacher_entropy": float(np.mean(-np.sum(t_probs * t_logp, axis=1))),
        "student_entropy": float(np.mean(-np.sum(s_probs * s_logp, axis=1))),
        "top1_agreement": float(np.mean(teacher_top1 == student_top1)),
        f"teacher_top1_in_student_top{top_k}": float(np.mean(np.any(s_top == teacher_top1[:, None], axis=1))),
        f"student_top1_in_teacher_top{top_k}": float(np.mean(np.any(t_top == student_top1[:, None], axis=1))),
    }

    if actions is not None:
        label_actions = actions[legal_rows].astype(np.int64)
        valid = (label_actions >= 0) & (label_actions < s_logp.shape[1])
        valid &= legal_masks[np.arange(len(label_actions)), np.clip(label_actions, 0, s_logp.shape[1] - 1)] > 0.0
        if np.any(valid):
            idx = np.arange(len(label_actions))[valid]
            stats["label_rows"] = float(len(idx))
            stats["teacher_label_nll"] = float(np.mean(-t_logp[idx, label_actions[valid]]))
            stats["student_label_nll"] = float(np.mean(-s_logp[idx, label_actions[valid]]))
            stats["teacher_label_probability"] = float(np.mean(t_probs[idx, label_actions[valid]]))
            stats["student_label_probability"] = float(np.mean(s_probs[idx, label_actions[valid]]))
            stats["teacher_label_top1"] = float(np.mean(teacher_top1[valid] == label_actions[valid]))
            stats["student_label_top1"] = float(np.mean(student_top1[valid] == label_actions[valid]))
            stats[f"teacher_label_top{top_k}"] = float(
                np.mean(np.any(t_top[valid] == label_actions[valid, None], axis=1))
            )
            stats[f"student_label_top{top_k}"] = float(
                np.mean(np.any(s_top[valid] == label_actions[valid, None], axis=1))
            )
    return stats


def policy_logits_batch(algo, obs: np.ndarray, masks: np.ndarray, *, batch_size: int) -> np.ndarray:
    policy = algo.get_policy()
    model = policy.model
    model.eval()
    rows: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(obs), batch_size):
            end = min(start + batch_size, len(obs))
            obs_t = torch.as_tensor(obs[start:end], dtype=torch.float32, device=policy.device)
            mask_t = torch.as_tensor(masks[start:end], dtype=torch.float32, device=policy.device)
            model_obs = make_action_mask_model_obs(model, obs_t, mask_t)
            logits, _ = model({"obs": model_obs}, [], None)
            rows.append(logits.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(rows, axis=0) if rows else np.zeros((0, masks.shape[1]), dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose KL/agreement between two RLlib action-mask checkpoints")
    parser.add_argument("--config", default="configs/junqi_full_belief_v3.yaml")
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--student-checkpoint", required=True)
    parser.add_argument("--dataset", required=True, help=".npz containing obs and action_mask arrays")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-rows", type=int, default=0, help="0 uses all rows")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    try:
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
        from ray.tune.registry import register_env
    except ImportError as exc:
        raise SystemExit("ray[rllib] is not installed. Run: pip install 'ray[rllib]'") from exc

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    data = np.load(args.dataset, allow_pickle=False)
    obs = data["obs"].astype(np.float32)
    masks = data["action_mask"].astype(np.float32)
    if args.max_rows > 0:
        obs = obs[: args.max_rows]
        masks = masks[: args.max_rows]
    actions = data["action"].astype(np.int64)[: len(obs)] if "action" in data.files else None

    register_action_mask_model()
    register_env("junqi_rllib", make_env_creator(game_cfg, action_mask=True))
    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=1)
    teacher = Algorithm.from_checkpoint(str(Path(args.teacher_checkpoint).resolve()))
    student = Algorithm.from_checkpoint(str(Path(args.student_checkpoint).resolve()))
    try:
        teacher_logits = policy_logits_batch(teacher, obs, masks, batch_size=args.batch_size)
        student_logits = policy_logits_batch(student, obs, masks, batch_size=args.batch_size)
        stats = policy_kl_stats(
            teacher_logits,
            student_logits,
            masks,
            temperature=args.temperature,
            top_k=args.top_k,
            actions=actions,
        )
        stats["teacher_checkpoint"] = str(Path(args.teacher_checkpoint).resolve())
        stats["student_checkpoint"] = str(Path(args.student_checkpoint).resolve())
        stats["dataset"] = str(Path(args.dataset).resolve())
        for key in sorted(stats):
            print(f"{key}={stats[key]}", flush=True)
        if args.out_json:
            out = Path(args.out_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")
    finally:
        teacher.stop()
        student.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
