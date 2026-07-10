"""Filter leaky search-label datasets by agreement with a fog-of-war policy.

The intent is to keep only full-information search labels that are also
plausible under the current belief-state policy.  A row is retained when the
search teacher's top action appears in the policy's legal top-N actions for the
same observation and legal mask.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.rllib_mask import make_action_mask_model_obs, register_action_mask_model
from scripts.eval_rllib_policy import make_env_creator


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def policy_topk_batch(algo, obs: np.ndarray, masks: np.ndarray, *, top_n: int, batch_size: int) -> np.ndarray:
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
            logits_np = logits.detach().cpu().numpy().astype(np.float32)
            mask_np = masks[start:end]
            batch_actions = np.full((end - start, top_n), -1, dtype=np.int64)
            for i in range(end - start):
                legal = np.flatnonzero(mask_np[i] > 0.0)
                if len(legal) == 0:
                    continue
                order = legal[np.argsort(logits_np[i, legal])[::-1]][:top_n]
                batch_actions[i, : len(order)] = order.astype(np.int64)
            rows.append(batch_actions)
    return np.concatenate(rows, axis=0) if rows else np.zeros((0, top_n), dtype=np.int64)


def filter_dataset(data: np.lib.npyio.NpzFile, keep: np.ndarray) -> dict[str, np.ndarray]:
    n = len(keep)
    out = {}
    for key in data.files:
        value = data[key]
        if value.shape[:1] == (n,):
            out[key] = value[keep]
        else:
            out[key] = value
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter leaky search labels by fog-policy top-N agreement")
    parser.add_argument("--config", default="configs/junqi_full_belief_v3.yaml")
    parser.add_argument("--checkpoint", required=True, help="fog-of-war policy checkpoint")
    parser.add_argument("--dataset", required=True, help="input .npz search-label dataset")
    parser.add_argument("--policy-top-n", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    try:
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
        from ray.tune.registry import register_env
    except ImportError as exc:
        raise SystemExit("ray[rllib] is not installed. Run: pip install 'ray[rllib]'") from exc

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    register_action_mask_model()
    register_env("junqi_rllib", make_env_creator(game_cfg, action_mask=True))
    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=1)
    algo = Algorithm.from_checkpoint(str(Path(args.checkpoint).resolve()))

    try:
        data = np.load(args.dataset, allow_pickle=False)
        obs = data["obs"].astype(np.float32)
        masks = data["action_mask"].astype(np.float32)
        search_top = data["topk_actions"].astype(np.int64)[:, 0]
        policy_top = policy_topk_batch(algo, obs, masks, top_n=args.policy_top_n, batch_size=args.batch_size)
        keep = np.any(policy_top == search_top[:, None], axis=1)
        filtered = filter_dataset(data, keep)
        filtered["policy_filter_checkpoint"] = np.asarray(args.checkpoint)
        filtered["policy_filter_top_n"] = np.asarray(args.policy_top_n, dtype=np.int32)
        filtered["policy_filter_kept"] = np.asarray(int(keep.sum()), dtype=np.int32)
        filtered["policy_filter_total"] = np.asarray(int(len(keep)), dtype=np.int32)

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **filtered)
        kept = int(keep.sum())
        total = int(len(keep))
        rate = kept / total if total else 0.0
        print(
            f"saved={out} kept={kept}/{total} keep_rate={rate:.3f} "
            f"policy_top_n={args.policy_top_n}",
            flush=True,
        )
    finally:
        algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
