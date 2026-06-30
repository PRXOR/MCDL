"""Behavior cloning warm-start from oracle teacher datasets.

This trains the same RLlib action-mask model used by PPO and saves a normal
RLlib checkpoint, so it can be evaluated with ``eval_rllib_policy.py`` or used
as ``train_rllib_ppo.py --init-checkpoint``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.train.rllib_mask import register_action_mask_model
from junqi.train.train import resolve_device, set_seed
from scripts.train_rllib_ppo import _configure_ppo, make_env_creator


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_ppo_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        learning_rate=args.learning_rate,
        gamma=1.0,
        entropy_coeff=0.0,
        train_batch_size=args.batch_size,
        minibatch_size=args.batch_size,
        num_epochs=1,
        action_mask=True,
        masked_cnn=args.masked_cnn,
        masked_transformer=args.masked_transformer,
        masked_residual_mlp=args.masked_residual_mlp,
        fcnet_hiddens=args.fcnet_hiddens,
        fcnet_activation=args.fcnet_activation,
        cnn_channels=args.cnn_channels,
        cnn_hidden=args.cnn_hidden,
        transformer_hidden=args.transformer_hidden,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        transformer_ff_hidden=args.transformer_ff_hidden,
        transformer_dropout=args.transformer_dropout,
        residual_hidden=args.residual_hidden,
        residual_blocks=args.residual_blocks,
        residual_dropout=args.residual_dropout,
        device=args.device,
    )


def batch_iter(n: int, batch_size: int, rng: np.random.Generator):
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def main() -> None:
    parser = argparse.ArgumentParser(description="Oracle BC warm-start for RLlib action-mask PPO")
    parser.add_argument("--config", default="configs/junqi_full.yaml")
    parser.add_argument("--dataset", required=True, nargs="+", help="one or more .npz datasets")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--target-temperature", type=float, default=100.0)
    parser.add_argument("--leaky-weight", type=float, default=0.2)
    parser.add_argument("--hard-target", action="store_true", help="train only against oracle best action instead of top-k soft targets")
    parser.add_argument("--init-checkpoint", default=None, help="optional RLlib checkpoint to fine-tune with BC")
    parser.add_argument("--fcnet-hiddens", type=int, nargs="*", default=[512, 512, 256])
    parser.add_argument("--fcnet-activation", default="relu")
    parser.add_argument("--masked-cnn", action="store_true")
    parser.add_argument("--masked-transformer", action="store_true")
    parser.add_argument("--masked-residual-mlp", action="store_true")
    parser.add_argument("--cnn-channels", type=int, default=64)
    parser.add_argument("--cnn-hidden", type=int, default=128)
    parser.add_argument("--transformer-hidden", type=int, default=128)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-ff-hidden", type=int, default=512)
    parser.add_argument("--transformer-dropout", type=float, default=0.0)
    parser.add_argument("--residual-hidden", type=int, default=1024)
    parser.add_argument("--residual-blocks", type=int, default=4)
    parser.add_argument("--residual-dropout", type=float, default=0.0)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="runs/oracle_bc")
    parser.add_argument("--checkpoint-every", type=int, default=0)
    args = parser.parse_args()

    try:
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
        from ray.tune.registry import register_env
    except ImportError as exc:
        raise SystemExit("ray[rllib] is not installed. Run: pip install 'ray[rllib]'") from exc

    cfg_dict = load_config(args.config)
    game_cfg = game_config_from_dict(cfg_dict.get("game", {}))
    device = resolve_device(args.device)
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    datasets = [np.load(path) for path in args.dataset]
    obs = np.concatenate([data["obs"].astype(np.float32) for data in datasets], axis=0)
    action_mask = np.concatenate([data["action_mask"].astype(np.float32) for data in datasets], axis=0)
    actions = np.concatenate([data["action"].astype(np.int64) for data in datasets], axis=0)
    topk_actions = np.concatenate([data["topk_actions"].astype(np.int64) for data in datasets], axis=0)
    topk_scores = np.concatenate([data["topk_scores"].astype(np.float32) for data in datasets], axis=0)
    leaky = np.concatenate([data["leaky"].astype(bool) for data in datasets], axis=0)
    if len(obs) == 0:
        raise SystemExit("empty dataset")

    # Keep this identical to train/eval scripts so saved checkpoints can be
    # loaded by Algorithm.from_checkpoint after those scripts register the env.
    env_name = "junqi_rllib"
    env_config = {
        "opponent": "heuristic",
        "seed": args.seed,
        "alternate_player": True,
        "height": game_cfg.height,
        "width": game_cfg.width,
    }
    register_action_mask_model()
    register_env(env_name, make_env_creator(game_cfg, "heuristic", args.seed, action_mask=True))
    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = _configure_ppo(make_ppo_args(args), env_name, env_config)
    build_algo = getattr(config, "build_algo", None)
    algo: Algorithm = build_algo() if build_algo is not None else config.build()
    if args.init_checkpoint:
        init_path = str(Path(args.init_checkpoint).resolve())
        src_algo = Algorithm.from_checkpoint(init_path)
        try:
            algo.set_weights(src_algo.get_weights())
            print(f"[init] weights <- {init_path}", flush=True)
        finally:
            src_algo.stop()
    try:
        policy = algo.get_policy()
        model = policy.model
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

        n = len(obs)
        print(
            f"[bc] datasets={len(args.dataset)} samples={n} leak_rate={float(leaky.mean()):.3f} "
            f"epochs={args.epochs} device={device} out={out_dir}",
            flush=True,
        )
        for epoch in range(1, args.epochs + 1):
            total_loss = 0.0
            total_weight = 0.0
            correct = 0
            for idx in batch_iter(n, args.batch_size, rng):
                obs_t = torch.as_tensor(obs[idx], dtype=torch.float32, device=policy.device)
                mask_t = torch.as_tensor(action_mask[idx], dtype=torch.float32, device=policy.device)
                action_t = torch.as_tensor(actions[idx], dtype=torch.long, device=policy.device)
                weights = np.where(leaky[idx], args.leaky_weight, 1.0).astype(np.float32)
                weight_t = torch.as_tensor(weights, dtype=torch.float32, device=policy.device)

                input_dict = {"obs": {"obs": obs_t, "action_mask": mask_t}}
                logits, _ = model(input_dict, [], None)
                log_probs = torch.log_softmax(logits, dim=-1)

                if args.hard_target:
                    loss_per = torch.nn.functional.cross_entropy(logits, action_t, reduction="none")
                else:
                    topa = torch.as_tensor(topk_actions[idx], dtype=torch.long, device=policy.device)
                    tops = torch.as_tensor(topk_scores[idx], dtype=torch.float32, device=policy.device)
                    valid = topa >= 0
                    safe_topa = torch.clamp(topa, min=0)
                    target_logits = tops / max(args.target_temperature, 1e-6)
                    target_logits = target_logits.masked_fill(~valid, -1e9)
                    target = torch.softmax(target_logits, dim=-1)
                    chosen_log_probs = torch.gather(log_probs, 1, safe_topa)
                    loss_per = -(target * chosen_log_probs * valid.float()).sum(dim=1)
                loss = (loss_per * weight_t).sum() / torch.clamp(weight_t.sum(), min=1.0)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()

                with torch.no_grad():
                    pred = torch.argmax(logits, dim=1)
                    correct += int((pred == action_t).sum().item())
                total_loss += float(loss.item()) * float(weight_t.sum().item())
                total_weight += float(weight_t.sum().item())

            print(
                f"[bc:{epoch}/{args.epochs}] loss={total_loss / max(total_weight, 1.0):.4f} "
                f"top1_acc={correct / n:.3f}",
                flush=True,
            )
            if args.checkpoint_every and epoch % args.checkpoint_every == 0:
                ckpt = algo.save(str(out_dir / f"checkpoint_{epoch}"))
                ckpt_path = getattr(ckpt, "checkpoint", ckpt)
                print(f"  [checkpoint@{epoch}] {ckpt_path}", flush=True)

        checkpoint = algo.save(str(out_dir))
        checkpoint_path = getattr(checkpoint, "checkpoint", checkpoint)
        with open(out_dir / "bc_config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(vars(args), f, allow_unicode=True)
        print(f"[saved] {checkpoint_path}", flush=True)
    finally:
        algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
