"""Audit R-NaD leaf values on independent game-grouped trajectory data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from junqi.agents.deployment_policy import eagerness_ratio
from junqi.game import encoding
from junqi.game.config import game_config_from_dict
from junqi.train.rnad_learner import load_rnad_network_checkpoint
from junqi.train.value_calibration import (
    crossfit_linear_value_calibration,
    value_regression_metrics,
)


def _canonical_observations(data, cfg, *, eagerness_alpha: float) -> np.ndarray:
    observations = np.asarray(data["obs"], dtype=np.float32)
    players = np.asarray(data["player"], dtype=np.int64)
    canonical = np.empty_like(observations)
    progress_plane = encoding.no_combat_progress_plane(cfg)
    for row in range(len(observations)):
        observation = observations[row].copy()
        if cfg.belief_version >= 4:
            planes = observation.reshape(encoding.obs_shape(cfg))
            ratio = float(planes[progress_plane, 0, 0])
            planes[progress_plane] = eagerness_ratio(
                ratio, eagerness_alpha
            )
        canonical[row] = encoding.canonicalize_observation(
            observation, cfg, int(players[row])
        )
    return canonical


@torch.no_grad()
def _predict(network, observations, *, device: str, batch_size: int) -> np.ndarray:
    predictions = []
    network.eval()
    for start in range(0, len(observations), batch_size):
        batch = torch.as_tensor(
            observations[start : start + batch_size], device=device
        )
        predictions.append(network(batch).value.detach().cpu().numpy())
    return np.concatenate(predictions).astype(np.float64)


def _targets(data) -> np.ndarray:
    winners = np.asarray(data["winner"], dtype=np.int64)
    players = np.asarray(data["player"], dtype=np.int64)
    return np.where(winners < 0, 0.0, np.where(winners == players, 1.0, -1.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="R-NaD value calibration audit")
    parser.add_argument("--config", default="configs/junqi_full_belief_v4_rnad.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--name", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eagerness-alpha", type=float, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.checkpoint) != len(args.name):
        raise ValueError("checkpoint and name counts must match")
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")

    with open(args.config, "r", encoding="utf-8") as handle:
        config_dict = yaml.safe_load(handle)
    cfg = game_config_from_dict(config_dict["game"])
    eagerness_alpha = float(
        args.eagerness_alpha
        if args.eagerness_alpha is not None
        else config_dict.get("deployment", {}).get("eagerness_alpha", 1.0)
    )
    data = dict(np.load(args.dataset, allow_pickle=False))
    observations = _canonical_observations(
        data, cfg, eagerness_alpha=eagerness_alpha
    )
    targets = _targets(data)
    game_ids = np.asarray(data["game_id"])
    move_ids = np.asarray(data["move_id"], dtype=np.int64)
    rows = []
    for name, checkpoint in zip(args.name, args.checkpoint, strict=True):
        network = load_rnad_network_checkpoint(checkpoint, cfg, device=args.device)
        raw = _predict(
            network, observations, device=args.device, batch_size=args.batch_size
        )
        bounded = np.tanh(raw)
        calibrated, fit = crossfit_linear_value_calibration(
            bounded,
            targets,
            game_ids,
            folds=args.folds,
            seed=args.seed,
        )
        phase_metrics = {}
        for phase, mask in (
            ("opening", move_ids < 10),
            ("midgame", (move_ids >= 10) & (move_ids < 30)),
            ("late", move_ids >= 30),
        ):
            if np.any(mask):
                phase_metrics[phase] = value_regression_metrics(
                    calibrated[mask], targets[mask]
                )
        rows.append(
            {
                "name": name,
                "checkpoint": str(Path(checkpoint).resolve()),
                "dataset": str(Path(args.dataset).resolve()),
                "games": int(len(np.unique(game_ids))),
                "rows": int(len(targets)),
                "eagerness_alpha": eagerness_alpha,
                "raw": value_regression_metrics(raw, targets),
                "bounded": value_regression_metrics(bounded, targets),
                "crossfit_calibrated": value_regression_metrics(
                    calibrated, targets
                ),
                "crossfit_fit": fit,
                "phases": phase_metrics,
            }
        )
        del network
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    for row in rows:
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
