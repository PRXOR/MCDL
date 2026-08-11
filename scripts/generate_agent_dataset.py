"""Generate imitation data from scripted agents such as deep OracleSearch."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, ".")

from junqi.game.config import game_config_from_dict
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece
from junqi.train.sb3_env import make_sb3_opponent


def _empty_result() -> dict[str, np.ndarray]:
    return {
        "obs": np.zeros((0, 0), dtype=np.float32),
        "action_mask": np.zeros((0, 0), dtype=np.float32),
        "action": np.zeros((0,), dtype=np.int64),
        "topk_actions": np.zeros((0, 0), dtype=np.int64),
        "topk_scores": np.zeros((0, 0), dtype=np.float32),
        "player": np.zeros((0,), dtype=np.int8),
        "game_id": np.zeros((0,), dtype=np.int32),
        "move_id": np.zeros((0,), dtype=np.int32),
        "winner": np.zeros((0,), dtype=np.int8),
        "label_agreement": np.zeros((0,), dtype=np.float32),
        "label_margin": np.zeros((0,), dtype=np.float32),
        "label_samples": np.zeros((0,), dtype=np.int16),
        "sample_weight": np.zeros((0,), dtype=np.float32),
        "skipped_unranked": np.zeros((1,), dtype=np.int32),
        "filtered_unmatched": np.zeros((1,), dtype=np.int32),
    }


def _generate_chunk(
    *,
    cfg_dict: dict,
    teacher_name: str,
    opponent_name: str,
    games: int,
    max_samples: int | None,
    seed: int,
    game_offset: int,
    top_k: int,
    score_mode: str,
    require_ranked_label: bool,
    label_both_sides: bool,
    required_revealed_opponent_piece: str | None,
) -> dict[str, np.ndarray]:
    cfg = game_config_from_dict(cfg_dict.get("game", {}))
    teacher = make_sb3_opponent(teacher_name, seed=seed + 11)
    opponent = make_sb3_opponent(opponent_name, seed=seed + 17)
    env = JunqiEnv(cfg)

    obs_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    actions: list[int] = []
    topk_actions: list[np.ndarray] = []
    topk_scores: list[np.ndarray] = []
    players: list[int] = []
    game_ids: list[int] = []
    move_ids: list[int] = []
    winners: list[int] = []
    label_agreements: list[float] = []
    label_margins: list[float] = []
    label_samples: list[int] = []
    sample_weights: list[float] = []
    skipped_unranked = 0
    filtered_unmatched = 0
    required_piece = (
        Piece[required_revealed_opponent_piece]
        if required_revealed_opponent_piece is not None
        else None
    )

    for local_game in range(games):
        global_game = game_offset + local_game
        env.reset(seed=seed * 100_000 + local_game)
        agents = {0: teacher, 1: opponent} if global_game % 2 == 0 else {0: opponent, 1: teacher}
        for agent in set(agents.values()):
            reset = getattr(agent, "reset", None)
            if reset is not None:
                reset()
        while not env.done:
            player = env.current_player
            legal = env.legal_actions(player)
            if not legal:
                env.done = True
                env.winner = 1 - player
                break
            acting = agents[player]
            should_label = acting is teacher or label_both_sides
            if should_label and required_piece is not None:
                if env.board is None or not np.any(
                    (env.board.owner == 1 - player)
                    & env.board.revealed
                    & (env.board.piece == int(required_piece))
                ):
                    filtered_unmatched += 1
                    should_label = False
            ranked = None
            if should_label:
                rank_actions = getattr(acting, "rank_actions", None)
                if rank_actions is not None:
                    ranked = rank_actions(env, player, limit=top_k)
            if ranked:
                action = int(ranked[0][1])
            else:
                fallback_action = getattr(acting, "fallback_action", None)
                if fallback_action is not None:
                    action = int(fallback_action(env, player))
                else:
                    action = int(acting.act(env, player))
            if should_label and (max_samples is None or len(actions) < max_samples):
                if require_ranked_label and not ranked:
                    skipped_unranked += 1
                else:
                    obs_rows.append(env.observe(player).astype(np.float32))
                    mask_rows.append(env.legal_mask(player).astype(np.float32))
                    actions.append(action)
                    top_actions = np.full(top_k, -1, dtype=np.int64)
                    top_scores = np.full(top_k, -np.inf, dtype=np.float32)
                    if ranked:
                        for i, (score, top_action) in enumerate(ranked[:top_k]):
                            top_actions[i] = int(top_action)
                            top_scores[i] = -float(i) if score_mode == "rank" else float(score)
                    else:
                        top_actions[0] = action
                        top_scores[0] = 0.0
                    topk_actions.append(top_actions)
                    topk_scores.append(top_scores)
                    players.append(player)
                    game_ids.append(global_game)
                    move_ids.append(env.move_count)
                    info = getattr(acting, "last_consensus_info", None) or {}
                    agreement = float(info.get("agreement", 1.0 if ranked else 0.0))
                    margin = float(info.get("margin", 1.0 if ranked else 0.0))
                    samples = int(info.get("samples", 1 if ranked else 0))
                    label_agreements.append(agreement)
                    label_margins.append(margin)
                    label_samples.append(samples)
                    sample_weights.append(float(max(0.0, min(1.0, agreement * max(margin, 1.0 / max(samples, 1))))))
            env.step(action)

        winner = -1 if env.winner is None else int(env.winner)
        while len(winners) < len(actions):
            winners.append(winner)
        if max_samples is not None and len(actions) >= max_samples:
            break

    if not actions:
        out = _empty_result()
        out["skipped_unranked"] = np.asarray([skipped_unranked], dtype=np.int32)
        out["filtered_unmatched"] = np.asarray(
            [filtered_unmatched], dtype=np.int32
        )
        return out
    return {
        "obs": np.asarray(obs_rows, dtype=np.float32),
        "action_mask": np.asarray(mask_rows, dtype=np.float32),
        "action": np.asarray(actions, dtype=np.int64),
        "topk_actions": np.asarray(topk_actions, dtype=np.int64),
        "topk_scores": np.asarray(topk_scores, dtype=np.float32),
        "player": np.asarray(players, dtype=np.int8),
        "game_id": np.asarray(game_ids, dtype=np.int32),
        "move_id": np.asarray(move_ids, dtype=np.int32),
        "winner": np.asarray(winners, dtype=np.int8),
        "label_agreement": np.asarray(label_agreements, dtype=np.float32),
        "label_margin": np.asarray(label_margins, dtype=np.float32),
        "label_samples": np.asarray(label_samples, dtype=np.int16),
        "sample_weight": np.asarray(sample_weights, dtype=np.float32),
        "skipped_unranked": np.asarray([skipped_unranked], dtype=np.int32),
        "filtered_unmatched": np.asarray([filtered_unmatched], dtype=np.int32),
    }


def _concat_chunks(chunks: list[dict[str, np.ndarray]], max_samples: int | None) -> dict[str, np.ndarray]:
    skipped = sum(int(chunk.get("skipped_unranked", np.zeros((1,), dtype=np.int32))[0]) for chunk in chunks)
    filtered = sum(
        int(chunk.get("filtered_unmatched", np.zeros((1,), dtype=np.int32))[0])
        for chunk in chunks
    )
    nonempty_chunks = [chunk for chunk in chunks if len(chunk["action"]) > 0]
    if not nonempty_chunks:
        out = _empty_result()
        out["skipped_unranked"] = np.asarray([skipped], dtype=np.int32)
        out["filtered_unmatched"] = np.asarray([filtered], dtype=np.int32)
        return out
    chunks = nonempty_chunks
    if not chunks:
        return _empty_result()
    out = {key: np.concatenate([chunk[key] for chunk in chunks], axis=0) for key in chunks[0]}
    _ = out.pop("skipped_unranked", None)
    _ = out.pop("filtered_unmatched", None)
    if max_samples is not None and len(out["action"]) > max_samples:
        for key in out:
            out[key] = out[key][:max_samples]
    out["skipped_unranked"] = np.asarray([skipped], dtype=np.int32)
    out["filtered_unmatched"] = np.asarray([filtered], dtype=np.int32)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scripted-agent imitation data")
    parser.add_argument("--config", default="configs/junqi_full_belief_v3.yaml")
    parser.add_argument("--teacher", default="oracle_search:depth=3,top_k=8")
    parser.add_argument("--opponent", default="oracle_mix")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--score-mode", choices=["raw", "rank"], default="raw")
    parser.add_argument(
        "--require-ranked-label",
        action="store_true",
        help="skip teacher states whose rank_actions returns no consensus label",
    )
    parser.add_argument(
        "--non-leaky-labels",
        action="store_true",
        help="mark generated labels as non-leaky, for teachers that only use observation-consistent beliefs",
    )
    parser.add_argument(
        "--label-both-sides",
        action="store_true",
        help="Record both sides when teacher and opponent specifications are identical",
    )
    parser.add_argument(
        "--require-revealed-opponent-piece",
        choices=[piece.name for piece in Piece if piece != Piece.EMPTY],
        help="record only states where this enemy identity is publicly revealed",
    )
    parser.add_argument("--out", default="runs/policy_dataset/scripted_teacher.npz")
    args = parser.parse_args()
    if args.label_both_sides and args.teacher != args.opponent:
        raise ValueError("--label-both-sides requires identical teacher and opponent")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    max_samples = args.max_samples if args.max_samples > 0 else None
    workers = max(1, int(args.workers))
    if workers == 1:
        chunks = [
            _generate_chunk(
                cfg_dict=cfg_dict,
                teacher_name=args.teacher,
                opponent_name=args.opponent,
                games=args.games,
                max_samples=max_samples,
                seed=args.seed,
                game_offset=0,
                top_k=args.top_k,
                score_mode=args.score_mode,
                require_ranked_label=args.require_ranked_label,
                label_both_sides=args.label_both_sides,
                required_revealed_opponent_piece=(
                    args.require_revealed_opponent_piece
                ),
            )
        ]
    else:
        games_per_worker = [(args.games + i) // workers for i in range(workers)]
        sample_per_worker = None
        if max_samples is not None:
            sample_per_worker = (max_samples + workers - 1) // workers
        chunks = []
        futures = []
        offset = 0
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for worker_i, games in enumerate(games_per_worker):
                if games <= 0:
                    continue
                futures.append(
                    executor.submit(
                        _generate_chunk,
                        cfg_dict=cfg_dict,
                        teacher_name=args.teacher,
                        opponent_name=args.opponent,
                        games=games,
                        max_samples=sample_per_worker,
                        seed=args.seed + worker_i * 10_000,
                        game_offset=offset,
                        top_k=args.top_k,
                        score_mode=args.score_mode,
                        require_ranked_label=args.require_ranked_label,
                        label_both_sides=args.label_both_sides,
                        required_revealed_opponent_piece=(
                            args.require_revealed_opponent_piece
                        ),
                    )
                )
                offset += games
            for future in as_completed(futures):
                chunks.append(future.result())
    data = _concat_chunks(chunks, max_samples)
    n = len(data["action"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        obs=data["obs"].astype(np.float32),
        action_mask=data["action_mask"].astype(np.float32),
        action=data["action"].astype(np.int64),
        topk_actions=data["topk_actions"].astype(np.int64),
        topk_scores=data["topk_scores"].astype(np.float32),
        leaky=np.zeros(n, dtype=bool) if args.non_leaky_labels else np.ones(n, dtype=bool),
        player=data["player"].astype(np.int8),
        game_id=data["game_id"].astype(np.int32),
        move_id=data["move_id"].astype(np.int32),
        winner=data["winner"].astype(np.int8),
        label_agreement=data["label_agreement"].astype(np.float32),
        label_margin=data["label_margin"].astype(np.float32),
        label_samples=data["label_samples"].astype(np.int16),
        sample_weight=data["sample_weight"].astype(np.float32),
        skipped_unranked=data["skipped_unranked"].astype(np.int32),
        filtered_unmatched=data["filtered_unmatched"].astype(np.int32),
        config_path=np.asarray(args.config),
        teacher_checkpoint=np.asarray(args.teacher),
        opponent=np.asarray(args.opponent),
        label_both_sides=np.asarray(args.label_both_sides),
        required_revealed_opponent_piece=np.asarray(
            args.require_revealed_opponent_piece or ""
        ),
    )
    print(
        f"saved={out} samples={n} skipped_unranked={int(data['skipped_unranked'][0])} "
        f"filtered_unmatched={int(data['filtered_unmatched'][0])} "
        f"mean_sample_weight={float(data['sample_weight'].mean()) if n else 0.0:.3f} "
        f"games={args.games} workers={workers} top_k={args.top_k} "
        f"score_mode={args.score_mode} label_both_sides={args.label_both_sides} "
        f"teacher={args.teacher} opponent={args.opponent}",
        flush=True,
    )


if __name__ == "__main__":
    main()
