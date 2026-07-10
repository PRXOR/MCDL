from junqi.agents.base import Agent
from junqi.game.config import GameConfig
from junqi.train.evaluate import EvalResult, evaluate
from scripts.eval_rllib_league import _aggregate_chunks_for_row


class FirstLegalAgent(Agent):
    def act(self, env, player: int) -> int:
        return int(env.legal_actions(player)[0])


def _add(a: EvalResult, b: EvalResult) -> EvalResult:
    return EvalResult(
        wins=a.wins + b.wins,
        losses=a.losses + b.losses,
        draws=a.draws + b.draws,
        games=a.games + b.games,
    )


def test_evaluate_chunks_match_full_result() -> None:
    cfg = GameConfig(max_moves=40)
    full = evaluate(FirstLegalAgent(), FirstLegalAgent(), cfg, games=6, base_seed=123)
    first = evaluate(FirstLegalAgent(), FirstLegalAgent(), cfg, games=2, base_seed=123, start_index=0)
    second = evaluate(FirstLegalAgent(), FirstLegalAgent(), cfg, games=4, base_seed=123, start_index=2)
    combined = _add(first, second)

    assert (combined.wins, combined.losses, combined.draws, combined.games) == (
        full.wins,
        full.losses,
        full.draws,
        full.games,
    )


def test_aggregate_chunks_dedupes_and_sums_exact_ranges() -> None:
    chunks = [
        {
            "row_type": "chunk",
            "name": "candidate",
            "checkpoint": "ckpt",
            "seed": 0,
            "total_games": 5,
            "chunk_start": 0,
            "games": 2,
            "vs_anchor_score": 0.5,
            "vs_anchor_win": 1,
            "vs_anchor_loss": 1,
            "vs_anchor_draw": 0,
        },
        {
            "row_type": "chunk",
            "name": "candidate",
            "checkpoint": "ckpt",
            "seed": 0,
            "total_games": 5,
            "chunk_start": 2,
            "games": 2,
            "vs_anchor_score": 0.25,
            "vs_anchor_win": 0,
            "vs_anchor_loss": 1,
            "vs_anchor_draw": 1,
        },
        {
            "row_type": "chunk",
            "name": "candidate",
            "checkpoint": "ckpt",
            "seed": 0,
            "total_games": 5,
            "chunk_start": 4,
            "games": 1,
            "vs_anchor_score": 1.0,
            "vs_anchor_win": 1,
            "vs_anchor_loss": 0,
            "vs_anchor_draw": 0,
        },
        {
            "row_type": "chunk",
            "name": "candidate",
            "checkpoint": "ckpt",
            "seed": 0,
            "total_games": 5,
            "chunk_start": 2,
            "games": 2,
            "vs_anchor_score": 0.25,
            "vs_anchor_win": 0,
            "vs_anchor_loss": 1,
            "vs_anchor_draw": 1,
        },
    ]

    row = _aggregate_chunks_for_row(
        name="candidate",
        checkpoint="ckpt",
        seed=0,
        total_games=5,
        chunks=chunks,
        anchors=["anchor"],
        hard_anchors=[],
        device="cpu",
        games_per_chunk=2,
    )

    assert row is not None
    assert row["games"] == 5
    assert row["vs_anchor_win"] == 2
    assert row["vs_anchor_loss"] == 2
    assert row["vs_anchor_draw"] == 1
    assert row["vs_anchor_score"] == 0.5
