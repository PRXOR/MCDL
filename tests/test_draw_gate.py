from scripts.check_draw_gate import evaluate_draw_gate
from scripts.eval_rnad_residual_gate_vs_backbone import wilson_interval


def _row(seed: int, draws: int, *, games: int = 100, illegal: int = 0) -> dict:
    return {
        "name": "candidate",
        "opponent": "candidate",
        "mode": "deployment_mirror_selfplay",
        "seed": seed,
        "games": games,
        "draw": draws,
        "illegal_action_fallbacks": illegal,
    }


def test_draw_gate_passes_only_below_threshold_for_all_required_seeds():
    result = evaluate_draw_gate([_row(0, 29), _row(50, 20), _row(100, 10)], name="candidate")

    assert result.passed
    assert result.games == 300
    assert result.draws == 59


def test_draw_gate_rejects_threshold_boundary():
    result = evaluate_draw_gate([_row(0, 30), _row(50, 10), _row(100, 10)], name="candidate")

    assert not result.passed
    assert any("seed 0 draw rate" in reason for reason in result.reasons)


def test_draw_gate_rejects_missing_seed_and_short_runs():
    result = evaluate_draw_gate([_row(0, 10, games=50), _row(50, 10)], name="candidate")

    assert not result.passed
    assert any("requires at least 100" in reason for reason in result.reasons)
    assert any("seed 100" in reason for reason in result.reasons)


def test_draw_gate_rejects_nonmirror_and_illegal_fallbacks():
    rows = [_row(0, 0, illegal=1), _row(50, 0), _row(100, 0)]
    rows.append({**_row(0, 0), "opponent": "recovered"})

    result = evaluate_draw_gate(rows, name="candidate")

    assert not result.passed
    assert any("illegal-action" in reason for reason in result.reasons)


def test_wilson_interval_requires_clear_head_to_head_majority():
    lower_59, upper_59 = wilson_interval(59, 100)
    lower_60, upper_60 = wilson_interval(60, 100)
    assert lower_59 < 0.5 < upper_59
    assert lower_60 > 0.5
    assert upper_60 > lower_60
