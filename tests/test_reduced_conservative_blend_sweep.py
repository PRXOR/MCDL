import pytest

from scripts.sweep_reduced_conservative_blend import _aggregate, _parse_fractions


def _profile(exploitability, draw, player0_gap, player1_gap):
    return {
        "exploitability": exploitability,
        "outcomes": {"draw": draw},
        "player0_gap": player0_gap,
        "player1_gap": player1_gap,
    }


def test_parse_fractions_requires_ordered_unique_probabilities():
    assert _parse_fractions("0,0.5,1") == [0.0, 0.5, 1.0]
    with pytest.raises(ValueError, match="unique and increasing"):
        _parse_fractions("0.5,0.5")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _parse_fractions("-0.1,0.5")


def test_aggregate_reports_robust_gates():
    result = _aggregate(
        [
            _profile(0.004, 0.1, 0.003, 0.005, ),
            _profile(0.008, 0.2, 0.012, 0.004, ),
        ]
    )
    assert result["max_exploitability"] == 0.008
    assert result["mean_exploitability"] == pytest.approx(0.006)
    assert result["max_player_gap"] == 0.012
    assert result["max_draw"] == 0.2
    assert result["chains_at_or_below_0_005"] == 1
    assert result["chains_at_or_below_0_0075"] == 1
    assert result["chains_at_or_below_0_01"] == 2
