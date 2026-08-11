import copy

import pytest

from scripts.summarize_reduced_warm_start_family import build_summary


def _report(seed):
    return {
        "seed": seed,
        "advantage_warm_start": True,
        "iterations": 50,
        "traversals_per_player": 256,
        "advantage_steps_per_player_iteration": 100,
        "eval_every": 50,
        "elapsed_seconds": 100.0,
        "cfr_history": [
            {
                "advantage_fit": {"0": {"weighted_mse": 0.01}},
                "advantage_coverage": {"0": 0.5},
                "strategy_coverage": {"0": 0.4},
            }
        ],
    }


def _direct(conflicts=0):
    return {
        "weight_schemes": {
            "strategy_visit": {"aliases": {"conflicting_groups": conflicts}}
        }
    }


def _audit(value=0.005, draw=0.1, conflicts=0):
    profile = {
        "exploitability": value,
        "outcomes": {"draw": draw, "player0_win": 0.4, "player1_win": 0.5},
    }
    return {
        "direct_fraction": 0.7,
        "profiles": {
            "average": copy.deepcopy(profile),
            "direct": copy.deepcopy(profile),
            "conservative": copy.deepcopy(profile),
        },
        "aliases": {"conflicting_groups": conflicts},
    }


def test_warm_start_family_requires_three_passing_chains():
    seeds = [1, 2, 3]
    summary = build_summary(
        [_report(seed) for seed in seeds],
        [_direct() for _ in seeds],
        [_audit() for _ in seeds],
        seeds,
    )
    assert summary["family_pass"] is True
    assert summary["passed_chains"] == 3


def test_warm_start_family_preserves_single_target_failure():
    seeds = [1, 2, 3]
    audits = [_audit(), _audit(value=0.008), _audit()]
    summary = build_summary(
        [_report(seed) for seed in seeds],
        [_direct() for _ in seeds],
        audits,
        seeds,
    )
    assert summary["family_pass"] is False
    assert summary["passed_chains"] == 2


def test_warm_start_family_rejects_nonterminal_eval_contract():
    seeds = [1, 2, 3]
    reports = [_report(seed) for seed in seeds]
    reports[1]["eval_every"] = 10
    with pytest.raises(ValueError, match="unexpected eval interval"):
        build_summary(
            reports,
            [_direct() for _ in seeds],
            [_audit() for _ in seeds],
            seeds,
        )


def test_warm_start_family_validates_the_traversal_budget():
    seeds = [1, 2, 3]
    reports = [_report(seed) for seed in seeds]
    reports[1]["traversals_per_player"] = 144
    with pytest.raises(ValueError, match="unexpected traversal count"):
        build_summary(
            reports,
            [_direct() for _ in seeds],
            [_audit() for _ in seeds],
            seeds,
        )


def test_warm_start_family_accepts_an_explicit_lower_budget():
    seeds = [1, 2, 3]
    reports = [_report(seed) for seed in seeds]
    for report in reports:
        report["traversals_per_player"] = 144
    summary = build_summary(
        reports,
        [_direct() for _ in seeds],
        [_audit() for _ in seeds],
        seeds,
        expected_traversals=144,
    )
    assert summary["contract"]["traversals_per_player"] == 144
    assert summary["family_pass"] is True
