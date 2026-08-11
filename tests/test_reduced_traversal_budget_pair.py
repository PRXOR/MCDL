import copy

from scripts.summarize_reduced_traversal_budget_pair import build_summary


def _report(traversals):
    return {
        "seed": 9,
        "advantage_warm_start": True,
        "traversals_per_player": traversals,
        "iterations": 50,
        "eval_every": 50,
        "elapsed_seconds": 10.0,
        "cfr_history": [{"advantage_fit": {}, "advantage_coverage": {}, "strategy_coverage": {}}],
    }


def _direct():
    return {"weight_schemes": {"strategy_visit": {"aliases": {"conflicting_groups": 0}}}}


def _target(value):
    profile = {"exploitability": value, "outcomes": {"draw": 0.1}}
    return {
        "direct_fraction": 0.7,
        "profiles": {"average": copy.deepcopy(profile), "direct": copy.deepcopy(profile), "conservative": copy.deepcopy(profile)},
        "aliases": {"conflicting_groups": 0},
    }


def test_traversal_budget_pair_selects_lowest_passing_budget():
    summary = build_summary(_report(144), _report(192), _direct(), _direct(), _target(0.006), _target(0.004))
    assert summary["pass"] is True
    assert summary["selected_traversals"] == 144


def test_traversal_budget_pair_falls_back_to_high_budget():
    summary = build_summary(_report(144), _report(192), _direct(), _direct(), _target(0.009), _target(0.006))
    assert summary["pass"] is True
    assert summary["selected_traversals"] == 192


def test_traversal_budget_pair_preserves_double_failure():
    summary = build_summary(_report(144), _report(192), _direct(), _direct(), _target(0.009), _target(0.008))
    assert summary["pass"] is False
    assert summary["selected_traversals"] is None
