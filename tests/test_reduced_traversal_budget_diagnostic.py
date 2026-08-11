import copy

import pytest

from scripts.summarize_reduced_traversal_budget_diagnostic import (
    build_diagnostic_summary,
)


def _report():
    return {
        "seed": 8090,
        "advantage_warm_start": True,
        "traversals_per_player": 144,
        "iterations": 50,
        "eval_every": 50,
        "elapsed_seconds": 10.0,
        "cfr_history": [
            {
                "advantage_fit": {},
                "advantage_coverage": {},
                "strategy_coverage": {},
            }
        ],
    }


def _direct():
    return {
        "weight_schemes": {
            "strategy_visit": {"aliases": {"conflicting_groups": 0}}
        }
    }


def _target(value=0.006):
    profile = {"exploitability": value, "outcomes": {"draw": 0.1}}
    return {
        "direct_fraction": 0.7,
        "profiles": {
            "average": copy.deepcopy(profile),
            "direct": copy.deepcopy(profile),
            "conservative": copy.deepcopy(profile),
        },
        "aliases": {"conflicting_groups": 0},
    }


def _stop(inspected=False):
    return {
        "status": "compute_budget_failure_with_t144_diagnostic_salvage",
        "strength_metrics_inspected_before_decision": inspected,
    }


def test_single_arm_is_never_reported_as_a_formal_pair_pass():
    summary = build_diagnostic_summary(_report(), _direct(), _target(), _stop())
    assert summary["diagnostic_gate_pass"] is True
    assert summary["formal_pair_pass"] is None
    assert summary["status"] == "diagnostic_only_no_formal_pair_result"


def test_single_arm_rejects_a_post_metric_compute_downgrade():
    with pytest.raises(ValueError, match="precede strength inspection"):
        build_diagnostic_summary(_report(), _direct(), _target(), _stop(True))
