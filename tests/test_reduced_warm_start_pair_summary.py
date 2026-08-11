import copy

import pytest

from scripts.summarize_reduced_warm_start_pair import build_summary


def _report(warm_start):
    return {
        "advantage_warm_start": warm_start,
        "seed": 7,
        "iterations": 50,
        "traversals_per_player": 256,
        "advantage_steps_per_player_iteration": 100,
        "policy_steps": 1,
        "batch_size": 256,
        "advantage_learning_rate": 3.0e-4,
        "policy_learning_rate": 3.0e-4,
        "regret_scale": 144.0,
        "regret_target_normalization": "per_player_rms",
        "nonpositive_fallback": "argmax",
        "chance_sampling": "stratified",
        "averaging_delay": 25,
        "network_kwargs": {"channels": 32},
        "tree": {"nodes": 10},
        "deterministic": True,
        "elapsed_seconds": 100.0 if not warm_start else 105.0,
        "cfr_history": [
            {
                "advantage_fit": {"0": {"weighted_mse": 0.1}},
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


def _conservative(exploitability, direct, draw=0.1, conflicts=0):
    profile = lambda value: {
        "exploitability": value,
        "outcomes": {"draw": draw, "player0_win": 0.4, "player1_win": 0.5},
    }
    return {
        "direct_fraction": 0.7,
        "profiles": {
            "average": profile(exploitability),
            "direct": profile(direct),
            "conservative": profile(exploitability),
        },
        "aliases": {"conflicting_groups": conflicts},
    }


def _summary(**overrides):
    values = {
        "cold_report": _report(False),
        "warm_report": _report(True),
        "cold_direct": _direct(),
        "warm_direct": _direct(),
        "cold_conservative": _conservative(0.10, 0.12),
        "warm_conservative": _conservative(0.05, 0.06),
    }
    values.update(overrides)
    return build_summary(**values)


def test_warm_start_pair_summary_passes_all_registered_gates():
    summary = _summary()
    assert summary["pass"] is True
    assert summary["gates"]["conservative_relative_improvement"]["actual"] == 0.5
    assert summary["gates"]["runtime_ratio"]["actual"] == 1.05


def test_warm_start_pair_summary_preserves_failed_improvement_gate():
    summary = _summary(
        warm_conservative=_conservative(0.085, 0.06),
    )
    assert summary["pass"] is False
    assert (
        summary["gates"]["conservative_relative_improvement"]["pass"]
        is False
    )


def test_warm_start_pair_summary_rejects_frozen_contract_change():
    warm = copy.deepcopy(_report(True))
    warm["seed"] = 8
    with pytest.raises(ValueError, match="paired report field differs: seed"):
        _summary(warm_report=warm)
