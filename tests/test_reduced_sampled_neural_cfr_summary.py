import copy

import pytest

from scripts.summarize_reduced_sampled_neural_cfr import evaluate_report


def _report() -> dict:
    return {
        "seed": 6240,
        "iterations": 100,
        "traversals_per_player": 256,
        "advantage_steps_per_player_iteration": 250,
        "policy_steps": 1500,
        "batch_size": 256,
        "averaging_delay": 25,
        "regret_target_normalization": "per_player_rms",
        "nonpositive_fallback": "argmax",
        "network_kwargs": {
            "channels": 32,
            "blocks_per_level": 1,
            "policy_embedding": 16,
        },
        "tree": {"chance_outcomes": 16, "infosets": 720},
        "memory": {"advantage_samples": 10, "strategy_samples": 20},
        "cfr_history": [
            {
                "iteration": 100,
                "sampled_memory_regret_matching": {"exploitability": 0.001},
            }
        ],
        "final": {
            "memory_average": {"exploitability": 0.003},
            "deployed_policy": {
                "exploitability": 0.004,
                "outcomes": {"draw": 0.25},
            },
            "network_current": {"exploitability": 0.08},
            "policy_fit": {"step": 1500, "weighted_policy_kl": 0.002},
        },
        "elapsed_seconds": 1.0,
    }


def test_hscf_summary_gates_average_not_final_current():
    result = evaluate_report(_report())
    assert result["pass"]
    assert result["metrics"]["final_current_exploitability_diagnostic"] == 0.08


def test_hscf_summary_rejects_failed_gate_and_contract_mismatch():
    failed = copy.deepcopy(_report())
    failed["final"]["deployed_policy"]["exploitability"] = 0.02
    assert not evaluate_report(failed)["pass"]
    mismatch = copy.deepcopy(_report())
    mismatch["traversals_per_player"] = 100
    with pytest.raises(ValueError, match="contract mismatch"):
        evaluate_report(mismatch)


def test_hscf_summary_can_enforce_complexity_ladder_tree_contract():
    report = _report()
    result = evaluate_report(
        report,
        expected_tree={"chance_outcomes": 16, "infosets": 720},
        experiment="H-SCF-02",
    )
    assert result["pass"]
    with pytest.raises(ValueError, match="H-SCF-02 contract mismatch"):
        evaluate_report(
            report,
            expected_tree={"chance_outcomes": 144, "infosets": 19544},
            experiment="H-SCF-02",
        )


def test_hscf_summary_can_require_deterministic_backend_contract():
    report = _report()
    with pytest.raises(ValueError, match="deterministic"):
        evaluate_report(report, require_deterministic=True)
    report["deterministic"] = True
    assert evaluate_report(report, require_deterministic=True)["pass"]
