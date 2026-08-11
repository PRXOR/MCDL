from pathlib import Path
import subprocess
import sys

import pytest

from scripts.summarize_reduced_fresh_target_chains import (
    _effective_direct_gates,
    _effective_generator_gates,
    _validate_generator,
    _validate_refit_source,
)


def _generator_report():
    return {
        "iterations": 100,
        "traversals_per_player": 256,
        "chance_sampling": "stratified",
        "advantage_steps_per_player_iteration": 250,
        "policy_steps": 1500,
        "batch_size": 256,
        "averaging_delay": 25,
        "regret_target_normalization": "per_player_rms",
        "nonpositive_fallback": "argmax",
        "deterministic": True,
        "seed": 7920,
        "tree": {"chance_outcomes": 144, "infosets": 59268},
        "cfr_history": [{"iteration": 100}],
        "final": {
            "memory_average": {
                "exploitability": 0.009,
                "outcomes": {"draw": 0.1},
            }
        },
    }


def _refit_report():
    return {
        "steps": 1500,
        "learning_rate": 1.0e-4,
        "deterministic": True,
        "network_kwargs": {"channels": 128},
        "history": [{"step": 1500, "weighted_policy_kl": 0.006}],
        "initialized_from": {"checkpoint_sha256": "initial"},
        "deployed_policy": {
            "exploitability": 0.004,
            "outcomes": {"draw": 0.1},
        },
        "absolute_deployment_delta": 0.001,
        "target_strategy": {"exploitability": 0.003},
        "elapsed_seconds": 1.0,
        "seed": 7922,
        "checkpoint": "policy.pt",
        "checkpoint_sha256": "final",
        "memory_targets_sha256": "target",
        "source_report_sha256": "source",
    }


def test_generator_contract_and_gates_pass():
    result = _validate_generator(_generator_report(), 7920)
    assert all(result["gates"].values())


def test_generator_contract_rejects_seed_drift():
    with pytest.raises(ValueError, match="seed"):
        _validate_generator(_generator_report(), 7930)


def test_generator_contract_accepts_explicit_short_budget():
    report = _generator_report()
    report["iterations"] = 50
    report["cfr_history"] = [{"iteration": 50}]
    result = _validate_generator(report, 7920, expected_iterations=50)
    assert result["seed"] == 7920


def test_refit_source_hashes_are_sealed():
    result = _validate_refit_source(
        _refit_report(),
        target_hash="target",
        source_hash="source",
        expected_seed=7922,
        expected_steps=1500,
        expected_learning_rate=1.0e-4,
        require_initialization=True,
    )
    assert result["pass"] is True
    with pytest.raises(ValueError, match="memory_targets_sha256"):
        _validate_refit_source(
            _refit_report(),
            target_hash="wrong",
            source_hash="source",
            expected_seed=7922,
            expected_steps=1500,
            expected_learning_rate=1.0e-4,
            require_initialization=True,
        )


def test_summary_script_entrypoint_imports_from_repo_root():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/summarize_reduced_fresh_target_chains.py", "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_average_gate_can_only_be_explicitly_demoted_to_diagnostic():
    gates = {
        "memory_average_exploitability": False,
        "memory_average_draw": True,
    }
    effective, diagnostics = _effective_generator_gates(
        gates, require_memory_average=False
    )
    assert effective == {"memory_average_draw": True}
    assert diagnostics == {"memory_average_exploitability": False}
    assert gates["memory_average_exploitability"] is False


def test_direct_gate_can_only_be_explicitly_demoted_to_diagnostic():
    gates = {"direct_exploitability": False, "conflicting_aliases": True}
    effective, diagnostics = _effective_direct_gates(
        gates, require_direct_exploitability=False
    )
    assert effective == {"conflicting_aliases": True}
    assert diagnostics == {"direct_exploitability": False}
    assert gates["direct_exploitability"] is False
