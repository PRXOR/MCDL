import pytest

from scripts.summarize_reduced_policy_refits import evaluate_refit_report


def _report():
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
        "seed": 1,
        "checkpoint": "policy.pt",
        "checkpoint_sha256": "final",
        "memory_targets_sha256": "target",
        "source_report_sha256": "source",
    }


def test_refit_summary_accepts_complete_pass():
    result = evaluate_refit_report(
        _report(),
        expected_steps=1500,
        expected_learning_rate=1.0e-4,
        expected_channels=128,
        require_initialization=True,
    )
    assert result["pass"] is True
    assert all(result["gates"].values())


def test_refit_summary_rejects_contract_drift():
    report = _report()
    report["network_kwargs"]["channels"] = 64
    with pytest.raises(ValueError, match="network_kwargs.channels"):
        evaluate_refit_report(
            report,
            expected_steps=1500,
            expected_learning_rate=1.0e-4,
            expected_channels=128,
            require_initialization=True,
        )
