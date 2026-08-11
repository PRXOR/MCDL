import pytest

from scripts.summarize_reduced_external_sampling import evaluate_report


def _report() -> dict:
    checkpoints = []
    for player in (0, 1):
        for samples, rmse in ((1_000, 0.001), (10_000, 0.0004), (50_000, 0.0002)):
            coverage = 1.0
            if player == 1 and samples == 1_000:
                coverage = 0.8
            if player == 1 and samples == 10_000:
                coverage = 479 / 480
            checkpoints.append(
                {
                    "player": player,
                    "samples": samples,
                    "coverage": coverage,
                    "regret": {
                        "rmse": rmse,
                        "max_abs_error": 0.001,
                        "max_abs_z": 2.0,
                    },
                    "profile_utility": {
                        "absolute_error": 0.001,
                        "standard_error": 0.001,
                    },
                }
            )
    return {"seed": 1, "checkpoints": checkpoints}


def test_hes02_relaxes_only_intermediate_coverage_gate():
    strict = evaluate_report(_report(), protocol="hes01")
    corrected = evaluate_report(_report(), protocol="hes02")
    assert not strict["pass"]
    assert not strict["gates"]["player1_coverage_10k_50k"]
    assert corrected["pass"]
    assert corrected["gates"]["player1_coverage_10k"]
    assert corrected["gates"]["player1_coverage_50k"]


def test_external_sampling_summary_rejects_unknown_protocol():
    with pytest.raises(ValueError, match="unknown"):
        evaluate_report(_report(), protocol="anything")
