import copy

from scripts.compare_reduced_exact_cfr_variants import evaluate_gates


def _variants(*, baseline=0.01, dcfr=0.008, pdcfr=0.007, draw=0.1):
    def arm(exploitability, arm_draw=draw):
        return {
            "final": {
                "exploitability": exploitability,
                "outcomes": {"draw": arm_draw},
            }
        }

    return {
        "cfr_plus": arm(baseline),
        "dcfr_plus": arm(dcfr),
        "pdcfr_plus": arm(pdcfr),
    }


def test_gate_selects_predictive_variant_only_after_dcfr_passes():
    result = evaluate_gates(_variants())

    assert result["dcfr_accepted"] is True
    assert result["pdcfr_selected"] is True
    assert result["selected_variant"] == "pdcfr_plus"


def test_gate_keeps_passing_dcfr_when_predictive_variant_is_worse():
    result = evaluate_gates(_variants(pdcfr=0.009))

    assert result["dcfr_accepted"] is True
    assert result["pdcfr_selected"] is False
    assert result["selected_variant"] == "dcfr_plus"


def test_gate_rejects_family_when_dcfr_improvement_is_too_small():
    result = evaluate_gates(_variants(dcfr=0.0095, pdcfr=0.009))

    assert result["dcfr_accepted"] is False
    assert result["pdcfr_selected"] is False
    assert result["selected_variant"] is None


def test_draw_gate_is_strict_and_arm_specific():
    variants = _variants()
    variants["dcfr_plus"]["final"]["outcomes"]["draw"] = 0.3
    rejected = evaluate_gates(variants)
    assert rejected["dcfr_accepted"] is False

    variants = _variants()
    variants["pdcfr_plus"]["final"]["outcomes"]["draw"] = 0.3
    result = evaluate_gates(variants)
    assert result["dcfr_accepted"] is True
    assert result["pdcfr_selected"] is False
    assert result["selected_variant"] == "dcfr_plus"


def test_zero_baseline_does_not_divide_by_zero_or_accept_dcfr():
    variants = _variants(baseline=0.0, dcfr=0.0, pdcfr=0.0)
    result = evaluate_gates(copy.deepcopy(variants))

    assert result["gates"]["dcfr_relative_improvement"]["actual"] == 0.0
    assert result["dcfr_accepted"] is False
