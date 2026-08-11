from scripts.summarize_public_belief_action_return_reliability import (
    summarize_reports,
)


def _reports():
    audit = {
        "status": "accepted",
        "root_collection_rate": 0.9,
        "draw_rate": 0.0,
    }
    split = {
        "minimum_difference": 0.25,
        "decisive_pairs_in_both_halves": 30,
        "pair_direction_agreement": 0.8,
    }
    analysis = {
        "format": "public-belief-action-return-diagnostic-v2",
        "rollouts_per_action": [256],
        "paired_bootstrap": {
            "minimum_difference": 0.25,
            "mean_bootstrap_se": 0.08,
            "reliable_decisive_rate": 0.6,
            "reliable_decisive_pairs": 18,
            "decisive_pairs": 30,
        },
        "split_half": {
            "belief": [dict(split, split_axis="belief")],
            "continuation": [dict(split, split_axis="continuation")],
        },
    }
    return audit, analysis


def test_reliability_summary_accepts_all_registered_gates() -> None:
    audit, analysis = _reports()
    report = summarize_reports(audit, analysis)
    assert report["status"] == "accepted"
    assert report["passed_gates"] == report["total_gates"] == 10


def test_reliability_summary_rejects_unstable_belief_ordering() -> None:
    audit, analysis = _reports()
    analysis["split_half"]["belief"][0]["pair_direction_agreement"] = 0.7
    report = summarize_reports(audit, analysis)
    assert report["status"] == "rejected"
    assert report["gates"]["belief_split_agreement"] is False
