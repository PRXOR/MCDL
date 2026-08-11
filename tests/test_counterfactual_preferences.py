import numpy as np

from junqi.agents.belief_search import RecoveredBeliefSearchAgent
from junqi.agents.random_agent import RandomAgent
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.train.counterfactual_preferences import (
    PairedRolloutResult,
    classify_counterfactual_preference,
    concatenate_paired_rollout_results,
    paired_counterfactual_rollouts,
    paired_policy_matchup_rollouts,
    summarize_soft_counterfactual_target,
)
from scripts.generate_rnad_counterfactual_preferences import (
    _select_gate_candidate,
)


def test_counterfactual_classification_uses_paired_direction_and_confidence():
    result = PairedRolloutResult(
        teacher_outcomes=np.asarray([1.0, 1.0, -1.0], dtype=np.float32),
        student_outcomes=np.asarray([-1.0, 0.0, -1.0], dtype=np.float32),
        teacher_utilities=np.asarray([1.0, 1.0, -1.0], dtype=np.float32),
        student_utilities=np.asarray([-1.0, 0.0, -1.0], dtype=np.float32),
        teacher_lengths=np.asarray([4, 3, 2]),
        student_lengths=np.asarray([3, 4, 2]),
    )
    preference = classify_counterfactual_preference(
        result,
        teacher_action=10,
        student_action=20,
        min_agreement=0.66,
        min_advantage=0.5,
        min_decisive_samples=2,
    )
    assert preference is not None
    assert preference.preferred_action == 10
    assert preference.rejected_action == 20
    assert preference.preferred_source == "teacher"
    assert np.isclose(preference.teacher_advantage, 1.0)
    assert np.isclose(preference.agreement, 1.0)
    assert np.isclose(preference.decisive_fraction, 2.0 / 3.0)

    reversed_result = PairedRolloutResult(
        teacher_outcomes=result.student_outcomes,
        student_outcomes=result.teacher_outcomes,
        teacher_utilities=result.student_utilities,
        student_utilities=result.teacher_utilities,
        teacher_lengths=result.student_lengths,
        student_lengths=result.teacher_lengths,
    )
    reversed_preference = classify_counterfactual_preference(
        reversed_result,
        teacher_action=10,
        student_action=20,
        min_agreement=0.66,
        min_advantage=0.5,
        min_decisive_samples=2,
    )
    assert reversed_preference is not None
    assert reversed_preference.preferred_action == 20
    assert reversed_preference.preferred_source == "student"


def test_counterfactual_rollouts_finish_from_common_belief_samples():
    cfg = GameConfig(
        height=12,
        width=5,
        setup_rows=6,
        board_type="junqi",
        max_moves=4,
        belief_version=4,
        shaping=False,
        draw_penalty=0.0,
    )
    env = JunqiEnv(cfg)
    env.reset(seed=30)
    legal = env.legal_actions(0)
    assert len(legal) >= 2
    belief = RecoveredBeliefSearchAgent(
        depth=1,
        top_k=2,
        samples=1,
        min_agreement=0.0,
        min_margin=0.0,
        time_limit_ms=0,
        seed=31,
    )
    result = paired_counterfactual_rollouts(
        env,
        player=0,
        teacher_action=legal[0],
        student_action=legal[1],
        belief_agent=belief,
        samples=2,
        continuation_depth=1,
        continuation_top_k=1,
        tiebreak_scale=0.1,
        seed=32,
    )
    assert result.teacher_outcomes.shape == (2,)
    assert result.student_outcomes.shape == (2,)
    assert np.all(np.isin(result.teacher_outcomes, [-1.0, 0.0, 1.0]))
    assert np.all(np.isin(result.student_outcomes, [-1.0, 0.0, 1.0]))
    assert np.all(np.abs(result.teacher_utilities) <= 1.1 + 1.0e-6)
    assert np.all(np.abs(result.student_utilities) <= 1.1 + 1.0e-6)
    assert np.all(result.teacher_lengths <= cfg.max_moves - 1)
    assert np.all(result.student_lengths <= cfg.max_moves - 1)


def test_counterfactual_matchup_uses_separate_model_and_opponent_policies():
    cfg = GameConfig(
        height=12,
        width=5,
        setup_rows=6,
        board_type="junqi",
        max_moves=4,
        belief_version=4,
        shaping=False,
        draw_penalty=0.0,
    )
    env = JunqiEnv(cfg)
    env.reset(seed=40)
    legal = env.legal_actions(0)
    belief = RecoveredBeliefSearchAgent(
        depth=1,
        top_k=2,
        samples=1,
        min_agreement=0.0,
        min_margin=0.0,
        time_limit_ms=0,
        seed=41,
    )
    result = paired_policy_matchup_rollouts(
        env,
        player=0,
        teacher_action=legal[0],
        student_action=legal[1],
        belief_agent=belief,
        samples=2,
        model_agent_factory=RandomAgent,
        opponent_agent_factory=RandomAgent,
        tiebreak_scale=0.1,
        seed=42,
    )
    assert result.teacher_outcomes.shape == (2,)
    assert result.student_outcomes.shape == (2,)
    assert np.all(result.teacher_lengths <= cfg.max_moves - 1)
    assert np.all(result.student_lengths <= cfg.max_moves - 1)


def test_counterfactual_results_concatenate_for_sequential_confirmation():
    first = PairedRolloutResult(
        teacher_outcomes=np.asarray([1.0]),
        student_outcomes=np.asarray([0.0]),
        teacher_utilities=np.asarray([1.05]),
        student_utilities=np.asarray([0.02]),
        teacher_lengths=np.asarray([2]),
        student_lengths=np.asarray([3]),
    )
    combined = concatenate_paired_rollout_results(first, first)
    assert combined.teacher_outcomes.tolist() == [1.0, 1.0]
    np.testing.assert_allclose(combined.student_utilities, [0.02, 0.02])
    assert combined.differences.shape == (2,)


def test_soft_counterfactual_target_retains_noisy_labels_with_lower_weight():
    consistent = PairedRolloutResult(
        teacher_outcomes=np.asarray([1.0, 1.0, 1.0]),
        student_outcomes=np.asarray([-1.0, -1.0, -1.0]),
        teacher_utilities=np.asarray([1.0, 1.0, 1.0]),
        student_utilities=np.asarray([-1.0, -1.0, -1.0]),
        teacher_lengths=np.asarray([2, 2, 2]),
        student_lengths=np.asarray([3, 3, 3]),
    )
    noisy = PairedRolloutResult(
        teacher_outcomes=np.asarray([1.0, -1.0, 1.0]),
        student_outcomes=np.asarray([-1.0, 1.0, 0.0]),
        teacher_utilities=np.asarray([1.0, -1.0, 1.0]),
        student_utilities=np.asarray([-1.0, 1.0, 0.0]),
        teacher_lengths=np.asarray([2, 3, 2]),
        student_lengths=np.asarray([3, 2, 4]),
    )
    strong = summarize_soft_counterfactual_target(
        consistent, teacher_action=10, student_action=20
    )
    weak = summarize_soft_counterfactual_target(
        noisy, teacher_action=10, student_action=20
    )
    assert strong.preferred_action == 10
    assert strong.standard_error == 0.0
    assert strong.sample_weight > weak.sample_weight > 0.0
    assert weak.standard_error > 0.0
    assert weak.teacher_advantage > 0.0


def test_gate_candidate_selection_keeps_overrides_boundaries_and_disagreement():
    common = {
        "mode": "override_or_boundary",
        "decision_margin": 0.2,
        "max_uncertainty": 0.3,
        "boundary_width": 0.05,
    }
    assert _select_gate_candidate(
        **common,
        mean=0.8,
        uncertainty=0.1,
        positive_fraction=1.0,
        would_override=True,
    )
    assert _select_gate_candidate(
        **common,
        mean=0.22,
        uncertainty=0.1,
        positive_fraction=1.0,
        would_override=False,
    )
    assert _select_gate_candidate(
        **common,
        mean=-0.3,
        uncertainty=0.1,
        positive_fraction=0.6,
        would_override=False,
    )
    assert not _select_gate_candidate(
        **common,
        mean=-0.3,
        uncertainty=0.1,
        positive_fraction=0.0,
        would_override=False,
    )
