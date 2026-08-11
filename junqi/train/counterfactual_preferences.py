"""Paired long-horizon preference labels from common belief determinizations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..agents.belief_search import BeliefConsistentSearchAgent
from ..agents.base import Agent
from ..agents.recovered_search import RecoveredSearchAgent
from ..game.env import JunqiEnv


@dataclass(frozen=True)
class PairedRolloutResult:
    teacher_outcomes: np.ndarray
    student_outcomes: np.ndarray
    teacher_utilities: np.ndarray
    student_utilities: np.ndarray
    teacher_lengths: np.ndarray
    student_lengths: np.ndarray

    @property
    def differences(self) -> np.ndarray:
        return self.teacher_utilities - self.student_utilities


@dataclass(frozen=True)
class CounterfactualPreference:
    preferred_action: int
    rejected_action: int
    teacher_advantage: float
    agreement: float
    decisive_fraction: float
    sample_weight: float
    preferred_source: str


@dataclass(frozen=True)
class SoftCounterfactualTarget:
    preferred_action: int
    rejected_action: int
    teacher_advantage: float
    standard_deviation: float
    standard_error: float
    agreement: float
    decisive_fraction: float
    sample_weight: float
    preferred_source: str


def concatenate_paired_rollout_results(
    first: PairedRolloutResult, second: PairedRolloutResult
) -> PairedRolloutResult:
    return PairedRolloutResult(
        teacher_outcomes=np.concatenate(
            [first.teacher_outcomes, second.teacher_outcomes]
        ),
        student_outcomes=np.concatenate(
            [first.student_outcomes, second.student_outcomes]
        ),
        teacher_utilities=np.concatenate(
            [first.teacher_utilities, second.teacher_utilities]
        ),
        student_utilities=np.concatenate(
            [first.student_utilities, second.student_utilities]
        ),
        teacher_lengths=np.concatenate(
            [first.teacher_lengths, second.teacher_lengths]
        ),
        student_lengths=np.concatenate(
            [first.student_lengths, second.student_lengths]
        ),
    )


def _terminal_outcome(env: JunqiEnv, player: int) -> float:
    if env.winner is None:
        return 0.0
    return 1.0 if env.winner == player else -1.0


def _rollout_branch(
    env: JunqiEnv,
    *,
    player: int,
    seed: int,
    continuation_depth: int,
    continuation_top_k: int,
    tiebreak_scale: float,
) -> tuple[float, float, int]:
    agent = RecoveredSearchAgent(
        depth=continuation_depth,
        top_k=continuation_top_k,
        time_limit_ms=0,
        tt_size=50_000,
        tie_break="first",
        seed=seed,
    )
    start = env.move_count
    maximum_length = max(env.cfg.max_moves - start, 1)
    while not env.done:
        actor = env.current_player
        env.step(int(agent.act(env, actor)))
    outcome = _terminal_outcome(env, player)
    length = env.move_count - start
    remaining_bonus = 1.0 - min(length / maximum_length, 1.0)
    if outcome > 0.0:
        utility = outcome + tiebreak_scale * remaining_bonus
    elif outcome < 0.0:
        utility = outcome - tiebreak_scale * remaining_bonus
    else:
        utility = tiebreak_scale * float(
            np.tanh(agent.evaluate(env, player) / 3000.0)
        )
    return outcome, utility, length


def paired_counterfactual_rollouts(
    env: JunqiEnv,
    *,
    player: int,
    teacher_action: int,
    student_action: int,
    belief_agent: BeliefConsistentSearchAgent,
    samples: int,
    continuation_depth: int,
    continuation_top_k: int,
    tiebreak_scale: float,
    seed: int,
) -> PairedRolloutResult:
    """Compare two root actions with common sampled boards and continuation RNG."""
    if samples <= 0 or continuation_depth <= 0 or continuation_top_k <= 0:
        raise ValueError("samples and continuation search settings must be positive")
    if teacher_action == student_action:
        raise ValueError("counterfactual actions must differ")
    if not 0.0 <= tiebreak_scale < 0.5:
        raise ValueError("counterfactual tiebreak scale must be in [0, 0.5)")
    legal = set(env.legal_actions(player))
    if teacher_action not in legal or student_action not in legal:
        raise ValueError("counterfactual action is illegal in the root state")

    teacher_outcomes = np.empty(samples, dtype=np.float32)
    student_outcomes = np.empty(samples, dtype=np.float32)
    teacher_utilities = np.empty(samples, dtype=np.float32)
    student_utilities = np.empty(samples, dtype=np.float32)
    teacher_lengths = np.empty(samples, dtype=np.int32)
    student_lengths = np.empty(samples, dtype=np.int32)
    for sample in range(samples):
        sampled = belief_agent._sample_env(env, player)
        teacher_branch = sampled.clone()
        student_branch = sampled.clone()
        teacher_branch.step(int(teacher_action))
        student_branch.step(int(student_action))
        continuation_seed = seed + sample * 1_000_003
        (
            teacher_outcomes[sample],
            teacher_utilities[sample],
            teacher_lengths[sample],
        ) = _rollout_branch(
            teacher_branch,
            player=player,
            seed=continuation_seed,
            continuation_depth=continuation_depth,
            continuation_top_k=continuation_top_k,
            tiebreak_scale=tiebreak_scale,
        )
        (
            student_outcomes[sample],
            student_utilities[sample],
            student_lengths[sample],
        ) = _rollout_branch(
            student_branch,
            player=player,
            seed=continuation_seed,
            continuation_depth=continuation_depth,
            continuation_top_k=continuation_top_k,
            tiebreak_scale=tiebreak_scale,
        )
    return PairedRolloutResult(
        teacher_outcomes=teacher_outcomes,
        student_outcomes=student_outcomes,
        teacher_utilities=teacher_utilities,
        student_utilities=student_utilities,
        teacher_lengths=teacher_lengths,
        student_lengths=student_lengths,
    )


def _rollout_matchup_branch(
    env: JunqiEnv,
    *,
    player: int,
    model_agent: Agent,
    opponent_agent: Agent,
    tiebreak_scale: float,
) -> tuple[float, float, int]:
    start = env.move_count
    maximum_length = max(env.cfg.max_moves - start, 1)
    while not env.done:
        actor = env.current_player
        agent = model_agent if actor == player else opponent_agent
        env.step(int(agent.act(env, actor)))
    outcome = _terminal_outcome(env, player)
    length = env.move_count - start
    remaining_bonus = 1.0 - min(length / maximum_length, 1.0)
    if outcome > 0.0:
        utility = outcome + tiebreak_scale * remaining_bonus
    elif outcome < 0.0:
        utility = outcome - tiebreak_scale * remaining_bonus
    else:
        evaluator = RecoveredSearchAgent(
            depth=1, top_k=1, time_limit_ms=0, tie_break="first"
        )
        utility = tiebreak_scale * float(
            np.tanh(evaluator.evaluate(env, player) / 3000.0)
        )
    return outcome, utility, length


def paired_policy_matchup_rollouts(
    env: JunqiEnv,
    *,
    player: int,
    teacher_action: int,
    student_action: int,
    belief_agent: BeliefConsistentSearchAgent,
    samples: int,
    model_agent_factory: Callable[[int], Agent],
    opponent_agent_factory: Callable[[int], Agent],
    tiebreak_scale: float,
    seed: int,
) -> PairedRolloutResult:
    """Compare root actions under the actual model-vs-belief-teacher matchup."""
    if samples <= 0:
        raise ValueError("paired matchup samples must be positive")
    if teacher_action == student_action:
        raise ValueError("counterfactual actions must differ")
    if not 0.0 <= tiebreak_scale < 0.5:
        raise ValueError("counterfactual tiebreak scale must be in [0, 0.5)")
    legal = set(env.legal_actions(player))
    if teacher_action not in legal or student_action not in legal:
        raise ValueError("counterfactual action is illegal in the root state")

    arrays = {
        "teacher_outcomes": np.empty(samples, dtype=np.float32),
        "student_outcomes": np.empty(samples, dtype=np.float32),
        "teacher_utilities": np.empty(samples, dtype=np.float32),
        "student_utilities": np.empty(samples, dtype=np.float32),
        "teacher_lengths": np.empty(samples, dtype=np.int32),
        "student_lengths": np.empty(samples, dtype=np.int32),
    }
    for sample in range(samples):
        sampled = belief_agent._sample_env(env, player)
        teacher_branch = sampled.clone()
        student_branch = sampled.clone()
        teacher_branch.step(int(teacher_action))
        student_branch.step(int(student_action))
        continuation_seed = seed + sample * 1_000_003
        teacher_result = _rollout_matchup_branch(
            teacher_branch,
            player=player,
            model_agent=model_agent_factory(continuation_seed + 11),
            opponent_agent=opponent_agent_factory(continuation_seed + 23),
            tiebreak_scale=tiebreak_scale,
        )
        student_result = _rollout_matchup_branch(
            student_branch,
            player=player,
            model_agent=model_agent_factory(continuation_seed + 11),
            opponent_agent=opponent_agent_factory(continuation_seed + 23),
            tiebreak_scale=tiebreak_scale,
        )
        for prefix, result in (
            ("teacher", teacher_result),
            ("student", student_result),
        ):
            arrays[f"{prefix}_outcomes"][sample] = result[0]
            arrays[f"{prefix}_utilities"][sample] = result[1]
            arrays[f"{prefix}_lengths"][sample] = result[2]
    return PairedRolloutResult(**arrays)


def classify_counterfactual_preference(
    result: PairedRolloutResult,
    *,
    teacher_action: int,
    student_action: int,
    min_agreement: float,
    min_advantage: float,
    min_decisive_samples: int,
) -> CounterfactualPreference | None:
    if (
        not 0.0 <= min_agreement <= 1.0
        or min_advantage < 0.0
        or min_decisive_samples <= 0
    ):
        raise ValueError("invalid counterfactual preference threshold")
    differences = result.differences.astype(np.float64)
    if not len(differences):
        return None
    teacher_advantage = float(differences.mean())
    if abs(teacher_advantage) + 1.0e-9 < min_advantage:
        return None
    decisive = np.abs(differences) > 1.0e-9
    decisive_count = int(decisive.sum())
    if decisive_count < min_decisive_samples:
        return None
    direction = 1.0 if teacher_advantage > 0.0 else -1.0
    agreement = float(np.mean(differences[decisive] * direction > 0.0))
    if agreement + 1.0e-9 < min_agreement:
        return None
    decisive_fraction = decisive_count / len(differences)
    teacher_preferred = teacher_advantage > 0.0
    return CounterfactualPreference(
        preferred_action=(teacher_action if teacher_preferred else student_action),
        rejected_action=(student_action if teacher_preferred else teacher_action),
        teacher_advantage=teacher_advantage,
        agreement=agreement,
        decisive_fraction=float(decisive_fraction),
        sample_weight=float(
            min(
                1.0,
                agreement
                * decisive_fraction
                * abs(teacher_advantage)
                / 2.0,
            )
        ),
        preferred_source=("teacher" if teacher_preferred else "student"),
    )


def summarize_soft_counterfactual_target(
    result: PairedRolloutResult,
    *,
    teacher_action: int,
    student_action: int,
    uncertainty_floor: float = 0.05,
) -> SoftCounterfactualTarget:
    """Retain every paired label while downweighting low-signal comparisons."""
    if teacher_action == student_action:
        raise ValueError("counterfactual actions must differ")
    if uncertainty_floor <= 0.0:
        raise ValueError("uncertainty floor must be positive")
    differences = result.differences.astype(np.float64)
    if not len(differences) or not np.all(np.isfinite(differences)):
        raise ValueError("soft counterfactual target requires finite paired samples")
    teacher_advantage = float(differences.mean())
    standard_deviation = float(
        differences.std(ddof=1) if len(differences) > 1 else 0.0
    )
    standard_error = standard_deviation / np.sqrt(float(len(differences)))
    decisive = np.abs(differences) > 1.0e-9
    decisive_fraction = float(decisive.mean())
    if teacher_advantage > 0.0:
        direction = 1.0
        teacher_preferred = True
    elif teacher_advantage < 0.0:
        direction = -1.0
        teacher_preferred = False
    else:
        direction = 0.0
        teacher_preferred = False
    agreement = float(
        np.mean(differences[decisive] * direction > 0.0)
        if direction and np.any(decisive)
        else 0.0
    )
    signal = abs(teacher_advantage)
    reliability = signal / (
        signal + 1.96 * standard_error + float(uncertainty_floor)
    )
    return SoftCounterfactualTarget(
        preferred_action=(
            teacher_action if teacher_preferred else student_action
        ),
        rejected_action=(
            student_action if teacher_preferred else teacher_action
        ),
        teacher_advantage=teacher_advantage,
        standard_deviation=standard_deviation,
        standard_error=float(standard_error),
        agreement=agreement,
        decisive_fraction=decisive_fraction,
        sample_weight=float(decisive_fraction * reliability),
        preferred_source=("teacher" if teacher_preferred else "student"),
    )
