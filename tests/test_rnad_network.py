import copy
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi.agents.deployment_policy import (
    AnchoredBudgetedProbabilityProvider,
    InterpolatedProbabilityProvider,
    PolicyModeProbabilityProvider,
    UniformMixtureProbabilityProvider,
    eagerness_ratio,
    prepare_deployment_distribution,
    prepare_policy_distribution,
)
from junqi.agents.cfr_advantage import (
    CFRAdvantagePrior,
    CFRContextRegretNetwork,
    CFRContextRootRegretPrior,
    RecoveredPoolCFRAdvantagePrior,
    load_cfr_context_root_regret_prior,
)
from junqi.agents.rnad_network import (
    RNaDPolicyValueNet,
    RNaDProbabilityProvider,
    RNaDRevealedCommanderAdapter,
    RNaDResidualPolicyAdapter,
    factorized_policy_components,
    migrate_v4_network_state_to_v5,
)
from junqi.agents.public_belief_search import (
    CFRInformationSetRecord,
    CFRInstantaneousRegretRecord,
)
from junqi.agents.residual_gate import (
    ResidualGateEnsemble,
    ResidualGateMember,
    extract_residual_gate_features,
    residual_gate_feature_dim,
)
from junqi.agents.support_action_ranker import (
    SupportActionRanker,
    SupportRerankAgent,
    rerank_support_probabilities,
    support_pairwise_ranking_loss,
)
from junqi.game import encoding
from junqi.game.board import Board
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from junqi.game.pieces import Piece
from junqi.train.rnad_learner import (
    RNADHyperparameters,
    RNADLearner,
    load_rnad_deployment_probability_provider,
    load_rnad_network_checkpoint,
)
from junqi.train.cfr_advantage import (
    audit_external_regret_dataset,
    audit_instantaneous_regret_dataset,
    canonicalize_cfr_advantage_dataset,
    cfr_advantage_loss,
    resolve_cfr_dataset_paths,
)
from junqi.train.rnad_gate_rollouts import collect_residual_gate_episode
from junqi.train.rnad_distill import (
    anchored_deployment_distillation_loss,
    anchored_deployment_preference_loss,
    augment_preferences_horizontal_mirror,
    canonicalize_gate_behavior_dataset,
    canonicalize_gate_distillation_dataset,
    canonicalize_search_preferences,
    canonicalize_search_dataset,
    factorized_distillation_loss,
    factorized_preference_loss,
    gate_behavior_distillation_loss,
    gate_distillation_loss,
    confidence_weight_vote_search_dataset,
    continuous_deployment_distillation_loss,
    evaluate_deployment_policy_shift,
    harden_vote_search_dataset,
    merge_search_datasets,
)
from junqi.train.rnad_selfplay import (
    collect_population_batch,
    collect_selfplay_episode,
    collect_synchronous_batch,
    select_decisive_suffix_starts,
    select_outcome_stratified_batch,
    select_population_balanced_batch,
)
from junqi.train.rnad_teacher_ppo import (
    _batched_deployment_distribution,
    _deployed_policy_straight_through,
    _runtime_policy_straight_through,
    collect_grouped_teacher_chunk,
    collect_teacher_ppo_chunk,
    grouped_outcome_advantages,
    grouped_value_control_variate_advantages,
    train_anchored_teacher_ppo,
    train_grouped_teacher_grpo,
)
from scripts.train_rnad_teacher_grpo import _load_rollouts, _save_rollouts
from scripts.train_cfr_advantage import _evaluate as evaluate_cfr_advantage
from scripts.analyze_synchronous_root_regret_repeatability import (
    _repeatability_metrics,
)
from scripts.generate_public_belief_cfr_dataset import (
    average_synchronous_root_samples,
    encode_cfr_strategy,
    select_external_regret_samples,
)


def test_v4_to_v5_network_migration_preserves_legacy_semantics() -> None:
    common = dict(
        height=4,
        width=5,
        setup_rows=2,
        board_type="junqi",
        pieces={Piece.FLAG: 1, Piece.ENGINEER: 1, Piece.COMMANDER: 1},
    )
    cfg4 = GameConfig(**common, belief_version=4)
    cfg5 = GameConfig(**common, belief_version=5)
    kwargs = dict(channels=8, blocks_per_level=1, policy_embedding=4)
    torch.manual_seed(91)
    old = RNaDPolicyValueNet(cfg4, **kwargs).eval()
    new = RNaDPolicyValueNet(cfg5, **kwargs).eval()
    new.load_state_dict(migrate_v4_network_state_to_v5(old.state_dict()))
    old_planes = torch.randn(2, *encoding.obs_shape(cfg4))
    new_planes = torch.zeros(2, *encoding.obs_shape(cfg5))
    insertion = 2 * encoding.NUM_PIECE_TYPES
    new_planes[:, :insertion] = old_planes[:, :insertion]
    new_planes[:, insertion] = torch.randn_like(new_planes[:, insertion])
    new_planes[:, insertion + 1 :] = old_planes[:, insertion:]
    with torch.no_grad():
        old_output = old(old_planes.reshape(2, -1))
        new_output = new(new_planes.reshape(2, -1))
    torch.testing.assert_close(new_output.source_logits, old_output.source_logits)
    torch.testing.assert_close(
        new_output.destination_logits, old_output.destination_logits
    )
    torch.testing.assert_close(new_output.value, old_output.value)
    torch.testing.assert_close(
        new_output.destination_values, old_output.destination_values
    )


def test_revealed_commander_adapter_is_exactly_inactive_without_reveal() -> None:
    cfg = GameConfig(
        height=4,
        width=5,
        setup_rows=2,
        board_type="junqi",
        pieces={Piece.FLAG: 1, Piece.ENGINEER: 1, Piece.COMMANDER: 1},
        belief_version=5,
    )
    torch.manual_seed(92)
    base = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=4
    ).eval()
    adapter = RNaDRevealedCommanderAdapter(
        base, hidden_channels=4, blocks=1
    ).eval()
    with torch.no_grad():
        adapter.residual[-1].weight.normal_(std=0.1)
        adapter.residual[-1].bias.normal_(std=0.1)
    planes = torch.randn(2, *encoding.obs_shape(cfg))
    planes[:, adapter.commander_channel].zero_()
    observations = planes.reshape(2, -1)

    with torch.no_grad():
        output, reference = adapter.outputs_with_reference(observations)

    assert torch.equal(output.source_logits, reference.source_logits)
    assert torch.equal(output.destination_logits, reference.destination_logits)
    assert torch.equal(output.value, reference.value)
    assert torch.equal(output.destination_values, reference.destination_values)


def test_revealed_commander_adapter_changes_only_target_policy() -> None:
    cfg = GameConfig(
        height=4,
        width=5,
        setup_rows=2,
        board_type="junqi",
        pieces={Piece.FLAG: 1, Piece.ENGINEER: 1, Piece.COMMANDER: 1},
        belief_version=5,
    )
    torch.manual_seed(93)
    base = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=4
    ).eval()
    adapter = RNaDRevealedCommanderAdapter(
        base, hidden_channels=4, blocks=1
    ).eval()
    with torch.no_grad():
        adapter.residual[-1].weight.normal_(std=0.2)
        adapter.residual[-1].bias.normal_(std=0.2)
    planes = torch.randn(2, *encoding.obs_shape(cfg))
    planes[:, adapter.commander_channel].zero_()
    planes[0, adapter.commander_channel, 1, 2] = 1.0
    observations = planes.reshape(2, -1)

    with torch.no_grad():
        output, reference = adapter.outputs_with_reference(observations)

    assert not torch.equal(output.source_logits[0], reference.source_logits[0])
    assert not torch.equal(
        output.destination_logits[0], reference.destination_logits[0]
    )
    assert torch.equal(output.source_logits[1], reference.source_logits[1])
    assert torch.equal(
        output.destination_logits[1], reference.destination_logits[1]
    )
    assert torch.equal(output.value, reference.value)
    assert torch.equal(output.destination_values, reference.destination_values)


def _pilot_config(max_moves: int = 8) -> GameConfig:
    return GameConfig(
        height=12,
        width=5,
        setup_rows=6,
        board_type="junqi",
        max_moves=max_moves,
        belief_version=4,
        shaping=False,
        draw_penalty=0.0,
    )


def test_support_action_ranker_preserves_exact_base_support():
    cfg = _pilot_config()
    ranker = SupportActionRanker(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    features = torch.randn(2, 8, cfg.height, cfg.width)
    actions = torch.tensor([[1, 62, -1], [120, 182, 244]])
    probabilities = torch.tensor([[0.7, 0.3, 0.0], [0.2, 0.3, 0.5]])
    support = actions >= 0
    scores = ranker(features, actions, probabilities, support)
    assert scores.shape == actions.shape

    unchanged = rerank_support_probabilities(
        probabilities, scores, support, residual_scale=0.0
    )
    reranked = rerank_support_probabilities(
        probabilities, scores + torch.tensor([[1.0, -1.0, 0.0], [1.0, 0.0, -1.0]]),
        support,
        residual_scale=2.0,
    )
    torch.testing.assert_close(unchanged, probabilities)
    torch.testing.assert_close(reranked.sum(dim=-1), torch.ones(2))
    assert torch.equal(reranked > 0.0, support)


def test_support_pairwise_ranking_loss_rewards_correct_order():
    ranks = torch.tensor([[0, 1, 2], [1, 0, -1]])
    support = torch.tensor([[True, True, True], [True, True, False]])
    weights = torch.ones(2)
    correct = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    reversed_scores = -correct
    correct_loss, correct_stats = support_pairwise_ranking_loss(
        correct, ranks, support, weights
    )
    reversed_loss, _ = support_pairwise_ranking_loss(
        reversed_scores, ranks, support, weights
    )
    assert correct_loss < reversed_loss
    assert correct_stats["pair_accuracy"] == 1.0


def test_cfr_advantage_loss_rewards_value_order_and_centering():
    targets = torch.tensor([[1.0, 0.0, -1.0], [0.4, -0.4, float("nan")]])
    support = torch.tensor([[True, True, True], [True, True, False]])
    weights = torch.ones(2)
    correct = torch.tensor([[2.0, 1.0, 0.0], [1.0, -1.0, 0.0]])
    reversed_scores = -correct

    correct_loss, correct_stats = cfr_advantage_loss(
        correct,
        targets,
        support,
        weights,
        pairwise_coefficient=1.0,
    )
    reversed_loss, _ = cfr_advantage_loss(
        reversed_scores,
        targets,
        support,
        weights,
        pairwise_coefficient=1.0,
    )

    assert correct_loss < reversed_loss
    assert correct_stats["pair_accuracy"] == 1.0
    assert correct_stats["top1_accuracy"] == 1.0

    single_loss, single_stats = cfr_advantage_loss(
        torch.tensor([[0.0, 0.0]]),
        torch.tensor([[0.0, float("nan")]]),
        torch.tensor([[True, False]]),
        torch.ones(1),
        pairwise_coefficient=1.0,
    )
    assert torch.isfinite(single_loss)
    assert single_stats["eligible_row_rate"] == 0.0


def test_cfr_instantaneous_regret_loss_preserves_sign_and_policy_semantics():
    targets = torch.tensor([[1.0, 0.0, -1.0], [-0.5, 0.5, 0.0]])
    support = torch.ones_like(targets, dtype=torch.bool)
    weights = torch.ones(2)
    correct = targets.clone()
    shifted = targets + 5.0

    correct_loss, statistics = cfr_advantage_loss(
        correct,
        targets,
        support,
        weights,
        pairwise_coefficient=1.0,
        center_regression=False,
    )
    shifted_loss, _ = cfr_advantage_loss(
        shifted,
        targets,
        support,
        weights,
        pairwise_coefficient=1.0,
        center_regression=False,
    )

    assert correct_loss < shifted_loss
    assert statistics["balanced_sign_accuracy"] == 1.0
    assert statistics["regret_matching_kl"] < 1.0e-8


def test_cfr_context_regret_network_accepts_live_strategy_and_iteration():
    cfg = _pilot_config()
    network = CFRContextRegretNetwork(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    features = torch.randn(2, 8, cfg.height, cfg.width)
    actions = torch.tensor([[1, 62, -1], [120, 182, 244]])
    base = torch.tensor([[0.4, 0.6, 0.0], [0.2, 0.3, 0.5]])
    strategy = torch.tensor([[1.0, 0.0, 0.0], [0.1, 0.2, 0.7]])
    cumulative = torch.tensor([[2.0, 0.0, float("nan")], [0.1, 0.2, 0.7]])
    iterations = torch.tensor([0.25, 1.0])
    support = actions >= 0

    scores = network(
        features, actions, base, strategy, cumulative, iterations, support
    )

    assert scores.shape == actions.shape
    assert torch.isfinite(scores).all()
    assert scores[0, 2] == 0.0
    scores[support].sum().backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in network.parameters()
    )


def test_root_regret_prior_loader_requires_synchronous_first_update(tmp_path):
    cfg = _pilot_config()
    network = CFRContextRegretNetwork(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    checkpoint = {
        "format": "rnad-v4-cfr-context-regret-v2",
        "status": "development_heldout",
        "ranker": network.state_dict(),
        "network_kwargs": {
            "input_channels": 8,
            "hidden_channels": 8,
            "blocks": 1,
        },
        "information_role": "root",
        "target_scale": 1.0,
        "regret_policy_blend": 0.5,
    }
    path = tmp_path / "context.pt"
    torch.save(checkpoint, path)

    with pytest.raises(ValueError, match="accepted independent evaluation"):
        load_cfr_context_root_regret_prior(
            path, torch.nn.Identity(), cfg, eagerness_alpha=1.0
        )

    checkpoint["status"] = "independent_accepted"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="synchronous regret supervision"):
        load_cfr_context_root_regret_prior(
            path, torch.nn.Identity(), cfg, eagerness_alpha=1.0
        )

    checkpoint["instantaneous_regret_target"] = "synchronous"
    checkpoint["iteration_scope"] = "first"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="repeated consensus supervision"):
        load_cfr_context_root_regret_prior(
            path, torch.nn.Identity(), cfg, eagerness_alpha=1.0
        )

    checkpoint["instantaneous_regret_schema"] = (
        "synchronous_consensus_preupdate_v2"
    )
    checkpoint["iteration_scope"] = "all"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="first-iteration supervision"):
        load_cfr_context_root_regret_prior(
            path, torch.nn.Identity(), cfg, eagerness_alpha=1.0
        )

    checkpoint["iteration_scope"] = "first"
    torch.save(checkpoint, path)
    prior, loaded = load_cfr_context_root_regret_prior(
        path, torch.nn.Identity(), cfg, eagerness_alpha=1.0
    )
    assert isinstance(prior, CFRContextRootRegretPrior)
    assert loaded["instantaneous_regret_target"] == "synchronous"


def test_cfr_regret_update_metric_uses_preupdate_cumulative_regrets():
    target = torch.tensor([[1.0, -1.0]])
    support = torch.ones_like(target, dtype=torch.bool)
    preupdate = torch.ones_like(target)

    _loss, correct = cfr_advantage_loss(
        target,
        target,
        support,
        torch.ones(1),
        pairwise_coefficient=1.0,
        center_regression=False,
        preupdate_cumulative_regrets=preupdate,
    )
    _loss, no_update = cfr_advantage_loss(
        torch.zeros_like(target),
        target,
        support,
        torch.ones(1),
        pairwise_coefficient=1.0,
        center_regression=False,
        preupdate_cumulative_regrets=preupdate,
    )

    assert correct["regret_update_kl"] < 1.0e-8
    assert no_update["regret_update_kl"] == pytest.approx(np.log(2.0))
    assert correct["no_update_regret_kl"] == pytest.approx(np.log(2.0))


def test_cfr_evaluation_is_invariant_to_batch_partitioning():
    prepared = {
        "features": np.zeros((3, 1, 1, 1), dtype=np.float32),
        "base_probabilities": np.asarray(
            [[0.6, 0.4], [0.2, 0.8], [0.5, 0.5]], dtype=np.float32
        ),
    }
    arrays = {
        "actions": np.asarray([[0, 1], [0, 1], [0, 1]], dtype=np.int64),
        "candidate_mask": np.ones((3, 2), dtype=bool),
        "targets": np.asarray(
            [[1.0, -1.0], [-0.25, 0.25], [0.5, -0.5]], dtype=np.float32
        ),
        "sample_weights": np.asarray([1.0, 64.0, 2.0], dtype=np.float32),
        "solver_strategies": np.full((3, 2), 0.5, dtype=np.float32),
        "solver_iteration_fractions": np.asarray(
            [1.0 / 64.0, 1.0, 0.5], dtype=np.float32
        ),
        "preupdate_cumulative_regrets": np.ones((3, 2), dtype=np.float32),
    }
    common = {
        "device": "cpu",
        "target_scale": 1.0,
        "pairwise_coefficient": 1.0,
        "center_regression": False,
        "condition_on_solver_context": True,
        "sign_coefficient": 0.25,
        "regret_policy_coefficient": 1.0,
        "regret_policy_temperature": 0.1,
        "regret_policy_blend": 0.5,
        "use_zero_scores": True,
    }
    rows = np.arange(3, dtype=np.int64)

    per_row = evaluate_cfr_advantage(
        torch.nn.Identity(), prepared, arrays, rows, batch_size=1, **common
    )
    all_rows = evaluate_cfr_advantage(
        torch.nn.Identity(), prepared, arrays, rows, batch_size=3, **common
    )

    assert per_row.keys() == all_rows.keys()
    for key in per_row:
        assert per_row[key] == pytest.approx(all_rows[key], abs=1.0e-7)


def test_cfr_dataset_accepts_regret_only_nonroot_information_sets():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=904)
    player = env.current_player
    legal = env.legal_actions(player)[:2]
    actions = np.asarray(
        [[legal[0], legal[1], -1], [legal[0], legal[1], -1]], dtype=np.int64
    )
    data = {
        "obs": np.stack([env.observe(player), env.observe(player)]),
        "action_mask": np.stack(
            [env.legal_mask(player), env.legal_mask(player)]
        ),
        "player": np.asarray([player, player], dtype=np.int8),
        "game_id": np.asarray([1, 2], dtype=np.int32),
        "sample_weight": np.ones(2, dtype=np.float32),
        "cfr_actions": actions,
        "cfr_action_values": np.asarray(
            [[0.2, -0.1, np.nan], [np.nan, np.nan, np.nan]],
            dtype=np.float32,
        ),
        "cfr_action_advantages": np.asarray(
            [[0.15, -0.15, np.nan], [np.nan, np.nan, np.nan]],
            dtype=np.float32,
        ),
        "cfr_cumulative_regrets": np.asarray(
            [[0.3, 0.0, np.nan], [np.nan, np.nan, np.nan]], dtype=np.float32
        ),
        "cfr_instantaneous_regrets": np.asarray(
            [[np.nan, np.nan, np.nan], [-0.1, 0.1, np.nan]], dtype=np.float32
        ),
        "cfr_player_role": np.asarray([0, 1], dtype=np.int8),
        "topk_actions": actions.copy(),
        "topk_scores": np.asarray(
            [
                [np.log(0.25), np.log(0.75), -np.inf],
                [np.log(0.5), np.log(0.5), -np.inf],
            ],
            dtype=np.float32,
        ),
        "cfr_iteration": np.asarray([1, 2], dtype=np.int16),
        "cfr_iterations": np.asarray(4, dtype=np.int16),
        "leaky": np.zeros(2, dtype=bool),
    }

    arrays = canonicalize_cfr_advantage_dataset(
        data, cfg, eagerness_alpha=2.0
    )

    assert len(arrays["observations"]) == 2
    assert np.isnan(arrays["advantages"][1, :2]).all()
    assert np.isnan(arrays["cumulative_regrets"][1, :2]).all()
    np.testing.assert_allclose(
        arrays["instantaneous_regrets"][1, :2], [-0.1, 0.1]
    )
    np.testing.assert_array_equal(arrays["player_roles"], [0, 1])
    np.testing.assert_allclose(
        arrays["solver_strategies"], [[0.25, 0.75, 0.0], [0.5, 0.5, 0.0]]
    )
    np.testing.assert_allclose(arrays["solver_iteration_fractions"], [0.25, 0.5])


def test_external_regret_reservoir_selection_balances_traverser_roles():
    samples = [
        SimpleNamespace(traverser=role, sample_id=role * 100 + index)
        for role in (0, 1)
        for index in range(10)
    ]

    selected = select_external_regret_samples(
        samples, 8, np.random.default_rng(905)
    )

    assert len(selected) == 8
    assert sum(sample.traverser == 0 for sample in selected) == 4
    assert sum(sample.traverser == 1 for sample in selected) == 4
    assert len({sample.sample_id for sample in selected}) == 8


def test_external_regret_audit_checks_strategy_residual_and_zero_support_actions():
    instantaneous = np.asarray([[-3.0, 1.0, 7.0, np.nan]], dtype=np.float32)
    data = {
        "action_mask": np.asarray([[0, 1, 1, 1]], dtype=np.float32),
        "game_id": np.asarray([1], dtype=np.int32),
        "winner": np.asarray([0], dtype=np.int8),
        "sample_weight": np.asarray([3.0], dtype=np.float32),
        "topk_actions": np.asarray([[1, 2, -1, -1]], dtype=np.int64),
        "topk_scores": np.asarray(
            [[np.log(0.25), np.log(0.75), -np.inf, -np.inf]], dtype=np.float32
        ),
        "cfr_actions": np.asarray([[1, 2, 3, -1]], dtype=np.int64),
        "cfr_cumulative_regrets": np.full((1, 4), np.nan, dtype=np.float32),
        "cfr_instantaneous_regrets": instantaneous,
        "cfr_preupdate_cumulative_regrets": np.asarray(
            [[0.25, 0.75, 0.0, np.nan]], dtype=np.float32
        ),
        "cfr_iteration": np.asarray([3], dtype=np.int16),
        "cfr_chance_sampling_reach": np.asarray([1.0 / 3.0], dtype=np.float32),
        "cfr_opponent_sampling_reach": np.asarray([0.5], dtype=np.float32),
        "cfr_is_external": np.asarray([True]),
        "cfr_player_role": np.asarray([1], dtype=np.int8),
        "cfr_depth": np.asarray([1], dtype=np.int8),
        "leaky": np.asarray([False]),
        "target_mode": np.asarray("cfr_external_sampling_instantaneous_regret"),
        "regret_target": np.asarray("external"),
        "external_regret_schema": np.asarray("preupdate_cumulative_v2"),
    }

    statistics = audit_external_regret_dataset(data)

    assert statistics["rows"] == 1
    assert statistics["strategy_zero_action_fraction"] == pytest.approx(1.0 / 3.0)
    assert statistics["weighted_regret_residual_max"] < 1.0e-6
    assert statistics["has_preupdate_cumulative_regrets"] is True
    assert statistics["preupdate_strategy_residual_max"] < 1.0e-6
    broken = dict(data)
    broken_target = instantaneous.copy()
    broken_target[:, :3] += 1.0
    broken["cfr_instantaneous_regrets"] = broken_target
    with pytest.raises(ValueError, match="zero residual"):
        audit_external_regret_dataset(broken)


def test_synchronous_regret_audit_accepts_exact_full_traversal_update():
    data = {
        "action_mask": np.asarray([[0, 1, 1]], dtype=np.float32),
        "game_id": np.asarray([1], dtype=np.int32),
        "winner": np.asarray([0], dtype=np.int8),
        "sample_weight": np.asarray([1.0], dtype=np.float32),
        "topk_actions": np.asarray([[1, 2]], dtype=np.int64),
        "topk_scores": np.asarray([[np.log(0.5), np.log(0.5)]], dtype=np.float32),
        "cfr_actions": np.asarray([[1, 2]], dtype=np.int64),
        "cfr_cumulative_regrets": np.full((1, 2), np.nan, dtype=np.float32),
        "cfr_instantaneous_regrets": np.asarray([[2.0, -2.0]], dtype=np.float32),
        "cfr_preupdate_cumulative_regrets": np.asarray(
            [[0.0, 0.0]], dtype=np.float32
        ),
        "cfr_iteration": np.asarray([1], dtype=np.int16),
        "cfr_chance_sampling_reach": np.asarray([np.nan], dtype=np.float32),
        "cfr_opponent_sampling_reach": np.asarray([np.nan], dtype=np.float32),
        "cfr_is_external": np.asarray([False]),
        "cfr_player_role": np.asarray([0], dtype=np.int8),
        "cfr_depth": np.asarray([0], dtype=np.int8),
        "leaky": np.asarray([False]),
        "target_mode": np.asarray("cfr_synchronous_instantaneous_regret"),
        "regret_target": np.asarray("synchronous"),
        "instantaneous_regret_schema": np.asarray(
            "synchronous_full_traversal_preupdate_v1"
        ),
    }

    statistics = audit_instantaneous_regret_dataset(data)

    assert statistics["regret_target"] == "synchronous"
    assert statistics["weighted_regret_residual_max"] < 1.0e-7
    assert statistics["chance_reach_min"] is None
    with pytest.raises(ValueError, match="expected an external"):
        audit_external_regret_dataset(data)


def test_synchronous_consensus_averages_labels_and_audits_dispersion():
    information_state = CFRInformationSetRecord(
        information_set=b"root",
        player=0,
        player_role=0,
        depth=0,
        move_count=0,
        observation=np.zeros((2, 2, 2), dtype=np.float32),
        legal_mask=np.asarray([0.0, 1.0, 1.0], dtype=np.float32),
        actions=(1, 2),
        average_strategy=np.asarray([0.5, 0.5], dtype=np.float32),
        cumulative_regrets=np.asarray([0.0, 0.0], dtype=np.float32),
        occurrences=2,
        is_root=True,
    )
    samples = [
        CFRInstantaneousRegretRecord(
            information_state=information_state,
            regrets=np.asarray(regrets, dtype=np.float32),
            cumulative_regrets=np.asarray([0.0, 0.0], dtype=np.float32),
            strategy=np.asarray([0.5, 0.5], dtype=np.float32),
            iteration=1,
            traverser=0,
            chance_sampling_reach=float("nan"),
            opponent_sampling_reach=float("nan"),
        )
        for regrets in ([1.0, -1.0], [3.0, -3.0])
    ]

    averaged, dispersion = average_synchronous_root_samples(samples)

    np.testing.assert_allclose(averaged.regrets, [2.0, -2.0])
    np.testing.assert_allclose(dispersion, [1.0, 1.0])
    data = {
        "action_mask": np.asarray([[0, 1, 1]], dtype=np.float32),
        "game_id": np.asarray([1], dtype=np.int32),
        "winner": np.asarray([0], dtype=np.int8),
        "sample_weight": np.asarray([1.0], dtype=np.float32),
        "topk_actions": np.asarray([[1, 2]], dtype=np.int64),
        "topk_scores": np.asarray([[np.log(0.5), np.log(0.5)]], dtype=np.float32),
        "cfr_actions": np.asarray([[1, 2]], dtype=np.int64),
        "cfr_cumulative_regrets": np.full((1, 2), np.nan, dtype=np.float32),
        "cfr_instantaneous_regrets": averaged.regrets[None],
        "cfr_instantaneous_regret_std": dispersion[None],
        "cfr_preupdate_cumulative_regrets": np.asarray(
            [[0.0, 0.0]], dtype=np.float32
        ),
        "cfr_iteration": np.asarray([1], dtype=np.int16),
        "cfr_chance_sampling_reach": np.asarray([np.nan], dtype=np.float32),
        "cfr_opponent_sampling_reach": np.asarray([np.nan], dtype=np.float32),
        "cfr_is_external": np.asarray([False]),
        "cfr_player_role": np.asarray([0], dtype=np.int8),
        "cfr_depth": np.asarray([0], dtype=np.int8),
        "cfr_is_root": np.asarray([True]),
        "cfr_consensus_repeats": np.asarray([2], dtype=np.int16),
        "label_samples": np.asarray([6], dtype=np.int16),
        "root_samples": np.asarray(3, dtype=np.int16),
        "synchronous_regret_repeats": np.asarray(2, dtype=np.int16),
        "leaky": np.asarray([False]),
        "target_mode": np.asarray("cfr_synchronous_instantaneous_regret"),
        "regret_target": np.asarray("synchronous"),
        "instantaneous_regret_schema": np.asarray(
            "synchronous_consensus_preupdate_v2"
        ),
    }

    statistics = audit_instantaneous_regret_dataset(data)

    assert statistics["consensus_repeats"] == 2
    assert statistics["consensus_regret_std_mean"] == pytest.approx(1.0)
    assert statistics["consensus_regret_standard_error_mean"] == pytest.approx(
        1.0 / np.sqrt(2.0)
    )


def test_synchronous_repeatability_metrics_reward_identical_group_means():
    repeated = np.asarray(
        [[1.0, -1.0], [1.0, -1.0], [1.0, -1.0], [1.0, -1.0]],
        dtype=np.float32,
    )

    metrics = _repeatability_metrics([repeated], width=2)

    assert metrics["single_sample_vs_leave_one_out_mean"]["best"]["pair_accuracy"] == 1.0
    assert metrics["single_sample_vs_leave_one_out_mean"]["best"]["regret_update_kl"] < 1e-8
    assert metrics["independent_group_agreement"]["1"]["best"]["balanced_sign_accuracy"] == 1.0
    assert metrics["independent_group_agreement"]["2"]["best"]["top1_accuracy"] == 1.0


def test_cfr_dataset_manifest_resolves_relative_game_shards(tmp_path):
    first = tmp_path / "part-000.npz"
    second = tmp_path / "part-001.npz"
    np.savez(first, marker=np.asarray(0))
    np.savez(second, marker=np.asarray(1))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "format": "public-belief-cfr-shards-v1",
                "shards": [{"path": first.name}, {"path": second.name}],
            }
        ),
        encoding="utf-8",
    )

    assert resolve_cfr_dataset_paths([str(manifest)]) == [
        first.resolve(),
        second.resolve(),
    ]


def test_cfr_advantage_prior_ranks_only_legal_actions():
    cfg = _pilot_config(max_moves=4)
    backbone = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    ranker = SupportActionRanker(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    prior = CFRAdvantagePrior(
        backbone, ranker, cfg, eagerness_alpha=2.0
    )
    env = JunqiEnv(cfg)
    env.reset(seed=119)

    ranked = prior.rank_actions(env, env.current_player, limit=5)
    proposal = env.legal_actions(env.current_player)[:4]
    proposal_scores = prior.score_actions(env, env.current_player, proposal)

    assert len(ranked) == 5
    assert len({action for _score, action in ranked}) == 5
    assert all(action in env.legal_actions(env.current_player) for _score, action in ranked)
    assert proposal_scores.shape == (4,)
    assert np.all(np.isfinite(proposal_scores))


def test_cfr_context_root_prior_returns_calibrated_nonnegative_regrets():
    cfg = _pilot_config(max_moves=4)
    backbone = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    network = CFRContextRegretNetwork(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    with torch.no_grad():
        network.score_head[-1].bias.fill_(1.0)
    prior = CFRContextRootRegretPrior(
        backbone,
        network,
        cfg,
        eagerness_alpha=2.0,
        target_scale=0.2,
        policy_blend=0.8,
    )
    env = JunqiEnv(cfg)
    env.reset(seed=120)
    actions = tuple(env.legal_actions(env.current_player)[:3])

    regrets = prior(env, env.current_player, actions, 64)

    np.testing.assert_allclose(regrets, np.full(3, 0.2), atol=1.0e-6)
    np.testing.assert_allclose(prior.last_raw_regrets, regrets)
    np.testing.assert_allclose(prior.last_initial_regrets, regrets)


def test_recovered_pool_cfr_prior_compresses_only_proposed_legal_actions():
    cfg = _pilot_config(max_moves=4)
    backbone = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    ranker = SupportActionRanker(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    prior = CFRAdvantagePrior(
        backbone, ranker, cfg, eagerness_alpha=2.0
    )
    pooled = RecoveredPoolCFRAdvantagePrior(
        prior,
        pool_multiplier=2,
        search_depth=1,
        search_top_k=4,
        candidate_samples=1,
        seed=120,
    )
    env = JunqiEnv(cfg)
    env.reset(seed=121)

    ranked = pooled.rank_actions(env, env.current_player, limit=2)

    assert len(ranked) == 2
    assert len({action for _score, action in ranked}) == 2
    assert all(action in env.legal_actions(env.current_player) for _score, action in ranked)


def test_recovered_pool_cfr_prior_rejects_negative_learned_slots():
    cfg = _pilot_config(max_moves=4)
    backbone = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    ranker = SupportActionRanker(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    prior = CFRAdvantagePrior(
        backbone, ranker, cfg, eagerness_alpha=2.0
    )

    try:
        RecoveredPoolCFRAdvantagePrior(prior, learned_slots=-1)
    except ValueError as error:
        assert "slots" in str(error)
    else:
        raise AssertionError("negative learned slots must be rejected")


def test_recovered_pool_cfr_prior_preserves_base_slots_before_learned_slot():
    cfg = _pilot_config(max_moves=4)
    env = JunqiEnv(cfg)
    env.reset(seed=122)
    proposals = env.legal_actions(env.current_player)[:6]

    class FakePrior:
        def score_actions(self, _env, _player, actions):
            assert actions == proposals
            return np.asarray([0.0, 1.0, 2.0, 3.0, 9.0, 4.0])

    class FakeProposal:
        _last_unfiltered_ranked = []

        def rank_actions(self, _env, _player, *, limit=None):
            assert limit == 6
            return [(float(6 - index), action) for index, action in enumerate(proposals)]

    pooled = RecoveredPoolCFRAdvantagePrior(
        FakePrior(),
        pool_multiplier=2,
        search_depth=1,
        search_top_k=6,
        candidate_samples=1,
        learned_slots=1,
        seed=123,
    )
    pooled._proposal = FakeProposal()

    ranked = pooled.rank_actions(env, env.current_player, limit=3)

    assert [action for _score, action in ranked] == [
        proposals[0],
        proposals[1],
        proposals[4],
    ]


def test_support_rerank_agent_produces_legal_action():
    cfg = _pilot_config(max_moves=4)
    backbone = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    ranker = SupportActionRanker(
        cfg, input_channels=8, hidden_channels=8, blocks=1
    )
    agent = SupportRerankAgent(
        backbone,
        cfg,
        ranker,
        threshold=0.03,
        bins=16,
        eagerness_alpha=2.0,
        residual_scale=1.0,
        seed=17,
    )
    env = JunqiEnv(cfg)
    env.reset(seed=18)
    action = agent.act(env, env.current_player)
    assert action in env.legal_actions(env.current_player)
    assert agent.decisions == 1
    assert 1 <= agent.support_sum <= 16


def test_batched_deployment_distribution_matches_numpy_reference():
    rng = np.random.default_rng(712)
    probabilities = rng.random((9, 41))
    probabilities[0] = 1.0
    legal = rng.random((9, 41)) > 0.6
    legal[:, 0] = True
    expected = np.stack(
        [
            prepare_deployment_distribution(
                row, mask, threshold=0.03, bins=16
            )
            for row, mask in zip(probabilities, legal, strict=True)
        ]
    )
    actual = _batched_deployment_distribution(
        torch.as_tensor(probabilities, dtype=torch.float32),
        torch.as_tensor(legal),
        threshold=0.03,
        bins=16,
    )
    np.testing.assert_array_equal(actual.numpy(), expected.astype(np.float32))


def test_deployed_policy_straight_through_preserves_player_permutation():
    cfg = _pilot_config()
    rng = np.random.default_rng(713)
    legal = np.zeros((2, cfg.num_actions), dtype=bool)
    legal[0, rng.choice(cfg.num_actions, size=37, replace=False)] = True
    legal[1, rng.choice(cfg.num_actions, size=43, replace=False)] = True
    raw = rng.random((2, cfg.num_actions)).astype(np.float32)
    raw = np.where(legal, raw, 0.0)
    raw /= raw.sum(axis=-1, keepdims=True)
    players = np.asarray([0, 1], dtype=np.int8)
    expected = np.zeros_like(raw)
    for row, player in enumerate(players):
        permutation = np.asarray(
            [
                encoding.canonicalize_action(action, cfg, int(player))
                for action in range(cfg.num_actions)
            ],
            dtype=np.int64,
        )
        expected[row, permutation] = prepare_deployment_distribution(
            raw[row, permutation],
            legal[row, permutation],
            threshold=0.03,
            bins=16,
        )
    raw_tensor = torch.tensor(raw, requires_grad=True)
    actual = _deployed_policy_straight_through(
        raw_tensor,
        torch.as_tensor(legal).reshape(2, cfg.num_cells, cfg.num_cells),
        players,
        cfg=cfg,
        threshold=0.03,
        bins=16,
    )
    np.testing.assert_array_equal(actual.detach().numpy(), expected)
    actual.sum().backward()
    torch.testing.assert_close(raw_tensor.grad, torch.ones_like(raw_tensor))


def test_continuous_runtime_policy_is_exact_raw_policy_with_direct_gradients():
    cfg = _pilot_config()
    raw = torch.rand((2, cfg.num_actions), requires_grad=True)
    legal = torch.zeros((2, cfg.num_actions), dtype=torch.bool)
    legal[:, :17] = True
    normalized = torch.where(legal, raw, torch.zeros_like(raw))
    normalized = normalized / normalized.sum(dim=-1, keepdim=True)
    actual = _runtime_policy_straight_through(
        normalized,
        legal.reshape(2, cfg.num_cells, cfg.num_cells),
        np.asarray([0, 1], dtype=np.int8),
        cfg=cfg,
        mode="continuous",
        threshold=0.9,
        bins=1,
    )
    torch.testing.assert_close(actual, normalized)
    actual[:, 0].sum().backward()
    assert raw.grad is not None
    assert torch.count_nonzero(raw.grad) > 0


def test_thresholded_runtime_policy_matches_numpy_and_has_kept_gradients():
    cfg = _pilot_config()
    raw = torch.tensor(
        [[0.51, 0.29, 0.19, 0.01] + [0.0] * (cfg.num_actions - 4)],
        requires_grad=True,
    )
    legal = torch.zeros((1, cfg.num_actions), dtype=torch.bool)
    legal[:, :4] = True
    actual = _runtime_policy_straight_through(
        raw,
        legal.reshape(1, cfg.num_cells, cfg.num_cells),
        np.asarray([0], dtype=np.int8),
        cfg=cfg,
        mode="thresholded",
        threshold=0.02,
        bins=1,
    )
    expected = torch.tensor([[0.51, 0.29, 0.19, 0.0]]) / 0.99
    torch.testing.assert_close(actual[:, :4], expected)
    actual[0, 0].backward()
    assert raw.grad[0, 0] != 0.0
    assert raw.grad[0, 3] == 0.0


def test_budgeted_runtime_policy_matches_numpy_support_and_direct_gradient():
    cfg = _pilot_config()
    raw = torch.tensor(
        [[0.51, 0.29, 0.19, 0.01] + [0.0] * (cfg.num_actions - 4)],
        requires_grad=True,
    )
    legal = torch.zeros((1, cfg.num_actions), dtype=torch.bool)
    legal[:, :4] = True
    actual = _runtime_policy_straight_through(
        raw,
        legal.reshape(1, cfg.num_cells, cfg.num_cells),
        np.asarray([0], dtype=np.int8),
        cfg=cfg,
        mode="budgeted",
        threshold=0.0,
        bins=4,
    )
    expected = prepare_policy_distribution(
        raw.detach().numpy()[0],
        legal.numpy()[0],
        mode="budgeted",
        threshold=0.0,
        bins=4,
    )
    np.testing.assert_allclose(actual.detach().numpy()[0], expected)
    actual[0, 0].backward()
    assert raw.grad[0, 0] != 0.0
    assert raw.grad[0, 2] == 0.0


def test_anchored_budgeted_runtime_support_cannot_change_with_current_logits():
    cfg = _pilot_config()
    support = torch.tensor(
        [[0.51, 0.29, 0.19, 0.01] + [0.0] * (cfg.num_actions - 4)]
    )
    current = torch.tensor(
        [[0.1, 0.2, 0.6, 0.1] + [0.0] * (cfg.num_actions - 4)],
        requires_grad=True,
    )
    legal = torch.zeros((1, cfg.num_actions), dtype=torch.bool)
    legal[:, :4] = True
    actual = _runtime_policy_straight_through(
        current,
        legal.reshape(1, cfg.num_cells, cfg.num_cells),
        np.asarray([0], dtype=np.int8),
        cfg=cfg,
        mode="anchored_budgeted",
        threshold=0.0,
        bins=4,
        support_raw_joint=support,
    )
    torch.testing.assert_close(
        actual[:, :4], torch.tensor([[1.0 / 3.0, 2.0 / 3.0, 0.0, 0.0]])
    )
    actual[0, 0].backward()
    assert current.grad[0, 0] != 0.0
    assert current.grad[0, 2] == 0.0


def test_continuous_deployment_distillation_penalizes_sparse_tail_mass():
    student = torch.tensor(
        [[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32, requires_grad=True
    )
    target = torch.tensor([[0.75, 0.25, 0.0, 0.0]], dtype=torch.float32)
    loss, metrics = continuous_deployment_distillation_loss(
        student,
        target,
        torch.ones(1),
        tail_mass_coefficient=2.0,
    )
    assert metrics["tail_mass"] == torch.tensor(0.3)
    assert metrics["forward_kl"] > 0.0
    loss.backward()
    assert student.grad is not None
    assert student.grad[0, 2] > 0.0


def test_rnad_network_factorized_policy_is_normalized_and_legal():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    observation, _ = env.reset(seed=4)
    mask = env.factorized_legal_mask()
    network = RNaDPolicyValueNet(
        cfg, channels=16, blocks_per_level=1, policy_embedding=8
    )
    output = network(torch.as_tensor(observation).unsqueeze(0))
    source, destination, joint = factorized_policy_components(
        output, torch.as_tensor(mask).unsqueeze(0)
    )

    assert output.source_logits.shape == (1, cfg.num_cells)
    assert output.destination_logits.shape == (1, cfg.num_cells, cfg.num_cells)
    assert output.value.shape == (1,)
    assert output.destination_values.shape == (1, cfg.num_cells)
    assert torch.isclose(source.sum(), torch.tensor(1.0))
    assert torch.isclose(joint.sum(), torch.tensor(1.0))
    assert torch.all(joint[0, ~torch.as_tensor(mask).reshape(-1)] == 0.0)
    invalid_sources = ~torch.as_tensor(mask).any(dim=1)
    assert torch.all(destination[0, invalid_sources] == 0.0)


def test_rnad_transformer_torso_preserves_spatial_policy_contract():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    observation, _ = env.reset(seed=41)
    network = RNaDPolicyValueNet(
        cfg,
        channels=32,
        blocks_per_level=1,
        policy_embedding=16,
        torso_type="transformer",
        transformer_layers=2,
        transformer_heads=4,
        transformer_ff_multiplier=2,
    )
    output = network(torch.as_tensor(observation).unsqueeze(0))
    assert output.source_logits.shape == (1, cfg.num_cells)
    assert output.destination_logits.shape == (1, cfg.num_cells, cfg.num_cells)
    assert output.value.shape == (1,)
    assert output.destination_values.shape == (1, cfg.num_cells)
    output.value.sum().backward()
    assert network.torso.position.grad is not None


def test_rnad_encode_and_heads_match_forward_and_gate_features_are_finite():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    observation, _ = env.reset(seed=3)
    legal = env.factorized_legal_mask()
    actions = env.legal_actions()
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    ).eval()
    observation_tensor = torch.as_tensor(observation).unsqueeze(0)
    direct = network(observation_tensor)
    encoded = network.encode(observation_tensor)
    separated = network.heads_from_features(encoded)
    torch.testing.assert_close(direct.source_logits, separated.source_logits)
    torch.testing.assert_close(
        direct.destination_logits, separated.destination_logits
    )
    torch.testing.assert_close(direct.value, separated.value)
    torch.testing.assert_close(
        direct.destination_values, separated.destination_values
    )

    features = extract_residual_gate_features(
        network,
        observation_tensor,
        torch.as_tensor(legal).unsqueeze(0),
        torch.as_tensor([actions[0]]),
        torch.as_tensor([actions[1]]),
    )
    assert features.shape == (1, residual_gate_feature_dim(network))
    assert torch.all(torch.isfinite(features))


def test_zero_initialized_residual_policy_adapter_exactly_matches_backbone():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    observation, _ = env.reset(seed=15)
    backbone = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    ).eval()
    adapter = RNaDResidualPolicyAdapter(
        backbone, hidden_channels=8, blocks=1
    ).eval()
    tensor = torch.as_tensor(observation).unsqueeze(0)
    expected = backbone(tensor)
    actual = adapter(tensor)
    torch.testing.assert_close(actual.source_logits, expected.source_logits)
    torch.testing.assert_close(
        actual.destination_logits, expected.destination_logits
    )
    torch.testing.assert_close(actual.value, expected.value)
    assert not any(parameter.requires_grad for parameter in backbone.parameters())
    assert any(parameter.requires_grad for parameter in adapter.residual.parameters())


def test_residual_gate_ensemble_fails_closed_on_any_confidence_constraint():
    feature_dim = 6

    def constant_member(value):
        member = ResidualGateMember(feature_dim, hidden_dim=4)
        for parameter in member.parameters():
            parameter.data.zero_()
        member.layers[-1].bias.data.fill_(value)
        return member

    features = torch.zeros((1, feature_dim))
    common = {
        "feature_mean": torch.zeros(feature_dim),
        "feature_std": torch.ones(feature_dim),
        "decision_margin": 0.2,
        "max_uncertainty": 1.0,
        "min_positive_fraction": 2.0 / 3.0,
    }
    accepted = ResidualGateEnsemble(
        [constant_member(1.0), constant_member(1.0), constant_member(-0.1)],
        **common,
    )
    assert accepted.decide(features)[0].use_teacher

    high_uncertainty = ResidualGateEnsemble(
        [constant_member(1.0), constant_member(1.0), constant_member(-0.1)],
        **{**common, "max_uncertainty": 0.1},
    )
    assert not high_uncertainty.decide(features)[0].use_teacher
    low_vote = ResidualGateEnsemble(
        [constant_member(1.0), constant_member(-0.1), constant_member(-0.1)],
        **common,
    )
    assert not low_vote.decide(features)[0].use_teacher
    low_margin = ResidualGateEnsemble(
        [constant_member(0.1), constant_member(0.1), constant_member(0.1)],
        **common,
    )
    assert not low_margin.decide(features)[0].use_teacher


def test_probability_provider_decanonicalizes_to_absolute_legal_actions():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=5)
    network = RNaDPolicyValueNet(
        cfg, channels=16, blocks_per_level=1, policy_embedding=8
    )
    provider = RNaDProbabilityProvider(network, cfg)
    for player in (0, 1):
        legal = env.legal_mask(player)
        probabilities = provider(
            env.observe(player), legal, player=player, eagerness=0.3
        )
        assert np.isclose(probabilities.sum(), 1.0)
        assert np.all(probabilities[~legal] == 0.0)


def test_probability_provider_batch_matches_individual_inference():
    cfg = _pilot_config()
    env0 = JunqiEnv(cfg)
    env1 = JunqiEnv(cfg)
    env0.reset(seed=6)
    env1.reset(seed=7)
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    provider = RNaDProbabilityProvider(network, cfg)
    observations = np.stack([env0.observe(0), env1.observe(1)])
    masks = np.stack([env0.legal_mask(0), env1.legal_mask(1)])
    batch = provider.batch(
        observations,
        masks,
        players=np.asarray([0, 1]),
        eagerness=np.asarray([0.1, 0.2]),
    )
    individual = np.stack(
        [
            provider(observations[0], masks[0], player=0, eagerness=0.1),
            provider(observations[1], masks[1], player=1, eagerness=0.2),
        ]
    )
    np.testing.assert_allclose(batch, individual, atol=1.0e-6)


def test_anchored_provider_matches_budgeted_runtime_and_eagerness_input():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=71)
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    raw = RNaDProbabilityProvider(network, cfg)
    support = InterpolatedProbabilityProvider(raw, raw, 0.4)
    provider = AnchoredBudgetedProbabilityProvider(
        raw, support, threshold=0.03, bins=16, eagerness_alpha=2.0
    )
    observation = env.observe(1)
    legal = env.legal_mask(1)
    actual = provider(observation, legal, player=1, eagerness=0.25)
    raw_probabilities = raw(
        observation,
        legal,
        player=1,
        eagerness=eagerness_ratio(0.25, 2.0),
    )
    expected = prepare_policy_distribution(
        raw_probabilities,
        legal,
        mode="budgeted",
        threshold=0.03,
        bins=16,
    )
    np.testing.assert_allclose(actual, expected, atol=1.0e-7)
    assert 1 <= int(np.count_nonzero(actual)) <= 16


def test_search_distillation_targets_are_canonical_legal_and_finite():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=8)
    observations = []
    masks = []
    actions = []
    players = []
    for player in (0, 1):
        legal = env.legal_actions(player)
        observations.append(env.observe(player))
        masks.append(env.legal_mask(player))
        actions.append([legal[0], legal[1]])
        players.append(player)
    data = {
        "obs": np.asarray(observations, dtype=np.float32),
        "action_mask": np.asarray(masks, dtype=bool),
        "player": np.asarray(players),
        "topk_actions": np.asarray(actions),
        "topk_scores": np.asarray([[0.0, -1.0], [0.0, -1.0]]),
        "winner": np.asarray([0, 0]),
        "sample_weight": np.asarray([1.0, 0.5]),
        "game_id": np.asarray([1, 2]),
    }
    arrays = canonicalize_search_dataset(data, cfg)
    np.testing.assert_allclose(arrays["policy_targets"].sum(axis=1), 1.0)
    assert np.all(
        arrays["legal_masks"] | (arrays["policy_targets"] == 0.0)
    )
    np.testing.assert_array_equal(arrays["value_targets"], [1.0, -1.0])

    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    observation = torch.as_tensor(arrays["observations"])
    conditional = torch.as_tensor(
        arrays["legal_masks"].reshape(-1, cfg.num_cells, cfg.num_cells)
    )
    loss, stats = factorized_distillation_loss(
        network(observation),
        conditional,
        torch.as_tensor(arrays["policy_targets"]),
        torch.as_tensor(arrays["value_targets"]),
        torch.as_tensor(arrays["sample_weights"]),
        value_coefficient=0.25,
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in stats.values())
    loss.backward()


def test_search_distillation_recovers_belief_vote_distribution():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=81)
    legal = env.legal_actions(0)[:3]
    counts = np.asarray([5.0, 3.0, 1.0], dtype=np.float32)
    data = {
        "obs": np.asarray([env.observe(0)], dtype=np.float32),
        "action_mask": np.asarray([env.legal_mask(0)], dtype=bool),
        "player": np.asarray([0]),
        "topk_actions": np.asarray([legal]),
        "topk_scores": np.log(counts)[None, :],
        "winner": np.asarray([0]),
        "sample_weight": np.asarray([1.0]),
        "game_id": np.asarray([1]),
    }

    arrays = canonicalize_search_dataset(data, cfg)
    canonical = [encoding.canonicalize_action(action, cfg, 0) for action in legal]

    np.testing.assert_allclose(
        arrays["policy_targets"][0, canonical], counts / counts.sum(), atol=1.0e-6
    )


def test_cfr_strategy_encoding_preserves_exact_behavior_probabilities():
    actions, probabilities, top_actions, top_scores = encode_cfr_strategy(
        [(0.7, 11), (0.3, 17), (0.0, 23)], 4
    )

    np.testing.assert_array_equal(actions, [11, 17, 23])
    np.testing.assert_allclose(probabilities, [0.7, 0.3, 0.0])
    np.testing.assert_array_equal(top_actions, [11, 17, -1, -1])
    np.testing.assert_allclose(np.exp(top_scores[:2]), [0.7, 0.3], atol=1.0e-7)
    assert np.all(np.isneginf(top_scores[2:]))


def test_search_distillation_applies_deployment_eagerness_transform():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=82)
    observation = env.observe(0).copy()
    progress_plane = (
        3 * encoding.NUM_PIECE_TYPES
        + 10
        + encoding.PUBLIC_MOVE_HISTORY_LENGTH
    )
    observation.reshape(encoding.obs_shape(cfg))[progress_plane] = 0.25
    action = env.legal_actions(0)[0]
    data = {
        "obs": observation[None, :],
        "action_mask": env.legal_mask(0)[None, :],
        "player": np.asarray([0]),
        "topk_actions": np.asarray([[action]]),
        "topk_scores": np.asarray([[0.0]]),
        "winner": np.asarray([0]),
        "sample_weight": np.asarray([1.0]),
        "game_id": np.asarray([1]),
    }

    arrays = canonicalize_search_dataset(data, cfg, eagerness_alpha=2.0)
    transformed = arrays["observations"].reshape(
        -1, *encoding.obs_shape(cfg)
    )[0, progress_plane]

    np.testing.assert_allclose(transformed, 1.0 - 0.75**2)


def test_search_dataset_merge_pads_different_sparse_widths():
    narrow = {
        "action": np.asarray([1]),
        "topk_actions": np.asarray([[1, 2]]),
        "topk_scores": np.asarray([[0.0, -1.0]], dtype=np.float32),
    }
    wide = {
        "action": np.asarray([3]),
        "topk_actions": np.asarray([[3, 4, 5]]),
        "topk_scores": np.asarray([[0.0, -1.0, -2.0]], dtype=np.float32),
    }

    merged = merge_search_datasets([narrow, wide])

    np.testing.assert_array_equal(merged["topk_actions"], [[1, 2, -1], [3, 4, 5]])
    assert np.isneginf(merged["topk_scores"][0, 2])


def test_vote_dataset_hardening_uses_plurality_and_confidence():
    data = {
        "action": np.asarray([10, 20]),
        "topk_actions": np.asarray([[10, 11, 12], [20, 21, -1]]),
        "topk_scores": np.asarray(
            [[np.log(5), np.log(3), 0.0], [np.log(6), np.log(3), -np.inf]],
            dtype=np.float32,
        ),
        "label_agreement": np.asarray([5 / 9, 6 / 9], dtype=np.float32),
        "label_margin": np.asarray([2 / 9, 3 / 9], dtype=np.float32),
        "label_samples": np.asarray([9, 9]),
        "sample_weight": np.ones(2, dtype=np.float32),
    }

    hardened = harden_vote_search_dataset(data)

    np.testing.assert_array_equal(hardened["topk_scores"][:, 0], [0.0, 0.0])
    assert np.all(np.isneginf(hardened["topk_scores"][:, 1:]))
    np.testing.assert_allclose(
        hardened["sample_weight"], [(5 / 9) * (2 / 9), (6 / 9) * (3 / 9)]
    )

    ranked = confidence_weight_vote_search_dataset(data)
    np.testing.assert_array_equal(ranked["topk_scores"], data["topk_scores"])
    np.testing.assert_allclose(ranked["sample_weight"], hardened["sample_weight"])


def test_exact_deployment_shift_is_zero_for_identical_networks():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=83)
    arrays = {
        "observations": np.asarray([env.observe(0)], dtype=np.float32),
        "legal_masks": np.asarray([env.legal_mask(0)], dtype=bool),
        "sample_weights": np.asarray([1.0], dtype=np.float32),
    }
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    reference = copy.deepcopy(network)

    stats = evaluate_deployment_policy_shift(
        network,
        reference,
        arrays,
        np.asarray([0]),
        cfg=cfg,
        device="cpu",
        batch_size=1,
        threshold=0.03,
        bins=16,
    )

    assert stats == {
        "forward_kl": 0.0,
        "total_variation": 0.0,
        "support_change": 0.0,
        "top1_change": 0.0,
    }


def test_search_preference_loss_is_canonical_anchored_and_finite():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=9)
    observations = []
    masks = []
    actions = []
    for player in (0, 1):
        legal = env.legal_actions(player)
        observations.append(env.observe(player))
        masks.append(env.legal_mask(player))
        actions.append([legal[1], legal[0], -1])
    data = {
        "obs": np.asarray(observations, dtype=np.float32),
        "action_mask": np.asarray(masks, dtype=bool),
        "player": np.asarray([0, 1]),
        "topk_actions": np.asarray(actions),
        "topk_scores": np.asarray([[0.0, -1.0, -np.inf]] * 2),
        "winner": np.asarray([0, 0]),
        "sample_weight": np.asarray([1.0, 0.5]),
        "game_id": np.asarray([1, 2]),
    }
    arrays = canonicalize_search_preferences(data, cfg)
    for row in range(2):
        ranked = arrays["ranked_actions"][row]
        assert ranked[0] >= 0 and ranked[1] >= 0 and ranked[2] == -1
        assert arrays["legal_masks"][row, ranked[0]]
        assert arrays["legal_masks"][row, ranked[1]]

    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    reference = copy.deepcopy(network).eval().requires_grad_(False)
    observation = torch.as_tensor(arrays["observations"])
    mask = torch.as_tensor(
        arrays["legal_masks"].reshape(-1, cfg.num_cells, cfg.num_cells)
    )
    loss, stats = factorized_preference_loss(
        network(observation),
        reference(observation),
        mask,
        torch.as_tensor(arrays["ranked_actions"]),
        torch.as_tensor(arrays["sample_weights"]),
        beta=1.0,
        anchor_kl_coefficient=0.1,
        sft_coefficient=0.02,
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in stats.values())
    torch.testing.assert_close(stats["anchor_kl"], torch.tensor(0.0))
    loss.backward()
    assert any(parameter.grad is not None for parameter in network.parameters())


def test_anchored_deployment_preference_loss_uses_only_frozen_support():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=91)
    player = 1
    observation = encoding.canonicalize_observation(
        env.observe(player), cfg, player
    )[None, :]
    legal = encoding.canonicalize_mask(
        env.legal_mask(player), cfg, player
    )[None, :]
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    reference = copy.deepcopy(network).eval().requires_grad_(False)
    obs_tensor = torch.as_tensor(observation)
    mask = torch.as_tensor(
        legal.reshape(-1, cfg.num_cells, cfg.num_cells), dtype=torch.bool
    )
    with torch.no_grad():
        _s, _d, reference_raw = factorized_policy_components(
            reference(obs_tensor), mask
        )
        deployed = _runtime_policy_straight_through(
            reference_raw,
            mask,
            np.asarray([player]),
            cfg=cfg,
            mode="anchored_budgeted",
            threshold=0.03,
            bins=16,
            support_raw_joint=reference_raw,
        )
    supported = torch.nonzero(deployed[0] > 0.0).flatten()
    assert len(supported) >= 2
    ranked = torch.full((1, 3), -1, dtype=torch.long)
    ranked[0, :2] = supported[:2]
    loss, stats = anchored_deployment_preference_loss(
        network(obs_tensor),
        reference(obs_tensor),
        mask,
        ranked,
        torch.ones(1),
        np.asarray([player]),
        cfg=cfg,
        threshold=0.03,
        bins=16,
        beta=1.0,
        anchor_kl_coefficient=0.1,
        sft_coefficient=0.02,
    )
    assert torch.isfinite(loss)
    assert stats["eligible_row_rate"] == 1.0
    assert stats["eligible_pairs_per_row"] == 1.0
    torch.testing.assert_close(stats["anchor_kl"], torch.tensor(0.0))
    loss.backward()
    assert any(parameter.grad is not None for parameter in network.parameters())


def test_anchored_deployment_distillation_projects_into_frozen_support():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=92)
    player = 0
    observation = encoding.canonicalize_observation(
        env.observe(player), cfg, player
    )[None, :]
    legal = encoding.canonicalize_mask(
        env.legal_mask(player), cfg, player
    )[None, :]
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    reference = copy.deepcopy(network).eval().requires_grad_(False)
    obs_tensor = torch.as_tensor(observation)
    mask = torch.as_tensor(
        legal.reshape(-1, cfg.num_cells, cfg.num_cells), dtype=torch.bool
    )
    with torch.no_grad():
        _s, _d, reference_raw = factorized_policy_components(
            reference(obs_tensor), mask
        )
        deployed = _runtime_policy_straight_through(
            reference_raw,
            mask,
            np.asarray([player]),
            cfg=cfg,
            mode="anchored_budgeted",
            threshold=0.03,
            bins=16,
            support_raw_joint=reference_raw,
        )
    supported = torch.nonzero(deployed[0] > 0.0).flatten()
    unsupported = torch.nonzero((deployed[0] == 0.0) & torch.as_tensor(legal[0])).flatten()
    assert len(supported) >= 2 and len(unsupported) >= 1
    targets = torch.zeros((1, cfg.num_actions))
    targets[0, supported[0]] = 0.5
    targets[0, supported[1]] = 0.25
    targets[0, unsupported[0]] = 0.25

    loss, stats = anchored_deployment_distillation_loss(
        network(obs_tensor),
        reference(obs_tensor),
        mask,
        targets,
        torch.ones(1),
        np.asarray([player]),
        cfg=cfg,
        threshold=0.03,
        bins=16,
        anchor_kl_coefficient=0.1,
    )

    assert torch.isfinite(loss)
    torch.testing.assert_close(stats["mean_target_coverage"], torch.tensor(0.75))
    torch.testing.assert_close(stats["eligible_row_rate"], torch.tensor(1.0))
    torch.testing.assert_close(stats["anchor_kl"], torch.tensor(0.0))
    loss.backward()
    assert any(parameter.grad is not None for parameter in network.parameters())


def test_gate_distillation_is_canonical_anchored_and_override_only():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=12)
    observations = []
    masks = []
    teachers = []
    students = []
    for player in (0, 1):
        legal = env.legal_actions(player)
        observations.append(env.observe(player))
        masks.append(env.legal_mask(player))
        teachers.append(legal[1] if player == 0 else -1)
        students.append(legal[0])
    arrays = canonicalize_gate_distillation_dataset(
        {
            "obs": np.asarray(observations, dtype=np.float32),
            "action_mask": np.asarray(masks, dtype=bool),
            "player": np.asarray([0, 1]),
            "teacher_action": np.asarray(teachers),
            "student_action": np.asarray(students),
            "gate_override": np.asarray([True, False]),
            "sample_weight": np.asarray([1.5, 1.0], dtype=np.float32),
            "game_id": np.asarray([1, 2]),
        },
        cfg,
    )
    assert arrays["teacher_actions"][1] == -1
    assert arrays["legal_masks"][0, arrays["teacher_actions"][0]]
    assert arrays["legal_masks"][1, arrays["student_actions"][1]]

    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    reference = copy.deepcopy(network).eval().requires_grad_(False)
    observations_tensor = torch.as_tensor(arrays["observations"])
    mask_tensor = torch.as_tensor(
        arrays["legal_masks"].reshape(-1, cfg.num_cells, cfg.num_cells)
    )
    loss, stats = gate_distillation_loss(
        network(observations_tensor),
        reference(observations_tensor),
        mask_tensor,
        torch.as_tensor(arrays["teacher_actions"]),
        torch.as_tensor(arrays["student_actions"]),
        torch.as_tensor(arrays["gate_overrides"]),
        torch.as_tensor(arrays["sample_weights"]),
        beta=1.0,
        anchor_kl_coefficient=1.0,
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in stats.values())
    torch.testing.assert_close(stats["anchor_kl"], torch.tensor(0.0))
    torch.testing.assert_close(
        stats["override_fraction"], torch.tensor(0.5)
    )
    loss.backward()
    assert any(parameter.grad is not None for parameter in network.parameters())


def test_gate_behavior_distillation_corrects_sampling_and_is_finite():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=13)
    observations = []
    masks = []
    students = []
    behavior_actions = []
    for player in (0, 1):
        legal = env.legal_actions(player)
        observations.append(env.observe(player))
        masks.append(env.legal_mask(player))
        students.append(legal[0])
        behavior_actions.append([legal[0], legal[1], -1])
    arrays = canonicalize_gate_behavior_dataset(
        {
            "obs": np.asarray(observations, dtype=np.float32),
            "action_mask": np.asarray(masks, dtype=bool),
            "player": np.asarray([0, 1]),
            "teacher_action": np.asarray([-1, -1]),
            "student_action": np.asarray(students),
            "gate_override": np.asarray([False, False]),
            "sample_weight": np.ones(2, dtype=np.float32),
            "game_id": np.asarray([1, 2]),
            "behavior_top_actions": np.asarray(behavior_actions),
            "behavior_top_probabilities": np.asarray(
                [[0.75, 0.25, 0.0], [0.5, 0.5, 0.0]], dtype=np.float32
            ),
            "sampling_probability": np.asarray([0.1, 1.0], dtype=np.float32),
        },
        cfg,
    )
    np.testing.assert_allclose(arrays["state_weights"], [10.0, 1.0])
    for row in range(2):
        valid = arrays["behavior_actions"][row] >= 0
        assert np.all(
            arrays["legal_masks"][row, arrays["behavior_actions"][row, valid]]
        )

    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    reference = copy.deepcopy(network).eval().requires_grad_(False)
    observation = torch.as_tensor(arrays["observations"])
    conditional = torch.as_tensor(
        arrays["legal_masks"].reshape(-1, cfg.num_cells, cfg.num_cells)
    )
    loss, stats = gate_behavior_distillation_loss(
        network(observation),
        reference(observation),
        conditional,
        torch.as_tensor(arrays["behavior_actions"]),
        torch.as_tensor(arrays["behavior_probabilities"]),
        torch.as_tensor(arrays["state_weights"]),
        anchor_kl_coefficient=1.0,
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in stats.values())
    torch.testing.assert_close(stats["anchor_kl"], torch.tensor(0.0))
    loss.backward()


def test_horizontal_preference_augmentation_is_legal_involution():
    cfg = _pilot_config()
    env = JunqiEnv(cfg)
    env.reset(seed=11)
    player = 1
    legal = env.legal_actions(player)
    data = {
        "obs": np.asarray([env.observe(player)], dtype=np.float32),
        "action_mask": np.asarray([env.legal_mask(player)], dtype=bool),
        "player": np.asarray([player]),
        "topk_actions": np.asarray([[legal[0], legal[1]]]),
        "topk_scores": np.asarray([[0.0, -1.0]]),
        "winner": np.asarray([-1]),
        "sample_weight": np.asarray([1.0]),
        "game_id": np.asarray([7]),
    }
    arrays = canonicalize_search_preferences(data, cfg)
    augmented = augment_preferences_horizontal_mirror(arrays, cfg)
    restored = augment_preferences_horizontal_mirror(
        {key: value[1:] for key, value in augmented.items()}, cfg
    )

    assert len(augmented["observations"]) == 2
    np.testing.assert_array_equal(augmented["game_ids"], [7, 7])
    for action in augmented["ranked_actions"][1]:
        assert augmented["legal_masks"][1, action]
    for key in ("observations", "legal_masks", "ranked_actions"):
        np.testing.assert_array_equal(restored[key][1], arrays[key][0])


def test_full_episode_collection_uses_canonical_legal_actions_and_zero_sum_rewards():
    cfg = _pilot_config(max_moves=6)
    env = JunqiEnv(cfg)
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    trajectory = collect_selfplay_episode(
        env, RNaDProbabilityProvider(network, cfg), seed=10
    )
    trajectory.validate()
    assert 1 <= trajectory.length <= cfg.max_moves
    assert trajectory.observations.shape == (trajectory.length, env.obs_size)
    assert trajectory.legal_masks.shape == (trajectory.length, env.num_actions)
    assert trajectory.deployment_supports.shape == trajectory.legal_masks.shape
    rows = np.arange(trajectory.length)
    assert np.all(trajectory.deployment_supports[rows, trajectory.actions])
    np.testing.assert_allclose(trajectory.rewards.sum(axis=1), 0.0)


def test_residual_gate_episode_records_exact_factorized_behavior():
    cfg = _pilot_config(max_moves=5)
    env = JunqiEnv(cfg)

    class UniformGate:
        def analyze(self, game_env, player):
            from junqi.agents.residual_gate import ResidualGateActionInfo

            legal = game_env.legal_mask(player)
            probabilities = legal.astype(np.float64)
            probabilities /= probabilities.sum()
            return ResidualGateActionInfo(
                deployed_distribution=probabilities,
                student_action=int(np.argmax(probabilities)),
                teacher_action=None,
                decision=None,
            )

    trajectory = collect_residual_gate_episode(env, UniformGate(), seed=14)
    trajectory.validate()
    assert trajectory.length == 5
    np.testing.assert_allclose(
        trajectory.behavior_action_prob,
        trajectory.behavior_source_prob * trajectory.behavior_destination_prob,
    )
    np.testing.assert_allclose(trajectory.rewards.sum(axis=1), 0.0)


def test_synchronous_batch_collects_multiple_complete_episodes():
    cfg = _pilot_config(max_moves=5)
    env = JunqiEnv(cfg)
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    trajectories = collect_synchronous_batch(
        env,
        RNaDProbabilityProvider(network, cfg),
        episodes=3,
        base_seed=20,
    )
    assert len(trajectories) == 3
    assert all(trajectory.length <= cfg.max_moves for trajectory in trajectories)
    for trajectory in trajectories:
        trajectory.validate()


def test_synchronous_batch_passes_repetition_filtered_masks_to_provider():
    cfg = _pilot_config(max_moves=1)
    initial = JunqiEnv(cfg)
    initial.board = Board(cfg)
    initial.current_player = 0
    initial.board.owner[1, 1] = 0
    initial.board.piece[1, 1] = int(Piece.PLATOON)
    initial.board.owner[0, 0] = 0
    initial.board.piece[0, 0] = int(Piece.FLAG)
    initial.board.owner[4, 4] = 1
    initial.board.piece[4, 4] = int(Piece.FLAG)
    initial._public_move_history = [(0, (1, 0), (1, 1), False)]
    reverse = encoding.coords_to_action(1, 1, 2, cfg)
    assert initial.legal_mask(0)[reverse]

    class CapturingBatchProvider:
        def __init__(self):
            self.masks = []

        def batch(self, observations, legal_masks, *, players, eagerness):
            del observations, players, eagerness
            self.masks.append(np.asarray(legal_masks, dtype=bool).copy())
            probabilities = np.asarray(legal_masks, dtype=np.float64)
            return probabilities / probabilities.sum(axis=1, keepdims=True)

    provider = CapturingBatchProvider()
    trajectories = collect_synchronous_batch(
        JunqiEnv(cfg),
        provider,
        episodes=1,
        base_seed=21,
        initial_envs=[initial],
    )

    assert not provider.masks[0][0, reverse]
    assert provider.masks[0][0].sum() > 0
    trajectories[0].validate()


def test_policy_mode_probability_provider_matches_budgeted_runtime_contract():
    cfg = _pilot_config(max_moves=4)
    env = JunqiEnv(cfg)
    env.reset(seed=22)
    legal = env.legal_mask(0)

    class CapturingProvider:
        def __init__(self):
            self.eagerness = None

        def batch(self, observations, legal_masks, *, players, eagerness):
            del observations, players
            self.eagerness = np.asarray(eagerness).copy()
            weights = np.arange(1, env.num_actions + 1, dtype=np.float64)
            return np.stack(
                [np.where(mask, weights, 0.0) for mask in legal_masks]
            )

    raw = CapturingProvider()
    provider = PolicyModeProbabilityProvider(
        raw,
        mode="budgeted",
        threshold=0.03,
        bins=16,
        eagerness_alpha=2.0,
    )
    actual = provider(
        env.observe(0), legal, player=0, eagerness=0.5
    )
    raw_distribution = np.where(
        legal,
        np.arange(1, env.num_actions + 1, dtype=np.float64),
        0.0,
    )
    expected = prepare_policy_distribution(
        raw_distribution,
        legal,
        mode="budgeted",
        threshold=0.03,
        bins=16,
    )
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(raw.eagerness, [eagerness_ratio(0.5, 2.0)])


def test_uniform_mixture_provider_uses_legal_behavior_and_delegates_eagerness():
    class FixedProvider:
        def transform_eagerness(self, value):
            return 2.0 * value

        def batch(self, observations, legal_masks, *, players, eagerness):
            del observations, legal_masks, players, eagerness
            return np.asarray([[0.9, 0.1, 0.0], [0.0, 0.2, 0.8]])

    provider = UniformMixtureProbabilityProvider(FixedProvider(), epsilon=0.2)
    actual = provider.batch(
        np.zeros((2, 1), dtype=np.float32),
        np.asarray([[True, True, False], [False, True, True]]),
        players=np.asarray([0, 1]),
        eagerness=np.asarray([0.1, 0.2]),
    )
    np.testing.assert_allclose(actual[0], [0.82, 0.18, 0.0])
    np.testing.assert_allclose(actual[1], [0.0, 0.26, 0.74])
    assert provider.transform_eagerness(0.25) == 0.5


def test_uniform_mixture_provider_rejects_invalid_epsilon():
    with pytest.raises(ValueError, match="epsilon"):
        UniformMixtureProbabilityProvider(object(), epsilon=1.0)


def test_population_batch_keeps_whole_game_assignments_and_balances_strata():
    cfg = _pilot_config(max_moves=4)
    candidate = RNaDProbabilityProvider(
        RNaDPolicyValueNet(
            cfg, channels=8, blocks_per_level=1, policy_embedding=8
        ),
        cfg,
    )
    opponents = [
        RNaDProbabilityProvider(
            RNaDPolicyValueNet(
                cfg, channels=8, blocks_per_level=1, policy_embedding=8
            ),
            cfg,
        )
        for _ in range(2)
    ]
    opponent_indices = [0, 0, 1, 1, 0, 0, 1, 1]
    candidate_players = [0, 1, 0, 1, 0, 1, 0, 1]
    trajectories = collect_population_batch(
        JunqiEnv(cfg),
        candidate,
        opponents,
        opponent_indices=opponent_indices,
        candidate_players=candidate_players,
        base_seed=23,
    )

    assert len(trajectories) == 8
    for index, trajectory in enumerate(trajectories):
        trajectory.validate()
        assert trajectory.opponent_index == opponent_indices[index]
        assert trajectory.candidate_player == candidate_players[index]
        np.testing.assert_array_equal(
            trajectory.learning_mask,
            trajectory.actors == candidate_players[index],
        )
        assert trajectory.behavior_source_policy.shape == (
            trajectory.length,
            cfg.num_cells,
        )
        assert trajectory.behavior_destination_policy.shape == (
            trajectory.length,
            cfg.num_cells,
        )

    selected = select_population_balanced_batch(
        trajectories,
        batch_size=4,
        opponent_count=2,
        seed=24,
    )
    counts = {
        (opponent, player): sum(
            trajectory.opponent_index == opponent
            and trajectory.candidate_player == player
            for trajectory in selected
        )
        for opponent in (0, 1)
        for player in (0, 1)
    }
    assert set(counts.values()) == {1}


def test_outcome_stratified_batch_prefers_decisive_games():
    cfg = _pilot_config(max_moves=3)
    env = JunqiEnv(cfg)
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    base = collect_synchronous_batch(
        env,
        RNaDProbabilityProvider(network, cfg),
        episodes=6,
        base_seed=30,
    )
    decisive = []
    for index, trajectory in enumerate(base):
        rewards = trajectory.rewards.copy()
        if index < 3:
            rewards[-1] = np.asarray([1.0, -1.0])
        decisive.append(replace(trajectory, rewards=rewards))
    selected = select_outcome_stratified_batch(
        decisive, batch_size=4, decisive_quota=2, seed=4
    )
    assert len(selected) == 4
    assert sum(np.any(trajectory.rewards) for trajectory in selected) >= 2


def test_decisive_suffix_curriculum_restarts_from_exact_hidden_state():
    cfg = _pilot_config(max_moves=8)
    env = JunqiEnv(cfg)
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    provider = RNaDProbabilityProvider(network, cfg)
    original = collect_synchronous_batch(
        env,
        provider,
        episodes=1,
        base_seed=40,
        capture_snapshots=True,
    )[0]
    rewards = original.rewards.copy()
    rewards[-1] = np.asarray([1.0, -1.0])
    decisive = replace(original, rewards=rewards)

    starts = select_decisive_suffix_starts(
        [decisive], horizon=3, count=2, seed=5
    )
    expected_index = max(0, decisive.length - 3)
    assert len(starts) == 2
    assert starts[0].move_count == decisive.snapshots[expected_index].move_count
    np.testing.assert_array_equal(
        starts[0].observe(0), decisive.snapshots[expected_index].observe(0)
    )
    np.testing.assert_array_equal(
        starts[0].board.piece, decisive.snapshots[expected_index].board.piece
    )

    suffixes = collect_synchronous_batch(
        env,
        provider,
        episodes=2,
        base_seed=50,
        initial_envs=starts,
    )
    assert all(1 <= trajectory.length <= 3 for trajectory in suffixes)
    assert all(trajectory.snapshots is None for trajectory in suffixes)
    for trajectory in suffixes:
        trajectory.validate()


def test_rnad_learner_executes_finite_update_and_polyak_step():
    cfg = _pilot_config(max_moves=4)
    learner = RNADLearner(
        cfg,
        channels=8,
        blocks_per_level=1,
        policy_embedding=8,
        hyperparameters=RNADHyperparameters(
            learning_rate=1.0e-3,
            target_tau=0.5,
            neurd_beta=10.0,
            gradient_clip=100.0,
        ),
    )
    env = JunqiEnv(cfg)
    trajectory = collect_selfplay_episode(
        env, learner.probability_provider(), seed=12
    )
    rewards = trajectory.rewards.copy()
    rewards[-1] = np.asarray([1.0, -1.0])
    trajectory = replace(trajectory, rewards=rewards)
    before = next(learner.target_network.parameters()).detach().clone()
    stats = learner.train_batch([trajectory])
    after = next(learner.target_network.parameters()).detach().clone()

    assert all(np.isfinite(value) for value in stats.values())
    assert stats["steps"] == trajectory.length
    assert stats["policy_gradient_norm"] > 0.0
    assert stats["value_gradient_norm"] > 0.0
    assert stats["torso_policy_gradient_norm"] > 0.0
    assert stats["torso_value_gradient_norm"] > 0.0
    assert -1.0 <= stats["torso_policy_value_gradient_cosine"] <= 1.0
    assert not torch.equal(before, after)
    assert learner.update_count == 1

    learner.advance_reference_policy()
    assert learner.reference_alpha == 0.0
    assert learner.outer_iteration == 1


def test_population_rnad_backpropagates_only_candidate_rows():
    cfg = _pilot_config(max_moves=4)
    learner = RNADLearner(
        cfg,
        channels=8,
        blocks_per_level=1,
        policy_embedding=8,
        hyperparameters=RNADHyperparameters(
            learning_rate=1.0e-3,
            target_tau=0.5,
            neurd_beta=10.0,
            gradient_clip=100.0,
        ),
    )
    opponent = RNaDProbabilityProvider(
        RNaDPolicyValueNet(
            cfg, channels=8, blocks_per_level=1, policy_embedding=8
        ),
        cfg,
    )
    trajectories = collect_population_batch(
        JunqiEnv(cfg),
        learner.deployment_probability_provider(),
        [opponent],
        opponent_indices=[0, 0],
        candidate_players=[0, 1],
        base_seed=25,
    )
    decisive = []
    for trajectory in trajectories:
        rewards = trajectory.rewards.copy()
        candidate = int(trajectory.candidate_player)
        rewards[-1, candidate] = 1.0
        rewards[-1, 1 - candidate] = -1.0
        decisive.append(replace(trajectory, rewards=rewards))
    learning_mask = np.concatenate(
        [trajectory.learning_mask for trajectory in decisive]
    )
    assert np.any(learning_mask) and np.any(~learning_mask)

    captured = []

    def retain_output_gradients(_module, _inputs, output):
        output.source_logits.retain_grad()
        output.destination_logits.retain_grad()
        output.value.retain_grad()
        output.destination_values.retain_grad()
        captured.append(output)

    handle = learner.network.register_forward_hook(retain_output_gradients)
    try:
        stats = learner.train_batch(decisive)
    finally:
        handle.remove()

    output = captured[-1]
    frozen_rows = torch.as_tensor(~learning_mask)
    learner_rows = torch.as_tensor(learning_mask)
    for gradient in (
        output.source_logits.grad,
        output.destination_logits.grad,
        output.value.grad,
        output.destination_values.grad,
    ):
        assert gradient is not None
        assert torch.count_nonzero(gradient[frozen_rows]) == 0
    assert torch.count_nonzero(output.source_logits.grad[learner_rows]) > 0
    assert stats["opponent_ratio_error_max"] < 1.0e-12
    assert 0.0 < stats["learning_fraction"] < 1.0


def test_anchored_rnad_learner_uses_stored_joint_support_end_to_end():
    cfg = _pilot_config(max_moves=4)
    learner = RNADLearner(
        cfg,
        channels=8,
        blocks_per_level=1,
        policy_embedding=8,
        hyperparameters=RNADHyperparameters(
            learning_rate=1.0e-3,
            target_tau=0.5,
            neurd_beta=10.0,
            gradient_clip=100.0,
        ),
        deployment_mode="anchored_budgeted",
        deployment_threshold=0.03,
        deployment_bins=16,
    )
    trajectory = collect_selfplay_episode(
        JunqiEnv(cfg),
        learner.deployment_probability_provider(eagerness_alpha=2.0),
        seed=72,
    )
    rewards = trajectory.rewards.copy()
    rewards[-1] = np.asarray([1.0, -1.0])
    trajectory = replace(trajectory, rewards=rewards)
    assert np.all(trajectory.deployment_supports.sum(axis=1) <= 16)
    stats = learner.train_batch([trajectory])
    assert all(np.isfinite(value) for value in stats.values())
    assert stats["importance_ratio_p99"] < 1.0001
    assert stats["deployment_support_mean"] <= 16.0


def test_rnad_checkpoint_loads_deployable_network(tmp_path):
    cfg = _pilot_config(max_moves=4)
    learner = RNADLearner(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    checkpoint = tmp_path / "rnad.pt"
    learner.save(checkpoint)
    loaded = load_rnad_network_checkpoint(checkpoint, cfg)
    for expected, actual in zip(
        learner.network.parameters(), loaded.parameters(), strict=True
    ):
        torch.testing.assert_close(expected, actual)
    assert not loaded.training


def test_policy_distill_checkpoint_loads_continuous_provider(tmp_path):
    cfg = _pilot_config(max_moves=4)
    network = RNaDPolicyValueNet(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    checkpoint = tmp_path / "policy_distill.pt"
    torch.save(
        {
            "format": "rnad-v4-policy-distill-v1",
            "network_kwargs": {
                "channels": 8,
                "blocks_per_level": 1,
                "policy_embedding": 8,
            },
            "network": network.state_dict(),
        },
        checkpoint,
    )
    provider = load_rnad_deployment_probability_provider(checkpoint, cfg)
    env = JunqiEnv(cfg)
    observation, _info = env.reset(seed=17)
    legal = env.legal_mask(0)
    probabilities = provider(
        observation, legal, player=0, eagerness=0.25
    )
    assert np.isclose(probabilities.sum(), 1.0)
    assert np.all(probabilities[~legal] == 0.0)


def test_rnad_checkpoint_reconstructs_anchored_collection_provider(tmp_path):
    cfg = _pilot_config(max_moves=4)
    learner = RNADLearner(
        cfg,
        channels=8,
        blocks_per_level=1,
        policy_embedding=8,
        deployment_mode="anchored_budgeted",
        deployment_threshold=0.03,
        deployment_bins=16,
    )
    learner.reference_alpha = 0.4
    with torch.no_grad():
        next(learner.network.parameters()).add_(0.01)
        next(learner.reference_network.parameters()).sub_(0.01)
    checkpoint = tmp_path / "anchored.pt"
    learner.save(checkpoint)
    loaded = load_rnad_deployment_probability_provider(
        checkpoint, cfg, eagerness_alpha=2.0
    )
    expected = learner.deployment_probability_provider(eagerness_alpha=2.0)
    env = JunqiEnv(cfg)
    env.reset(seed=29)
    observation = env.observe(0)
    legal = env.legal_mask(0)
    kwargs = {"player": 0, "eagerness": 0.5}
    np.testing.assert_allclose(
        loaded(observation, legal, **kwargs),
        expected(observation, legal, **kwargs),
        atol=1.0e-7,
    )


def test_rnad_checkpoint_resumes_all_training_networks_and_counters(tmp_path):
    cfg = _pilot_config(max_moves=4)
    learner = RNADLearner(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    learner.update_count = 17
    learner.outer_iteration = 3
    learner.reference_alpha = 0.4
    checkpoint = tmp_path / "resume.pt"
    learner.save(checkpoint)

    resumed = RNADLearner(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    resumed.load_training_state(checkpoint)
    assert resumed.update_count == 17
    assert resumed.outer_iteration == 3
    assert resumed.reference_alpha == 0.4
    for expected_network, actual_network in (
        (learner.network, resumed.network),
        (learner.target_network, resumed.target_network),
        (learner.reference_network, resumed.reference_network),
        (learner.previous_reference_network, resumed.previous_reference_network),
    ):
        for expected, actual in zip(
            expected_network.parameters(), actual_network.parameters(), strict=True
        ):
            torch.testing.assert_close(expected, actual)


def test_anchored_teacher_ppo_collects_and_updates_finite_policy(tmp_path):
    cfg = _pilot_config(max_moves=4)
    learner = RNADLearner(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    checkpoint = tmp_path / "behavior.pt"
    learner.save(checkpoint)
    cfg_dict = {
        "height": cfg.height,
        "width": cfg.width,
        "setup_rows": cfg.setup_rows,
        "board_type": cfg.board_type,
        "max_moves": cfg.max_moves,
        "belief_version": cfg.belief_version,
        "shaping": cfg.shaping,
        "draw_penalty": cfg.draw_penalty,
        "pieces": {piece.name: count for piece, count in cfg.pieces.items()},
    }
    trajectories = collect_teacher_ppo_chunk(
        cfg_dict,
        str(checkpoint),
        "random",
        [0, 1],
        base_seed=100,
        worker_index=0,
        eagerness_alpha=2.0,
        deployment_threshold=0.03,
        deployment_bins=16,
    )
    assert len(trajectories) == 2
    assert {trajectory.model_player for trajectory in trajectories} == {0, 1}
    assert all(trajectory.length <= cfg.max_moves for trajectory in trajectories)
    for trajectory in trajectories:
        selected = trajectory.legal_masks[
            np.arange(len(trajectory.actions)), trajectory.actions
        ]
        assert np.all(selected)

    anchor = copy.deepcopy(learner.network)
    optimizer = torch.optim.AdamW(learner.network.parameters(), lr=1.0e-3)
    before = next(learner.network.parameters()).detach().clone()
    stats = train_anchored_teacher_ppo(
        learner.network,
        anchor,
        optimizer,
        trajectories,
        cfg=cfg,
        device="cpu",
        epochs=1,
        minibatch_size=32,
        clip_epsilon=0.1,
        value_coefficient=0.5,
        entropy_coefficient=0.001,
        anchor_kl_coefficient=0.1,
        target_behavior_kl=0.02,
        gamma=1.0,
        gae_lambda=1.0,
        gradient_clip=10.0,
        deployment_threshold=0.03,
        deployment_bins=16,
        seed=200,
        deployment_audit_mode="budgeted",
    )
    after = next(learner.network.parameters()).detach().clone()
    assert all(np.isfinite(value) for value in stats.values())
    assert stats["steps"] == sum(len(t.actions) for t in trajectories)
    assert stats["behavior_kl"] >= 0.0
    assert 0.0 <= stats["deployment_support_change"] <= 1.0
    assert stats["deployment_forward_kl"] >= 0.0
    assert not torch.equal(before, after)


def test_anchored_ppo_collects_against_frozen_checkpoint(tmp_path):
    cfg = _pilot_config(max_moves=4)
    learner = RNADLearner(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    checkpoint = tmp_path / "frozen_policy.pt"
    learner.save(checkpoint)
    cfg_dict = {
        "height": cfg.height,
        "width": cfg.width,
        "setup_rows": cfg.setup_rows,
        "board_type": cfg.board_type,
        "max_moves": cfg.max_moves,
        "belief_version": cfg.belief_version,
        "shaping": cfg.shaping,
        "draw_penalty": cfg.draw_penalty,
        "pieces": {piece.name: count for piece, count in cfg.pieces.items()},
    }
    trajectories = collect_teacher_ppo_chunk(
        cfg_dict,
        str(checkpoint),
        None,
        [0, 1],
        base_seed=500,
        worker_index=0,
        eagerness_alpha=2.0,
        deployment_threshold=0.03,
        deployment_bins=16,
        deployment_mode="budgeted",
        opponent_checkpoint=str(checkpoint),
        opponent_policy_mode="budgeted",
    )
    assert len(trajectories) == 2
    assert {trajectory.model_player for trajectory in trajectories} == {0, 1}
    for trajectory in trajectories:
        assert trajectory.length <= cfg.max_moves
        assert np.all(
            trajectory.legal_masks[
                np.arange(len(trajectory.actions)), trajectory.actions
            ]
        )


def test_grouped_teacher_grpo_uses_common_layout_relative_outcomes(tmp_path):
    cfg = _pilot_config(max_moves=4)
    learner = RNADLearner(
        cfg, channels=8, blocks_per_level=1, policy_embedding=8
    )
    checkpoint = tmp_path / "group_behavior.pt"
    learner.save(checkpoint)
    cfg_dict = {
        "height": cfg.height,
        "width": cfg.width,
        "setup_rows": cfg.setup_rows,
        "board_type": cfg.board_type,
        "max_moves": cfg.max_moves,
        "belief_version": cfg.belief_version,
        "shaping": cfg.shaping,
        "draw_penalty": cfg.draw_penalty,
        "pieces": {piece.name: count for piece, count in cfg.pieces.items()},
    }
    trajectories = collect_grouped_teacher_chunk(
        cfg_dict,
        str(checkpoint),
        "random",
        [0, 1],
        replicas_per_group=2,
        base_seed=300,
        worker_index=0,
        eagerness_alpha=2.0,
        deployment_threshold=0.03,
        deployment_bins=16,
        deployment_mode="anchored_budgeted",
        support_checkpoint=str(checkpoint),
    )
    assert len(trajectories) == 4
    assert [sum(t.group_id == group for t in trajectories) for group in (0, 1)] == [
        2,
        2,
    ]
    for trajectory in trajectories:
        assert trajectory.deployment_supports is not None
        rows = np.arange(len(trajectory.actions))
        assert np.all(trajectory.deployment_supports[rows, trajectory.actions])
    rollout_path = tmp_path / "grouped_rollout.npz"
    _save_rollouts(rollout_path, trajectories)
    trajectories = _load_rollouts(rollout_path)
    assert all(trajectory.deployment_supports is not None for trajectory in trajectories)
    trajectories = [
        replace(trajectory, outcome=(-1.0 if index % 2 == 0 else 1.0))
        for index, trajectory in enumerate(trajectories)
    ]
    advantages, group_stats = grouped_outcome_advantages(trajectories)
    np.testing.assert_allclose(np.abs(advantages), 1.0)
    assert group_stats["mixed_outcome_groups"] == 2.0
    value_advantages, value_stats = grouped_value_control_variate_advantages(
        trajectories, folds=2, seed=350
    )
    assert len(value_advantages) == len(trajectories)
    assert value_stats["mixed_outcome_groups"] == 2.0
    assert np.isfinite(value_stats["crossfit_value_explained_variance"])
    for group in (0, 1):
        group_means = [
            values.mean()
            for values, trajectory in zip(
                value_advantages, trajectories, strict=True
            )
            if trajectory.group_id == group
        ]
        assert np.isclose(np.mean(group_means), 0.0, atol=1.0e-6)

    anchor = copy.deepcopy(learner.network)
    optimizer = torch.optim.AdamW(learner.network.parameters(), lr=1.0e-4)
    before = next(learner.network.parameters()).detach().clone()
    stats = train_grouped_teacher_grpo(
        learner.network,
        anchor,
        optimizer,
        trajectories,
        cfg=cfg,
        device="cpu",
        epochs=1,
        minibatch_size=32,
        clip_epsilon=0.1,
        entropy_coefficient=0.0,
        anchor_kl_coefficient=1.0,
        target_behavior_kl=0.02,
        gradient_clip=10.0,
        deployment_threshold=0.03,
        deployment_bins=16,
        seed=400,
        deployment_mode="anchored_budgeted",
        single_optimizer_step=True,
    )
    after = next(learner.network.parameters()).detach().clone()
    assert all(np.isfinite(value) for value in stats.values())
    assert stats["mixed_outcome_group_rate"] == 1.0
    assert stats["optimizer_steps"] == 1.0
    assert stats["deployment_support_change"] == 0.0
    assert not torch.equal(before, after)
