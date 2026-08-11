"""Minimal full-episode R-NaD learner for the Junqi pilot."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..agents.rnad_network import (
    RNaDRevealedCommanderAdapter,
    RNaDResidualPolicyAdapter,
    RNaDPolicyValueNet,
    RNaDProbabilityProvider,
    factorized_policy_components,
)
from ..agents.deployment_policy import (
    AnchoredBudgetedProbabilityProvider,
    InterpolatedProbabilityProvider,
)
from ..game.config import GameConfig
from .rnad import (
    full_episode_rnad_targets,
    neurd_loss,
    polyak_update_,
)
from .rnad_selfplay import RNADTrajectory


RNAD_STAGE_FORMATS = {"rnad-v4-stage2", "rnad-v5-stage2"}


def rnad_stage_format(cfg: GameConfig) -> str:
    return "rnad-v5-stage2" if cfg.belief_version >= 5 else "rnad-v4-stage2"


def _validate_checkpoint_belief_version(checkpoint: dict, cfg: GameConfig) -> None:
    stored = checkpoint.get("belief_version")
    if stored is not None and int(stored) != cfg.belief_version:
        raise ValueError("checkpoint belief version does not match game config")


@dataclass(frozen=True)
class RNADHyperparameters:
    eta: float = 0.2
    learning_rate: float = 5.0e-5
    target_tau: float = 0.001
    value_coefficient: float = 1.0
    neurd_beta: float = 2.0
    neurd_clip: float = 10_000.0
    gradient_clip: float = 10_000.0
    rho_bar: float = 1.0
    c_bar: float = 1.0


def _normalize_joint_support(
    joint: torch.Tensor, support: torch.Tensor
) -> torch.Tensor:
    if joint.shape != support.shape or joint.ndim != 2:
        raise ValueError("joint policy and deployment support shape mismatch")
    support = support.to(device=joint.device, dtype=torch.bool)
    if bool((~support.any(dim=-1)).any()):
        raise ValueError("deployment support contains an empty row")
    restricted = torch.where(support, joint, torch.zeros_like(joint))
    return restricted / restricted.sum(dim=-1, keepdim=True).clamp_min(
        torch.finfo(restricted.dtype).tiny
    )


def _factorize_joint_policy(
    joint: torch.Tensor, num_cells: int
) -> tuple[torch.Tensor, torch.Tensor]:
    matrix = joint.reshape(-1, num_cells, num_cells)
    source = matrix.sum(dim=-1)
    destination = torch.where(
        source.unsqueeze(-1) > 0.0,
        matrix / source.unsqueeze(-1).clamp_min(torch.finfo(matrix.dtype).tiny),
        torch.zeros_like(matrix),
    )
    return source, destination


def _gradient_interference_metrics(
    policy_loss: torch.Tensor,
    value_loss: torch.Tensor,
    named_parameters: list[tuple[str, torch.nn.Parameter]],
) -> dict[str, float]:
    """Measure actor/critic gradient scale and alignment before the joint update."""
    parameters = [parameter for _name, parameter in named_parameters]
    policy_gradients = torch.autograd.grad(
        policy_loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    value_gradients = torch.autograd.grad(
        value_loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )

    def _norm(gradients, selected) -> torch.Tensor:
        terms = [
            gradient.detach().square().sum()
            for gradient, keep in zip(gradients, selected, strict=True)
            if keep and gradient is not None
        ]
        if not terms:
            return torch.zeros((), device=policy_loss.device)
        return torch.stack(terms).sum().sqrt()

    all_parameters = [True] * len(named_parameters)
    torso_parameters = [
        name.startswith("torso.") for name, _parameter in named_parameters
    ]
    policy_norm = _norm(policy_gradients, all_parameters)
    value_norm = _norm(value_gradients, all_parameters)
    torso_policy_norm = _norm(policy_gradients, torso_parameters)
    torso_value_norm = _norm(value_gradients, torso_parameters)
    torso_dot_terms = [
        policy_gradient.detach().mul(value_gradient.detach()).sum()
        for policy_gradient, value_gradient, keep in zip(
            policy_gradients,
            value_gradients,
            torso_parameters,
            strict=True,
        )
        if keep and policy_gradient is not None and value_gradient is not None
    ]
    torso_dot = (
        torch.stack(torso_dot_terms).sum()
        if torso_dot_terms
        else torch.zeros((), device=policy_loss.device)
    )
    torso_cosine = torso_dot / (
        torso_policy_norm * torso_value_norm
    ).clamp_min(1.0e-12)
    return {
        "policy_gradient_norm": float(policy_norm.cpu()),
        "value_gradient_norm": float(value_norm.cpu()),
        "torso_policy_gradient_norm": float(torso_policy_norm.cpu()),
        "torso_value_gradient_norm": float(torso_value_norm.cpu()),
        "torso_policy_value_gradient_cosine": float(torso_cosine.cpu()),
    }


class RNADLearner:
    def __init__(
        self,
        cfg: GameConfig,
        *,
        channels: int = 128,
        blocks_per_level: int = 2,
        policy_embedding: int = 64,
        torso_type: str | None = None,
        transformer_layers: int = 4,
        transformer_heads: int = 8,
        transformer_ff_multiplier: int = 4,
        hyperparameters: RNADHyperparameters | None = None,
        deployment_mode: str = "continuous",
        deployment_threshold: float = 0.03,
        deployment_bins: int = 16,
        device: str = "cpu",
    ) -> None:
        if cfg.belief_version < 4:
            raise ValueError("R-NaD learner requires belief_version >= 4")
        if cfg.shaping or cfg.draw_penalty != 0.0:
            raise ValueError("R-NaD learner requires zero-sum terminal rewards without shaping")
        self.cfg = cfg
        self.device = torch.device(device)
        self.hyperparameters = hyperparameters or RNADHyperparameters()
        if deployment_mode not in {"continuous", "anchored_budgeted"}:
            raise ValueError(f"unsupported R-NaD deployment mode: {deployment_mode}")
        self.deployment_mode = deployment_mode
        self.deployment_threshold = float(deployment_threshold)
        self.deployment_bins = int(deployment_bins)
        self.network_kwargs = {
            "channels": int(channels),
            "blocks_per_level": int(blocks_per_level),
            "policy_embedding": int(policy_embedding),
        }
        if torso_type is not None:
            self.network_kwargs.update(
                {
                    "torso_type": str(torso_type),
                    "transformer_layers": int(transformer_layers),
                    "transformer_heads": int(transformer_heads),
                    "transformer_ff_multiplier": int(transformer_ff_multiplier),
                }
            )
        self.network = RNaDPolicyValueNet(cfg, **self.network_kwargs).to(self.device)
        self.target_network = copy.deepcopy(self.network).to(self.device)
        self.reference_network = copy.deepcopy(self.network).to(self.device)
        self.previous_reference_network = copy.deepcopy(self.network).to(self.device)
        for frozen in (
            self.target_network,
            self.reference_network,
            self.previous_reference_network,
        ):
            frozen.eval()
            frozen.requires_grad_(False)
        hp = self.hyperparameters
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=hp.learning_rate,
            betas=(0.0, 0.999),
        )
        self.reference_alpha = 1.0
        self.update_count = 0
        self.outer_iteration = 0

    def probability_provider(self) -> RNaDProbabilityProvider:
        return RNaDProbabilityProvider(self.network, self.cfg, device=str(self.device))

    def deployment_probability_provider(self, *, eagerness_alpha: float = 2.0):
        current = self.probability_provider()
        if self.deployment_mode == "continuous":
            return current
        previous = RNaDProbabilityProvider(
            self.previous_reference_network, self.cfg, device=str(self.device)
        )
        reference = RNaDProbabilityProvider(
            self.reference_network, self.cfg, device=str(self.device)
        )
        regularization = InterpolatedProbabilityProvider(
            previous, reference, self.reference_alpha
        )
        return AnchoredBudgetedProbabilityProvider(
            current,
            regularization,
            threshold=self.deployment_threshold,
            bins=self.deployment_bins,
            eagerness_alpha=eagerness_alpha,
        )

    def set_reference_alpha(self, alpha: float) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("reference alpha must be in [0, 1]")
        self.reference_alpha = float(alpha)

    @torch.no_grad()
    def advance_reference_policy(self) -> None:
        """Promote the target fixed point and begin a smooth reference transition."""
        self.previous_reference_network.load_state_dict(
            self.reference_network.state_dict()
        )
        self.reference_network.load_state_dict(self.target_network.state_dict())
        self.reference_alpha = 0.0
        self.outer_iteration += 1

    def train_batch(self, trajectories: list[RNADTrajectory]) -> dict[str, float]:
        if not trajectories:
            raise ValueError("R-NaD training batch cannot be empty")
        for trajectory in trajectories:
            trajectory.validate()
        observations_np = np.concatenate(
            [trajectory.observations for trajectory in trajectories], axis=0
        )
        masks_np = np.concatenate(
            [trajectory.legal_masks for trajectory in trajectories], axis=0
        )
        actions_np = np.concatenate(
            [trajectory.actions for trajectory in trajectories], axis=0
        )
        learning_masks_np = np.concatenate(
            [
                (
                    np.ones(trajectory.length, dtype=bool)
                    if trajectory.learning_mask is None
                    else trajectory.learning_mask
                )
                for trajectory in trajectories
            ],
            axis=0,
        )
        if not np.any(learning_masks_np):
            raise ValueError("R-NaD batch contains no learner-controlled actions")
        for trajectory in trajectories:
            if trajectory.learning_mask is not None and np.any(
                ~trajectory.learning_mask
            ):
                if (
                    trajectory.behavior_source_policy is None
                    or trajectory.behavior_destination_policy is None
                ):
                    raise ValueError(
                        "frozen-opponent turns require full factorized behavior policies"
                    )
        supports_np = np.concatenate(
            [trajectory.deployment_supports for trajectory in trajectories], axis=0
        )
        observations = torch.as_tensor(
            observations_np, dtype=torch.float32, device=self.device
        )
        conditional_mask = torch.as_tensor(
            masks_np.reshape(-1, self.cfg.num_cells, self.cfg.num_cells),
            dtype=torch.bool,
            device=self.device,
        )
        support_mask = torch.as_tensor(
            supports_np.reshape(-1, self.cfg.num_cells, self.cfg.num_cells),
            dtype=torch.bool,
            device=self.device,
        )

        with torch.no_grad():
            target_output = self.target_network(observations)
            target_source, target_destination, target_policy = factorized_policy_components(
                target_output, conditional_mask
            )
            previous_output = self.previous_reference_network(observations)
            previous_source, previous_destination, previous_policy = factorized_policy_components(
                previous_output, conditional_mask
            )
            reference_output = self.reference_network(observations)
            reference_source, reference_destination, reference_policy = factorized_policy_components(
                reference_output, conditional_mask
            )
            if self.deployment_mode == "anchored_budgeted":
                target_policy = _normalize_joint_support(
                    target_policy, support_mask.flatten(1)
                )
                previous_policy = _normalize_joint_support(
                    previous_policy, support_mask.flatten(1)
                )
                reference_policy = _normalize_joint_support(
                    reference_policy, support_mask.flatten(1)
                )
                regularization_policy = (
                    (1.0 - self.reference_alpha) * previous_policy
                    + self.reference_alpha * reference_policy
                )
                target_source, target_destination = _factorize_joint_policy(
                    target_policy, self.cfg.num_cells
                )
                regularization_source, regularization_destination = (
                    _factorize_joint_policy(
                        regularization_policy, self.cfg.num_cells
                    )
                )
            else:
                regularization_source = (
                    (1.0 - self.reference_alpha) * previous_source
                    + self.reference_alpha * reference_source
                )
                regularization_destination = (
                    (1.0 - self.reference_alpha) * previous_destination
                    + self.reference_alpha * reference_destination
                )

        target_source_np = target_source.cpu().numpy().astype(np.float64)
        target_destination_np = target_destination.cpu().numpy().astype(np.float64)
        regularization_source_np = regularization_source.cpu().numpy().astype(np.float64)
        regularization_destination_np = regularization_destination.cpu().numpy().astype(
            np.float64
        )
        target_source_values_np = target_output.value.cpu().numpy().astype(np.float64)
        target_destination_values_np = target_output.destination_values.cpu().numpy().astype(
            np.float64
        )
        source_q_targets: list[np.ndarray] = []
        destination_q_targets: list[np.ndarray] = []
        source_value_targets: list[np.ndarray] = []
        destination_value_targets: list[np.ndarray] = []
        importance_ratios: list[np.ndarray] = []
        opponent_ratio_errors: list[np.ndarray] = []
        offset = 0
        hp = self.hyperparameters
        for trajectory in trajectories:
            end = offset + trajectory.length
            length = trajectory.length
            rows = np.arange(length)
            global_rows = np.arange(offset, end)
            source_actions = trajectory.actions // self.cfg.num_cells
            destination_actions = trajectory.actions % self.cfg.num_cells
            legal_matrix = trajectory.legal_masks.reshape(
                length, self.cfg.num_cells, self.cfg.num_cells
            )
            deployment_matrix = trajectory.deployment_supports.reshape(
                length, self.cfg.num_cells, self.cfg.num_cells
            )
            policy_matrix = (
                deployment_matrix
                if self.deployment_mode == "anchored_budgeted"
                else legal_matrix
            )
            learning_mask = (
                np.ones(length, dtype=bool)
                if trajectory.learning_mask is None
                else trajectory.learning_mask
            )

            stage_rewards = np.zeros((2 * length, 2), dtype=np.float64)
            stage_rewards[1::2] = trajectory.rewards
            stage_actors = np.repeat(trajectory.actors, 2)
            stage_actions = np.empty(2 * length, dtype=np.int64)
            stage_actions[0::2] = source_actions
            stage_actions[1::2] = destination_actions
            stage_target_policy = np.empty(
                (2 * length, self.cfg.num_cells), dtype=np.float64
            )
            stage_target_policy[0::2] = target_source_np[offset:end]
            stage_target_policy[1::2] = target_destination_np[
                global_rows, source_actions
            ]
            stage_regularization_policy = np.empty_like(stage_target_policy)
            stage_regularization_policy[0::2] = regularization_source_np[offset:end]
            stage_regularization_policy[1::2] = regularization_destination_np[
                global_rows, source_actions
            ]
            stage_behavior_probability = np.empty(2 * length, dtype=np.float64)
            stage_behavior_probability[0::2] = trajectory.behavior_source_prob
            stage_behavior_probability[1::2] = trajectory.behavior_destination_prob
            opponent_rows = np.flatnonzero(~learning_mask)
            if opponent_rows.size:
                assert trajectory.behavior_source_policy is not None
                assert trajectory.behavior_destination_policy is not None
                source_stage_rows = 2 * opponent_rows
                destination_stage_rows = source_stage_rows + 1
                stage_target_policy[source_stage_rows] = (
                    trajectory.behavior_source_policy[opponent_rows]
                )
                stage_target_policy[destination_stage_rows] = (
                    trajectory.behavior_destination_policy[opponent_rows]
                )
                stage_regularization_policy[source_stage_rows] = (
                    trajectory.behavior_source_policy[opponent_rows]
                )
                stage_regularization_policy[destination_stage_rows] = (
                    trajectory.behavior_destination_policy[opponent_rows]
                )
            stage_values = np.empty(2 * length, dtype=np.float64)
            stage_values[0::2] = target_source_values_np[offset:end]
            stage_values[1::2] = target_destination_values_np[
                global_rows, source_actions
            ]
            stage_legal = np.empty(
                (2 * length, self.cfg.num_cells), dtype=bool
            )
            stage_legal[0::2] = policy_matrix.any(axis=-1)
            stage_legal[1::2] = policy_matrix[rows, source_actions]
            targets = full_episode_rnad_targets(
                stage_rewards,
                stage_actors,
                stage_actions,
                stage_target_policy,
                stage_regularization_policy,
                stage_behavior_probability,
                stage_values,
                stage_legal,
                eta=hp.eta,
                rho_bar=hp.rho_bar,
                c_bar=hp.c_bar,
            )
            stage_rows = np.arange(2 * length)
            source_q_targets.append(targets.q_values[0::2])
            destination_q_targets.append(targets.q_values[1::2])
            supervised_values = targets.value_targets[stage_rows, stage_actors]
            source_value_targets.append(supervised_values[0::2])
            destination_value_targets.append(supervised_values[1::2])
            selected_target_probability = stage_target_policy[
                stage_rows, stage_actions
            ]
            stage_ratios = selected_target_probability / np.maximum(
                stage_behavior_probability, 1.0e-12
            )
            stage_learning_mask = np.repeat(learning_mask, 2)
            importance_ratios.append(stage_ratios[stage_learning_mask])
            if np.any(~stage_learning_mask):
                opponent_ratio_errors.append(
                    np.abs(stage_ratios[~stage_learning_mask] - 1.0)
                )
            offset = end

        source_q_np = np.concatenate(source_q_targets, axis=0)
        destination_q_np = np.concatenate(destination_q_targets, axis=0)
        source_q_tensor = torch.as_tensor(
            source_q_np,
            dtype=torch.float32,
            device=self.device,
        )
        destination_q_tensor = torch.as_tensor(
            destination_q_np,
            dtype=torch.float32,
            device=self.device,
        )
        source_value_tensor = torch.as_tensor(
            np.concatenate(source_value_targets, axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        destination_value_tensor = torch.as_tensor(
            np.concatenate(destination_value_targets, axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        action_tensor = torch.as_tensor(actions_np, dtype=torch.long, device=self.device)
        selected_sources = torch.div(
            action_tensor, self.cfg.num_cells, rounding_mode="floor"
        )
        learning_tensor = torch.as_tensor(
            learning_masks_np, dtype=torch.bool, device=self.device
        )

        self.network.train()
        online_output = self.network(observations)
        training_mask = (
            support_mask
            if self.deployment_mode == "anchored_budgeted"
            else conditional_mask
        )
        source_mask = training_mask.any(dim=-1)
        source_policy_loss = neurd_loss(
            online_output.source_logits[learning_tensor],
            source_q_tensor[learning_tensor],
            source_mask[learning_tensor],
            step_size=hp.learning_rate,
            beta=hp.neurd_beta,
            advantage_clip=hp.neurd_clip,
        )
        tensor_rows = torch.arange(len(actions_np), device=self.device)
        selected_destination_logits = online_output.destination_logits[
            tensor_rows, selected_sources
        ]
        selected_destination_mask = training_mask[tensor_rows, selected_sources]
        destination_policy_loss = neurd_loss(
            selected_destination_logits[learning_tensor],
            destination_q_tensor[learning_tensor],
            selected_destination_mask[learning_tensor],
            step_size=hp.learning_rate,
            beta=hp.neurd_beta,
            advantage_clip=hp.neurd_clip,
        )
        policy_loss = source_policy_loss + destination_policy_loss
        source_value_loss = F.mse_loss(
            online_output.value[learning_tensor], source_value_tensor[learning_tensor]
        )
        selected_destination_values = online_output.destination_values[
            tensor_rows, selected_sources
        ]
        destination_value_loss = F.mse_loss(
            selected_destination_values[learning_tensor],
            destination_value_tensor[learning_tensor],
        )
        value_loss = 0.5 * (source_value_loss + destination_value_loss)
        gradient_metrics = _gradient_interference_metrics(
            policy_loss,
            value_loss,
            [
                (name, parameter)
                for name, parameter in self.network.named_parameters()
                if parameter.requires_grad
            ],
        )
        loss = policy_loss + hp.value_coefficient * value_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.network.parameters(), hp.gradient_clip
        )
        self.optimizer.step()
        polyak_update_(self.target_network, self.network, hp.target_tau)
        self.update_count += 1

        draws = sum(not np.any(trajectory.rewards) for trajectory in trajectories)
        total_steps = sum(t.length for t in trajectories)
        ratio_values = np.concatenate(importance_ratios)
        all_q_values = np.concatenate(
            [
                source_q_np[learning_masks_np].reshape(-1),
                destination_q_np[learning_masks_np].reshape(-1),
            ]
        )
        return {
            "loss": float(loss.detach().cpu()),
            "policy_loss": float(policy_loss.detach().cpu()),
            "value_loss": float(value_loss.detach().cpu()),
            "gradient_norm": float(torch.as_tensor(gradient_norm).cpu()),
            **gradient_metrics,
            "effective_value_gradient_norm": (
                abs(hp.value_coefficient) * gradient_metrics["value_gradient_norm"]
            ),
            "episodes": float(len(trajectories)),
            "steps": float(total_steps),
            "learning_steps": float(learning_masks_np.sum()),
            "learning_fraction": float(learning_masks_np.mean()),
            "draw_rate": float(draws / len(trajectories)),
            "combat_rate": float(
                sum(int(t.combats.sum()) for t in trajectories) / max(total_steps, 1)
            ),
            "mean_behavior_entropy": float(
                np.mean(np.concatenate([t.behavior_entropy for t in trajectories]))
            ),
            "mean_behavior_max_probability": float(
                np.mean(
                    np.concatenate(
                        [t.behavior_max_probability for t in trajectories]
                    )
                )
            ),
            "mean_behavior_source_probability": float(
                np.mean(
                    np.concatenate([t.behavior_source_prob for t in trajectories])
                )
            ),
            "mean_behavior_destination_probability": float(
                np.mean(
                    np.concatenate(
                        [t.behavior_destination_prob for t in trajectories]
                    )
                )
            ),
            "importance_ratio_p99": float(np.quantile(ratio_values, 0.99)),
            "importance_ratio_max": float(np.max(ratio_values)),
            "opponent_ratio_error_max": float(
                np.max(np.concatenate(opponent_ratio_errors))
                if opponent_ratio_errors
                else 0.0
            ),
            "q_abs_p99": float(np.quantile(np.abs(all_q_values), 0.99)),
            "q_abs_max": float(np.max(np.abs(all_q_values))),
            "reference_alpha": self.reference_alpha,
            "deployment_support_mean": float(supports_np.sum(axis=1).mean()),
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": rnad_stage_format(self.cfg),
                "belief_version": self.cfg.belief_version,
                "network_kwargs": self.network_kwargs,
                "hyperparameters": asdict(self.hyperparameters),
                "network": self.network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "reference_network": self.reference_network.state_dict(),
                "previous_reference_network": self.previous_reference_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "reference_alpha": self.reference_alpha,
                "update_count": self.update_count,
                "outer_iteration": self.outer_iteration,
                "deployment_mode": self.deployment_mode,
                "deployment_threshold": self.deployment_threshold,
                "deployment_bins": self.deployment_bins,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                ),
                "numpy_rng_state": np.random.get_state(),
            },
            destination,
        )

    def load_training_state(self, path: str | Path) -> None:
        """Resume the same R-NaD run, including targets, references, and RNG."""
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=False)
        if checkpoint.get("format") != rnad_stage_format(self.cfg):
            raise ValueError(f"R-NaD checkpoint schema does not match learner: {path}")
        _validate_checkpoint_belief_version(checkpoint, self.cfg)
        checkpoint_mode = checkpoint.get("deployment_mode", "continuous")
        if checkpoint_mode != self.deployment_mode:
            raise ValueError("checkpoint R-NaD deployment mode does not match learner")
        if checkpoint_mode == "anchored_budgeted" and (
            float(checkpoint.get("deployment_threshold", -1.0))
            != self.deployment_threshold
            or int(checkpoint.get("deployment_bins", -1)) != self.deployment_bins
        ):
            raise ValueError("checkpoint R-NaD deployment parameters do not match learner")
        if dict(checkpoint.get("network_kwargs", {})) != self.network_kwargs:
            raise ValueError("checkpoint network architecture does not match learner")
        expected_hyperparameters = asdict(self.hyperparameters)
        if dict(checkpoint.get("hyperparameters", {})) != expected_hyperparameters:
            raise ValueError("checkpoint R-NaD hyperparameters do not match learner")
        self.network.load_state_dict(checkpoint["network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.reference_network.load_state_dict(checkpoint["reference_network"])
        self.previous_reference_network.load_state_dict(
            checkpoint["previous_reference_network"]
        )
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.reference_alpha = float(checkpoint["reference_alpha"])
        self.update_count = int(checkpoint["update_count"])
        self.outer_iteration = int(checkpoint["outer_iteration"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint["cuda_rng_state_all"]]
            )
        if "numpy_rng_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng_state"])


def load_rnad_network_checkpoint(
    path: str | Path,
    cfg: GameConfig,
    *,
    device: str = "cpu",
) -> RNaDPolicyValueNet | RNaDResidualPolicyAdapter | RNaDRevealedCommanderAdapter:
    """Load only the deployable online network from an R-NaD checkpoint."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if checkpoint.get("format") in {
        "rnad-v4-value-leaf-v1",
        "rnad-v4-policy-distill-v1",
    }:
        network = RNaDPolicyValueNet(
            cfg, **dict(checkpoint.get("network_kwargs", {}))
        ).to(device)
        network.load_state_dict(checkpoint["network"])
        network.eval()
        return network
    if checkpoint.get("format") == "rnad-v4-residual-policy-adapter-v1":
        base = load_rnad_network_checkpoint(
            checkpoint["base_checkpoint"], cfg, device=device
        )
        if not isinstance(base, RNaDPolicyValueNet):
            raise ValueError("residual policy adapter requires a plain R-NaD backbone")
        adapter = RNaDResidualPolicyAdapter(
            base, **dict(checkpoint["adapter_kwargs"])
        ).to(device)
        adapter.load_adapter_state_dict(checkpoint["adapter"])
        adapter.eval()
        return adapter
    if checkpoint.get("format") == "rnad-v5-revealed-commander-adapter-v1":
        base = load_rnad_network_checkpoint(
            checkpoint["base_checkpoint"], cfg, device=device
        )
        if not isinstance(base, RNaDPolicyValueNet):
            raise ValueError("revealed-commander adapter requires a plain R-NaD base")
        adapter = RNaDRevealedCommanderAdapter(
            base, **dict(checkpoint["adapter_kwargs"])
        ).to(device)
        adapter.load_adapter_state_dict(checkpoint["adapter"])
        adapter.eval()
        return adapter
    if checkpoint.get("format") not in RNAD_STAGE_FORMATS:
        raise ValueError(f"not an R-NaD two-stage checkpoint: {path}")
    _validate_checkpoint_belief_version(checkpoint, cfg)
    network = RNaDPolicyValueNet(
        cfg, **dict(checkpoint.get("network_kwargs", {}))
    ).to(device)
    network.load_state_dict(checkpoint["network"])
    network.eval()
    return network


def load_rnad_deployment_probability_provider(
    path: str | Path,
    cfg: GameConfig,
    *,
    device: str = "cpu",
    eagerness_alpha: float = 2.0,
):
    """Reconstruct the exact saved R-NaD collection-time policy provider."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if checkpoint.get("format") == "rnad-v4-policy-distill-v1":
        network = load_rnad_network_checkpoint(path, cfg, device=device)
        return RNaDProbabilityProvider(network, cfg, device=device)
    if checkpoint.get("format") not in RNAD_STAGE_FORMATS:
        raise ValueError(f"not an R-NaD two-stage checkpoint: {path}")
    _validate_checkpoint_belief_version(checkpoint, cfg)
    kwargs = dict(checkpoint.get("network_kwargs", {}))

    def load_network(state_name: str) -> RNaDPolicyValueNet:
        network = RNaDPolicyValueNet(cfg, **kwargs).to(device)
        network.load_state_dict(checkpoint[state_name])
        network.eval()
        return network

    current = RNaDProbabilityProvider(
        load_network("network"), cfg, device=device
    )
    mode = str(checkpoint.get("deployment_mode", "continuous"))
    if mode == "continuous":
        return current
    if mode != "anchored_budgeted":
        raise ValueError(f"unsupported saved R-NaD deployment mode: {mode}")
    previous = RNaDProbabilityProvider(
        load_network("previous_reference_network"), cfg, device=device
    )
    reference = RNaDProbabilityProvider(
        load_network("reference_network"), cfg, device=device
    )
    support = InterpolatedProbabilityProvider(
        previous,
        reference,
        float(checkpoint["reference_alpha"]),
    )
    return AnchoredBudgetedProbabilityProvider(
        current,
        support,
        threshold=float(checkpoint["deployment_threshold"]),
        bins=int(checkpoint["deployment_bins"]),
        eagerness_alpha=eagerness_alpha,
    )
