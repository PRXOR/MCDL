import torch

from junqi.agents.action_context_q_gate import ActionContextQEnsemble


class _FixedActionContextQ(torch.nn.Module):
    def __init__(self, delta: float) -> None:
        super().__init__()
        self.delta = delta

    def forward(self, features, student_actions, teacher_actions, context):
        del student_actions, teacher_actions, context
        values = torch.stack(
            [torch.zeros(len(features)), torch.full((len(features),), self.delta)],
            dim=-1,
        ).to(features.device)
        return values, values


def test_action_context_q_gate_votes_on_member_thresholds():
    gate = ActionContextQEnsemble(
        [_FixedActionContextQ(value) for value in (0.5, 0.4, 0.3, 0.2, 0.1)],
        [0.25] * 5,
        minimum_votes=3,
        minimum_timestep=5,
        timestep_scale=75.0,
    )
    decision = gate.decide(
        torch.zeros(1, 2, 2, 2),
        torch.zeros(1, dtype=torch.long),
        torch.ones(1, dtype=torch.long),
        torch.zeros(1, 3),
    )[0]
    assert decision.use_teacher
    assert decision.positive_votes == 3
    assert abs(decision.mean_delta - 0.3) < 1.0e-6
