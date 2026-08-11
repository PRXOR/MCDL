import torch

from junqi.agents.binary_q_gate import BinaryTreatmentQEnsemble


class _FixedQ(torch.nn.Module):
    def __init__(self, delta: float) -> None:
        super().__init__()
        self.delta = delta

    def forward(self, features, context):
        values = torch.stack(
            [torch.zeros(len(features)), torch.full((len(features),), self.delta)],
            dim=-1,
        ).to(features.device)
        return values, values


def test_binary_q_gate_votes_on_member_specific_delta_thresholds():
    gate = BinaryTreatmentQEnsemble(
        [_FixedQ(value) for value in (0.5, 0.4, 0.3, 0.2, 0.1)],
        [0.25] * 5,
        minimum_votes=3,
        timestep_scale=75.0,
    )
    decision = gate.decide(
        torch.zeros(1, 2, 2, 2), torch.zeros(1, 2)
    )[0]
    assert decision.use_teacher
    assert decision.positive_votes == 3
    assert abs(decision.mean_delta - 0.3) < 1.0e-6
