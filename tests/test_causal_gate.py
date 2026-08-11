import numpy as np

from junqi.agents.causal_gate import CausalGateEnsemble, causal_gate_features


class _ConstantModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full(len(features), self.value, dtype=np.float64)


def test_causal_gate_feature_contract_pools_spatial_information():
    spatial = np.arange(2 * 3 * 2 * 2, dtype=np.float32).reshape(2, 3, 2, 2)
    features = causal_gate_features(
        spatial,
        np.asarray([0, 75]),
        np.asarray([0, 1]),
        timestep_scale=75.0,
    )
    assert features.shape == (2, 8)
    np.testing.assert_allclose(features[:, -2], [0.0, 1.0])
    np.testing.assert_allclose(features[:, -1], [0.0, 1.0])


def test_causal_gate_requires_member_specific_vote_thresholds():
    control = [_ConstantModel(0.0) for _ in range(5)]
    teacher = [_ConstantModel(value) for value in (0.5, 0.4, 0.3, 0.2, 0.1)]
    gate = CausalGateEnsemble(
        control,
        teacher,
        [0.25, 0.25, 0.25, 0.25, 0.25],
        minimum_votes=3,
        timestep_scale=75.0,
    )
    decision = gate.decide(np.zeros((1, 4), dtype=np.float32))[0]
    assert decision.use_teacher
    assert decision.positive_votes == 3
    assert np.isclose(decision.mean_effect, 0.3)

