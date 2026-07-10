import numpy as np

from scripts.train_rllib_ppo import _initialize_privileged_critic_from_source, _set_privileged_critic_only


def test_privileged_value_transfer_reproduces_source_and_zeros_private_columns():
    rng = np.random.default_rng(3)
    source = {"default_policy": {}}
    target = {"default_policy": {}}
    source_layers = [
        ("internal_model._value_branch_separate.0._model.0", 3, 4),
        ("internal_model._value_branch_separate.1._model.0", 3, 3),
        ("internal_model._value_branch_separate.2._model.0", 2, 3),
        ("internal_model._value_branch._model.0", 1, 2),
    ]
    target_layers = [
        ("privileged_value.0", 3, 7),
        ("privileged_value.2", 3, 3),
        ("privileged_value.4", 2, 3),
        ("privileged_value.6", 1, 2),
    ]
    for (source_name, out_dim, in_dim), (target_name, target_out, target_in) in zip(
        source_layers, target_layers
    ):
        source["default_policy"][source_name + ".weight"] = rng.normal(size=(out_dim, in_dim)).astype(np.float32)
        source["default_policy"][source_name + ".bias"] = rng.normal(size=(out_dim,)).astype(np.float32)
        target["default_policy"][target_name + ".weight"] = rng.normal(
            size=(target_out, target_in)
        ).astype(np.float32)
        target["default_policy"][target_name + ".bias"] = rng.normal(size=(target_out,)).astype(np.float32)

    transferred, copied = _initialize_privileged_critic_from_source(target, source)
    weights = transferred["default_policy"]
    assert copied == 8
    np.testing.assert_array_equal(weights["privileged_value.0.weight"][:, 4:], 0.0)

    public = rng.normal(size=(5, 4)).astype(np.float32)
    private = rng.normal(size=(5, 3)).astype(np.float32)

    def relu(x):
        return np.maximum(x, 0.0)

    source_state = public
    for name, _, _ in source_layers[:-1]:
        source_state = relu(
            source_state @ source["default_policy"][name + ".weight"].T
            + source["default_policy"][name + ".bias"]
        )
    source_value = (
        source_state @ source["default_policy"][source_layers[-1][0] + ".weight"].T
        + source["default_policy"][source_layers[-1][0] + ".bias"]
    )

    privileged_state = np.concatenate([public, private], axis=1)
    for name, _, _ in target_layers[:-1]:
        privileged_state = relu(
            privileged_state @ weights[name + ".weight"].T + weights[name + ".bias"]
        )
    privileged_value = (
        privileged_state @ weights[target_layers[-1][0] + ".weight"].T
        + weights[target_layers[-1][0] + ".bias"]
    )
    np.testing.assert_allclose(source_value, privileged_value, rtol=1e-6, atol=1e-6)


def test_critic_only_warmup_freezes_actor_parameters():
    torch = __import__("torch")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.use_privileged_critic = True
            self.actor = torch.nn.Linear(4, 3)
            self.privileged_value = torch.nn.Linear(7, 1)

    model = Model()
    trainable, total = _set_privileged_critic_only(model)
    assert trainable == sum(param.numel() for param in model.privileged_value.parameters())
    assert total == sum(param.numel() for param in model.parameters())
    assert all(not param.requires_grad for param in model.actor.parameters())
    assert all(param.requires_grad for param in model.privileged_value.parameters())
