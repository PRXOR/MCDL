import pytest
import numpy as np

from junqi.game.config import GameConfig
from junqi.game.pieces import Piece
from junqi.train.rllib_mask import JunqiActionMaskModel, JunqiRLlibMaskedEnv, _infer_plane_channels


def test_infer_plane_channels_from_flat_v2_obs():
    assert _infer_plane_channels((2220,), 12, 5) == 37


def test_infer_plane_channels_from_flat_v3_obs():
    assert _infer_plane_channels((2760,), 12, 5) == 46


def test_infer_plane_channels_rejects_non_divisible_shape():
    with pytest.raises(ValueError):
        _infer_plane_channels((2761,), 12, 5)


def test_resnet_mask_model_forward_from_to_logits():
    torch = pytest.importorskip("torch")
    gym = pytest.importorskip("gymnasium")
    from gymnasium import spaces

    obs_space = spaces.Dict(
        {
            "obs": spaces.Box(low=-1.0, high=1.0, shape=(2760,), dtype=np.float32),
            "action_mask": spaces.Box(low=0.0, high=1.0, shape=(3600,), dtype=np.float32),
        }
    )
    action_space = spaces.Discrete(3600)
    model = JunqiActionMaskModel(
        obs_space,
        action_space,
        3600,
        {
            "custom_model_config": {
                "use_resnet": True,
                "height": 12,
                "width": 5,
                "channels": 32,
                "blocks": 2,
                "head_dim": 32,
            }
        },
        "resnet_test",
    )
    obs = {
        "obs": {
            "obs": torch.zeros(2, 2760),
            "action_mask": torch.ones(2, 3600),
        }
    }
    logits, state = model(obs, [], None)
    assert state == []
    assert logits.shape == (2, 3600)
    value = model.value_function()
    assert value.shape == (2,)


def _full_v3_config():
    return GameConfig(
        height=12,
        width=5,
        setup_rows=6,
        board_type="junqi",
        max_moves=400,
        belief_version=3,
        pieces={
            Piece.FLAG: 1,
            Piece.LANDMINE: 3,
            Piece.BOMB: 2,
            Piece.ENGINEER: 3,
            Piece.PLATOON: 3,
            Piece.COMPANY: 3,
            Piece.BATTALION: 2,
            Piece.REGIMENT: 2,
            Piece.BRIGADE: 2,
            Piece.DIVISION: 2,
            Piece.CORPS: 1,
            Piece.COMMANDER: 1,
        },
    )


def test_privileged_env_changes_only_critic_obs_for_hidden_identity_swap():
    env = JunqiRLlibMaskedEnv(
        _full_v3_config(),
        opponent_name="random",
        seed=11,
        alternate_player=False,
        privileged_critic=True,
    )
    obs_before, _ = env.reset(seed=12)
    board = env.env.board
    assert board is not None
    positions = list(zip(*np.where((board.owner == 1) & ~board.revealed)))
    first = positions[0]
    second = next(rc for rc in positions[1:] if board.piece[rc] != board.piece[first])
    board.piece[first], board.piece[second] = board.piece[second], board.piece[first]
    obs_after = env._masked_obs(env.env.observe(env.ppo_player))

    assert obs_before["critic_obs"].shape == (5521,)
    np.testing.assert_array_equal(obs_before["obs"], obs_after["obs"])
    np.testing.assert_array_equal(obs_before["action_mask"], obs_after["action_mask"])
    assert not np.array_equal(obs_before["critic_obs"], obs_after["critic_obs"])


def test_privileged_critic_cannot_change_actor_logits():
    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from gymnasium import spaces

    obs_space = spaces.Dict({
        "obs": spaces.Box(low=-1.0, high=1.0, shape=(2760,), dtype=np.float32),
        "action_mask": spaces.Box(low=0.0, high=1.0, shape=(3600,), dtype=np.float32),
        "critic_obs": spaces.Box(low=-1.0, high=1.0, shape=(5521,), dtype=np.float32),
    })
    action_space = spaces.Discrete(3600)
    model = JunqiActionMaskModel(
        obs_space,
        action_space,
        3600,
        {
            "fcnet_hiddens": [64],
            "fcnet_activation": "relu",
            "custom_model_config": {
                "use_privileged_critic": True,
                "privileged_critic_hiddens": [32, 16],
            },
        },
        "privileged_test",
    )
    with torch.no_grad():
        for layer in model.privileged_value:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.fill_(0.001)
                layer.bias.fill_(0.1)

    public = torch.zeros(2, 2760)
    mask = torch.ones(2, 3600)
    logits_a, _ = model({"obs": {
        "obs": public,
        "action_mask": mask,
        "critic_obs": torch.zeros(2, 5521),
    }}, [], None)
    value_a = model.value_function().detach().clone()
    logits_b, _ = model({"obs": {
        "obs": public,
        "action_mask": mask,
        "critic_obs": torch.ones(2, 5521),
    }}, [], None)
    value_b = model.value_function().detach().clone()

    torch.testing.assert_close(logits_a, logits_b)
    assert not torch.allclose(value_a, value_b)
