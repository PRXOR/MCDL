"""RLlib action-mask environment and Torch model."""

from __future__ import annotations

import numpy as np

from ..game.encoding import num_obs_channels
from .sb3_env import JunqiSB3Env

try:  # optional RLlib dependency
    import gymnasium as gym
    from gymnasium import spaces
    import torch
    from ray.rllib.models import ModelCatalog
    from ray.rllib.models.torch.fcnet import FullyConnectedNetwork
    from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
    from ray.rllib.utils.torch_utils import FLOAT_MIN
except ImportError:  # pragma: no cover
    gym = None
    spaces = None
    torch = None
    ModelCatalog = None
    FullyConnectedNetwork = None
    TorchModelV2 = object
    FLOAT_MIN = -3.4e38


class JunqiRLlibMaskedEnv(JunqiSB3Env):
    """Same single-agent env as SB3, but exposes RLlib action masks."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if spaces is None:  # pragma: no cover
            raise ImportError("Install ray[rllib] to use JunqiRLlibMaskedEnv")
        raw_obs_space = self.observation_space
        self.observation_space = spaces.Dict(
            {
                "obs": raw_obs_space,
                "action_mask": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.cfg.num_actions,),
                    dtype=np.float32,
                ),
            }
        )

    def _map_action(self, action: int) -> int:
        action = int(action)
        legal = self.env.legal_actions(self.ppo_player)
        if not legal:
            return 0
        if action in legal:
            return action
        return int(self._rng.choice(legal))

    def _masked_obs(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "obs": obs.astype(np.float32),
            "action_mask": self.env.legal_mask(self.ppo_player).astype(np.float32),
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = super().reset(seed=seed, options=options)
        return self._masked_obs(obs), info

    def step(self, action: int):
        obs, reward, terminated, truncated, info = super().step(action)
        return self._masked_obs(obs), reward, terminated, truncated, info


class JunqiActionMaskModel(TorchModelV2, torch.nn.Module if torch is not None else object):  # type: ignore[misc]
    def __init__(self, obs_space, action_space, num_outputs, model_config, name) -> None:
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        torch.nn.Module.__init__(self)
        original_space = getattr(obs_space, "original_space", obs_space)
        internal_obs_space = original_space["obs"]
        custom_cfg = model_config.get("custom_model_config", {})
        self.use_cnn = bool(custom_cfg.get("use_cnn", False))
        self._value_out = None
        if self.use_cnn:
            self.c = num_obs_channels()
            self.h = int(custom_cfg["height"])
            self.w = int(custom_cfg["width"])
            channels = int(custom_cfg.get("channels", 64))
            hidden = int(custom_cfg.get("hidden", 128))
            self.trunk = torch.nn.Sequential(
                torch.nn.Conv2d(self.c, channels, kernel_size=3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Flatten(),
                torch.nn.Linear(channels * self.h * self.w, hidden),
                torch.nn.ReLU(),
            )
            self.policy = torch.nn.Linear(hidden, num_outputs)
            self.value = torch.nn.Linear(hidden, 1)
        else:
            self.internal_model = FullyConnectedNetwork(
                internal_obs_space,
                action_space,
                num_outputs,
                model_config,
                name + "_fc",
            )

    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]
        if self.use_cnn:
            x = obs["obs"].float().view(-1, self.c, self.h, self.w)
            x = self.trunk(x)
            logits = self.policy(x)
            self._value_out = self.value(x).squeeze(-1)
        else:
            logits, _ = self.internal_model({"obs": obs["obs"]}, state, seq_lens)
        action_mask = obs["action_mask"]
        inf_mask = torch.clamp(torch.log(action_mask), min=FLOAT_MIN)
        return logits + inf_mask, state

    def value_function(self):
        if self.use_cnn:
            return self._value_out
        return self.internal_model.value_function()


def register_action_mask_model() -> None:
    if ModelCatalog is None:  # pragma: no cover
        raise ImportError("Install ray[rllib] to register the action-mask model")
    ModelCatalog.register_custom_model("junqi_action_mask_model", JunqiActionMaskModel)
