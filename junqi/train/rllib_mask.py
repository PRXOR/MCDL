"""RLlib action-mask environment and Torch model."""

from __future__ import annotations

import numpy as np

from .sb3_env import JunqiSB3Env

try:  # optional RLlib dependency
    import gymnasium as gym
    from gymnasium import spaces
    import torch
    from ray.rllib.models import ModelCatalog
    from ray.rllib.models.torch.fcnet import FullyConnectedNetwork
    from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
except ImportError:  # pragma: no cover
    gym = None
    spaces = None
    torch = None
    ModelCatalog = None
    FullyConnectedNetwork = None
    TorchModelV2 = object

ACTION_MASK_LOGIT_MIN = -1.0e9


def _infer_plane_channels(obs_shape, height: int, width: int) -> int:
    shape = tuple(int(v) for v in obs_shape)
    if len(shape) == 3:
        return shape[0]
    flat = int(np.prod(shape))
    cells = int(height) * int(width)
    if cells <= 0 or flat % cells != 0:
        raise ValueError(f"cannot infer plane channels from obs_shape={shape}, board={height}x{width}")
    return flat // cells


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
    def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs) -> None:
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        torch.nn.Module.__init__(self)
        original_space = getattr(obs_space, "original_space", obs_space)
        internal_obs_space = original_space["obs"]
        custom_cfg = model_config.get("custom_model_config", {})
        self.use_cnn = bool(custom_cfg.get("use_cnn", False))
        self.use_transformer = bool(custom_cfg.get("use_transformer", False))
        self.use_residual_mlp = bool(custom_cfg.get("use_residual_mlp", False))
        self._value_out = None
        if self.use_transformer:
            self.h = int(custom_cfg["height"])
            self.w = int(custom_cfg["width"])
            self.c = _infer_plane_channels(internal_obs_space.shape, self.h, self.w)
            self.n_cells = self.h * self.w
            hidden = int(custom_cfg.get("hidden", 128))
            heads = int(custom_cfg.get("heads", 4))
            layers = int(custom_cfg.get("layers", 2))
            ff_hidden = int(custom_cfg.get("ff_hidden", hidden * 4))
            dropout = float(custom_cfg.get("dropout", 0.0))
            self.token_in = torch.nn.Linear(self.c, hidden)
            self.pos = torch.nn.Parameter(torch.zeros(1, self.n_cells, hidden))
            encoder_layer = torch.nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=heads,
                dim_feedforward=ff_hidden,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.from_proj = torch.nn.Linear(hidden, hidden)
            self.to_proj = torch.nn.Linear(hidden, hidden)
            self.policy = torch.nn.Linear(hidden, num_outputs)
            self.value = torch.nn.Sequential(
                torch.nn.LayerNorm(hidden),
                torch.nn.Linear(hidden, hidden),
                torch.nn.GELU(),
                torch.nn.Linear(hidden, 1),
            )
        elif self.use_residual_mlp:
            input_dim = int(np.prod(internal_obs_space.shape))
            hidden = int(custom_cfg.get("hidden", 1024))
            blocks = int(custom_cfg.get("blocks", 4))
            dropout = float(custom_cfg.get("dropout", 0.0))
            self.input_proj = torch.nn.Sequential(
                torch.nn.Linear(input_dim, hidden),
                torch.nn.GELU(),
            )
            self.blocks = torch.nn.ModuleList([
                torch.nn.Sequential(
                    torch.nn.LayerNorm(hidden),
                    torch.nn.Linear(hidden, hidden * 2),
                    torch.nn.GELU(),
                    torch.nn.Dropout(dropout),
                    torch.nn.Linear(hidden * 2, hidden),
                    torch.nn.Dropout(dropout),
                )
                for _ in range(blocks)
            ])
            self.final_norm = torch.nn.LayerNorm(hidden)
            self.policy = torch.nn.Linear(hidden, num_outputs)
            self.value = torch.nn.Linear(hidden, 1)
        elif self.use_cnn:
            self.h = int(custom_cfg["height"])
            self.w = int(custom_cfg["width"])
            self.c = _infer_plane_channels(internal_obs_space.shape, self.h, self.w)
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
        if self.use_transformer:
            planes = obs["obs"].float().view(-1, self.c, self.h, self.w)
            x = planes.permute(0, 2, 3, 1).reshape(-1, self.n_cells, self.c)
            x = self.token_in(x) + self.pos
            x = self.encoder(x)
            pooled = x.mean(dim=1)
            self._value_out = self.value(pooled).squeeze(-1)
            if obs["action_mask"].shape[-1] == self.n_cells * self.n_cells:
                from_x = self.from_proj(x)
                to_x = self.to_proj(x)
                logits = torch.einsum("bnd,bmd->bnm", from_x, to_x) / (from_x.shape[-1] ** 0.5)
                logits = logits.reshape(-1, self.n_cells * self.n_cells)
            else:
                logits = self.policy(pooled)
        elif self.use_residual_mlp:
            x = obs["obs"].float()
            x = self.input_proj(x)
            for block in self.blocks:
                x = x + block(x)
            x = self.final_norm(x)
            logits = self.policy(x)
            self._value_out = self.value(x).squeeze(-1)
        elif self.use_cnn:
            x = obs["obs"].float().view(-1, self.c, self.h, self.w)
            x = self.trunk(x)
            logits = self.policy(x)
            self._value_out = self.value(x).squeeze(-1)
        else:
            logits, _ = self.internal_model({"obs": obs["obs"]}, state, seq_lens)
        action_mask = obs["action_mask"]
        inf_mask = torch.where(
            action_mask > 0.0,
            torch.zeros_like(action_mask),
            torch.full_like(action_mask, ACTION_MASK_LOGIT_MIN),
        )
        return logits + inf_mask, state

    def value_function(self):
        if self.use_transformer or self.use_cnn or self.use_residual_mlp:
            return self._value_out
        return self.internal_model.value_function()


def register_action_mask_model() -> None:
    if ModelCatalog is None:  # pragma: no cover
        raise ImportError("Install ray[rllib] to register the action-mask model")
    ModelCatalog.register_custom_model("junqi_action_mask_model", JunqiActionMaskModel)
