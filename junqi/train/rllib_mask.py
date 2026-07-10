"""RLlib action-mask environment and Torch model."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .sb3_env import JunqiSB3Env, RecoveredRewardPotential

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


class _ConvResidualBlock(torch.nn.Module if torch is not None else object):  # type: ignore[misc]
    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            torch.nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
            torch.nn.GELU(),
            torch.nn.Dropout2d(dropout),
            torch.nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            torch.nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
        )
        self.act = torch.nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class JunqiRLlibMaskedEnv(JunqiSB3Env):
    """Same single-agent env as SB3, but exposes RLlib action masks."""

    def __init__(
        self,
        *args,
        privileged_critic: bool = False,
        privileged_critic_normalizer: float = 3000.0,
        **kwargs,
    ) -> None:
        self.use_privileged_critic = bool(privileged_critic)
        self._privileged_potential = (
            RecoveredRewardPotential(normalizer=privileged_critic_normalizer)
            if self.use_privileged_critic
            else None
        )
        super().__init__(*args, **kwargs)
        if spaces is None:  # pragma: no cover
            raise ImportError("Install ray[rllib] to use JunqiRLlibMaskedEnv")
        raw_obs_space = self.observation_space
        observation_spaces = {
            "obs": raw_obs_space,
            "action_mask": spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self.cfg.num_actions,),
                dtype=np.float32,
            ),
        }
        if self.use_privileged_critic:
            observation_spaces["critic_obs"] = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(2 * self.env.obs_size + 1,),
                dtype=np.float32,
            )
        self.observation_space = spaces.Dict(observation_spaces)

    def _map_action(self, action: int) -> int:
        action = int(action)
        legal = self.env.legal_actions(self.ppo_player)
        if not legal:
            return 0
        if action in legal:
            return action
        return int(self._rng.choice(legal))

    def _masked_obs(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        out = {
            "obs": obs.astype(np.float32),
            "action_mask": self.env.legal_mask(self.ppo_player).astype(np.float32),
        }
        if self.use_privileged_critic:
            opponent_obs = self.env.observe(1 - self.ppo_player).astype(np.float32)
            recovered_value = 0.0
            if not self.env.done:
                recovered_value = float(self._privileged_potential(self.env, self.ppo_player))
            out["critic_obs"] = np.concatenate(
                [out["obs"], opponent_obs, np.asarray([recovered_value], dtype=np.float32)]
            ).astype(np.float32)
        return out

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
        self.use_resnet = bool(custom_cfg.get("use_resnet", False))
        self.use_privileged_critic = bool(custom_cfg.get("use_privileged_critic", False))
        self.privileged_critic_size = 0
        self.distill_checkpoint = custom_cfg.get("distill_checkpoint")
        self.distill_kl_coeff = float(custom_cfg.get("distill_kl_coeff", 0.0))
        self.distill_temperature = float(custom_cfg.get("distill_temperature", 1.0))
        self._last_distill_kl = 0.0
        self._last_distill_loss = 0.0
        self._value_out = None
        if self.use_privileged_critic:
            if "critic_obs" not in original_space.spaces:
                raise ValueError("privileged critic requires critic_obs in the observation space")
            self.privileged_critic_size = int(np.prod(original_space["critic_obs"].shape))
            critic_hiddens = [int(v) for v in custom_cfg.get("privileged_critic_hiddens", [512, 256])]
            if not critic_hiddens or any(v <= 0 for v in critic_hiddens):
                raise ValueError("privileged_critic_hiddens must contain positive sizes")
            layers = []
            in_dim = self.privileged_critic_size
            for hidden in critic_hiddens:
                layers.extend([torch.nn.Linear(in_dim, hidden), torch.nn.ReLU()])
                in_dim = hidden
            layers.append(torch.nn.Linear(in_dim, 1))
            self.privileged_value = torch.nn.Sequential(*layers)
        if self.distill_checkpoint and (self.use_cnn or self.use_transformer or self.use_residual_mlp or self.use_resnet):
            raise ValueError("distill_checkpoint currently supports the masked MLP model only")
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
        elif self.use_resnet:
            self.h = int(custom_cfg["height"])
            self.w = int(custom_cfg["width"])
            self.c = _infer_plane_channels(internal_obs_space.shape, self.h, self.w)
            self.n_cells = self.h * self.w
            channels = int(custom_cfg.get("channels", 224))
            blocks = int(custom_cfg.get("blocks", 10))
            head_dim = int(custom_cfg.get("head_dim", channels))
            dropout = float(custom_cfg.get("dropout", 0.0))
            self.stem = torch.nn.Sequential(
                torch.nn.Conv2d(self.c, channels, kernel_size=3, padding=1, bias=False),
                torch.nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
                torch.nn.GELU(),
            )
            self.blocks = torch.nn.ModuleList([
                _ConvResidualBlock(channels, dropout=dropout)
                for _ in range(blocks)
            ])
            self.final_norm = torch.nn.GroupNorm(8 if channels % 8 == 0 else 1, channels)
            self.from_head = torch.nn.Conv2d(channels, head_dim, kernel_size=1)
            self.to_head = torch.nn.Conv2d(channels, head_dim, kernel_size=1)
            self.policy = torch.nn.Linear(channels, num_outputs)
            self.value = torch.nn.Sequential(
                torch.nn.Linear(channels, channels),
                torch.nn.GELU(),
                torch.nn.Linear(channels, 1),
            )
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
            if self.distill_checkpoint and self.distill_kl_coeff > 0.0:
                teacher = FullyConnectedNetwork(
                    internal_obs_space,
                    action_space,
                    num_outputs,
                    model_config,
                    name + "_distill_teacher",
                )
                _load_masked_mlp_teacher(teacher, self.distill_checkpoint)
                teacher.eval()
                for param in teacher.parameters():
                    param.requires_grad_(False)
                self.__dict__["_distill_teacher"] = teacher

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
        elif self.use_resnet:
            x = obs["obs"].float().view(-1, self.c, self.h, self.w)
            x = self.stem(x)
            for block in self.blocks:
                x = block(x)
            x = self.final_norm(x)
            pooled = x.mean(dim=(2, 3))
            self._value_out = self.value(pooled).squeeze(-1)
            if obs["action_mask"].shape[-1] == self.n_cells * self.n_cells:
                from_x = self.from_head(x).flatten(2).transpose(1, 2)
                to_x = self.to_head(x).flatten(2).transpose(1, 2)
                logits = torch.einsum("bnd,bmd->bnm", from_x, to_x) / (from_x.shape[-1] ** 0.5)
                logits = logits.reshape(-1, self.n_cells * self.n_cells)
            else:
                logits = self.policy(pooled)
        elif self.use_cnn:
            x = obs["obs"].float().view(-1, self.c, self.h, self.w)
            x = self.trunk(x)
            logits = self.policy(x)
            self._value_out = self.value(x).squeeze(-1)
        else:
            logits, _ = self.internal_model({"obs": obs["obs"]}, state, seq_lens)
        if self.use_privileged_critic:
            self._value_out = self.privileged_value(obs["critic_obs"].float()).squeeze(-1)
        action_mask = obs["action_mask"]
        inf_mask = torch.where(
            action_mask > 0.0,
            torch.zeros_like(action_mask),
            torch.full_like(action_mask, ACTION_MASK_LOGIT_MIN),
        )
        return logits + inf_mask, state

    def value_function(self):
        if self.use_privileged_critic:
            return self._value_out
        if self.use_transformer or self.use_cnn or self.use_residual_mlp or self.use_resnet:
            return self._value_out
        return self.internal_model.value_function()

    def custom_loss(self, policy_loss, loss_inputs):
        teacher = self.__dict__.get("_distill_teacher")
        if teacher is None or self.distill_kl_coeff <= 0.0:
            return policy_loss
        obs = _extract_loss_obs(loss_inputs)
        if obs is None:
            return policy_loss
        raw_obs = obs["obs"].float()
        action_mask = obs["action_mask"].float()
        teacher.to(raw_obs.device)
        temp = max(self.distill_temperature, 1.0e-6)
        with torch.no_grad():
            teacher_logits, _ = teacher({"obs": raw_obs}, [], None)
            teacher_logits = teacher_logits + _mask_to_logits(action_mask)
            teacher_probs = torch.softmax(teacher_logits / temp, dim=-1)
        student_logits, _ = self.forward({"obs": obs}, [], None)
        student_log_probs = torch.log_softmax(student_logits / temp, dim=-1)
        kl_per_row = torch.sum(
            teacher_probs * (torch.log(torch.clamp(teacher_probs, min=1.0e-12)) - student_log_probs),
            dim=-1,
        )
        raw_kl = kl_per_row.mean()
        kl_loss = raw_kl * (temp ** 2) * self.distill_kl_coeff
        self._last_distill_kl = float(raw_kl.detach().cpu().item())
        self._last_distill_loss = float(kl_loss.detach().cpu().item())
        if isinstance(policy_loss, list):
            return [loss + kl_loss for loss in policy_loss]
        return policy_loss + kl_loss

    def metrics(self):
        return {
            "distill_kl_coeff": self.distill_kl_coeff,
            "distill_kl": self._last_distill_kl,
            "distill_loss": self._last_distill_loss,
        }


def register_action_mask_model() -> None:
    if ModelCatalog is None:  # pragma: no cover
        raise ImportError("Install ray[rllib] to register the action-mask model")
    ModelCatalog.register_custom_model("junqi_action_mask_model", JunqiActionMaskModel)


def make_action_mask_model_obs(model, obs, action_mask, critic_obs=None):
    """Build direct model input, using a zero critic vector outside training."""
    out = {"obs": obs, "action_mask": action_mask}
    if getattr(model, "use_privileged_critic", False):
        if critic_obs is None:
            critic_obs = torch.zeros(
                (obs.shape[0], int(model.privileged_critic_size)),
                dtype=obs.dtype,
                device=obs.device,
            )
        out["critic_obs"] = critic_obs
    return out


def _mask_to_logits(action_mask):
    return torch.where(
        action_mask > 0.0,
        torch.zeros_like(action_mask),
        torch.full_like(action_mask, ACTION_MASK_LOGIT_MIN),
    )


def _extract_loss_obs(loss_inputs):
    obs = None
    if isinstance(loss_inputs, dict):
        obs = loss_inputs.get("obs")
        if obs is None:
            obs = loss_inputs.get("new_obs")
    if obs is None:
        return None
    if isinstance(obs, dict) and "obs" in obs and "action_mask" in obs:
        return obs
    return None


def _load_masked_mlp_teacher(teacher, checkpoint: str | Path) -> None:
    checkpoint = Path(checkpoint)
    candidates = [
        checkpoint / "policies" / "default_policy" / "policy_state.pkl",
        checkpoint / "policy_state.pkl",
    ]
    state_path = next((path for path in candidates if path.exists()), None)
    if state_path is None:
        raise FileNotFoundError(f"could not find policy_state.pkl under {checkpoint}")
    with open(state_path, "rb") as f:
        state = pickle.load(f)
    weights = state.get("weights")
    if not isinstance(weights, dict):
        raise ValueError(f"checkpoint policy state has no weights dict: {state_path}")
    teacher_state = {
        key.removeprefix("internal_model."): torch.as_tensor(value)
        for key, value in weights.items()
        if key.startswith("internal_model.")
    }
    missing, unexpected = teacher.load_state_dict(teacher_state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected teacher weights in {state_path}: {unexpected}")
    critical_missing = [key for key in missing if "_hidden_layers" in key or "_logits" in key]
    if critical_missing:
        raise ValueError(f"missing teacher policy weights in {state_path}: {critical_missing}")
