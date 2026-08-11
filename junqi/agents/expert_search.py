"""NN 启发式搜索专家。

搜索负责短期战术，NN 负责叶节点估值和动作排序。第一版使用确定性可见状态，
不做 belief sampling；未揭示敌子在模拟中使用真实环境状态，这是 teacher/evaluator
用途，后续可替换为 belief clone。
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..game.board import Board
from ..game.config import GameConfig
from ..game.env import JunqiEnv
from .base import Agent
from .networks import masked_softmax
from .value_network import PolicyValueNet, build_policy_value_net


class ExpertSearchAgent(Agent):
    def __init__(
        self,
        cfg: GameConfig,
        net: PolicyValueNet | None = None,
        *,
        depth: int = 2,
        top_k: int = 8,
        prior_weight: float = 0.5,
        device: str = "cpu",
        seed: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.net = (net or build_policy_value_net(cfg)).to(device)
        self.net.eval()
        self.depth = depth
        self.top_k = top_k
        self.prior_weight = prior_weight
        self.device = torch.device(device)
        self._rng = np.random.default_rng(seed)

    @classmethod
    def from_checkpoint(
        cls,
        cfg: GameConfig,
        checkpoint: str,
        *,
        depth: int = 2,
        top_k: int = 8,
        prior_weight: float = 0.5,
        device: str = "cpu",
    ) -> "ExpertSearchAgent":
        net = build_policy_value_net(cfg)
        sd = torch.load(checkpoint, map_location=device)
        net.load_state_dict(sd["model"] if "model" in sd else sd)
        return cls(cfg, net, depth=depth, top_k=top_k, prior_weight=prior_weight, device=device)

    def act(self, env: JunqiEnv, player: int) -> int:
        moves = env.legal_actions(player)
        if not moves:
            raise RuntimeError("ExpertSearchAgent: 无合法动作")
        ordered = self._ordered_actions(env, player, moves)
        if self.depth <= 1:
            scored = self._score_depth1(env, player, ordered)
        elif self.depth == 2:
            scored = self._score_depth2(env, player, ordered)
        else:
            scored = []
            for action in ordered:
                child = self._next_env(env, action)
                score = self._search(child, root_player=player, depth=self.depth - 1)
                scored.append((score, action))
        if self.prior_weight:
            priors = self._policy_priors(env, player, [a for _, a in scored])
            scored = [(score + self.prior_weight * priors.get(action, 0.0), action) for score, action in scored]
        best = max(s for s, _ in scored)
        cands = [a for s, a in scored if abs(s - best) < 1e-6]
        return int(self._rng.choice(cands))

    def _score_depth1(
        self, env: JunqiEnv, root_player: int, actions: list[int]
    ) -> list[tuple[float, int]]:
        children = [self._next_env(env, a) for a in actions]
        scores = self._values_or_terminal(children, root_player)
        return list(zip(scores, actions))

    def _score_depth2(
        self, env: JunqiEnv, root_player: int, actions: list[int]
    ) -> list[tuple[float, int]]:
        scored: list[tuple[float, int]] = []
        for action in actions:
            child = self._next_env(env, action)
            if child.done:
                scored.append((self._terminal_value(child, root_player), action))
                continue
            opp = child.current_player
            replies = self._ordered_actions(child, opp, child.legal_actions(opp))
            leaves = [self._next_env(child, reply) for reply in replies]
            vals = self._values_or_terminal(leaves, root_player)
            scored.append((min(vals), action))
        return scored

    def _search(self, env: JunqiEnv, *, root_player: int, depth: int) -> float:
        if env.done:
            if env.winner is None:
                return 0.0
            return 1.0 if env.winner == root_player else -1.0
        player = env.current_player
        moves = env.legal_actions(player)
        if not moves:
            return -1.0 if player == root_player else 1.0
        if depth <= 0:
            return self._value(env, root_player)

        ordered = self._ordered_actions(env, player, moves)
        vals = [
            self._search(self._next_env(env, action), root_player=root_player, depth=depth - 1)
            for action in ordered
        ]
        return max(vals) if player == root_player else min(vals)

    @torch.no_grad()
    def _value(self, env: JunqiEnv, player: int) -> float:
        obs = torch.as_tensor(env.observe(player), dtype=torch.float32, device=self.device).unsqueeze(0)
        _, value = self.net(obs)
        return float(value.item())

    @torch.no_grad()
    def _values_or_terminal(self, envs: list[JunqiEnv], player: int) -> list[float]:
        out: list[float | None] = []
        obs_batch = []
        batch_indices = []
        for i, env in enumerate(envs):
            if env.done:
                out.append(self._terminal_value(env, player))
            else:
                out.append(None)
                obs_batch.append(env.observe(player))
                batch_indices.append(i)
        if obs_batch:
            obs = torch.as_tensor(np.asarray(obs_batch), dtype=torch.float32, device=self.device)
            _, values = self.net(obs)
            vals = values.detach().cpu().numpy().tolist()
            for i, v in zip(batch_indices, vals):
                out[i] = float(v)
        return [float(v) for v in out]

    def _terminal_value(self, env: JunqiEnv, player: int) -> float:
        if env.winner is None:
            return 0.0
        return 1.0 if env.winner == player else -1.0

    @torch.no_grad()
    def _ordered_actions(self, env: JunqiEnv, player: int, moves: list[int]) -> list[int]:
        priors = self._policy_priors(env, player, moves)
        moves_sorted = sorted(moves, key=lambda a: priors[a], reverse=True)
        if self.top_k > 0:
            return moves_sorted[: self.top_k]
        return moves_sorted

    @torch.no_grad()
    def _policy_priors(self, env: JunqiEnv, player: int, moves: list[int]) -> dict[int, float]:
        obs = torch.as_tensor(env.observe(player), dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_np = env.legal_mask(player)
        mask = torch.as_tensor(mask_np, dtype=torch.bool, device=self.device).unsqueeze(0)
        logits, _ = self.net(obs)
        probs = masked_softmax(logits, mask).squeeze(0).cpu().numpy()
        return {a: float(probs[a]) for a in moves}

    def _next_env(self, env: JunqiEnv, action: int) -> JunqiEnv:
        assert env.board is not None
        new = JunqiEnv(env.cfg)
        new.board = env.board.clone()
        new.current_player = env.current_player
        new.move_count = env.move_count
        new.done = env.done
        new.winner = env.winner
        new.last_move = env.last_move
        new._last_shaping = env._last_shaping
        new._position_visits = dict(env._position_visits)
        new._last_repetition_count = env._last_repetition_count
        new._public_move_history = list(env._public_move_history)
        new._no_combat_count = env._no_combat_count
        new.step(action)
        return new
