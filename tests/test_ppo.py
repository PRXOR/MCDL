import numpy as np
import torch

from junqi.agents.ppo import PPOAgent, PPOAnnealedStochasticAgent, PPOGreedyAgent, PPOStochasticAgent
from junqi.agents.random_agent import RandomAgent
from junqi.game.config import GameConfig
from junqi.game.env import JunqiEnv
from scripts.train_ppo_baseline import collect_episode, collect_episode_vs_opponent


def _make_ppo(seed=0):
    cfg = GameConfig()
    net_cfg = {"type": "cnn", "hidden_sizes": [32]}
    agent = PPOAgent(cfg, net_cfg, device="cpu", seed=seed)
    return agent, JunqiEnv(cfg), cfg


def _make_recurrent_ppo(seed=0):
    cfg = GameConfig()
    net_cfg = {"type": "recurrent_cnn", "hidden_sizes": [32], "recurrent_size": 32}
    agent = PPOAgent(cfg, net_cfg, device="cpu", seed=seed)
    return agent, JunqiEnv(cfg), cfg


def test_ppo_agents_play_legal_actions():
    torch.manual_seed(0)
    agent, env, cfg = _make_ppo(seed=1)
    for wrapped in (
        PPOGreedyAgent(agent),
        PPOStochasticAgent(agent),
        PPOStochasticAgent(agent, temperature=0.5),
        PPOAnnealedStochasticAgent(agent, start=1.0, end=0.25),
    ):
        env.reset(seed=123)
        for _ in range(20):
            if env.done or not env.legal_actions(env.current_player):
                break
            p = env.current_player
            action = wrapped.act(env, p)
            assert action in env.legal_actions(p)
            env.step(action)


def test_collect_episode_and_ppo_update_runs():
    torch.manual_seed(0)
    agent, env, cfg = _make_ppo(seed=2)
    batch = collect_episode(env, agent, seed=456)
    assert len(batch["obs"]) > 0
    stats = agent.update(
        batch["obs"],
        batch["mask"],
        batch["action"],
        batch["old_logp"],
        batch["return"],
        batch["advantage"],
        epochs=1,
        batch_size=8,
        seed=2,
    )
    assert stats["updates"] > 0
    assert np.isfinite(stats["policy_loss"])


def test_collect_episode_vs_fixed_opponent_runs():
    torch.manual_seed(0)
    agent, env, cfg = _make_ppo(seed=3)
    batch = collect_episode_vs_opponent(
        env,
        agent,
        RandomAgent(seed=4),
        ppo_player=1,
        seed=789,
    )
    assert len(batch["obs"]) > 0
    assert batch["obs"].shape[0] == batch["action"].shape[0]


def test_recurrent_collect_episode_and_update_runs():
    torch.manual_seed(0)
    agent, env, cfg = _make_recurrent_ppo(seed=5)
    batch = collect_episode(env, agent, seed=321)
    assert len(batch["obs"]) > 0
    assert len(batch["sequences"]) > 0
    stats = agent.update(
        batch["obs"],
        batch["mask"],
        batch["action"],
        batch["old_logp"],
        batch["return"],
        batch["advantage"],
        epochs=1,
        batch_size=8,
        seed=5,
        sequences=batch["sequences"],
    )
    assert stats["updates"] > 0
    assert np.isfinite(stats["policy_loss"])
