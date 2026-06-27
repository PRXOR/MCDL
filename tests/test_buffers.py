"""缓冲区单测：环形回放正确性 + reservoir 抽样近似均匀。"""

import numpy as np

from junqi.train.buffers import ReplayBuffer, ReservoirBuffer


def test_replay_overwrites_and_size():
    buf = ReplayBuffer(capacity=10, obs_dim=4, num_actions=3)
    for i in range(25):
        obs = np.full(4, i, dtype=np.float32)
        buf.add(obs, action=i % 3, reward=float(i), next_obs=obs,
                next_mask=np.ones(3, dtype=bool), done=False)
    assert len(buf) == 10  # 容量封顶
    # 仅保留最近 10 条 (reward 15..24)
    rewards = set(buf.reward.tolist())
    assert rewards == set(float(x) for x in range(15, 25))


def test_replay_sample_shapes():
    buf = ReplayBuffer(capacity=100, obs_dim=4, num_actions=3)
    for i in range(50):
        obs = np.random.rand(4).astype(np.float32)
        buf.add(obs, i % 3, 1.0, obs, np.ones(3, dtype=bool), False)
    rng = np.random.default_rng(0)
    batch = buf.sample(16, rng)
    assert batch["obs"].shape == (16, 4)
    assert batch["action"].shape == (16,)
    assert batch["discount"].shape == (16,)
    assert batch["next_mask"].shape == (16, 3)


def test_replay_stores_discount():
    buf = ReplayBuffer(capacity=10, obs_dim=4, num_actions=3)
    obs = np.zeros(4, dtype=np.float32)
    buf.add(obs, 1, 0.5, obs, np.ones(3, dtype=bool), False, discount=0.25)
    assert buf.discount[0] == 0.25


def test_reservoir_fills_then_caps():
    buf = ReservoirBuffer(capacity=50, obs_dim=2)
    rng = np.random.default_rng(0)
    for i in range(200):
        buf.add(np.array([i, 0], dtype=np.float32), action=i, rng=rng)
    assert len(buf) == 50
    assert buf.total_seen == 200


def test_reservoir_uniformity():
    # 注入 0..N-1，每个 id 一条。容量 C。重复多次，统计每个 id 最终留存频率，
    # 理论上应近似均匀 = C/N。检验经验频率与理论值偏差在容差内。
    N = 100
    C = 20
    trials = 4000
    counts = np.zeros(N)
    rng = np.random.default_rng(123)
    for t in range(trials):
        buf = ReservoirBuffer(capacity=C, obs_dim=1)
        for i in range(N):
            buf.add(np.array([i], dtype=np.float32), action=i, rng=rng)
        kept = set(buf.action[: len(buf)].tolist())
        for k in kept:
            counts[k] += 1
    freq = counts / trials
    expected = C / N  # 0.2
    # 每个 id 的留存频率应接近 0.2；允许一定统计涨落
    assert abs(freq.mean() - expected) < 0.01
    assert freq.min() > expected - 0.06
    assert freq.max() < expected + 0.06


def test_reservoir_state_roundtrip():
    buf = ReservoirBuffer(capacity=20, obs_dim=3)
    rng = np.random.default_rng(0)
    for i in range(35):
        buf.add(np.full(3, i, dtype=np.float32), action=i, rng=rng)
    sd = buf.state_dict()
    restored = ReservoirBuffer(capacity=20, obs_dim=3)
    restored.load_state_dict(sd)
    assert len(restored) == len(buf)
    assert restored.total_seen == buf.total_seen
    np.testing.assert_array_equal(restored.obs[: len(buf)], buf.obs[: len(buf)])
    np.testing.assert_array_equal(restored.action[: len(buf)], buf.action[: len(buf)])


def test_reservoir_expert_size_roundtrip_and_mixed_sample():
    buf = ReservoirBuffer(capacity=20, obs_dim=2)
    rng = np.random.default_rng(1)
    for i in range(10):
        buf.add(np.full(2, i, dtype=np.float32), action=i, rng=rng)
    buf.mark_existing_as_expert()
    for i in range(10, 15):
        buf.add(np.full(2, i, dtype=np.float32), action=i, rng=rng)
    assert buf.expert_size == 10

    batch = buf.sample_mixed(8, rng, expert_fraction=0.5)
    assert batch["obs"].shape == (8, 2)
    assert batch["action"].shape == (8,)

    sd = buf.state_dict()
    restored = ReservoirBuffer(capacity=20, obs_dim=2)
    restored.load_state_dict(sd)
    assert restored.expert_size == 10
