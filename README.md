# 极简军棋（双人）深度强化学习

一个**非完全信息零和博弈**的自博弈强化学习项目。从极简版军棋起步，使用
**NFSP（Neural Fictitious Self-Play）** 训练智能体，理论上收敛到近似纳什均衡。
代码模块化、config 驱动，便于逐步扩展到完整军棋。

军棋与西洋陆军棋（Stratego）同构：双方看不到对方棋子身份，碰子时按军衔判胜负，
夺军旗即胜——正是 DeepMind 的 DeepNash 所解决的那类问题。

## 特性

- **自建环境**：双人回合制、迷雾视角的 `JunqiEnv`（PettingZoo AEC 风格，零外部依赖）。
- **非完全信息建模**：DeepNash 风格的平面观测编码 + 合法动作掩码。
- **NFSP 自博弈**：RL（DQN）学最佳响应 + SL（平均策略网）模仿历史最佳响应
  + reservoir 水库抽样 + anticipatory 参数 η。
- **CNN 默认网络**：早期 probe 显示 CNN 比 MLP 更容易学到局部战术和护旗/吃子模式；
  ladder 课程默认使用较小 head 与 `learn_every=4` 提高实验吞吐。
- **基线与评估**：随机 / 启发式对手，交替先后手的胜率评估。
- **NN 启发式搜索专家**：policy-value CNN 作为叶节点估值与动作排序，外层做 shallow minimax。
- **CLI 人机对弈**：ASCII 棋盘、迷雾视角、走子叙述。
- **可扩展**：仅改 `configs/*.yaml` 即可换棋盘尺寸 / 棋子组成，无需改训练代码；
  铁路、布阵阶段等 v1 扩展点已在代码中标注。

## 安装

```bash
pip install -r requirements.txt
```

需要 Python 3.10+ 与 PyTorch（已在 2.9 + CUDA 上验证；CPU 亦可）。

## 快速开始

```bash
# 1) 跑测试
pytest -q

# 2) 训练（默认读 configs/minimal.yaml；可用参数覆盖）
python -m junqi.train.train --config configs/minimal.yaml --episodes 20000

# 3) 人机对弈（用训练好的平均策略）
python -m junqi.cli.play --checkpoint runs/minimal/nfsp_latest.pt

# 无模型时先和启发式对手玩
python -m junqi.cli.play --opponent heuristic

# 4) 研究实验：比较 NFSP replay 数据流（旧 all transitions vs BR-only）
python -u scripts/ab_nfsp_replay.py --episodes 5000 --eval-every 500 --eval-games 200 --seeds 0 1 2

# 5) 比较同一 checkpoint 的 greedy / stochastic 平均策略
python -u scripts/eval_policy_modes.py --checkpoint runs/minimal/nfsp_latest.pt --games 1000

# 6) 训练并评估 NN 启发式搜索专家
python -u scripts/train_expert_value.py --games 1000 --epochs 5 --opponent heuristic --out runs/expert_value/policy_value.pt
python -u scripts/eval_expert_search.py --checkpoint runs/expert_value/policy_value.pt --depth 1 --top-k 8 --prior-weight 0.5 --games 200

# 7) 用专家生成数据预训练 NFSP，再接自博弈微调
python -u scripts/pretrain_nfsp_from_expert.py --expert-checkpoint runs/expert_value/policy_value.pt --games 50 --opponents expert heuristic random --epochs 10 --out runs/minimal/nfsp_expert_pretrained.pt
python -m junqi.train.train --init-checkpoint runs/minimal/nfsp_expert_pretrained.pt --sl-freeze-steps 10000 --episodes 5000 --out-dir runs/minimal_expert_init --save-buffers
```

训练过程会周期性评估 BR、greedy average、stochastic average 对 Random / Heuristic 的胜率，并把曲线写入
`runs/minimal/history.json`，模型存为 `runs/minimal/nfsp_*.pt`。

研究实验结果建议查看 `docs/research_next_steps.md`；A/B 脚本输出 JSONL 到
`runs/ab_nfsp_replay/results.jsonl`。

## 游戏规则（v0 极简版）

- **棋盘**：默认 5×5，正交四邻接，回合制。行 0 / 4 为双方布局区。
- **开局**：每局在各自后方区域**随机合法布局**（v0 不学布阵）。
- **棋子**（每方默认 5 子）：军旗 + rank1/rank2/rank3/rank4 各 1。
- **默认规则**：rank-only，去掉炸弹/地雷/扫雷等高方差特殊交互，只按军衔大小稳定结算。
- **移动**：可动子向正交相邻空格移动，或走入敌格发起攻击（纯网格单步，v0 不含铁路）。
- **战斗**：夺旗即胜；普通子按军衔比大小，高者胜，相等双亡。
- **胜负**：夺敌军旗 / 敌方无可动子 / 步数耗尽判和。终局奖励 +1 / -1 / 0（稀疏）。

完整规则见 `junqi/game/pieces.py` 的 `resolve()`。

## 目录结构

```
junqi/
  game/       # 规则与环境：pieces, config, board, env, encoding
  agents/     # base, random, heuristic, networks, dqn, nfsp
  train/      # buffers, selfplay, train, evaluate
  cli/        # play（人机对弈）
configs/      # minimal.yaml —— 棋盘/棋子/超参一处定义
tests/        # combat / env / encoding / buffers 单测
```

## NFSP 算法概要

每个 NFSP 智能体内部维护两套学习器：

- **RL（DQN）**：对当前对手的平均策略学**最佳响应**（ε-greedy、target net、Huber loss）。
- **SL（平均策略网）**：监督模仿自身历史最佳响应行为，样本存入 **reservoir buffer**
  （Algorithm R，保证均匀历史抽样）。
- **Anticipatory η**：每局以 η 概率走最佳响应（RL），否则走平均策略（SL）；
  仅在走最佳响应时把 `(obs, action)` 写入 SL reservoir 作为模仿目标。

自博弈中由同一个 NFSP 智能体执双方棋（参数共享）。**最终对弈用平均策略网络**——
NFSP 理论上它逼近纳什均衡。

## 扩展到完整军棋（v1 路线）

- `configs/`：加大棋盘、补齐兵种与数量。
- `board.py`：实现铁路滑行移动与工兵转弯（`legal_moves` / `apply_action` 已留接口）。
- `env.py`：可选的布阵阶段（开局由策略逐子放置）。
- 规模变大后可切换 `network.type: cnn`，或引入更强的自博弈算法（如 R-NaD）。
