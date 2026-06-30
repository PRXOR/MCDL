# 下一步研究：突破 NFSP 平台期

## 当前状态

项目已经完成极简军棋环境、NFSP 自博弈、CLI、reward shaping 和测试体系。

已知实验结果：

- 稀疏奖励 v0：vs_random 从 0.08 提升到 0.30-0.40 区间，vs_heuristic 约 0.13。
- shaping 版本：vs_random 末尾略高但整体仍在 0.30-0.44 噪声带，vs_heuristic 约 0.125。
- 结论：reward shaping 实现正确，但不是当前平台期的主要瓶颈。

## 外部方法对照

NFSP 论文要点：

- NFSP 将 fictitious self-play 扩展到深度 RL，核心是 RL best response + SL average policy。
- RL 组件应学习对对手平均策略的最佳响应；SL 组件只模仿历史 best-response 行为。
- OpenSpiel 将 NFSP 作为已验证 MARL 算法之一，同时也提供 Deep CFR、PSRO、RPG 等替代路线。

DeepNash / R-NaD 要点：

- Stratego 的关键难点是长回合、非完全信息、大动作空间、奖励稀疏、难以用树搜索分解。
- DeepNash 不依赖搜索，而用 Regularised Nash Dynamics 直接稳定多智能体学习动力学，避免围绕纳什均衡循环。
- 实践上强调不可预测性、信息价值、长期材料牺牲的战略价值，而不只是局部吃子奖励。

## 当前实现的主要瓶颈

### 1. NFSP 训练对象过于简化

当前 `NFSPAgent` 由同一个实例同时执双方，并共享 RL、SL、replay、reservoir。对称游戏中参数共享可以作为工程简化，但它也带来两个问题：

- 双方策略更新完全耦合，缺少真实的 player-wise learning dynamics。
- 经验混在同一个 replay 里，DQN 学到的是混合行为分布下的 Q，而不是更干净的“我方 best response vs 对手 average policy”。

这比 reward shaping 更可能解释平台期。

### 2. RL replay 收集了所有行为模式

当前 `observe_transition()` 会把 BR 模式和 average-policy 模式下产生的 transition 都写入 DQN replay。

这不一定是致命 bug，但会污染 best-response 学习目标：RL 组件本应接近最佳响应；如果 replay 同时包含平均策略行为，DQN 会被拖向混合策略数据分布。

### 3. 平均策略评估使用贪婪动作

`AveragePolicyAgent` 默认 `stochastic=False`，评估时取平均策略 logits 的 argmax。

在非完全信息零和博弈中，混合策略本身很重要。DeepNash 博客也强调不可预测性；把平均策略贪婪化会丢掉混合策略价值，也可能让启发式更容易剥削。

### 4. 网络缺少空间归纳偏置

默认 MLP 把 `[C,H,W]` 展平。6x6 虽小，但移动、接近、包围、护旗都是局部空间模式。CNN 已存在但未作为默认训练验证。

### 5. 评估指标不足

目前主要看 vs_random / vs_heuristic。它们有用但不够诊断：

- vs_random 对材料纪律不敏感。
- vs_heuristic 强但固定，容易把改进误判为无效。
- 缺少 checkpoint league / cross-play 矩阵，无法区分“真实增强”和“对某个基线过拟合”。

## 推荐优先级

### P0：先做评估修正，不改训练

目标：判断“平均策略贪婪化”是否隐藏了已有能力。

实验：

- 用同一 checkpoint 分别评估 `AveragePolicyAgent(stochastic=False)` 和 `AveragePolicyAgent(stochastic=True)`。
- 对 random、heuristic 各跑至少 1000 局，降低方差。
- 记录 win/loss/draw 和 score，不只看 win_rate。

预期：

- 如果 stochastic 明显优于 greedy，下一步应把评估/CLI 默认改成 stochastic 或 temperature-controlled sampling。
- 如果无差异，继续 P1。

工程量：很小，只需要一个评估脚本。

### P1：修正 NFSP credit/data flow

目标：让实现更贴近 NFSP。

改动建议：

- `run_selfplay_episode` 维护每个 pending transition 的 `was_br` 标记。
- DQN replay 只写入 BR 模式下的 transition，或至少加开关 `rl_only_br_transitions` 做 A/B。
- SL reservoir 继续只收 BR action。

预期：

- DQN 更像 best-response learner。
- SL 平均策略的 imitation target 更干净。
- 如果平台期来自 replay 污染，这个改动应比 shaping 更有效。

工程量：中等，需要改 `NFSPAgent.act()` 返回/记录行为模式，改 `selfplay.py` 转移收集，并补测试。

### P2：从单共享 agent 改为双 agent 自博弈

目标：恢复 player-wise NFSP dynamics。

改动建议：

- 训练时创建 `agent0`、`agent1` 两个 `NFSPAgent`。
- `selfplay.py` 根据 current_player 调对应 agent。
- 评估时可分别评估 agent0/agent1 的 average policy，或周期性做权重平均/选择更强者。

预期：

- 更贴近论文设定。
- 策略非平稳性更真实，但训练方差也会增加。
- 对称游戏中最终可再研究是否共享 encoder 或周期性同步。

工程量：中高，但仍局部集中在 train/selfplay。

### P3：默认切 CNN，并做小型超参网格

目标：验证空间归纳偏置是否改善样本效率。

实验矩阵：

- network: `mlp[256,256]` vs `cnn(channels=64, hidden=256)`。
- eta: `0.1` vs `0.2`。
- epsilon_start: `0.1` vs `0.2`。
- shaping: on vs off。

每组至少 3 个 seed，每 seed 5000 局。不要只看单 seed 的 2000 局。

预期：

- CNN 可能提升 vs_heuristic，因为启发式强在局部战术，CNN 更容易学到局部格局。

### P4：引入 checkpoint league / cross-play

目标：建立更可靠的研究闭环。

功能：

- 每 N episode 保存 checkpoint。
- 训练后生成 checkpoint-vs-checkpoint 胜率矩阵。
- 评估 latest 不只打 random/heuristic，还打历史 checkpoint 混合池。

预期：

- 能识别策略循环、退化、过拟合基线。
- 是以后做 PSRO/R-NaD 的基础设施。

### P5：R-NaD / NeuRD 路线作为中期研究

DeepNash 的核心不是 reward shaping，而是稳定多智能体学习动力学。完整 R-NaD 工程量较大，不建议马上替换 NFSP。

更现实的路线：

- 先把当前 NFSP 清理到 player-wise、BR-only replay、stochastic evaluation。
- 然后实现一个轻量 actor-critic / policy-gradient baseline。
- 再研究 NeuRD/R-NaD 的 policy update 形式是否可接入现有 `JunqiEnv`。

## 建议立即执行的下一步

先做 P0 + P1。

原因：

- P0 能最快验证“评估是否错估混合策略”。
- P1 是当前实现与 NFSP 理论最明显的偏差，工程代价可控。
- 这两步比继续调 shaping 或单纯加训练轮数更可能产生结构性改进。

成功判据：

- 1000 局评估下，vs_heuristic score 相比当前约 0.125/0.13 有稳定提升。
- 至少 3 个 seed 上均值提升，而不是单 seed 碰巧上升。
- draw rate 下降或 score 上升，二者任一即可；win_rate 不应单独作为唯一指标。

## 2026-06-19 执行记录

已完成 P0/P1 的工程落地。

新增内容：

- `scripts/eval_policy_modes.py`：同一 checkpoint 下对比 average policy 的 greedy 与 stochastic 评估。
- `nfsp.rl_only_br_transitions` 配置项：开启后 DQN replay 只收 BR 模式下的 transition。
- `NFSPAgent.last_action_was_br()`：让 self-play 在关闭 transition 时知道这笔样本是否来自 BR。
- `selfplay.py` 的 pending transition 从 `(obs, action)` 扩展为 `(obs, action, was_br)`。
- `scripts/smoke_train.py` 支持 `EPISODES`、`EVAL_EVERY`、`EVAL_GAMES`、`ETA`、`MIN_BUFFER`、`LEARN_EVERY`、`MAX_MOVES`、`RL_ONLY_BR` 环境变量，便于快速诊断。

测试结果：

- `pytest -q`：41/41 通过。
- 新增测试覆盖 stochastic average policy 合法动作、`eta=0 + rl_only_br_transitions=True` 时 DQN replay 不增长、`eta=1 + rl_only_br_transitions=True` 时 DQN/SL buffer 正常增长。

快速诊断结果：

- 随机初始化策略下，20 局 sanity eval 显示 stochastic 明显不同于 greedy：
- greedy vs random：win_rate 0.100，score 0.275。
- stochastic vs random：win_rate 0.450，score 0.525。
- greedy vs heuristic：win_rate 0.100，score 0.100。
- stochastic vs heuristic：win_rate 0.200，score 0.200。

说明：这个结果只证明“评估模式会显著影响表现”，不代表训练后 stochastic 一定更强。它强化了 P0 的必要性：后续正式训练必须同时报告 greedy 与 stochastic。

BR-only 训练诊断：

- 使用 `MAX_MOVES=40`、`ETA=1.0`、`MIN_BUFFER=20`、`EPISODES=10` 的短局 smoke。
- 结果：`rl_buf=400`、`sl_buf=400`、`rl_steps=18`、`sl_steps=18`，说明 BR-only replay 数据流和学习更新正常。
- 因为 `max_moves=40` 导致大量平局，此 smoke 不用于判断棋力。

下一步实验建议：

1. 跑正式 A/B：`RL_ONLY_BR=0` vs `RL_ONLY_BR=1`，每组至少 3 个 seed、5000 局起步。
2. 每个 checkpoint 同时跑 greedy 与 stochastic average policy，优先比较 `score` 和 draw rate。
3. 如果 BR-only 在多个 seed 上改善不明显，再进入 P2：双 `NFSPAgent` 自博弈。

推荐命令：

```powershell
# 模式评估（已有 checkpoint 时）
python -u scripts/eval_policy_modes.py --checkpoint runs/minimal/nfsp_latest.pt --games 1000

# BR-only smoke / 正式训练前诊断
$env:EPISODES='500'; $env:EVAL_EVERY='100'; $env:EVAL_GAMES='100'; $env:RL_ONLY_BR='1'; python -u scripts/smoke_train.py

# 对照旧 replay 行为
$env:EPISODES='500'; $env:EVAL_EVERY='100'; $env:EVAL_GAMES='100'; $env:RL_ONLY_BR='0'; python -u scripts/smoke_train.py
```

## 2026-06-20 执行记录

已把手工环境变量实验升级为可复现 A/B 脚本。

新增内容：

- `scripts/ab_nfsp_replay.py`：自动比较 `all`（旧 replay）与 `br_only`（只收 BR transition）。
- 每个 checkpoint 同时输出 4 个指标组合：greedy/stochastic × random/heuristic。
- 结果写入 JSONL，默认路径 `runs/ab_nfsp_replay/results.jsonl`。
- `scripts/smoke_train.py` 也同步输出 greedy 与 stochastic 的 vs_random / vs_heuristic。

sanity A/B：

```powershell
python -u scripts/ab_nfsp_replay.py --episodes 10 --eval-every 5 --eval-games 4 --seeds 0 --conditions all br_only --max-moves 30 --device cpu --out runs/ab_nfsp_replay/sanity.jsonl
```

观察到的关键现象：

- `all` 条件 ep10：`rl_buf=300`。
- `br_only` 条件 ep10：`rl_buf=30`。
- `sl_buf=30` 在两组一致。

这正是预期：旧行为把所有 transition 都写入 DQN replay；BR-only 只写入最佳响应模式 transition，而 SL reservoir 仍只收 BR action。

验证：

- `pytest -q`：41/41 通过。

下一步应跑正式 A/B：

```powershell
python -u scripts/ab_nfsp_replay.py --episodes 5000 --eval-every 500 --eval-games 200 --seeds 0 1 2 --device cuda --out runs/ab_nfsp_replay/results.jsonl
```

若 5000 局仍过慢，可先用 2000 局探路，但正式结论至少需要 3 seed。

## 2026-06-20 继续实验记录

### Replay A/B 结论

已跑 `1000 episodes × 2 seeds` 的 replay probe。

最终 ep1000 汇总：

- `all / greedy / heuristic`: win_rate 0.110+/-0.040, score 0.115+/-0.040
- `br_only / greedy / heuristic`: win_rate 0.115+/-0.025, score 0.115+/-0.025
- `all / stochastic / heuristic`: win_rate 0.145+/-0.015, score 0.145+/-0.015
- `br_only / stochastic / heuristic`: win_rate 0.115+/-0.005, score 0.117+/-0.002

判断：BR-only replay 没有稳定收益，不能作为当前主改进方向。保留配置开关，但不继续投入。

### Dual Agent 结论

已实现 `run_dual_selfplay_episode()` 与 `DualAveragePolicyAgent`，并跑 `500 episodes × 1 seed` probe。

最终 ep500：

- shared greedy vs heuristic: win_rate 0.140, score 0.140
- dual greedy vs heuristic: win_rate 0.120, score 0.120
- shared stochastic vs heuristic: win_rate 0.150, score 0.155
- dual stochastic vs heuristic: win_rate 0.080, score 0.095

判断：dual 早期不优于 shared。原因可能是当前观测没有朝向归一化，双 agent 进一步分散样本。暂不作为主线。

### Network A/B 结论

已跑 `500 episodes × 2 seeds` 的 MLP-vs-CNN probe。

最终 ep500 汇总：

- MLP greedy vs heuristic: win_rate 0.080+/-0.000, score 0.087+/-0.002
- CNN greedy vs heuristic: win_rate 0.150+/-0.020, score 0.152+/-0.022
- MLP greedy vs random: win_rate 0.335+/-0.035, score 0.430+/-0.015
- CNN greedy vs random: win_rate 0.415+/-0.055, score 0.495+/-0.020

判断：CNN 是目前最清晰的正向信号。已将 `configs/minimal.yaml` 默认 `network.type` 改为 `cnn`。

下一步主线：

1. 用 CNN 跑更长训练（至少 2000-5000 局，3 seed）。
2. 继续同时报告 greedy/stochastic，但目前 greedy 更稳定。
3. 如果 CNN 长训仍平台期，再做朝向归一化：把玩家1观测旋转到玩家0视角，并对动作做双向映射。

### CNN 1000 局扩展

已跑 CNN-only `1000 episodes × 2 seeds`。

最终 ep1000：

- CNN greedy vs random: win_rate 0.425+/-0.055, score 0.488+/-0.043
- CNN stochastic vs random: win_rate 0.395+/-0.005, score 0.475+/-0.025
- CNN greedy vs heuristic: win_rate 0.135+/-0.025, score 0.135+/-0.025
- CNN stochastic vs heuristic: win_rate 0.110+/-0.040, score 0.113+/-0.042

判断：CNN 确实提升了 vs_random，但 vs_heuristic 没有持续突破。CNN 是比 MLP 更好的默认，但不是最终解。

### BR/Q-network 诊断

新增 `BestResponsePolicyAgent`，直接评估 NFSP 的 RL/Q-network 贪婪策略。

CNN 500 局 seed0 结果：

- BR vs random: win_rate 0.310, score 0.430
- greedy average vs random: win_rate 0.430, score 0.530
- stochastic average vs random: win_rate 0.370, score 0.465
- BR vs heuristic: win_rate 0.120, score 0.135
- greedy average vs heuristic: win_rate 0.120, score 0.125
- stochastic average vs heuristic: win_rate 0.150, score 0.150

判断：BR/Q-network 不强于 average policy。因此当前瓶颈主要在 RL best-response 学习本身，而不是 SL/reservoir 把强 BR 稀释掉。

新的优先级：

1. 改 DQN 稳定性：Double DQN、reward/value clipping、较低学习率、target update 调参。
2. 动作/观测朝向归一化：共享 agent 不应同时学上下两个绝对坐标系。
3. 再考虑 actor-critic / PPO / advantage-based NFSP 替代 DQN。

### Double DQN 诊断

已实现 `nfsp.double_dqn` / `DQNAgent.double_dqn` 开关。

CNN 500 局、2 seeds 合并：

- Double DQN greedy vs heuristic: win_rate 0.110+/-0.050, score 0.113+/-0.048
- 标准 DQN CNN greedy vs heuristic: win_rate 0.150+/-0.020, score 0.152+/-0.022
- Double DQN greedy vs random: win_rate 0.365+/-0.085, score 0.450+/-0.065
- 标准 DQN CNN greedy vs random: win_rate 0.415+/-0.055, score 0.495+/-0.020

判断：Double DQN 没有稳定收益，已保留实现但默认关闭（`configs/minimal.yaml: double_dqn: false`）。

当前最可能的下一步高杠杆方向是“朝向归一化 + 动作映射”，因为共享 agent 当前需要同时学习玩家0/玩家1两个绝对坐标系。

### Canonical View 诊断

已实现 `nfsp.canonical_view` 开关：玩家1观测旋转 180 度到玩家0坐标系，动作/mask 同步做双向映射。

CNN 500 局、2 seeds 合并：

- raw greedy vs heuristic: win_rate 0.130+/-0.010, score 0.140+/-0.015
- canonical greedy vs heuristic: win_rate 0.135+/-0.085, score 0.143+/-0.088
- raw stochastic vs random: win_rate 0.410+/-0.040, score 0.493+/-0.027
- canonical stochastic vs random: win_rate 0.385+/-0.105, score 0.453+/-0.078

判断：canonical view 在 seed0 有强正信号，但 seed1 反向，合并后不优于 raw 且方差更大。保留实现与测试，但默认关闭。

当前结论：

- 稳定正向：CNN 默认优于 MLP。
- 不稳定/负向：shaping、BR-only replay、dual agent、Double DQN、canonical view。
- 主要瓶颈仍是 RL best-response 本身学不到稳定强策略。

下一步建议转向算法层：从 DQN-based NFSP 增加一个 actor-critic/PPO baseline，或实现轻量 advantage policy gradient，比继续调 DQN 小开关更可能突破平台。

## 2026-06-20 Rank-Only Ladder 课程调整

根据新的判断：旧棋局的炸弹、地雷、工兵等特殊项会引入高方差交换，可能干扰早期训练。已将默认 minimal 改成 rank-only ladder：

- 棋盘：5×5。
- 布局区：每方 1 行。
- 每方棋子：军旗 + rank1/rank2/rank3/rank4 各 1。
- 规则：无炸弹、无地雷、无扫雷，只按 rank 单调比大小；相等仍双亡。
- `max_moves=120`。
- 训练超参课程化：CNN head `[128]`、`batch_size=64`、`min_buffer_to_learn=500`、`learn_every=4`。

基线：

- random vs random（300 局）：win_rate 0.457，score 0.503，draw 28/300。
- heuristic vs random（300 局）：win_rate 0.893，score 0.895。

这说明新棋局平局率低、随机基线对称、启发式仍是强评估对手。

快速训练 probe（CNN，250 episodes，2 seeds，eval_games=50）：

- BR vs random: win_rate 0.400+/-0.040，score 0.505+/-0.015。
- greedy avg vs random: win_rate 0.340+/-0.020，score 0.430+/-0.020。
- stochastic avg vs random: win_rate 0.380+/-0.040，score 0.445+/-0.015。
- BR vs heuristic: win_rate 0.130+/-0.010，score 0.140+/-0.010。
- greedy avg vs heuristic: win_rate 0.130+/-0.030，score 0.130+/-0.030。
- stochastic avg vs heuristic: win_rate 0.170+/-0.010，score 0.170+/-0.010。

判断：rank-only ladder 的吞吐和稳定性明显更适合作为课程起点。stochastic average 在强启发式上更稳定，正式训练入口已改为同时记录 BR / greedy average / stochastic average。

## 2026-06-20 NN 启发式搜索专家

已实现第一版“人类专家”逻辑：

- `PolicyValueNet`：CNN trunk + policy logits + value head。
- `ExpertSearchAgent`：policy head 做 move ordering，depth-limited minimax 搜索，leaf 用 value head。
- `scripts/train_expert_value.py`：用 HeuristicAgent vs RandomAgent 生成 `(obs, action, outcome)`，训练 policy/value。
- `scripts/eval_expert_search.py`：评估专家搜索 vs random / heuristic。

小规模 smoke：

- 200 局 teacher 数据，3 epoch，depth=2，top_k=6。
- expert vs random：win_rate 0.740，score 0.770。
- expert vs heuristic：win_rate 0.430，score 0.430。

判断：NN 启发式搜索路线有效。即使用很少数据，搜索专家已经明显强于随机，并接近手写启发式。下一步可以扩大 teacher 数据、加入 expert self-improvement，并作为 NFSP curriculum 对手。

继续扩大到 1000 局 heuristic-vs-heuristic teacher 数据后，发现纯 value 搜索仍容易受估值误差影响；加入 policy prior 混合后效果显著提升。

当前最佳配置：`depth=1`, `top_k=8`, `prior_weight=0.5`。

- expert vs random（100 局）：win_rate 0.760，score 0.790。
- expert vs heuristic（100 局）：win_rate 0.570，score 0.570。

结论：第一版 NN 启发式搜索专家已经超过手写启发式。默认 `prior_weight` 已设为 0.5。

## 2026-06-20 Expert Data -> NFSP 预训练

已实现专家数据驱动的主模型初始化：

- `scripts/pretrain_nfsp_from_expert.py`：加载 `ExpertSearchAgent`，生成 `(obs, action)`，监督预训练 `NFSPAgent.policy`。
- `train.py --init-checkpoint`：加载预训练 NFSP checkpoint 继续自博弈。
- `train.py --sl-freeze-steps`：专家初始化后冻结 SL 更新，避免 average policy 早期灾难性遗忘。

关键发现：

- 单纯 `expert self-play` 数据会有分布偏差。
- 混合 `expert / heuristic / random` 三类对手更合理，但需要足够 epoch；150 局混合数据、10 epoch 后 imitation acc 约 0.734。
- 预训练 checkpoint `nfsp_expert_pretrained_mixed150_e10.pt`：
- stochastic avg vs random（200 局）：win_rate 0.435，score 0.497。
- stochastic avg vs heuristic（200 局）：win_rate 0.250，score 0.255。

微调诊断：

- 如果不冻结 SL，250 局 NFSP 自博弈会把 stochastic vs heuristic 拉低到约 0.07，属于专家策略遗忘。
- `sl_freeze_steps=10000` 仍不够，250 局内 step_counter 达到 18754，后半段会解冻。
- `sl_freeze_steps=100000` 时 250 局内 policy_max_diff=0.0，确认完全冻结。

建议训练流程：

1. 先用专家混合数据预训练 NFSP average policy。
2. 自博弈前期用 `--sl-freeze-steps 100000` 保持专家 average policy，主要训练 RL best response。
3. 后续再降低/取消 freeze，让 SL reservoir 慢慢吸收更强 BR 行为。

### 专家 Reservoir 关键改进

只保存 policy 权重不够；解冻后 SL reservoir 为空，会被早期少量 BR 样本迅速带偏。已改为：

- `ReservoirBuffer.state_dict()` / `load_state_dict()` 支持 checkpoint。
- 专家预训练后把全部专家 `(obs, action)` 写入 `agent.sl_buffer`。
- 专家预训练 checkpoint 用 `state_dict(include_buffers=True)` 保存。
- 普通训练 checkpoint 默认不保存 buffer；需要完整恢复时使用 `train.py --save-buffers`。

重新生成 `nfsp_expert_pretrained_mixed150_e10_buffer.pt`：

- dataset: 4164 条专家样本。
- imitation acc: 0.734。
- seeded sl_buffer: size=4164, seen=4164。

250 局微调，`sl_freeze_steps=10000`：

- stochastic avg vs random: win_rate 0.520, score 0.580。
- stochastic avg vs heuristic: win_rate 0.280, score 0.287。

1000 局微调，2 seeds：

- seed0 stochastic avg vs heuristic: win_rate 0.270, score 0.272。
- seed1 stochastic avg vs heuristic: win_rate 0.267, score 0.270。
- seed0 greedy avg vs random: win_rate 0.517, score 0.578。
- seed1 stochastic avg vs random: win_rate 0.540, score 0.580。

结论：专家数据 + reservoir seeded SL + 短期 freeze 是目前最稳定的主模型训练路线，明显优于 zero-shot NFSP。当前推荐 `--sl-freeze-steps 10000`，而不是完全冻结 100000 步，因为 reservoir 已经能防止早期遗忘。

## 2026-06-22 Ladder7 课程推进

已重新生成本地缺失的 ladder7 artifacts，并完成第一轮 staged NFSP。

专家 checkpoint：`runs/expert_value/ladder7_policy_value_2k_e8.pt`。

- teacher 数据：2000 局 heuristic-vs-heuristic。
- 训练：8 epoch，batch size 512。
- expert search 配置：`depth=1`, `top_k=8`, `prior_weight=0.5`。
- expert vs random（300 局）：win_rate 0.750，score 0.793。
- expert vs heuristic（300 局）：win_rate 0.537，score 0.540。

NFSP 预训练对比：

- `runs/ladder7/nfsp_expert_copied_distilled_mixed600.pt`：copy expert policy + 600 局混合 expert 数据 + 5 epoch distill。
- 结果不佳：stochastic vs heuristic（500 局）score 0.210；distillation 会削弱 copied policy。
- `runs/ladder7/nfsp_expert_copied_mixed600_buffer.pt`：copy expert policy + 同样 600 局混合数据 seeded SL reservoir，但 `epochs=0` 跳过 distill。
- copy-only 预训练更好：stochastic vs random（300 局）score 0.608，stochastic vs heuristic（300 局）score 0.200。

从 copy-only checkpoint staged NFSP：

```powershell
python -u -m junqi.train.train --config configs/ladder7.yaml --episodes 1000 --device cuda --init-checkpoint runs/ladder7/nfsp_expert_copied_mixed600_buffer.pt --sl-freeze-steps 10000 --out-dir runs/ladder7_expert_copied_mixed600_1k --save-buffers --eval-every 500 --checkpoint-every 500 --eval-games 200 --log-every 200
```

训练内评估：

- ep500 stochastic vs random：score 0.593。
- ep500 stochastic vs heuristic：score 0.280。
- ep1000 stochastic vs random：score 0.620。
- ep1000 stochastic vs heuristic：score 0.220。

500 局复评：

- `nfsp_ep500.pt` stochastic vs random：win_rate 0.528，score 0.601。
- `nfsp_ep500.pt` stochastic vs heuristic：win_rate 0.228，score 0.235。
- `nfsp_ep500.pt` greedy vs heuristic：win_rate 0.250，score 0.252。
- `nfsp_ep1000.pt` stochastic vs random：win_rate 0.456，score 0.545。
- `nfsp_ep1000.pt` stochastic vs heuristic：win_rate 0.218，score 0.220。

当前 best ladder7 checkpoint：`runs/ladder7_expert_copied_mixed600_1k/nfsp_ep500.pt`。

判断：ladder7 已达到“可继续研究”的下限，但还不够稳。ep500 达到 greedy vs heuristic 约 0.25、stochastic vs random 约 0.60；继续训练到 ep1000 出现退化，因此必须 checkpoint selection。下一步优先研究如何保留 copied expert policy，例如 KL-to-expert regularization、降低 SL lr、或 expert reservoir 采样加权；暂不建议直接扩大到更难棋局。

## 2026-06-22 Expert Policy Regularization

已实现 industry-standard 的 expert policy 保持机制：

- `NFSPAgent.set_expert_policy_anchor_from_current()`：冻结当前 average policy 作为 teacher。
- `nfsp.expert_reg_weight`：SL 更新时额外加入 KL-to-expert loss。
- `nfsp.expert_reg_steps`：控制 KL 正则持续 step 数，`<=0` 表示全程。
- `nfsp.expert_reg_temperature`：KL 蒸馏温度。
- `train.py --expert-reg-weight/--expert-reg-steps/--expert-reg-temperature`：命令行覆盖。
- `train.py --sl-lr`：命令行降低 SL learning rate，方便做保守更新实验。
- checkpoint 会保存/恢复 `expert_policy` anchor。

实验目的：减少 ladder7 从 copied expert policy 自博弈时的 average policy 漂移。

对照旧 best：`runs/ladder7_expert_copied_mixed600_1k/nfsp_ep500.pt`。

- stochastic vs random（500 局）：score 0.601。
- stochastic vs heuristic（500 局）：score 0.235。
- greedy vs heuristic（500 局）：score 0.252。

KL 实验：`expert_reg_weight=0.1`, 默认 `sl_lr=1e-3`, 500 episodes。

- checkpoint：`runs/ladder7_expert_reg_w01_500/nfsp_ep500.pt`。
- stochastic vs random（500 局）：score 0.580。
- stochastic vs heuristic（500 局）：score 0.255。
- greedy vs heuristic（500 局）：score 0.233。

较弱 KL：`expert_reg_weight=0.05`, 默认 `sl_lr=1e-3`, 500 episodes。

- checkpoint：`runs/ladder7_expert_reg_w005_500/nfsp_ep500.pt`。
- stochastic vs random（500 局）：score 0.585。
- stochastic vs heuristic（500 局）：score 0.248。
- greedy vs heuristic（500 局）：score 0.219。

KL + lowered SL LR：`expert_reg_weight=0.1`, `sl_lr=3e-4`。

- checkpoint：`runs/ladder7_expert_reg_w01_sllr3e4_1k/nfsp_ep500.pt`。
- stochastic vs random（500 局）：score 0.588。
- stochastic vs heuristic（500 局）：score 0.263。
- greedy vs heuristic（500 局）：score 0.224。
- ep1000 stochastic vs heuristic 退化到 score 0.228。

结论：KL-to-expert + lower SL LR 对 stochastic average policy 有小幅正收益，把 ladder7 stochastic vs heuristic 从 0.235 提到 0.263，但代价是 BR 变弱，且 ep1000 仍退化。当前 ladder7 新 best 若以 stochastic vs heuristic 为主，是 `runs/ladder7_expert_reg_w01_sllr3e4_1k/nfsp_ep500.pt`；若更重视 greedy vs heuristic，则旧 best `runs/ladder7_expert_copied_mixed600_1k/nfsp_ep500.pt` 仍更好。

下一步不应直接长训。更合理的业界路线：

1. 做 checkpoint early stopping / league selection，正式使用 ep500 一类早停点。
2. 尝试 expert reservoir sample weighting，而不是只靠 KL，因为 KL 会压制 BR 探索。
3. 尝试分阶段 schedule：前 500 局 KL=0.1，之后降低到 0 或 0.03，而不是全程固定。
4. 如果继续做算法改造，优先考虑 actor-critic / PPO-style policy learner，当前 DQN BR 仍是主要短板。

### KL Schedule 与 Expert Reservoir Weighting 追加实验

已继续验证两个业界常用稳定化方向：

1. 早期 KL schedule。
2. demonstration / expert replay 加权采样。

新增实现：

- `ReservoirBuffer.expert_size`：标记 reservoir 前缀中的专家样本数。
- `ReservoirBuffer.mark_existing_as_expert()`：把当前已有 SL 样本标记为 expert demonstration。
- `ReservoirBuffer.sample_mixed()`：按比例从 expert 前缀和全体 reservoir 混合采样。
- `NFSPAgent.expert_sl_fraction`：控制 SL batch 中 expert 样本比例。
- `train.py --expert-sl-fraction` / `--mark-existing-sl-as-expert`：训练入口支持 expert reservoir weighting。
- `pretrain_nfsp_from_expert.py`：生成的新 expert-pretrain checkpoint 会自动标记 seeded SL buffer 为 expert。

KL schedule 实验：`expert_reg_weight=0.1`, `sl_lr=3e-4`, `expert_reg_steps=20000`。

- checkpoint：`runs/ladder7_expert_reg_w01_sllr3e4_steps20k_1k/nfsp_ep500.pt`。
- ep500 stochastic vs heuristic（500 局）：score 0.216。
- ep1000 stochastic vs heuristic（500 局）：score 0.204。
- 判断：硬截止 schedule 明显不如全程 KL，也不如旧 best。可能原因是 KL 结束后 policy 仍发生漂移；线性 decay 可能比硬截止合理，但当前证据不支持继续投入这个分支。

Expert reservoir weighting 实验：从旧 copy-only checkpoint 加载后使用 `--mark-existing-sl-as-expert`，把 22216 条 expert seeded SL 样本标记为 expert。

`expert_sl_fraction=0.5`：

- checkpoint：`runs/ladder7_expert_slfrac05_1k/nfsp_ep500.pt`。
- ep500 stochastic vs heuristic（500 局）：score 0.220。
- ep1000 stochastic vs heuristic（500 局）：score 0.245。
- ep1000 stochastic vs random（500 局）：score 0.586。

`expert_sl_fraction=0.25`：

- checkpoint：`runs/ladder7_expert_slfrac025_500/nfsp_ep500.pt`。
- ep500 stochastic vs heuristic（500 局）：score 0.205。
- ep500 stochastic vs random（500 局）：score 0.584。

判断：expert reservoir weighting 没有超过固定 KL 或旧 best；0.5 在训练内 200 局看似强，但 500 局复评回落明显。当前不把它作为主线，但保留实现，后续可与更强 expert data 或更小 SL LR 组合。

当前排序：

1. stochastic vs heuristic 最好：`runs/ladder7_expert_reg_w01_sllr3e4_1k/nfsp_ep500.pt`，score 0.263。
2. greedy vs heuristic 最好：`runs/ladder7_expert_copied_mixed600_1k/nfsp_ep500.pt`，score 0.252。
3. expert reservoir weighting：没有达到新 best。

下一步建议从“保持 expert policy”转向“改善 BR learner”：当前多个实验都显示 average policy 可以被短期稳定，但 BR/Q-network 本身弱且容易拖累后续训练。更高杠杆方向是实现一个轻量 PPO/actor-critic baseline，或者至少给 DQN 加 n-step return / dueling head / prioritized replay，而不是继续在 SL 侧调权重。

## 2026-06-22 BR Learner 改进：n-step 与 Dueling DQN

已开始从 SL 侧转向 BR/Q learner 侧。

### n-step return

实现：

- `ReplayBuffer.discount`：每条 transition 存自己的 bootstrap discount。
- `NFSPAgent.n_step_return`：在 NFSP 写入 DQN replay 前，把同一玩家的连续 transition 聚合成 n-step return。
- `train.py --n-step-return`：命令行覆盖。

实验：`n_step_return=3`，从 copy-only expert checkpoint 出发，1000 episodes。

- checkpoint：`runs/ladder7_nstep3_1k/nfsp_ep500.pt`。
- ep500 stochastic vs heuristic（500 局）：score 0.212。
- ep1000 stochastic vs heuristic（500 局）：score 0.171。

判断：n-step return 单独使用没有改善，甚至低于旧 best。当前 ladder7 的主要问题不只是终局奖励传播长度。

### Dueling DQN

实现：

- `DuelingMLP` / `DuelingConvNet`：Q(s,a)=V(s)+A(s,a)-mean(A)。
- `build_q_network(..., dueling=True)`：只给 DQN/Q 网络使用，average policy 仍用普通 logits 网络。
- `nfsp.dueling_dqn` / `train.py --dueling-dqn`。
- `train.py --init-average-only`：从旧 checkpoint 只加载 average policy 与 SL reservoir，允许 Q 网络结构改变后重新初始化 RL learner。
- `scripts/eval_policy_modes.py` 会从 checkpoint 的 `rl.dueling_dqn` 自动构建匹配 Q 网络。

seed0 实验：`dueling_dqn=True`，1000 episodes。

- checkpoint：`runs/ladder7_dueling_1k/nfsp_ep500.pt`。
- ep500 greedy vs heuristic（500 局）：score 0.261。
- ep500 stochastic vs heuristic（500 局）：score 0.257。
- ep500 stochastic vs random（500 局）：score 0.619。
- checkpoint：`runs/ladder7_dueling_1k/nfsp_ep1000.pt`。
- ep1000 stochastic vs heuristic（500 局）：score 0.278。
- ep1000 stochastic vs random（500 局）：score 0.582。

这刷新了单 seed 的 stochastic vs heuristic best：0.278，高于固定 KL 的 0.263。

组合实验：`dueling_dqn=True`, `expert_reg_weight=0.1`, `sl_lr=3e-4`。

- checkpoint：`runs/ladder7_dueling_kl_w01_sllr3e4_1k/nfsp_ep500.pt`。
- ep500 stochastic vs heuristic（500 局）：score 0.262。
- ep1000 stochastic vs heuristic（500 局）：score 0.218。

判断：dueling + KL 不如纯 dueling，KL 可能压制了 dueling BR 带来的探索/新样本收益。

seed1 验证：`dueling_dqn=True`，1000 episodes。

- checkpoint：`runs/ladder7_dueling_1k_seed1/nfsp_ep500.pt`。
- ep500 stochastic vs heuristic（500 局）：score 0.235。
- ep500 greedy vs heuristic（500 局）：score 0.232。
- checkpoint：`runs/ladder7_dueling_1k_seed1/nfsp_ep1000.pt`。
- ep1000 stochastic vs heuristic（500 局）：score 0.211。

结论：dueling DQN 是目前 BR 侧最有希望的改动，但 seed 方差明显。seed0 刷新 best，seed1 回到旧水平附近。因此不能宣称稳健突破，需要 3 seed 小网格继续确认。

当前 checkpoint 排序更新：

1. 单 seed stochastic vs heuristic 最高：`runs/ladder7_dueling_1k/nfsp_ep1000.pt`，score 0.278。
2. 更稳的 stochastic vs heuristic：`runs/ladder7_expert_reg_w01_sllr3e4_1k/nfsp_ep500.pt`，score 0.263。
3. greedy vs heuristic 最高：`runs/ladder7_dueling_1k/nfsp_ep500.pt`，score 0.261。

下一步建议：不要继续把所有技巧堆叠。先做小规模 3-seed 对照：baseline copy-only、KL+low-SL-LR、dueling、dueling+低 epsilon 或低 rl_lr。若 dueling 均值仍正，再考虑 prioritized replay；若 seed 方差继续很大，应转向 actor-critic/PPO baseline。

### Dueling 3-seed 追加验证

已补齐 seed2，并尝试降低 DQN RL 学习率。

seed2：`dueling_dqn=True`，1000 episodes。

- checkpoint：`runs/ladder7_dueling_1k_seed2/nfsp_ep500.pt`。
- ep500 stochastic vs heuristic（500 局）：score 0.230。
- ep500 stochastic vs random（500 局）：score 0.611。
- ep500 BR vs heuristic（500 局）：score 0.159。
- checkpoint：`runs/ladder7_dueling_1k_seed2/nfsp_ep1000.pt`。
- ep1000 greedy vs heuristic（500 局）：score 0.254。
- ep1000 stochastic vs heuristic（500 局）：score 0.215。

Dueling 三 seed 的 stochastic vs heuristic 复评：

- seed0 ep500: 0.257；seed0 ep1000: 0.278。
- seed1 ep500: 0.235；seed1 ep1000: 0.211。
- seed2 ep500: 0.230；seed2 ep1000: 0.215。

粗略均值：

- ep500 stochastic vs heuristic：约 0.241。
- ep1000 stochastic vs heuristic：约 0.235。

判断：dueling 的 seed0 高点是真实可用 checkpoint，但三 seed 均值没有超过 KL+low-SL-LR 的单 seed 0.263，也没有形成稳健突破。dueling 对 `vs_random` 和部分 greedy 指标有帮助，但不能单独解决 ladder7 稳定性。

降低 RL LR 实验：`dueling_dqn=True`, `rl_lr=3e-4`。

- checkpoint：`runs/ladder7_dueling_rllr3e4_1k/nfsp_ep500.pt`。
- ep500 stochastic vs heuristic（500 局）：score 0.229。
- checkpoint：`runs/ladder7_dueling_rllr3e4_1k/nfsp_ep1000.pt`。
- ep1000 stochastic vs heuristic（500 局）：score 0.241。

判断：降低 RL 学习率没有改善 dueling 的不稳定性。

当前研究判断：

- 继续调 DQN 小开关的边际收益下降。
- n-step 无效；KL 有小收益但压制 BR；expert weighting 无效；dueling 有 seed0 高点但不稳；降低 RL lr 无效。
- 下一阶段应实现轻量 actor-critic/PPO baseline，用 policy-gradient 方式直接训练行为策略，再决定是否替代 NFSP 的 DQN BR 组件。

## 2026-06-22 PPO / Actor-Critic Baseline

已实现轻量 PPO baseline，作为 DQN BR learner 的 policy-gradient 对照。

新增内容：

- `junqi/agents/ppo.py`：`PPOAgent`、greedy/stochastic wrapper、clipped PPO update。
- 复用 `PolicyValueNet`：CNN trunk + policy logits + value head。
- `scripts/train_ppo_baseline.py`：自博弈采样、PPO update、评估、checkpoint。
- `scripts/eval_ppo_policy.py`：评估 PPO checkpoint 的 greedy/stochastic policy。
- 支持从 NFSP average policy 初始化：`--init-nfsp-checkpoint`。
- 支持从 expert policy-value checkpoint 初始化完整 actor+critic：`--init-policy-value-checkpoint`。
- 支持 GAE：`--gae-lambda`。

Minimal smoke：`runs/ppo_minimal_smoke/ppo_ep200.pt`。

- 从零训练 200 episodes，数值稳定。
- stochastic vs random 约 0.475；stochastic vs heuristic 约 0.100。
- 结论：PPO 闭环可运行，但从零短训不强。

Ladder7 PPO，从 NFSP expert average 初始化：`runs/ppo_ladder7_expert_init_500/ppo_ep500.pt`。

- greedy vs heuristic（500 局）：score 0.192。
- stochastic vs heuristic（500 局）：score 0.190。
- 判断：标准 PPO 自博弈会把 expert-init policy 拉低。

Conservative PPO：`lr=1e-4`, `clip_eps=0.1`, `entropy_coef=0.003`。

- checkpoint：`runs/ppo_ladder7_expert_init_conservative_500/ppo_ep500.pt`。
- 训练内 stochastic vs heuristic 约 0.185。
- 判断：保守更新仍未改善。

PPO 从完整 expert policy-value 初始化：`runs/ppo_ladder7_policy_value_init_500/ppo_ep500.pt`。

- 训练内 stochastic vs heuristic 约 0.205。
- 判断：value head 初始化不足以解决问题。

PPO + GAE，从完整 expert policy-value 初始化：`runs/ppo_ladder7_policy_value_init_gae_500/ppo_ep500.pt`。

- greedy vs heuristic（500 局）：score 0.214。
- stochastic vs heuristic（500 局）：score 0.215。
- stochastic vs random（500 局）：score 0.595。
- 判断：GAE 明显降低 value loss，但棋力仍低于 NFSP/KL/dueling best。

PPO 当前结论：

- 作为工程 baseline 已跑通，但当前自博弈 PPO 没有超过 NFSP expert-pretrain 路线。
- 问题可能不是 PPO 算法形式本身，而是训练信号：完全自博弈、单共享 policy、缺少固定强对手/league，导致 policy-gradient 也容易从 expert policy 漂移。
- 若继续 PPO 路线，下一步应引入 curriculum opponent mix：一定比例对 fixed expert / heuristic / historical checkpoints 训练，而不是纯 self-play。
- 另一个方向是把 PPO 用作 BR learner：对固定 average-policy 对手训练 policy-gradient BR，再把 BR 行为写入 SL；这更贴近 NFSP，但工程量更大。

当前总体排序不变：

1. 单 seed 最高：dueling seed0 ep1000，stochastic vs heuristic 0.278。
2. 更可控的 expert 保持：KL+low-SL-LR ep500，stochastic vs heuristic 0.263。
3. PPO GAE 当前最好只有 stochastic vs heuristic 0.215，不作为主线。

### PPO Curriculum Opponent Mix

纯 self-play PPO 失败后，改为 curriculum opponent mix：rollout 对手轮换 `self / heuristic / random`。

新增实现：

- `collect_episode_vs_opponent()`：PPO 对固定 opponent 对弈时，只收 PPO 方轨迹。
- `train_ppo_baseline.py --opponents self heuristic random`：rollout 中轮换训练对手。
- 固定对手训练时 PPO 交替执先/后手，避免只学一个方向。

配置：

- 初始化：`runs/expert_value/ladder7_policy_value_2k_e8.pt`，完整 policy-value expert。
- PPO：`lr=1e-4`, `clip_eps=0.1`, `entropy_coef=0.003`, `gae_lambda=0.95`。
- 对手：`self heuristic random`。

600 episodes 初步结果：`runs/ppo_ladder7_curriculum_pv_600/ppo_ep600.pt`。

- greedy vs heuristic（500 局）：score 0.287。
- stochastic vs heuristic（500 局）：score 0.178。
- stochastic vs random（500 局）：score 0.607。

1200 episodes 默认 entropy：`runs/ppo_ladder7_curriculum_pv_1200/ppo_ep900.pt`。

- greedy vs heuristic（500 局）：score 0.305。
- stochastic vs heuristic（500 局）：score 0.259。
- greedy vs random（500 局）：score 0.583。
- stochastic vs random（500 局）：score 0.649。

这是当前 greedy vs heuristic 的新 best，也是第一个 500 局复评超过 0.30 的方案。

低 entropy：`entropy_coef=0.001`。

- checkpoint：`runs/ppo_ladder7_curriculum_pv_ent001_1200/ppo_ep1200.pt`。
- greedy vs heuristic（500 局）：score 0.248。
- stochastic vs heuristic（500 局）：score 0.284。
- stochastic vs random（500 局）：score 0.668。

这是当前 stochastic vs heuristic 的新 best，也超过了 dueling seed0 的 0.278。

当前 ladder7 新排序：

1. greedy vs heuristic best：`runs/ppo_ladder7_curriculum_pv_1200/ppo_ep900.pt`，score 0.305。
2. stochastic vs heuristic best：`runs/ppo_ladder7_curriculum_pv_ent001_1200/ppo_ep1200.pt`，score 0.284。
3. stochastic vs random best：`runs/ppo_ladder7_curriculum_pv_ent001_1200/ppo_ep1200.pt`，score 0.668。

关键结论：PPO 本身不是问题，纯 self-play 才是问题。引入固定 opponent curriculum 后，PPO 立刻超过 NFSP/DQN 侧所有方案。后续主线应切到 PPO curriculum / league，而不是继续调 DQN。

下一步建议：

1. 做 seed1/seed2 curriculum PPO 验证，确认不是 seed0 偶然结果。
2. 加入 fixed expert-search opponent，而不只是 heuristic/random。
3. 保存 historical PPO checkpoints 作为 opponent pool，形成小型 league。
4. 如果 curriculum PPO 在 3 seed 上稳定超过 0.28-0.30，再考虑扩展 ladder7 后续棋局。

### 多变体棋局验证与布置方案探索

为避免只在单一 ladder7 上过拟合，新增 4 个与 ladder7 网络维度兼容的 6x6 rank-only 变体：

- `configs/ladder7_sparse5.yaml`：双行布局，5 子稀疏兵力。
- `configs/ladder7_heavy7.yaml`：双行布局，7 子但重子偏置。
- `configs/ladder7_dense9.yaml`：双行布局，9 子密集兵力。
- `configs/ladder7_frontline6.yaml`：单行前沿布局，6 子。

这些变体保持 `height=6,width=6`，因此现有 6x6 checkpoint 可直接交叉评估。

#### 当前 best PPO 的跨变体评估

`runs/ppo_ladder7_curriculum_pv_1200/ppo_ep900.pt`：

- 原 ladder7 greedy vs heuristic（500 局）：score 0.305。
- dense9 greedy vs heuristic（500 局）：score 0.303。
- frontline6 greedy vs heuristic（500 局）：score 0.278。
- sparse5 greedy vs heuristic（200 局）：score 0.228。
- heavy7 greedy vs heuristic（200 局）：score 0.260。

结论：PPO curriculum 的策略对 dense9 泛化较好，对 frontline6 中等，对 sparse5 较弱。

低 entropy PPO `runs/ppo_ladder7_curriculum_pv_ent001_1200/ppo_ep1200.pt`：

- 原 ladder7 stochastic vs heuristic（500 局）：score 0.284。
- dense9 stochastic vs heuristic（200 局）：score 0.275。
- frontline6 stochastic vs heuristic（200 局）：score 0.190。
- sparse5 stochastic vs heuristic（200 局）：score 0.168。

结论：低 entropy 提升原 ladder7 stochastic，但跨变体不如默认 entropy 的 greedy 策略稳定。

NFSP dueling seed0 `runs/ladder7_dueling_1k/nfsp_ep1000.pt` 作为对照：

- dense9 greedy/stochastic vs heuristic（200 局）：0.237 / 0.240。
- frontline6 greedy/stochastic vs heuristic（200 局）：0.195 / 0.220。
- sparse5 greedy/stochastic vs heuristic（200 局）：0.195 / 0.228。
- heavy7 greedy/stochastic vs heuristic（200 局）：0.260 / 0.268。

结论：PPO curriculum 在 dense9/frontline6 上明显优于 NFSP dueling；在 sparse5 上 NFSP stochastic 略好；heavy7 两者接近。

#### 多变体混训

实现：`train_ppo_baseline.py --variant-configs ...`，rollout 在多个兼容棋局配置之间轮换。

实验：`runs/ppo_ladder7_multivariant_pv_1500/ppo_ep900.pt`，训练变体为 ladder7 + dense9 + frontline6 + heavy7 + sparse5。

- 原 ladder7 greedy vs heuristic（500 局）：score 0.219。
- dense9 greedy vs heuristic（500 局）：score 0.245。
- frontline6 greedy vs heuristic（500 局）：score 0.336。
- sparse5 greedy vs heuristic（500 局）：score 0.191。
- heavy7 greedy vs heuristic（500 局）：score 0.252。

判断：简单全混没有得到全局稳健策略，反而明显偏向 frontline6。多变体训练需要分组或加权，不能无脑混合。

#### 专项变体训练

frontline6 专训：`runs/ppo_frontline6_curriculum_pv_1200/ppo_ep900.pt`。

- frontline6 greedy vs heuristic（500 局）：score 0.386。
- frontline6 stochastic vs heuristic（500 局）：score 0.274。
- 反评原 ladder7 greedy/stochastic vs heuristic（200 局）：0.190 / 0.198。

判断：单行前沿布置可训练出很强专项策略，但迁移回双行 ladder7 很差，属于布置方案专精。

dense9 专训：`runs/ppo_dense9_curriculum_pv_1200/ppo_ep900.pt`。

- dense9 greedy vs heuristic（500 局）：score 0.338。
- dense9 stochastic vs heuristic（500 局）：score 0.238。
- 反评原 ladder7 greedy/stochastic vs heuristic（200 局）：0.305 / 0.198。

判断：dense9 专训既能提升密集兵力棋局，又能较好迁移回原 ladder7 的 greedy 策略。当前看，双行密集 rank-only 课程比单行 frontline 更适合作为下一阶段泛化课程。

当前建议：

1. 主线改为 PPO curriculum + 双行密集课程，不直接使用单行 frontline 混训。
2. 训练课程优先使用 ladder7 和 dense9，少量 heavy7；暂时排除 sparse5/frontline6，避免拉偏策略。
3. 下一步应做 `ladder7 + dense9 + heavy7` 加权混训，验证是否能同时保住原 ladder7 的 0.30+ 和 dense9 的 0.33+。
4. 如果该组合稳定，再继续加入更复杂棋局；frontline6 可作为独立专项任务，不作为通用课程。

### 策略课程继续探索：混训 vs 中间课程预训练

先修正一个实验设计问题：之前 `variant` 与 `opponent` 都按 episode 序号轮换，当两者数量相同，例如 3 个 variant 和 3 个 opponent，会形成固定配对，污染课程判断。已把 `train_ppo_baseline.py` 改为独立随机采样 variant 与 opponent。

#### 双行混训：ladder7 + dense9 + heavy7

实验：`runs/ppo_ladder7_dense9_heavy7_random_pv_1200/ppo_ep900.pt`。

- ladder7 greedy/stochastic vs heuristic（500 局）：0.249 / 0.220。
- dense9 greedy/stochastic vs heuristic（500 局）：0.260 / 0.216。
- heavy7 greedy/stochastic vs heuristic（500 局）：0.243 / 0.211。

判断：即使修正随机采样后，简单双行混训仍不如单棋局 curriculum 或 dense9 专训。混训会平均化策略，但没有自动得到更强泛化。

#### Dense9 中间课程预训练 -> 目标棋局微调

使用 `runs/ppo_dense9_curriculum_pv_1200/ppo_ep900.pt` 作为中间课程 checkpoint，再微调目标棋局。

Dense9 -> ladder7 微调 600 episodes：`runs/ppo_dense9_to_ladder7_finetune_600/ppo_ep600.pt`。

- ladder7 greedy vs heuristic（500 局）：score 0.318。
- ladder7 stochastic vs heuristic（500 局）：score 0.283。
- ladder7 greedy vs random（500 局）：score 0.608。
- ladder7 stochastic vs random（500 局）：score 0.623。

这刷新了 ladder7 greedy 综合 best，并且 stochastic 也接近低 entropy best。

Dense9 -> heavy7 微调 600 episodes：`runs/ppo_dense9_to_heavy7_finetune_600/ppo_ep600.pt`。

- heavy7 greedy vs heuristic（500 局）：score 0.323。
- heavy7 stochastic vs heuristic（500 局）：score 0.291。
- heavy7 greedy vs random（500 局）：score 0.609。
- heavy7 stochastic vs random（500 局）：score 0.654。

这显著超过直接 heavy7 交叉评估结果，说明 dense9 是有效中间课程。

当前关键结论：

- “无脑多变体混训”不如“中间课程预训练 + 目标微调”。
- Dense9 是目前最好的中间课程：兵力更密、双行布局不改变任务结构，学到的策略能迁移到 ladder7/heavy7。
- Frontline6 是专项布置，不适合作为通用课程。
- Sparse5 和当前主线差异太大，也不适合作为早期混训。

当前 best 更新：

1. ladder7 best：`runs/ppo_dense9_to_ladder7_finetune_600/ppo_ep600.pt`，greedy/stochastic vs heuristic 0.318 / 0.283。
2. dense9 best：`runs/ppo_dense9_curriculum_pv_1200/ppo_ep900.pt`，greedy/stochastic vs heuristic 0.338 / 0.238。
3. heavy7 best：`runs/ppo_dense9_to_heavy7_finetune_600/ppo_ep600.pt`，greedy/stochastic vs heuristic 0.323 / 0.291。
4. frontline6 专项 best：`runs/ppo_frontline6_curriculum_pv_1200/ppo_ep900.pt`，greedy/stochastic vs heuristic 0.386 / 0.274。

下一步建议：

1. 用 dense9 中间课程对 seed1/seed2 做验证，确认该策略稳定性。
2. 若稳定，再扩展到更复杂的 6x6/7x7 rank-only 棋局。
3. 保留变体交叉评估作为常规 gate：任何新策略必须同时评估目标棋局、dense9、heavy7，避免过拟合单一布置。

### Dense9 -> Ladder7 稳定性验证：seed1

seed1 dense9 中间课程训练时遇到工具超时，因此改为分段训练并先 checkpoint 再评估，避免丢进度。

工程修正：

- `train_ppo_baseline.py` 现在先保存 checkpoint，再做评估，避免评估阶段超时导致模型丢失。

seed1 dense9 中间课程约 600 episodes：`runs/ppo_dense9_curriculum_pv_stage2_seed1/ppo_ep360.pt`。

- dense9 greedy vs heuristic（200 局）：score 0.305。
- dense9 stochastic vs heuristic（200 局）：score 0.205。

用该 checkpoint 微调 ladder7 600 episodes：`runs/ppo_dense9_to_ladder7_finetune_600_seed1/ppo_ep600.pt`。

- ladder7 greedy vs heuristic（500 局）：score 0.273。
- ladder7 stochastic vs heuristic（500 局）：score 0.237。

判断：600 episodes dense9 中间课程不够强，迁移到 ladder7 后只达到中等水平。

继续 seed1 dense9 到约 900 episodes：`runs/ppo_dense9_curriculum_pv_stage3_seed1/ppo_ep300.pt`。

- dense9 greedy vs heuristic（200 局）：score 0.285。
- dense9 stochastic vs heuristic（200 局）：score 0.305。

再微调 ladder7 600 episodes：`runs/ppo_dense9_900_to_ladder7_finetune_600_seed1/ppo_ep600.pt`。

- ladder7 greedy vs heuristic（500 局）：score 0.291。
- ladder7 stochastic vs heuristic（500 局）：score 0.295。
- ladder7 greedy vs random（500 局）：score 0.560。
- ladder7 stochastic vs random（500 局）：score 0.633。

这说明 dense9 -> ladder7 策略在 seed1 也有稳定正信号，尤其 stochastic 指标已超过 seed0 的 0.283。

低 entropy 微调对照：`runs/ppo_dense9_900_to_ladder7_finetune_ent001_600_seed1/ppo_ep600.pt`。

- ladder7 greedy vs heuristic（500 局）：score 0.277。
- ladder7 stochastic vs heuristic（500 局）：score 0.269。

判断：目标棋局微调阶段不应降低 entropy 到 0.001；默认 `entropy_coef=0.003` 更好。

当前 dense9 -> ladder7 稳定性：

- seed0：greedy/stochastic vs heuristic 0.318 / 0.283。
- seed1：greedy/stochastic vs heuristic 0.291 / 0.295。

结论：dense9 中间课程 + ladder7 微调已在 2 个 seed 上成立，且两个 seed 都达到约 0.29+。下一步应补 seed2，或在 seed0/1 上继续尝试更长 ladder7 微调是否能稳定突破 0.32。

### Dense9 -> Ladder7 稳定性验证：seed2

seed2 也按分段方式训练 dense9 中间课程到约 900 episodes。

中间课程 checkpoint：`runs/ppo_dense9_curriculum_pv_stage3_seed2/ppo_ep300.pt`。

- dense9 greedy vs heuristic（200 局）：score 0.355。
- dense9 stochastic vs heuristic（200 局）：score 0.290。

说明 seed2 的 dense9 中间课程质量很好。

第一次 ladder7 微调 600 episodes：`runs/ppo_dense9_900_to_ladder7_finetune_600_seed2/ppo_ep600.pt`。

- ladder7 greedy vs heuristic（500 局）：score 0.265。
- ladder7 stochastic vs heuristic（500 局）：score 0.247。
- ladder7 stochastic vs random（500 局）：score 0.705。

判断：seed2 初次微调出现“对 random 极强、对 heuristic 不够强”的偏移。

继续 ladder7 微调到约 1200 episodes：`runs/ppo_dense9_900_to_ladder7_finetune_1200_seed2/ppo_ep600.pt`。

- ladder7 greedy vs heuristic（500 局）：score 0.294。
- ladder7 stochastic vs heuristic（500 局）：score 0.250。
- ladder7 greedy vs random（500 局）：score 0.594。
- ladder7 stochastic vs random（500 局）：score 0.672。

延长微调能修复 greedy 指标，但 stochastic 对 heuristic 仍较弱。

Dense9 -> Ladder7 三 seed 汇总：

- seed0：greedy/stochastic vs heuristic 0.318 / 0.283。
- seed1：greedy/stochastic vs heuristic 0.291 / 0.295。
- seed2：greedy/stochastic vs heuristic 0.294 / 0.250（延长微调后）。

粗略均值：

- greedy vs heuristic：约 0.301。
- stochastic vs heuristic：约 0.276。

结论：

- dense9 -> ladder7 已有 3 seed 稳定正信号。
- greedy policy 稳定达到约 0.30，是当前最可靠的部署/评估模式。
- stochastic policy 仍有 seed 方差，seed2 偏弱；如果目标是混合策略强度，需要额外约束或更合理的温度/采样策略。

下一步建议：

1. 对 PPO policy 增加 evaluation temperature，评估 `temperature < 1` 的 stochastic policy，可能比纯 sample 或 greedy 更稳。
2. 在 ladder7 微调阶段增加 heuristic 对手比例，解决 seed2 对 random 过强但对 heuristic 弱的问题。
3. 若进入更大棋局，优先使用 greedy policy 作为主指标，因为它在三 seed 上最稳。

### PPO 低温采样评估

为 PPO stochastic policy 增加了评估温度参数：`scripts/eval_ppo_policy.py --temperature`。默认 `1.0`，不改变训练行为。低温只影响 stochastic wrapper，greedy 指标保持可比。

seed2 extended checkpoint：`runs/ppo_dense9_900_to_ladder7_finetune_1200_seed2/ppo_ep600.pt`。

- temperature 1.00：stochastic vs heuristic score 0.250。
- temperature 0.75：stochastic vs heuristic score 0.283。
- temperature 0.50：stochastic vs heuristic score 0.319。
- temperature 0.25：stochastic vs heuristic score 0.340。

同一 `temperature=0.25` 对三 seed 的 ladder7 复评：

- seed0 `runs/ppo_dense9_to_ladder7_finetune_600/ppo_ep600.pt`：stochastic vs heuristic score 0.357。
- seed1 `runs/ppo_dense9_900_to_ladder7_finetune_600_seed1/ppo_ep600.pt`：stochastic vs heuristic score 0.317。
- seed2 `runs/ppo_dense9_900_to_ladder7_finetune_1200_seed2/ppo_ep600.pt`：stochastic vs heuristic score 0.340。

低温采样结论：

- `temperature=0.25` 明显优于原始 stochastic sample，并且三 seed 都超过各自 greedy 或接近 greedy。
- 三 seed stochastic vs heuristic 粗略均值从原始采样约 0.276 提升到约 0.338。
- 当前 ladder7 最强评估模式应使用 PPO stochastic + low temperature，而不是纯 greedy 或原始 stochastic。
- 需要继续做 dense9/heavy7 gate，确认低温不是只对 ladder7 heuristic 有效。

### PPO 局内变化温度 / 退火评估

实现了局内温度曲线：`PPOAnnealedStochasticAgent`。评估入口支持：

```powershell
python -u scripts/eval_ppo_policy.py --config configs/ladder7.yaml --checkpoint <ckpt> --modes stochastic --opponents heuristic --temperature-start 0.5 --temperature-end 0.25 --temperature-power 1.0
```

温度按当前局面进度变化：

```text
progress = move_count / max_moves
temperature = end + (start - end) * (1 - progress) ** power
```

为了加速扫描，`eval_ppo_policy.py` 也支持 `--modes` 和 `--opponents`，可只评 stochastic vs heuristic。

seed2 extended checkpoint 初筛（300 局，ladder7 stochastic vs heuristic）：

- fixed 0.25：score 0.327。
- 1.0 -> 0.25：score 0.317。
- 0.75 -> 0.25：score 0.330。
- 0.5 -> 0.25：score 0.332。
- 0.75 -> 0.2：score 0.327。
- 1.0 -> 0.25, power=2：score 0.322。

三 seed 快速筛（100 局，ladder7 stochastic vs heuristic）：

- fixed 0.25：seed0/1/2 = 0.340 / 0.330 / 0.350。
- 0.5 -> 0.25：seed0/1 = 0.270 / 0.320，seed0 明显变差。
- 0.25 -> 0.5：seed0/1/2 = 0.290 / 0.330 / 0.400，seed2 强但 seed0 弱。
- 0.25 -> 0.1：seed0/1/2 = 0.345 / 0.330 / 0.310。
- 0.1 -> 0.25：seed0/1/2 = 0.260 / 0.300 / 0.340。

结论：

- 局内变化温度没有稳定超过固定低温 `0.25`。
- 高温开局再降温（常规退火）会在部分 seed 上损失强度，尤其 seed0。
- 低温递减 `0.25 -> 0.1` 最接近固定 `0.25`，但 seed2 变差。
- 当前主推仍是 fixed stochastic temperature `0.25`；变化温度可以保留为研究开关，但不作为默认评估模式。

### Recurrent PPO / 隐式 belief memory

新增 recurrent PPO 路径，用于让策略从历史行动中形成隐状态 belief。

实现内容：

- `RecurrentPolicyValueNet`：CNN 编码单步观测后接 `GRUCell`，输出 policy/value。
- `PPOAgent.is_recurrent`：自动识别 recurrent 网络。
- `PPOAgent.reset_memory()`：每局或 rollout 开始清空 hidden state。
- `PPOAgent.act_with_info()`：recurrent 模式按玩家维护 hidden state。
- PPO rollout 现在保留每个玩家的时间序列。
- recurrent update 对序列做 BPTT，而普通 CNN PPO 仍走原来的 flat minibatch update。
- `evaluate.play_game()` 会在每局开始调用 agent 的 `reset_memory()`，避免跨局串记忆。
- 新配置：`configs/ladder7_recurrent.yaml`。

专家初始化：

- recurrent PPO 可以用 `--init-policy-value-checkpoint` 从已有 expert policy-value checkpoint 部分加载权重。
- 能匹配形状的 CNN trunk/head/policy/value 会加载；GRU memory 层随机初始化。
- smoke 显示 `runs/expert_value/ladder7_policy_value_2k_e8.pt` 可匹配加载 10 个 tensor。

smoke 命令：

```powershell
python -u scripts/train_ppo_baseline.py --config configs/ladder7_recurrent.yaml --episodes 2 --rollout-episodes 1 --ppo-epochs 1 --batch-size 32 --lr 0.0001 --clip-eps 0.1 --entropy-coef 0.003 --gae-lambda 0.95 --opponents heuristic --device cpu --init-policy-value-checkpoint runs/expert_value/ladder7_policy_value_2k_e8.pt --out-dir runs/smoke_recurrent_ppo --eval-every 10000 --eval-games 1 --checkpoint-every 2
```

评估命令：

```powershell
python -u scripts/eval_ppo_policy.py --config configs/ladder7_recurrent.yaml --checkpoint runs/smoke_recurrent_ppo/ppo_ep2.pt --games 2 --device cpu --modes stochastic --opponents heuristic --temperature 0.25
```

测试：`65 passed`。

下一步训练建议：

```powershell
python -u scripts/train_ppo_baseline.py --config configs/ladder7_recurrent.yaml --episodes 300 --seed 0 --rollout-episodes 30 --ppo-epochs 1 --batch-size 512 --lr 0.00005 --clip-eps 0.1 --entropy-coef 0.003 --gae-lambda 0.95 --opponents self heuristic random --device cuda --init-policy-value-checkpoint runs/expert_value/ladder7_policy_value_2k_e8.pt --out-dir runs/ppo_ladder7_recurrent_pv_stage_seed0 --eval-every 10000 --eval-games 1 --checkpoint-every 30
```

注意：

- recurrent PPO 序列训练比 flat PPO 更慢，先用 300 episode 分段验证。
- 不建议马上从 dense9 feed-forward checkpoint 初始化 recurrent，因为 recurrent 网络结构不同；当前可靠初始化方式是 expert policy-value partial load。
- 如果 recurrent ladder7 有正信号，再复制 dense9 -> ladder7 curriculum 到 recurrent 路径。

### Recurrent PPO 第一轮 ladder7 结果

第一版 recurrent 架构直接用 GRU hidden 作为 policy/value 输入。虽然 policy/value 权重形状能从 expert checkpoint 加载，但输入分布变成随机 GRU hidden，破坏了 expert prior。

结果很差：

- `runs/ppo_ladder7_recurrent_pv_stage2_seed0/ppo_ep150.pt`（累计约 300 episodes）
- greedy vs heuristic（200 局，评估超时前输出）：score 0.045。
- stochastic temperature 0.25 vs heuristic（200 局）：score 0.100。
- stochastic temperature 0.25 vs random（200 局）：score 0.383。

修正：把 recurrent 网络改成 residual memory 架构。

- CNN head feature 仍直接作为 policy/value 输入。
- GRU hidden 经过 `memory_proj` 后加到 feature 上。
- `memory_proj` 零初始化，所以刚加载 expert checkpoint 时行为接近 feed-forward expert prior。
- GRU memory 作为可学习残差逐步介入。

Residual recurrent ladder7 训练：

- stage1: `runs/ppo_ladder7_recurrent_residual_pv_stage_seed0/ppo_ep240.pt`，累计约 240 episodes。
- stage2: 从 ep240 继续到 `runs/ppo_ladder7_recurrent_residual_pv_stage2_seed0/ppo_ep180.pt`，累计约 420 episodes。

主要结果：

- ep240 stochastic temperature 0.25 vs heuristic（200 局）：score 0.258。
- ep240 stochastic temperature 0.25 vs random（200 局）：score 0.593。
- ep420 stochastic temperature 0.25 vs heuristic（200 局）：score 0.237。
- ep420 stochastic temperature 0.25 vs random（200 局）：score 0.583。
- stage2 ep150 快速 100 局一度有 0.325，但 300 局复评回落到 heuristic score 0.257、random score 0.553，属于采样噪声。

结论：

- residual recurrent 修复了“破坏 expert prior”的问题，明显强于第一版 recurrent。
- 但第一轮 ladder7 recurrent 仍弱于 feed-forward dense9 -> ladder7 最优结果。
- 直接在 ladder7 上给 recurrent 加长训练没有看到收益，420 episodes 已有退化迹象。
- 当前不应把 recurrent 作为默认主线替代 feed-forward PPO。

下一步如果继续 memory/belief：

1. 走 `dense9 recurrent -> ladder7 recurrent` curriculum，而不是直接 ladder7 recurrent。
2. 降低 recurrent 训练学习率或冻结 expert feature/policy 若干阶段，只训练 `memory_proj`/GRU，避免破坏已有 prior。
3. 显式 belief tracker 可作为下一阶段：用历史移动/交战结果维护对每个未知棋子的 rank 分布，再拼到 observation 中；这可能比纯 GRU 更样本高效。

### Stable-Baselines3 PPO baseline

新增 SB3 baseline，用于把当前棋盘设定套到 Gymnasium/SB3 格式上训练并与自研 PPO 对比。

实现内容：

- `junqi/train/sb3_env.py`
  - `JunqiSB3Env`：单智能体 Gymnasium wrapper。
  - SB3 控制一方，对 fixed opponent 训练。
  - 支持交替先后手。
  - 支持 `heuristic`、`random`、`mixed` 对手。
  - `SB3AgentAdapter`：把 SB3 checkpoint 接回项目 `evaluate()`。
- `scripts/train_sb3_ppo.py`
  - 训练 SB3 PPO。
- `scripts/eval_sb3_policy.py`
  - 用项目统一评估流程评估 SB3 checkpoint。
- `requirements.txt`
  - 增加 optional external RL baseline: `gymnasium`, `stable-baselines3`。

重要限制：

- vanilla SB3 PPO 不支持 action mask。
- 当前 wrapper 把 SB3 输出动作通过 `action % len(legal_actions)` 映射到当前合法动作列表。
- 这让任务可运行，但动作语义不如自研 PPO 的 masked categorical 干净。
- SB3 baseline 也没有 expert policy-value 初始化、没有 self-play、没有 dense9 curriculum、没有 temperature calibration。

Smoke：

```powershell
python -u scripts/train_sb3_ppo.py --config configs/ladder7.yaml --total-timesteps 200 --opponent heuristic --n-steps 64 --batch-size 32 --n-epochs 1 --device cpu --seed 0 --out-dir runs/sb3_smoke_ladder7
python -u scripts/eval_sb3_policy.py --config configs/ladder7.yaml --checkpoint runs/sb3_smoke_ladder7/sb3_ppo.zip --games 10 --device cpu --seed 0
```

SB3 50k heuristic opponent：

- checkpoint: `runs/sb3_ladder7_heuristic_50k_seed0/sb3_ppo.zip`
- deterministic vs random（500 局）：score 0.400。
- deterministic vs heuristic（500 局）：score 0.184。
- stochastic vs random（500 局）：score 0.560。
- stochastic vs heuristic（500 局）：score 0.213。

SB3 50k mixed opponent：

- checkpoint: `runs/sb3_ladder7_mixed_50k_seed0/sb3_ppo.zip`
- deterministic vs random（500 局）：score 0.400。
- deterministic vs heuristic（500 局）：score 0.184。
- stochastic vs random（500 局）：score 0.596。
- stochastic vs heuristic（500 局）：score 0.178。

与当前自研 PPO 对比：

- 自研 feed-forward dense9 -> ladder7 + low temperature 最优约：stochastic vs heuristic 0.317-0.357（三 seed，均值约 0.338）。
- SB3 50k 最好 heuristic score：0.213。
- SB3 50k 最好 random score：0.596，接近但仍低于自研 PPO low-temperature 常见 0.62-0.70 区间。

结论：

- 直接套 vanilla SB3 PPO 可以工作，但在当前设定下明显弱于自研 PPO 路线。
- 差距主要来自 action mask 缺失、无专家初始化、无 self-play/curriculum、无 dense9 中间课程。
- 如果继续 SB3 路线，应优先尝试 `sb3-contrib MaskablePPO`，其次再考虑 VecEnv 并行、专家 imitation 初始化或自定义 policy extractor。

### Ray/RLlib PPO baseline

新增 Ray/RLlib PPO baseline，复用 SB3 的 `JunqiSB3Env` 单智能体 Gymnasium wrapper。

实现内容：

- `scripts/train_rllib_ppo.py`
  - 注册 `junqi_rllib` Gymnasium env。
  - 使用 RLlib `PPOConfig` 训练。
  - 支持 `heuristic`、`random`、`mixed` opponent。
- `scripts/eval_rllib_policy.py`
  - `Algorithm.from_checkpoint()` 加载 RLlib checkpoint。
  - `RLlibAgentAdapter` 接回项目统一 `evaluate()`。
- `requirements.txt`
  - 增加 `ray[rllib]>=2.9`。

安装情况：

- 实际安装版本：Ray/RLlib `2.55.1`。
- Ray 安装时把 `gymnasium` 调整到 `1.2.2`，把 `packaging` 升到 `26.2`。
- pip 对一些全局包报兼容警告，但当前项目测试通过。

Smoke：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/ladder7.yaml --iterations 1 --opponent heuristic --train-batch-size 256 --minibatch-size 64 --num-epochs 1 --device cpu --seed 0 --out-dir runs/rllib_smoke_ladder7
python -u scripts/eval_rllib_policy.py --config configs/ladder7.yaml --checkpoint runs/rllib_smoke_ladder7 --games 10 --device cpu --seed 0
```

RLlib 10 iterations heuristic opponent：

- checkpoint: `runs/rllib_ladder7_heuristic_i10_seed0`
- deterministic vs random（500 局）：score 0.518。
- deterministic vs heuristic（500 局）：score 0.174。
- explore vs random（500 局）：score 0.522。
- explore vs heuristic（500 局）：score 0.106。

RLlib 10 iterations mixed opponent：

- checkpoint: `runs/rllib_ladder7_mixed_i10_seed0`
- deterministic vs random（500 局）：score 0.497。
- deterministic vs heuristic（500 局）：score 0.135。
- explore vs random（500 局）：score 0.528。
- explore vs heuristic（500 局）：score 0.116。

与 SB3 / 自研 PPO 对比：

- 自研 feed-forward dense9 -> ladder7 + low temperature：heuristic score 约 0.317-0.357，均值约 0.338。
- SB3 50k heuristic opponent：最好 heuristic score 0.213。
- RLlib 10 iterations heuristic opponent：最好 heuristic score 0.174。
- RLlib 的 random score 可到 0.528，但仍弱于 SB3 mixed stochastic 0.596 和自研 PPO 常见 0.62-0.70。

结论：

- RLlib vanilla PPO 能接入并训练，但当前单智能体 wrapper + 非 mask 动作映射下，明显弱于自研 PPO，也弱于 SB3 的最好 heuristic score。
- 和 SB3 一样，主要短板是没有 action mask、没有 expert 初始化、没有 self-play/dense9 curriculum。
- RLlib 的优势在于后续更适合多智能体 self-play 和 action-mask observation dict；如果继续 RLlib，应优先改成 action-mask 模型或 RLlib multi-agent env，而不是继续增加 vanilla 单智能体训练步数。

### RLlib action-mask 改进

新增 RLlib action-mask 路径：

- `junqi/train/rllib_mask.py`
  - `JunqiRLlibMaskedEnv`：observation 为 `{"obs", "action_mask"}`。
  - `JunqiActionMaskModel`：custom Torch `ModelV2`，在 logits 上加合法动作 mask。
  - 支持 MLP 或 CNN extractor。
- `scripts/train_rllib_ppo.py --action-mask`
  - 启用 masked env/model。
- `scripts/eval_rllib_policy.py --action-mask`
  - 评估 masked checkpoint。

关键修正：

- 早期 masked RLlib 结果有 bug：masked model 输出的是完整动作空间中的真实 action id，但 env/adapter 仍沿用 SB3 的 `action % len(legal_actions)` 重映射。
- 这会把合法 action id 错误改成另一个合法动作，污染训练和评估。
- 已修正：masked env/adapter 现在如果 action 已合法，则直接执行；只有非法 fallback 才 modulo 映射。
- 因此旧 masked RLlib 分数不作为结论。

修正后 masked MLP RLlib，10 iterations heuristic opponent：

- checkpoint: `runs/rllib_mask_fixed_ladder7_heuristic_i10_seed0`
- deterministic vs random（500 局）：score 0.466。
- deterministic vs heuristic（500 局）：score 0.168。
- explore vs random（500 局）：score 0.559。
- explore vs heuristic（500 局）：score 0.180。

修正后 masked MLP RLlib，50 iterations heuristic opponent：

- checkpoint: `runs/rllib_mask_fixed_ladder7_heuristic_i50_seed0`
- deterministic vs random（500 局）：score 0.667。
- deterministic vs heuristic（500 局）：score 0.374。
- explore vs random（500 局）：score 0.757。
- explore vs heuristic（500 局）：score 0.404。

多变体 gate（同一 50-iteration checkpoint，explore，300 局）：

- dense9 vs random：score 0.760。
- dense9 vs heuristic：score 0.423。
- heavy7 vs random：score 0.755。
- heavy7 vs heuristic：score 0.377。

CNN masked RLlib：

- `--masked-cnn` 可运行，但 10 iterations heuristic 没有优于 MLP。
- checkpoint: `runs/rllib_mask_cnn_ladder7_heuristic_i10_seed0`
- explore vs heuristic（500 局）：score 0.134。
- 暂不作为主线。

新结论：

- 修正后的 RLlib action-mask PPO 路线出现了当前最强结果。
- `runs/rllib_mask_fixed_ladder7_heuristic_i50_seed0` explore policy 在 ladder7 vs heuristic 达到 0.404，超过自研 dense9 -> ladder7 low-temperature PPO 的约 0.338 均值。
- 更重要的是 dense9/heavy7 gate 也强，说明不是只对 ladder7 单配置过拟合。
- 当前 RLlib 最佳模式是 action-mask MLP + heuristic opponent + longer training + explore=True。

下一步建议：

1. 对 RLlib masked MLP 做 seed1/seed2 复现，确认 0.40 级别是否稳定。
2. 增加 checkpoint-every 或训练脚本内评估，找是否 50 iterations 是最优还是还能继续提升。
3. 尝试 RLlib masked dense9 -> ladder7 curriculum，或 heuristic/random/self 多阶段课程，而不是 mixed 随机池。
4. 如果继续 CNN，需要调低 lr 或更长训练；10 iterations CNN 明显没学起来。

### RLlib masked 稳定性、checkpoint selection 与 curriculum

扩展了 `scripts/train_rllib_ppo.py`：

- `--checkpoint-every`：按 iteration 保存 RLlib checkpoint。
- `--eval-every` / `--eval-games` / `--eval-explore`：训练中用项目 evaluator 快速评估。
- `--init-checkpoint`：从已有 RLlib checkpoint 迁移 policy weights 到新 config，用于 curriculum fine-tune。

稳定性验证：masked MLP + heuristic opponent + explore eval。

- seed0 direct 50 iterations：`runs/rllib_mask_fixed_ladder7_heuristic_i50_seed0`
  - ladder7 vs heuristic（500 局）：score 0.404。
  - ladder7 vs random（500 局）：score 0.757。
- seed1 direct 50 iterations：训练中快速评估 peak 在 checkpoint_40，但 500 局复评只有 0.297。
- seed1 continued to 80 iterations：`runs/rllib_mask_fixed_ladder7_heuristic_i80_seed1`
  - ladder7 vs heuristic（500 局）：score 0.432。
  - ladder7 vs random（500 局）：score 0.764。
- seed2 direct 50 iterations：`runs/rllib_mask_fixed_ladder7_heuristic_i50_seed2`
  - ladder7 vs heuristic（500 局）：score 0.428。
  - ladder7 vs random（500 局）：score 0.789。

结论：

- RLlib masked MLP 的 0.40+ 结果可复现，但不同 seed 的收敛速度不同。
- checkpoint selection 必须保留；seed1 需要继续到约 80 iterations 才达到 seed0/2 水平。
- 稳定后，三 seed ladder7 vs heuristic 约为 0.404 / 0.432 / 0.428。

RLlib dense9 -> ladder7 curriculum：

1. dense9 stage：`runs/rllib_mask_dense9_heuristic_i50_seed0`
   - dense9 快速 eval@50：vs heuristic score 0.440（50 局）。
2. ladder7 fine-tune：`runs/rllib_mask_dense9_to_ladder7_i30_seed0`
   - 从 dense9 checkpoint 迁移 weights 到 ladder7 config。
   - 快速 eval peak 在 checkpoint_20。

正式评估：`runs/rllib_mask_dense9_to_ladder7_i30_seed0/checkpoint_20`，explore mode。

- ladder7 vs random（500 局）：score 0.828。
- ladder7 vs heuristic（500 局）：score 0.484。
- dense9 vs random（300 局）：score 0.825。
- dense9 vs heuristic（300 局）：score 0.477。
- heavy7 vs random（300 局）：score 0.835。
- heavy7 vs heuristic（300 局）：score 0.473。

新最优结论：

- RLlib masked dense9 -> ladder7 curriculum 是当前最强路线。
- ladder7 heuristic score 0.484，明显超过 direct RLlib masked 约 0.40-0.43，也超过自研 PPO low-temperature 约 0.338。
- dense9/heavy7 gate 也接近 0.47，说明泛化强于之前所有路线。

### GUI 对弈/观战工具

新增 `scripts/gui_play.py`，基于 Tkinter 的简单可扩展可视化窗口。

功能：

- 选择棋局 config。
- 选择 Player0 / Player1 agent 类型。
- 支持人类点击移动棋子。
- 支持模型一步执行或自动播放。
- 支持上帝视角或当前玩家视角。
- 支持模型 vs 模型观战。

当前 agent 类型：

- `Human`
- `Random`
- `Heuristic`
- `PPO LowTemp`
- `PPO Greedy`
- `RLlib Masked Explore`
- `RLlib Masked Deterministic`

默认 Player1 checkpoint 指向当前最佳 RLlib curriculum checkpoint：

```text
runs/rllib_mask_dense9_to_ladder7_i30_seed0/checkpoint_20
```

启动：

```powershell
python scripts/gui_play.py --config configs/ladder7.yaml
```

使用说明：

- Human 走子：先点己方棋子，再点相邻目标格。
- 如果双方都是模型，勾选 `Auto` 可以自动播放。
- PPO 类型需要在对应 checkpoint 输入框填 PPO `.pt` 文件。
- RLlib 类型需要填 RLlib checkpoint 目录。

扩展方式：

- 新策略只需在 `AgentManager.make_agent()` 添加一个 agent type。
- 新棋局只需在 Config 输入框填 YAML 路径；只要棋盘尺寸和 checkpoint 兼容即可。
### 完整二人军棋棋盘规则实现

新增完整二人陆军棋 / 军棋规则模式，保持原简化实验配置不变。

配置：

- `configs/junqi_full.yaml`
- `game.board_type: junqi`
- 棋盘：12 x 5，共 60 个停靠点。
- 每方布局区：6 x 5，共 30 点。
- 每方 5 个行营，不能布子。
- 每方 2 个大本营。

标准棋子数量（每方 25 子）：

- 军旗 1
- 地雷 3
- 炸弹 2
- 工兵 3
- 排长 3
- 连长 3
- 营长 2
- 团长 2
- 旅长 2
- 师长 2
- 军长 1
- 司令 1

新增棋子枚举：

- `BATTALION` 营长
- `REGIMENT` 团长
- `BRIGADE` 旅长
- `DIVISION` 师长
- `CORPS` 军长

布阵规则：

- 军旗必须放在己方两个大本营之一。
- 行营不能放子。
- 炸弹不能放在第一排（己方最靠近对手的一排）。
- 地雷可放在己方非行营合法点位。
- 当前仍使用随机合法布阵；未来可接入人工布阵/阵型库。

行走规则：

- `board_type=grid` 仍使用旧动作空间：`from_cell * 4 + direction`。
- `board_type=junqi` 使用完整点到点动作空间：`from_cell * num_cells + to_cell`。
- 公路线：可动棋子沿相邻正交点走一步。
- 铁路线：普通可动棋子在无阻挡时可沿铁路直线不限格。
- 工兵在铁路上可沿无阻挡铁路多段转弯，到达任意可达铁路点。
- 地雷和军旗不可移动。
- 进入大本营的棋子不能再移动。
- 行营内有棋子时，对方不能攻击该棋子；空行营可进入。

战斗规则：

- 司令 > 军长 > 师长 > 旅长 > 团长 > 营长 > 连长 > 排长 > 工兵。
- 同级相遇同归于尽。
- 工兵可拆地雷。
- 炸弹遇任意敌棋同归于尽；炸弹撞军旗时双方移除，但军旗被攻击仍由环境判为攻击方获胜。
- 非工兵碰地雷沿用 `mine_kills_both` 开关：可同归于尽或地雷胜。

当前铁路/点位约定：

- 横向铁路：第 1、5、6、10 行。
- 纵向铁路：第 0、2、4 列，从第 1 行连到第 10 行。
- 每方行营：上方 `(2,1),(2,3),(3,2),(4,1),(4,3)`，下方镜像。
- 每方大本营：上方 `(0,1),(0,3)`，下方镜像。

测试覆盖：

- 完整棋子数量和布阵约束。
- 军旗在大本营。
- 炸弹不在第一排。
- 行营不能被攻击。
- 大本营内棋子不能移动。
- 普通棋铁路直线长距离。
- 工兵铁路转弯和实际执行。
- 铁路被任意棋子阻挡。

验证：`73 passed`。

注意：

- 标准军棋存在地区规则差异；当前采用常见二人暗棋/明棋规则的核心行走与战斗部分。
- 暂未实现“司令阵亡后明示军旗位置”等裁判信息规则。
- 暂未实现人工布阵阶段，当前为随机合法布阵。
- 由于完整军棋动作空间变为 3600（60x60），旧 6x6 checkpoint 不能直接用于完整棋盘。

### 完整棋盘 RLlib 初步训练

完整棋盘已接入 RLlib action-mask 路径。

兼容修正：

- `HeuristicAgent` 原先假设动作是 `from_cell * 4 + direction`。
- 完整棋盘使用 `from_cell * num_cells + to_cell`，因此改为通过 `encoding.action_to_coords()` 获取目标坐标。
- `Board.decode_action()` 对完整棋盘非直线 from-to 动作不再抛错；需要真实目标时应使用 `action_to_coords()`。
- 增加测试确保 `HeuristicAgent` 可在完整棋盘上返回合法动作。

Smoke：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 1 --opponent heuristic --action-mask --train-batch-size 256 --minibatch-size 64 --num-epochs 1 --device cpu --seed 0 --out-dir runs/rllib_mask_full_smoke --checkpoint-every 1 --eval-every 1 --eval-games 2 --eval-explore
```

结果：完整棋盘 RLlib masked MLP 可端到端训练与评估。一局平均长度约 90-140 步，明显长于 6x6 ladder。

直接 heuristic 训练 10 iterations：

- checkpoint: `runs/rllib_mask_full_heuristic_i10_seed0/checkpoint_5`
- 100 局复评：
- vs random：score 0.610。
- vs heuristic：score 0.075。

random -> heuristic 课程：

1. random stage 20 iterations：`runs/rllib_mask_full_random_i20_seed0`
   - 快速 eval@10：vs random 0.700，vs heuristic 0.150。
2. 从 random checkpoint_10 迁移到 heuristic，lr=1e-4 微调 20 iterations：`runs/rllib_mask_full_random10_to_heuristic_i20_seed0/checkpoint_20`
   - 100 局复评：vs random 0.670，vs heuristic 0.195。

CNN 尝试：

- `runs/rllib_mask_cnn_full_heuristic_i10_seed0`
- 10 iterations 没有早期收益。
- 快速 eval@10：vs random 0.375，vs heuristic 0.025。

当前结论：

- 完整棋盘规则和 RLlib action-mask 路径可以跑通。
- 从 6x6 迁移到完整棋盘后，任务难度显著上升：动作空间 3600、棋子 25 枚、铁路长程、隐藏信息更多、局长更长。
- 直接 heuristic 训练太难，random -> heuristic 课程有改善，但当前最好 heuristic score 仍只有约 0.195。
- CNN 在短训练下不如 MLP，暂不主推。

下一步建议：

1. 做完整棋盘的中间课程，而不是直接 full：例如只使用完整 12x5 棋盘但减少棋子/去掉炸弹地雷，逐步加规则。
2. 对 full 使用更长 random/self/heuristic 分阶段训练，并启用 checkpoint selection。
3. 引入人工或专家阵型初始化，避免随机布阵过于高方差。
4. 为完整棋盘设计专用 heuristic/expert teacher，当前 heuristic 只是简化可见信息规则。

### 完整棋盘扩大 RLlib 参数量

用户判断中间体棋盘布局价值不高，改为直接完整棋局训练并扩大模型参数量。

训练脚本扩展：

- `scripts/train_rllib_ppo.py --fcnet-hiddens ...`
- `scripts/train_rllib_ppo.py --fcnet-activation ...`

大模型配置：

```powershell
--action-mask --fcnet-hiddens 512 512 256 --fcnet-activation relu --train-batch-size 4096 --minibatch-size 512 --num-epochs 4 --learning-rate 0.0001
```

阶段 1：直接 full vs heuristic，20 iterations。

- checkpoint: `runs/rllib_mask_full_big_heuristic_i20_seed0`
- 训练内 eval@20（20 局）：vs heuristic score 0.300。
- 100 局正式复评 explore：
- vs random：score 0.770。
- vs heuristic：score 0.380。

阶段 2：从 i20 继续 full vs heuristic，再训 20 iterations，累计约 40 iterations。

- checkpoint: `runs/rllib_mask_full_big_heuristic_i40_seed0`
- 训练内 eval@20（20 局）：vs heuristic score 0.500。
- 100 局正式复评 explore：
- vs random：score 0.810。
- vs heuristic：score 0.555。
- 100 局正式复评 deterministic：
- vs random：score 0.755。
- vs heuristic：score 0.525。

结论：

- 对完整棋盘，扩大 MLP 参数量非常有效。
- 大模型直接 full heuristic 训练 40 iterations 后已经稳定超过当前 heuristic baseline。
- 这显著优于此前小模型 random -> heuristic 课程的 full heuristic score 0.195。
- 当前完整棋盘最强 checkpoint：`runs/rllib_mask_full_big_heuristic_i40_seed0`。

下一步建议：

1. 对 i40 做更大样本复评（300-500 局）确认 0.52-0.56 是否稳定。
2. 继续从 i40 训练到 i60/i80，但必须 checkpoint selection，避免过拟合或退化。
3. 跑 seed1/seed2，确认大模型 full 训练是否稳定。
4. 将 GUI 默认 RLlib checkpoint 更新为 full 大模型，方便人类试玩完整棋盘。

### 完整棋盘行走/布阵规则修正

用户在 GUI 中观察到完整棋盘存在严重行走问题：

- 棋子可沿不存在路径移动。
- 有棋子疑似在非铁路上走多格。
- 布阵规则缺少“地雷只能放最后两排”。

根因：

- 初版完整棋盘仍部分沿用矩形网格邻接，默认任意正交相邻点都有路。
- 铁路/公路没有用显式线路图区分。
- 完整棋盘 from-to 动作虽然能表达远距离目标，但合法性生成过宽。

修正：

- 新增显式 `road_neighbors()`：完整棋盘只按线路图生成一步路。
- 新增显式 `rail_neighbors()`：铁路只在指定横线/纵线相邻铁路点之间连接。
- 中央山界处 row5-row6 的列 1、3 不连通；列 0、2、4 为铁路连通。
- 行营保留对角线路，但普通非行营点不再任意斜走。
- 普通棋铁路长走只允许沿同一条直线铁路无阻挡移动。
- 工兵铁路移动只在铁路图上 BFS，可转弯但不能跨过任意棋子。
- `env.step()` 现在会检查动作是否合法，防止绕过 mask/GUI 直接执行非法动作。
- 布阵时地雷只能放己方最后两排：player0 为 row0/row1，player1 为 row10/row11。
- 炸弹仍不能放第一排。
- 进入大本营的任意棋子不能移动。

新增/更新测试：

- 地雷后两排布阵约束。
- 中央山界非铁路断路。
- 行营对角线与非任意斜线。
- 行营内敌子不可被攻击。
- 大本营内棋子不可移动。
- 铁路阻挡。
- 工兵铁路转弯生成和执行。
- `env.step()` 拒绝不存在路径。
- `HeuristicAgent` 兼容完整棋盘 from-to 动作编码。

验证：

- `pytest -q`：77 passed。
- 完整棋盘 RLlib action-mask smoke 通过。

重要影响：

- 之前完整棋盘 RLlib checkpoint 是在错误线路规则下训练的，不再作为有效实验结果。
- GUI 默认对手已临时改回 `Heuristic`，避免误用旧 full checkpoint。
- 需要按修正后的完整规则重新训练 full-board RLlib 大模型。

### 完整棋盘新规则大模型重训（rules_v2）

修正行走规则后从零重训完整棋盘大模型（`512 512 256 relu`），不再使用旧错误规则 checkpoint。

训练链：

1. **i20** `runs/rllib_mask_full_rules_v2_big_heuristic_i20_seed0`
   - 从零开始，lr=0.0001, entropy=0.003
   - reward_mean: -1.34 → -1.05
   - best ckpt_15: vs heuristic 0.275 (20局)
   
2. **i35** `runs/rllib_mask_full_rules_v2_big_heuristic_i35_seed0` (从 i20/ckpt_15 续训)
   - lr 降至 0.00005
   - reward_mean: -1.03 → -0.68
   - best ckpt_20: vs heuristic 0.450 (20局)

3. **i55** `runs/rllib_mask_full_rules_v2_big_heuristic_i55_seed0` (从 i35/ckpt_20 续训)
   - lr=0.00005
   - reward_mean: -0.29 → -0.23
   - ckpt_15 100局正式评估: vs random 0.850, vs heuristic **0.505**

4. **i75** `runs/rllib_mask_full_rules_v2_big_heuristic_i75_seed0` (从 i55/ckpt_20 续训)
   - lr=0.00005
   - reward_mean: -0.10 → -0.18
   - ckpt_20 100局正式评估: vs random 0.855, vs heuristic **0.620**

5. **i95** `runs/rllib_mask_full_rules_v2_big_heuristic_i95_seed0` (从 i75/ckpt_20 续训)
   - lr=0.00005, entropy 降至 0.002
   - reward_mean 趋近 0（模型与 heuristic 训练对手基本持平）
   - ckpt_15 100局正式评估:
     - explore: vs random 0.830, vs heuristic **0.660**
     - deterministic: vs random 0.825, vs heuristic **0.700**

当前完整棋盘最强 checkpoint：

- `runs/rllib_mask_full_rules_v2_big_heuristic_i95_seed0/checkpoint_15`
- deterministic vs heuristic **0.700**
- explore vs heuristic 0.660
- vs random 0.830

训练曲线汇总（100局 explore vs heuristic）：

| 阶段 | vs heuristic | vs random | reward_mean |
|------|-------------|-----------|-------------|
| i55 ckpt15 | 0.505 | 0.850 | -0.23 |
| i75 ckpt20 | 0.620 | 0.855 | -0.18 |
| i95 ckpt15 | 0.660 | 0.830 | ~0 |

结论：

- 修正后的行走规则使模型学到了更真实的军棋策略。
- 模型已显著超越旧错误规则 checkpoint（旧 i40 vs heuristic 0.555 vs 新 i95 det 0.700）。
- reward_mean 趋近 0 说明模型已接近与 heuristic 训练对手持平，继续仅用 heuristic 对手训练的收益递减。
- GUI 默认对手已更新为新规则 i95 checkpoint_15。
- 下一步建议：切换到自博弈训练或混合对手池，以突破 heuristic 天花板。

### 完整棋盘铁道拓扑二次修正（rules_v3）— 已撤回

用户在 GUI 中观察到棋子沿中心列（col 2）纵向远距离移动，起初被误判为铁道拓扑错误。

**错误修正（已撤回）**：曾将 col 2 从纵向铁路中移除（RAIL_COLS 改为 (0,4)），但这不正确——中心列**当然有纵向铁路**。已恢复 `RAIL_COLS = (0, 2, 4)`。

**真正根因**：`RLlibAgentAdapter.act()` 和 GUI `step_model()` 中的 `legal[action % len(legal)]` modulo remapping bug。当模型输出非法动作时，该 bug 将其映射到完全不同的合法动作，导致棋子出现在不该出现的位置。已修正为随机选择合法动作。

**其他修正（保留）**：

- GUI 报错框改为状态栏显示，不再弹 `messagebox`。
- RLlib 算法缓存：同一 checkpoint 的两个玩家共享一个 Algorithm 实例。
- GUI 全面重写为 Canvas 可视化（椭圆行营、矩形普通、细线公路、粗线铁道、红色箭头）。
- GUI 默认改为 `junqi_full.yaml`，双方 RLlib Masked Explore。
- v2 checkpoints 仍然有效（拓扑未变），GUI 默认恢复为 v2 i95 checkpoint_15。

根因：

- v2 规则仍错误地将 col 2（中间列）设为纵向铁路。
- 标准二人军棋的纵向铁路仅存在于最外两列（col 0 和 col 4）。
- col 2 的格子仅在横向铁路排（row 1,5,6,10）上属于铁路格。

~~曾错误地移除 col 2 纵向铁路并重训 v3，现已撤回。v3 训练结果作废。~~

保留的修正（与拓扑无关）：

- **modulo remapping bug**（已修正）：真正根因。
- 新增 `all_road_edges()` / `all_rail_edges()` / `reconstruct_move_path()` 供 GUI 绘制。
- 新增回归测试验证拓扑正确性（`pytest -q`：89 passed）。

GUI 全面重写（Canvas 可视化）：

- 矩形表示普通位置，椭圆表示行营（camp）。
- 细灰线表示公路连接（含行营对角线）。
- 粗深色线表示铁路连接。
- 红色箭头表示最近一步移动路径（折线时分段绘制）。
- 默认配置改为 `configs/junqi_full.yaml`，双方默认为 RLlib Masked Explore。
- 默认 checkpoint 恢复为 v2 i95 checkpoint_15（vs heuristic 0.660/0.700）。

下一步建议：

1. 尝试课程学习：random → heuristic 对手池。
2. 尝试自博弈训练。
3. 调整 reward shaping 鼓励进攻（降低和棋奖励）。
4. 尝试更大模型或更高学习率。
## 2026-06-27 Oracle Teacher 路线：完全明棋专家作为战术老师

当前 v6 belief2 + R-NaD 流程已经把完整棋盘 action-mask 模型推进到：

- `runs/rllib_mask_full_rules_v6_belief2_rnad_heur_i20_seed0/checkpoint_15`
- 100 局 explore vs random：score `0.885`
- 100 局 explore vs heuristic：score `0.770`

这个结果说明 RL pipeline 有效，但 GUI 对局中仍有若干“不像人”的局部动作，例如放任确定工兵、对已知/可推断弱子处理不坚决、对已知下界较高的敌子仍做低质量碰撞。人类专家对 random/heuristic 通常应接近满分，因此下一阶段不应只继续堆 PPO 迭代，而应引入更强的专家先验。

### 核心设定

引入完全明棋 `OracleExpertAgent`，但它只作为 teacher / benchmark / 数据生成器，不作为最终实战策略。

训练结构：

```text
Full-info Oracle Teacher:
  可看到双方全部棋子真身，用上帝视角做战术选择。

Fog-of-war Student Policy:
  仍只输入正常 belief v2 observation，不允许看到暗棋真身。

目标:
  用 oracle 生成高质量动作分布或 top-k 标签，让 student 在迷雾信息下学习更像专家的战术先验，之后再接 PPO/R-NaD 微调。
```

### 为什么不能直接硬模仿 oracle

完全明棋专家会利用学生看不到的信息。例如 oracle 知道某个暗棋是排长，因此用连长吃它；但 student 只看到 unknown。如果无条件行为克隆，student 可能学成“看见 unknown 就冲”，造成信息泄露式错误迁移。

因此 oracle 数据必须带泄露控制：

- 优先监督“从迷雾视角也合理”的动作：夺旗、吃已揭示弱子、避免撞已揭示强子、追杀确定工兵、保护军旗区。
- 对强依赖暗棋真身的动作降低权重，或只作为 soft target 的一部分。
- 最终 student 输入必须保持 belief v2，不使用 full-info observation。

### 分阶段计划

1. 实现 `OracleExpertAgent` 初版。
   - 目标是作为上帝视角战术 oracle，先验证它能稳定压制 random/heuristic。
   - 初版优先级：夺旗、必胜吃子、拆雷、避免送子、追杀工兵、靠近敌方军旗区、材料收益。

2. 建立 oracle benchmark。
   - `oracle vs random` 目标：score `0.95+`。
   - `oracle vs heuristic` 目标：score `0.90+`。
   - 如果达不到，先加强 oracle，不急着蒸馏。

3. 生成专家数据。
   - 保存 student 的迷雾 observation、legal action mask、oracle top-k 动作及分数、动作是否依赖暗棋真身。
   - 数据来源包括 oracle vs random、oracle vs heuristic、oracle vs oracle、oracle vs 当前 PPO。

4. Behavior cloning warm-start。
   - 用迷雾 observation 训练当前 action-mask policy 模型模仿 oracle soft target。
   - 目标不是复制上帝视角，而是学会减少明显战术错误。

5. PPO/R-NaD 微调。
   - 从 BC checkpoint 接 v6 belief2 的有效流程：heuristic consolidation -> high-entropy self-play -> low-entropy heuristic consolidation。

### 成功判据

- Oracle 自身对 random/heuristic 达到专家级上限。
- BC student 在不使用上帝视角输入的前提下，相比 v6 在 random/heuristic 上提升，且 GUI 中“明显怪动作”减少。
- RL 微调后仍保持低平局率和更强的局部战术一致性。

### 2026-06-27 初版实现结果

已新增：

- `junqi/agents/oracle_expert.py`：完全明棋 `OracleExpertAgent`。
- `scripts/eval_oracle_expert.py`：oracle 专用评估脚本。
- `tests/test_oracle_expert.py`：覆盖夺旗、避免明显送子、工兵拆雷等基础行为。

初版 oracle 规则重点：

- 夺旗最高优先级。
- 使用完整棋子真身判断交战胜负。
- 必胜吃子、工兵拆雷、处理敌方工兵。
- 避免明显失败攻击。
- 向敌方军旗区推进，并考虑己方旗区附近威胁。

评估命令：

```powershell
python -u scripts/eval_oracle_expert.py --config configs/junqi_full.yaml --games 200 --seed 1
```

结果：

- oracle vs random：199 胜 1 负 0 和，score `0.995`。
- oracle vs heuristic：195 胜 5 负 0 和，score `0.975`。

结论：

- oracle 已达到当前 teacher/benchmark 的强度要求。
- 下一步应生成 oracle 数据，但必须带泄露控制，避免 student 硬模仿只有上帝视角才合理的撞子动作。

### 2026-06-27 Oracle 数据生成器

已新增：

- `OracleExpertAgent.score_actions()`：返回所有合法动作的 oracle 分数。
- `OracleExpertAgent.top_actions()`：返回按分数排序的 top-k 动作。
- `OracleExpertAgent.is_leaky_action()`：保守标记攻击未揭示敌子的动作，供 BC 降权或过滤。
- `scripts/generate_oracle_dataset.py`：生成离线 imitation 数据。

输出 `.npz` 字段：

- `obs`：行动方正常迷雾 observation，不含上帝视角信息。
- `action_mask`：合法动作 mask。
- `action`：oracle 最优动作。
- `topk_actions` / `topk_scores`：oracle top-k soft target。
- `leaky`：该最优动作是否攻击未揭示敌子。
- `player`、`game_id`、`move_id`、`winner`：审计元信息。

smoke 命令：

```powershell
python -u scripts/generate_oracle_dataset.py --config configs/junqi_full.yaml --games 4 --opponent random --top-k 6 --max-samples 20 --seed 0 --out runs/oracle_dataset/smoke_oracle_random.npz
```

smoke 结果：

- `samples=20`
- `obs.shape=(20, 2220)`，对应 37 × 12 × 5。
- `action_mask.shape=(20, 3600)`。
- oracle 动作全部在合法 mask 内。
- `leak_rate=0.400`。

下一步：实现 BC warm-start。建议先用 `leaky=False` 样本和 soft top-k target 训练，再逐步加入 leaky 样本的低权重监督。

### 2026-06-28 BC warm-start 初步结果

已新增：

- `scripts/train_oracle_bc.py`：读取 oracle `.npz`，训练与 RLlib PPO 相同的 action-mask 模型，并保存可被 `eval_rllib_policy.py` / `train_rllib_ppo.py --init-checkpoint` 加载的 RLlib checkpoint。
- 支持 soft top-k target、hard target、`leaky_weight`、`--init-checkpoint` 从已有 RLlib checkpoint 做 BC fine-tune。

兼容性验证：

```powershell
python -u scripts/train_oracle_bc.py --config configs/junqi_full.yaml --dataset runs/oracle_dataset/smoke_oracle_random.npz --epochs 1 --batch-size 8 --out-dir runs/oracle_bc_smoke_compat
python -u scripts/eval_rllib_policy.py --config configs/junqi_full.yaml --checkpoint runs/oracle_bc_smoke_compat --games 4 --device cpu --seed 0 --action-mask --explore
```

结论：BC checkpoint 格式兼容现有 RLlib 评估/训练工具。

5k oracle-vs-heuristic 数据：

```powershell
python -u scripts/generate_oracle_dataset.py --config configs/junqi_full.yaml --games 120 --opponent heuristic --top-k 8 --max-samples 5000 --seed 1 --out runs/oracle_dataset/oracle_heuristic_5k_seed1.npz
```

数据：

- `samples=5000`
- `leak_rate=0.284`

实验 A：从随机初始化做 soft top-k BC。

```powershell
python -u scripts/train_oracle_bc.py --config configs/junqi_full.yaml --dataset runs/oracle_dataset/oracle_heuristic_5k_seed1.npz --epochs 5 --batch-size 128 --learning-rate 0.0001 --leaky-weight 0.2 --target-temperature 100.0 --out-dir runs/oracle_bc_heuristic_5k_seed1
```

结果：

- BC top1_acc：`0.069 -> 0.251`
- 50局 explore：vs random `0.700`，vs heuristic `0.340`
- 接 PPO 20 iter 后候选 `checkpoint_15` 100局：vs random `0.815`，vs heuristic `0.490`

实验 B：从随机初始化做 hard target、`leaky_weight=0`。

结果：

- BC top1_acc：`0.079 -> 0.311`
- 50局 explore：vs random `0.470`，vs heuristic `0.090`

实验 C：从当前最强 v6 checkpoint 做低学习率 soft BC fine-tune。

```powershell
python -u scripts/train_oracle_bc.py --config configs/junqi_full.yaml --dataset runs/oracle_dataset/oracle_heuristic_5k_seed1.npz --init-checkpoint runs/rllib_mask_full_rules_v6_belief2_rnad_heur_i20_seed0/checkpoint_15 --epochs 3 --batch-size 128 --learning-rate 0.00001 --leaky-weight 0.1 --target-temperature 100.0 --out-dir runs/oracle_bc_finetune_v6_5k_soft_seed3
```

结果：

- 50局 explore：vs random `0.820`，vs heuristic `0.450`
- 相比 v6 原始 100局 vs heuristic `0.770` 明显退化。

结论：

- 当前 naive oracle BC 会破坏已学策略，不能直接作为下一阶段主路线。
- 问题不在 checkpoint 兼容性，而在监督信号：oracle 的 full-info 行为和 student 的 fog-info 行为分布差异太大。
- 后续不采用 oracle 标签/辅助任务路线。更符合目标的用法是把 oracle 作为强对手加入 RL curriculum：学生仍只接收迷雾 observation 和环境胜负/奖励反馈，不模仿 oracle 动作。

### 2026-06-28 Oracle 作为训练对手

已新增：

- `make_sb3_opponent("oracle")`：完全明棋 oracle 可作为固定训练对手。
- `make_sb3_opponent("oracle_mix")`：加权对手池 `heuristic, heuristic, random, oracle`，即以 heuristic 为主、少量 oracle 压力。
- `scripts/train_rllib_ppo.py --opponent oracle|oracle_mix`。

设计原则：

- 不向 student 提供 oracle 动作标签。
- 不向 student 提供 full-info observation。
- oracle 只改变 RL 对手分布，提供更强压力和更少随机错误的环境反馈。

短实验：从 v6 最强 checkpoint 出发，先训练 `oracle_mix`，再做 heuristic consolidation。

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 10 --opponent oracle_mix --action-mask --fcnet-hiddens 512 512 256 --fcnet-activation relu --train-batch-size 4096 --minibatch-size 512 --num-epochs 4 --learning-rate 0.00003 --entropy-coeff 0.002 --device cpu --seed 4 --init-checkpoint runs/rllib_mask_full_rules_v6_belief2_rnad_heur_i20_seed0/checkpoint_15 --out-dir runs/rllib_mask_full_rules_v8_oraclemix_i10_seed4 --checkpoint-every 5 --eval-every 5 --eval-games 20 --eval-explore

python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 10 --opponent heuristic --action-mask --fcnet-hiddens 512 512 256 --fcnet-activation relu --train-batch-size 4096 --minibatch-size 512 --num-epochs 4 --learning-rate 0.00003 --entropy-coeff 0.001 --device cpu --seed 4 --init-checkpoint runs/rllib_mask_full_rules_v8_oraclemix_i10_seed4/checkpoint_10 --out-dir runs/rllib_mask_full_rules_v8_oraclemix_heur_i10_seed4 --checkpoint-every 5 --eval-every 5 --eval-games 20 --eval-explore
```

100 局正式评估：

- `runs/rllib_mask_full_rules_v8_oraclemix_i10_seed4/checkpoint_10`
- vs random：score `0.850`
- vs heuristic：score `0.750`

- `runs/rllib_mask_full_rules_v8_oraclemix_heur_i10_seed4/checkpoint_10`
- vs random：79 胜 9 负 12 和，score `0.850`
- vs heuristic：79 胜 16 负 5 和，score `0.815`

结论：

- `oracle_mix` 作为 RL 对手是有效方向，显著优于直接 BC。
- 当前 v8 刷新 vs heuristic 最优：从 v6 的 `0.770` 提升到 `0.815`。
- 代价是 vs random 从 v6 的 `0.885` 降到 `0.850`，后续需要加入 random/heuristic/oracle 的更平衡 curriculum 或多阶段回补。

### 2026-06-28 评测口径变更

后续默认评测取消 `vs_random`，改为：

- `vs_heuristic`：衡量对可见信息启发式基线的稳定性。
- `vs_oracle`：衡量对完全明棋强对手的抗压能力。

`random` 仍可作为训练 curriculum 或数据生成对手使用，但不再作为默认评测指标输出。

已更新：

- `scripts/eval_rllib_policy.py`
- `scripts/train_rllib_ppo.py` 的 `--eval-every` 输出和 `history.yaml`
- `scripts/eval_sb3_policy.py`
- `scripts/eval_ppo_policy.py`
- `scripts/eval_policy_modes.py`
- `scripts/eval_oracle_expert.py`
- legacy NFSP/PPO smoke 与训练评测输出

### 2026-06-28 参数量与 Transformer 路线

目标：从“更大参数量”和“Transformer 全局关系建模”两个方向提升模型上限，尤其是 `vs_oracle`。

实现：

- `JunqiActionMaskModel` 新增 `--masked-transformer` 模式。
- Transformer 把 12×5 的 60 个棋点作为 token，输入为每格 37-channel belief v2 特征。
- 对完整军棋 from-to 动作，使用 source token 与 target token 的双线性打分生成 3600 个 action logits。
- `scripts/train_rllib_ppo.py` 新增 Transformer 参数：
- `--transformer-hidden`
- `--transformer-heads`
- `--transformer-layers`
- `--transformer-ff-hidden`
- `--transformer-dropout`
- 新增 `--init-checkpoint-partial`，允许更大 MLP 从旧 checkpoint 复制重叠权重。对 2D 权重的新增输入列置零，避免新增随机连接立即破坏旧策略。

构建验证：

- Transformer smoke 可训练/保存/评估。
- 大 MLP smoke 可训练/保存/评估。
- `pytest -q` 通过。

短实验 A：大 MLP 从零训练。

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 10 --opponent heuristic --action-mask --fcnet-hiddens 1024 1024 512 256 --fcnet-activation relu ...
```

结果：学习很慢，10 轮内明显弱于 v8。结论：更大参数不能从零短训，需要 warm-start 或长训。

短实验 B：Transformer 从零训练。

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 10 --opponent heuristic --action-mask --masked-transformer --transformer-hidden 128 --transformer-heads 4 --transformer-layers 2 --transformer-ff-hidden 512 ...
```

结果：10 轮内未超过 MLP。结论：Transformer 路线已可运行，但从零训练样本效率较低，后续需要更长训练或从已有策略蒸馏/迁移，但不能用 oracle 标签。

短实验 C：大 MLP partial warm-start。

初始化：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 0 --opponent heuristic --action-mask --fcnet-hiddens 1024 1024 512 --fcnet-activation relu --init-checkpoint runs/rllib_mask_full_rules_v8_oraclemix_heur_i10_seed4/checkpoint_10 --init-checkpoint-partial --out-dir runs/rllib_bigmlp_partial_init_v2_seed16
```

50 局初始评估：

- vs heuristic：score `0.740`
- vs oracle：score `0.260`

说明 partial init 基本保留了 v8 策略。

继续 oracle_mix 训练：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 10 --opponent oracle_mix --action-mask --fcnet-hiddens 1024 1024 512 --fcnet-activation relu --learning-rate 0.00002 --entropy-coeff 0.0015 --init-checkpoint runs/rllib_bigmlp_partial_init_v2_seed16 --out-dir runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16
```

100 局正式评估：

- `runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10`
- vs heuristic：75 胜 23 负 2 和，score `0.760`
- vs oracle：37 胜 63 负 0 和，score `0.370`

对比 v8（用户 seed0 评估）：

- v8 vs heuristic：score `0.780`
- v8 vs oracle：score `0.285`

结论：

- 大 MLP partial warm-start 明显提升 `vs_oracle`，从 `0.285` 到 `0.370`。
- 代价是 `vs_heuristic` 从约 `0.780` 降到 `0.760`。
- 当前如果以 heuristic/oracle 双指标平均看，v9 比 v8 更强；如果只追求 heuristic，v8 略高。
- 后续应围绕 v9 做更平衡的 `oracle_mix -> heuristic` 微调，但本次 10 轮 heuristic consolidation 会把 oracle score 打回去，不采用。

### 2026-06-28 Residual / 更深 Transformer / 更长训练评估

新增实现：

- `--masked-residual-mlp`：Residual MLP action-mask 模型。
- 参数：`--residual-hidden`、`--residual-blocks`、`--residual-dropout`。
- 更深 Transformer smoke：`--transformer-layers 4 --transformer-heads 8` 已验证可构建、训练、保存、评估。

工程验证：

- residual MLP smoke 通过。
- 4-layer / 8-head Transformer smoke 通过。
- `pytest -q` 通过。

路线评估：

- LSTM：暂不作为第一优先级实现。原因是当前 RLlib action-mask 模型是 feed-forward `ModelV2`，完整接入 LSTM 需要重写 recurrent state、seq lens、rollout batch 处理；在已有 `belief_min_rank`、`last_move`、`last_combat` 等显式历史摘要存在时，短期收益不如继续扩展当前大 MLP/oracle_mix curriculum 稳定。
- Residual MLP：已实现，适合后续从零或蒸馏式长训；但不能直接复用 v9 FCNet 权重，短期不替换当前主线。
- 更深 Transformer：多层 multi-head attention 工程可用，但从零短训样本效率仍偏低。它更适合作为长期路线，可能需要更长训练或先用非 oracle 的策略蒸馏/自博弈数据 warm-start。

更长训练实验：从 v9 大 MLP 继续 `oracle_mix` 20 轮。

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 20 --opponent oracle_mix --action-mask --fcnet-hiddens 1024 1024 512 --fcnet-activation relu --learning-rate 0.000015 --entropy-coeff 0.0015 --init-checkpoint runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 --out-dir runs/rllib_mask_full_rules_v10_bigmlp_long_oraclemix_i20_seed17
```

100 局正式评估最佳候选 `checkpoint_5`：

- vs heuristic：75 胜 25 负 0 和，score `0.750`
- vs oracle：33 胜 65 负 2 和，score `0.340`

结论：

- v10 长训没有超过 v9。
- 当前最佳仍是 `runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10`。
- 继续训练并非单调提升；`oracle_mix` 后期会出现对 heuristic/oracle 双指标的波动和退化。
- 下一步更稳的方向是 checkpoint selection / league-style early stopping：短周期训练、密集保存、以 `0.5 * vs_heuristic + 0.5 * vs_oracle` 选模型，而不是单次长训到底。

### 2026-06-28 大参数多头 Transformer 训练尝试

实验配置：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 20 --opponent heuristic --action-mask --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --transformer-dropout 0.0 --train-batch-size 4096 --minibatch-size 512 --num-epochs 4 --learning-rate 0.00005 --entropy-coeff 0.003 --device cpu --seed 30 --out-dir runs/rllib_mask_full_rules_v11_transformer_h192_l4_h8_heur_i20_seed30
```

由于 CPU 上耗时很高，首次运行在第 14 轮附近超时，但已保存 `checkpoint_10`。随后从 `checkpoint_10` 继续 10 轮：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 10 --opponent heuristic --action-mask --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --train-batch-size 4096 --minibatch-size 512 --num-epochs 4 --learning-rate 0.00005 --entropy-coeff 0.003 --device cpu --seed 30 --init-checkpoint runs/rllib_mask_full_rules_v11_transformer_h192_l4_h8_heur_i20_seed30/checkpoint_10 --out-dir runs/rllib_mask_full_rules_v11_transformer_h192_l4_h8_heur_cont_i10_seed30
```

最终候选：

- `runs/rllib_mask_full_rules_v11_transformer_h192_l4_h8_heur_cont_i10_seed30/checkpoint_10`

50 局评估：

- vs heuristic：5 胜 32 负 13 和，score `0.230`
- vs oracle：0 胜 50 负 0 和，score `0.000`

结论：

- 大参数 multi-head Transformer 工程上可运行，但从零 PPO 训练样本效率很差。
- 当前 CPU 条件下，它远不如 v9 大 MLP partial warm-start。
- 这条路线若继续，需要先解决 warm-start 问题，例如用非 oracle 标签的 v9 policy distillation / self-play trajectory distillation 初始化 Transformer，再接 RL；不建议继续从零 PPO 长训。

### 2026-06-28 v9 Policy Distillation 初始化 Transformer

为避免 oracle 标签泄露，改用当前最佳 v9 迷雾策略作为 teacher，生成正常 fog-of-war observation 下的动作数据：

```powershell
python -u scripts/generate_policy_dataset.py --config configs/junqi_full.yaml --checkpoint runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 --games 120 --opponent oracle_mix --max-samples 5000 --seed 40 --explore --out runs/policy_dataset/v9_oraclemix_5k_seed40.npz
```

数据：

- `samples=5000`
- teacher 是 v9 MLP，输入/输出均为正常迷雾策略，不使用 oracle 标签。

Transformer distillation：

```powershell
python -u scripts/train_oracle_bc.py --config configs/junqi_full.yaml --dataset runs/policy_dataset/v9_oraclemix_5k_seed40.npz --epochs 8 --batch-size 128 --learning-rate 0.0001 --hard-target --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --device cpu --seed 41 --out-dir runs/transformer_distill_v9_5k_h192_l4_h8_seed41
```

BC 结果：

- top1_acc：`0.193 -> 0.399`

50 局 warm-start 评估：

- vs heuristic：score `0.500`
- vs oracle：score `0.260`

这显著好于同架构从零 PPO 的 `vs heuristic 0.230 / vs oracle 0.000`。

随后接 `oracle_mix` RL fine-tune：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 10 --opponent oracle_mix --action-mask --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --learning-rate 0.00002 --entropy-coeff 0.0015 --init-checkpoint runs/transformer_distill_v9_5k_h192_l4_h8_seed41 --out-dir runs/rllib_mask_full_rules_v12_transformer_distill_oraclemix_i10_seed42
```

最佳候选 `checkpoint_5` 100 局：

- vs heuristic：52 胜 39 负 9 和，score `0.565`
- vs oracle：17 胜 83 负 0 和，score `0.170`

结论：

- v9 policy distillation 能有效 warm-start Transformer，证明路线方向成立。
- 但 5k 数据和 CPU 短训仍不足以超过 v9 MLP；RL fine-tune 后还会退化。
- 若继续 Transformer，应扩大 policy-distillation 数据量（例如 50k-200k）、混合 deterministic/explore teacher、并先把 imitation score 推高，再接非常低学习率 RL；当前最佳仍保持 v9 MLP。

### 2026-06-28 Transformer 20k 混合策略蒸馏

继续扩大非 oracle 标签的 policy distillation 数据，混合 v9 explore 和 deterministic teacher：

```powershell
python -u scripts/generate_policy_dataset.py --config configs/junqi_full.yaml --checkpoint runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 --games 240 --opponent oracle_mix --max-samples 10000 --seed 50 --explore --out runs/policy_dataset/v9_oraclemix_explore_10k_seed50.npz

python -u scripts/generate_policy_dataset.py --config configs/junqi_full.yaml --checkpoint runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 --games 240 --opponent oracle_mix --max-samples 10000 --seed 51 --out runs/policy_dataset/v9_oraclemix_deterministic_10k_seed51.npz
```

训练：

```powershell
python -u scripts/train_oracle_bc.py --config configs/junqi_full.yaml --dataset runs/policy_dataset/v9_oraclemix_explore_10k_seed50.npz runs/policy_dataset/v9_oraclemix_deterministic_10k_seed51.npz --epochs 12 --batch-size 128 --learning-rate 0.0001 --hard-target --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --device cpu --seed 52 --out-dir runs/transformer_distill_v9_mix20k_h192_l4_h8_seed52
```

结果：

- top1_acc：`0.396 -> 0.677`
- 100 局评估：
- vs heuristic：72 胜 22 负 6 和，score `0.750`
- vs oracle：33 胜 66 负 1 和，score `0.335`

与 5k distillation 相比明显提升，说明 Transformer 路线确实受益于更多非 oracle 策略数据。

随后尝试极低学习率 `oracle_mix` RL fine-tune：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 5 --opponent oracle_mix --action-mask --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --learning-rate 0.000005 --entropy-coeff 0.001 --num-epochs 2 --init-checkpoint runs/transformer_distill_v9_mix20k_h192_l4_h8_seed52 --out-dir runs/rllib_mask_full_rules_v13_transformer_distill20k_oraclemix_i5_seed53
```

20 局评估退化：

- vs heuristic：score `0.625`
- vs oracle：score `0.200`

结论：

- 当前 Transformer 最好 checkpoint 是纯 distillation：`runs/transformer_distill_v9_mix20k_h192_l4_h8_seed52`。
- RL fine-tune 仍会破坏 Transformer imitation，不采用。
- Transformer 还没超过 v9 MLP，但已经接近；继续方向应扩大数据到 50k/100k，并先验证 imitation checkpoint，而不是急着 RL fine-tune。

### 2026-06-28 50k / Soft-logit Transformer 蒸馏

继续扩大 hard-label policy distillation 到 50k：

- 10k explore + 10k deterministic（旧）
- 15k explore + 15k deterministic（新增）

训练命令：

```powershell
python -u scripts/train_oracle_bc.py --config configs/junqi_full.yaml --dataset runs/policy_dataset/v9_oraclemix_explore_10k_seed50.npz runs/policy_dataset/v9_oraclemix_deterministic_10k_seed51.npz runs/policy_dataset/v9_oraclemix_explore_15k_seed60.npz runs/policy_dataset/v9_oraclemix_deterministic_15k_seed61.npz --epochs 10 --batch-size 256 --learning-rate 0.00008 --hard-target --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --device cpu --seed 62 --out-dir runs/transformer_distill_v9_mix50k_h192_l4_h8_seed62 --checkpoint-every 5
```

结果：

- top1_acc：`0.426 -> 0.706`
- final 100 局：vs heuristic `0.675`，vs oracle `0.235`
- checkpoint_5 100 局：vs heuristic `0.615`，vs oracle `0.235`

虽然 imitation top1 更高，但棋力低于 20k hard-label checkpoint：

- `runs/transformer_distill_v9_mix20k_h192_l4_h8_seed52`
- vs heuristic `0.750`
- vs oracle `0.335`

说明更大数据 + 更高训练精度并不单调改善棋力，可能过拟合了 teacher 轨迹分布或降低了有用随机性。

随后实现 soft-logit policy dataset：`generate_policy_dataset.py --top-k` 会保存 teacher 在合法动作上的 top-k logits，用于 soft distillation。

20k soft-logit 数据：

```powershell
python -u scripts/generate_policy_dataset.py --config configs/junqi_full.yaml --checkpoint runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 --games 240 --opponent oracle_mix --max-samples 10000 --seed 70 --explore --top-k 16 --out runs/policy_dataset/v9_oraclemix_explore_soft10k_seed70.npz

python -u scripts/generate_policy_dataset.py --config configs/junqi_full.yaml --checkpoint runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 --games 240 --opponent oracle_mix --max-samples 10000 --seed 71 --top-k 16 --out runs/policy_dataset/v9_oraclemix_deterministic_soft10k_seed71.npz
```

Soft distillation：

```powershell
python -u scripts/train_oracle_bc.py --config configs/junqi_full.yaml --dataset runs/policy_dataset/v9_oraclemix_explore_soft10k_seed70.npz runs/policy_dataset/v9_oraclemix_deterministic_soft10k_seed71.npz --epochs 10 --batch-size 256 --learning-rate 0.00008 --target-temperature 1.0 --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --device cpu --seed 72 --out-dir runs/transformer_distill_v9_soft20k_h192_l4_h8_seed72 --checkpoint-every 5
```

结果：

- top1_acc：`0.333 -> 0.513`
- final 100 局：vs heuristic `0.545`，vs oracle `0.215`
- checkpoint_5 100 局：vs heuristic `0.520`，vs oracle `0.180`

结论：

- 当前 soft-logit top-k 蒸馏不如 hard-label policy distillation。
- 当前最佳 Transformer 仍是 `runs/transformer_distill_v9_mix20k_h192_l4_h8_seed52`。
- 当前总体最佳仍是 v9 MLP：`runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10`。
- 如果继续 Transformer，下一步不要简单增加 epochs；应做 validation-based checkpoint selection，或者改用更多样的 teacher pool（v8/v9/v10 多 checkpoint）而不是单 v9 teacher。

### 2026-06-28 为什么 checkpoint5 经常优于 checkpoint20

现象：多条路线中经常训练到 checkpoint20，但最佳评估点在 checkpoint5 或 checkpoint10。

主要原因：

- PPO 在非完全信息自博弈/混合对手环境中不是单调改进算法。策略更新可能提升当前训练对手上的即时回报，同时破坏对 heuristic/oracle 的泛化。
- `oracle_mix`、self-play 这类对手分布本身非平稳。对手变强或同步后，策略会快速适应当前分布，早期 checkpoint 反而保留了更通用的策略。
- 完整军棋奖励稀疏，20 局训练内评估方差较大；一次 checkpoint 的小样本高分不一定稳定，但“后期退化”在 100 局复评中也多次出现。
- 高熵探索和低熵巩固有阶段性最优点。继续训练会降低策略多样性，可能让模型变得更确定但更容易被 oracle/heuristic 剥削。
- 更大模型尤其明显：容量提升后更容易快速过拟合当前 curriculum，因此“训练更久”不等价于“评测更强”。

工程改进：训练脚本加入 validation-style best checkpoint selection。

新增参数：

- `--best-checkpoint-metric combined|heuristic|oracle`，默认 `combined`。
- `--early-stop-patience N`，连续 N 次 eval 没有刷新 best 时早停；默认 `0` 禁用。

当 `--eval-every` 启用时，训练会计算：

```text
combined_score = 0.5 * vs_heuristic_score + 0.5 * vs_oracle_score
```

并自动保存：

```text
<out-dir>/best_checkpoint
```

推荐以后所有实验都采用短周期密集评估，而不是只看最后 checkpoint：

```powershell
python -u scripts/train_rllib_ppo.py ... --eval-every 5 --eval-games 50 --checkpoint-every 5 --best-checkpoint-metric combined --early-stop-patience 2
```

如果训练昂贵，可先用 20 局 eval 做筛选，再对候选 `best_checkpoint` 和若干 `checkpoint_N` 做 100 局正式复评。

### 2026-06-29 重要路线重训与 best-checkpoint 复评

按新的 best checkpoint 机制重训三条最有价值路线：

1. 大 MLP partial warm-start + `oracle_mix`。
2. Transformer distillation checkpoint + self-play。
3. Transformer self best + 短 `oracle_mix` 微调。

#### 路线 1：大 MLP partial + oracle_mix

命令：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 20 --opponent oracle_mix --action-mask --fcnet-hiddens 1024 1024 512 --fcnet-activation relu --learning-rate 0.00002 --entropy-coeff 0.0015 --seed 100 --init-checkpoint runs/rllib_mask_full_rules_v8_oraclemix_heur_i10_seed4/checkpoint_10 --init-checkpoint-partial --out-dir runs/retrain_v15_bigmlp_partial_oraclemix_seed100 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

训练中 best：`checkpoint_5`，combined `0.475`。早停在 checkpoint15 后触发。

100 局正式评估：

- `runs/retrain_v15_bigmlp_partial_oraclemix_seed100/best_checkpoint`
- seed100：vs heuristic `0.770`，vs oracle `0.325`，combined `0.5475`
- seed0：vs heuristic `0.680`，vs oracle `0.290`，combined `0.485`

#### 路线 2：Transformer distill + self-play

命令：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 10 --selfplay --selfplay-update-every 5 --action-mask --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --learning-rate 0.00002 --entropy-coeff 0.004 --seed 101 --init-checkpoint runs/transformer_distill_v9_mix20k_h192_l4_h8_seed52 --out-dir runs/retrain_v15_transformer_self_seed101 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 2
```

训练中 best：`checkpoint_5`，combined `0.475`。

100 局正式评估：

- `runs/retrain_v15_transformer_self_seed101/best_checkpoint`
- vs heuristic `0.705`
- vs oracle `0.305`
- combined `0.505`

#### 路线 3：Transformer self 后 oracle_mix 微调

命令：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 5 --opponent oracle_mix --action-mask --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --learning-rate 0.000005 --entropy-coeff 0.001 --num-epochs 2 --seed 102 --init-checkpoint runs/retrain_v15_transformer_self_seed101/best_checkpoint --out-dir runs/retrain_v15_transformer_self_oraclemix_seed102 --checkpoint-every 5 --eval-every 5 --eval-games 30 --eval-explore --best-checkpoint-metric combined --early-stop-patience 1
```

30 局 eval：vs heuristic `0.617`，vs oracle `0.233`，combined `0.425`。不采用。

#### 对照旧 v9

同 seed0 复评当前 v9：

- `runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10`
- vs heuristic `0.705`
- vs oracle `0.350`
- combined `0.5275`

同 seed100 复评当前 v9：

- vs heuristic `0.690`
- vs oracle `0.285`
- combined `0.4875`

结论：

- best-checkpoint 机制工作正常，确实能捕获早期最优点，并避免继续训练到退化 checkpoint。
- 本批重训没有稳定刷新当前最佳。不同 eval seed 下 big MLP 新重训和旧 v9 各有优势，说明 100 局仍存在明显方差。
- GUI 默认保持 v9 不变。
- 后续若要严格选最强，需要固定多 seed 评估矩阵，例如 seed `0, 50, 100` 各 100 局，比较平均 combined，而不是单 seed 决策。

### 2026-06-29 多 seed league 评估矩阵

新增脚本：

```powershell
python -u scripts/eval_rllib_league.py --config configs/junqi_full.yaml --action-mask --explore --games 50 --seeds 0 50 100 --names v9_bigmlp retrain_bigmlp transformer_self --checkpoints runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 runs/retrain_v15_bigmlp_partial_oraclemix_seed100/best_checkpoint runs/rllib_mask_full_rules_v14_transformer_self_i10_seed80/checkpoint_5 --out runs/eval_league/v15_candidates_50g.jsonl
```

50 局 x 3 seed 粗筛结果：

| model | heuristic mean | oracle mean | combined mean | combined std |
|---|---:|---:|---:|---:|
| v9_bigmlp | 0.727 | 0.327 | 0.527 | 0.039 |
| retrain_bigmlp | 0.643 | 0.223 | 0.433 | 0.037 |
| transformer_self | 0.647 | 0.330 | 0.488 | 0.074 |

结论：`v9_bigmlp` 仍为第一，`transformer_self` 第二但方差更高，`retrain_bigmlp` 明显落后。

随后只对前两名做 100 局 x 3 seed 正式对照：

```powershell
python -u scripts/eval_rllib_league.py --config configs/junqi_full.yaml --action-mask --explore --games 100 --seeds 0 50 100 --names v9_bigmlp transformer_self --checkpoints runs/rllib_mask_full_rules_v9_bigmlp_partial_v2_oraclemix_i10_seed16/checkpoint_10 runs/rllib_mask_full_rules_v14_transformer_self_i10_seed80/checkpoint_5 --out runs/eval_league/v15_top2_100g.jsonl
```

100 局正式对照：

| model | seed | heuristic | oracle | combined |
|---|---:|---:|---:|---:|
| v9_bigmlp | 0 | 0.655 | 0.330 | 0.493 |
| v9_bigmlp | 50 | 0.755 | 0.295 | 0.525 |
| v9_bigmlp | 100 | 0.750 | 0.280 | 0.515 |
| transformer_self | 0 | 0.720 | 0.305 | 0.512 |
| transformer_self | 50 | 0.645 | 0.280 | 0.463 |
| transformer_self | 100 | 0.705 | 0.350 | 0.527 |

100 局均值：

| model | heuristic mean | oracle mean | combined mean |
|---|---:|---:|---:|
| v9_bigmlp | 0.720 | 0.302 | 0.511 |
| transformer_self | 0.690 | 0.312 | 0.501 |

结论：

- 100 局 x 3 seed 下，`v9_bigmlp` 仍以 combined `0.511` 小幅领先 `transformer_self` 的 `0.501`。
- `transformer_self` 对 oracle 均值略高，但 heuristic 均值低，综合仍未超过 v9。
- 当前 GUI 默认继续保持 `v9_bigmlp`。
- 若后续要推进 Transformer，目标应是提升 heuristic 稳定性，而不是继续牺牲 heuristic 去换 oracle 分数。

### 2026-06-28 Transformer Self 路线

从当前最佳 Transformer distillation checkpoint 出发，尝试 self-play，让 Transformer 不再只模仿 v9，而是通过自身对抗改进：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 10 --selfplay --selfplay-update-every 5 --action-mask --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --transformer-dropout 0.0 --train-batch-size 4096 --minibatch-size 512 --num-epochs 4 --learning-rate 0.00002 --entropy-coeff 0.004 --device cpu --seed 80 --init-checkpoint runs/transformer_distill_v9_mix20k_h192_l4_h8_seed52 --out-dir runs/rllib_mask_full_rules_v14_transformer_self_i10_seed80 --checkpoint-every 5 --eval-every 5 --eval-games 20 --eval-explore
```

训练在第 9 轮后因 CPU 超时中断，但 `checkpoint_5` 已保存。

正式 100 局评估：

- `runs/rllib_mask_full_rules_v14_transformer_self_i10_seed80/checkpoint_5`
- vs heuristic：76 胜 19 负 5 和，score `0.785`
- vs oracle：34 胜 66 负 0 和，score `0.340`

这是当前最佳 Transformer：

- heuristic 指标超过 v9 MLP 的约 `0.760`。
- oracle 指标低于 v9 MLP 的约 `0.370`。
- 双指标平均约 `0.5625`，非常接近 v9 MLP 的约 `0.565`。

随后尝试极短 `oracle_mix` 微调：

```powershell
python -u scripts/train_rllib_ppo.py --config configs/junqi_full.yaml --iterations 5 --opponent oracle_mix --action-mask --masked-transformer --transformer-hidden 192 --transformer-heads 8 --transformer-layers 4 --transformer-ff-hidden 768 --learning-rate 0.000005 --entropy-coeff 0.001 --num-epochs 2 --init-checkpoint runs/rllib_mask_full_rules_v14_transformer_self_i10_seed80/checkpoint_5 --out-dir runs/rllib_mask_full_rules_v14_transformer_self_oraclemix_i5_seed81
```

100 局结果：

- vs heuristic：score `0.730`
- vs oracle：score `0.355`

结论：

- Transformer self-play 是有效路线，显著提升了纯 distillation Transformer。
- oracle_mix 微调不采用：oracle 略升但 heuristic 明显下降，综合不如 self checkpoint_5。
- 当前最佳 Transformer 为 `runs/rllib_mask_full_rules_v14_transformer_self_i10_seed80/checkpoint_5`。
- 当前总体最佳仍可保留 v9 MLP，除非更重视 heuristic 表现和 Transformer 的后续可扩展性。
