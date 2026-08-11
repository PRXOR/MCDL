# 显式反事实优化：Full-tree Neural CFR 研究记录

日期：2026-07-23

## 1. 研究问题

H-LADDER-01/02 已经证明，普通 sampled R-NaD 在 720 信息集的横向移动子博弈上会停在约
0.052-0.080 exploitability；四倍数据和均匀探索都没有修复。H-REP-01 又证明同一 95K
参数策略网络能把精确 CFR+ 策略拟合到约 `6e-5` exploitability。因此下一步不能继续归因于
参数量，而要直接检验 action-level counterfactual optimization。

本轮目标是：不读取最终 CFR 策略标签，只从当前策略下的反事实分支值生成即时 regret，并由
regret matching 和平均策略导出可部署模型。

## 2. 新增实现与数学契约

### 2.1 Exact counterfactual oracle

`ReducedJunqiTree.counterfactual_regret_deltas()` 现在公开返回：

- 每个信息集、每个动作的精确即时反事实 regret；
- 不含 chance 和对手 reach 的本方 realization reach；
- 当前 profile 对 player0 的精确价值。

player0 使用 `chance * reach1 * (child_value - node_value)`，player1 使用
`chance * reach0 * (node_value - child_value)`。测试同时验证当前策略对 regret 的内积为零、
profile value 与独立 expected-value evaluator 一致。原 tabular CFR+ 也改为复用这个接口，避免
神经版与基线各自维护一套符号和 reach 逻辑。

### 2.2 Neural CFR memory

每轮 `t`：

1. 用当前神经策略完整遍历 1,990 节点；
2. 将全部 720 个 action-regret 样本以权重 `t` 写入 advantage memory；
3. 每个信息集只做正比例的 max-abs 数值归一化，不改变 regret-matching 策略；
4. 下一轮策略仅由 advantage 网络的 signed source-plus-destination score 做 regret matching；
5. 平均策略使用 `max(t - 25, 0) * own_reach` 的 delayed linear weighting；
6. 最后用全新的同结构网络拟合 average-strategy memory，并通过普通
   `RNaDProbabilityProvider` 做 exact deployment evaluation。

训练报告同时保留 exact memory regret matching、神经 current、未蒸馏 memory average 和
deployed policy 四层指标，因此可以定位误差来自反事实目标、advantage 逼近、时间平均还是部署蒸馏。

## 3. H-CF-01：warm-start 失败 2/3

固定 100 轮、每轮 25 次 720-row full-batch 更新、delay 25、最终 3,000 步策略蒸馏。

| Seed | Memory exploitability | Deployed exploitability | Draw | Weighted KL | Gate |
|---:|---:|---:|---:|---:|---|
| 6090 | 0.007326 | 0.007362 | 23.71% | 0.000455 | pass |
| 6100 | 0.011047 | 0.011159 | 23.24% | 0.000492 | fail |
| 6110 | 0.008330 | 0.008081 | 23.58% | 0.000210 | pass |

按逐种子 `<=0.01` 的预注册门槛，家族只能记为 2/3 失败，不能因为均值 0.00887 合格而晋级。
失败机制也很明确：exact memory regret matching 往往已经为零可利用，但 warm-start 网络会在
近零 regret 上出现暂时错误符号；普通 regret matching 会把微小正误差放大为近确定性策略，且
移动目标下的同一组参数会让错误在时间上相关。

## 4. 公开优秀方法带来的修正

[Deep CFR 原论文](https://proceedings.mlr.press/v97/brown19b/brown19b.pdf)明确采用每个 CFR
iteration 从随机初始化重新训练 advantage network。其消融实验报告，持续 fine-tune 同一网络的
最终 exploitability 更差，作者将其归因于随迭代变化的目标使网络陷入坏局部极值。论文还使用
linear CFR 权重来提高对函数逼近误差的容忍度。

[Single Deep CFR](https://arxiv.org/abs/1901.07621)进一步指出，单独训练 average-strategy
network 会引入第二层逼近误差。本项目暂时保留策略网络，因为它是现有 GUI/评测的部署接口，但
同时必须报告蒸馏前后的 exact exploitability，不能只报 KL。

## 5. H-CF-02：from-scratch 通过 3/3

H-CF-02 只把 advantage 训练改成论文式的每轮随机重置，并把每轮监督预算提高到第一个不再明显
欠拟合的 1,000 个 full batches。其余 game、memory、delay、网络和 gate 全部不变。

| Seed | Memory exploitability | Deployed exploitability | Draw | Weighted KL | Gate |
|---:|---:|---:|---:|---:|---|
| 6120 | 0.005689 | 0.005359 | 24.07% | 0.000184 | pass |
| 6130 | 0.008871 | 0.008768 | 23.63% | 0.000115 | pass |
| 6140 | 0.005763 | 0.005810 | 23.99% | 0.000195 | pass |

家族 3/3 通过。平均 memory/deployed exploitability 为 `0.006775/0.006646`，相比
H-LADDER-01 最好种子的 0.052245 约低 7.9 倍。draw 全部低于 30%，没有通过制造高和棋率来
换低 exploitability。部署蒸馏的绝对影响很小，三种子最大约 `0.00033`。

## 6. 得失与边界

### 得到的可靠结论

1. 当前 observation、legal mask、action head 和 95K 网络足以支持显式反事实优化。
2. action-level counterfactual regret 比普通 outcome/R-NaD 更新更能覆盖低 self-play reach 的
   best-response 压力点。
3. 每轮重训的主要价值不是让每个 current 都完美，而是打破逼近错误的时间相关性，使 delayed
   average 能吸收独立误差。
4. 只看自博弈 W/L/D 不够。多个 current 的 W/L/D 已是 25/50/25，但离轨信息集仍能贡献可测的
   best-response gap。
5. weighted policy KL 很低而 unweighted KL 仍可较高，说明低 own-reach 信息集并未被平均策略
   memory 同等拟合；exact exploitability 通过，但迁移时仍需 coverage audit。

### 仍然不能声称

- H-CF-02 不是 full-board 强模型，任何 reduced checkpoint 都不应切换 GUI 默认模型。
- 它没有验证 external sampling 的无偏性、方差或样本效率。
- tabular CFR+ 同预算 exploitability 约 `1.09e-4`，仍比神经版本低约两个数量级；函数逼近误差
  没有消失。
- 每种子平均约 704 秒，是 H-CF-01 的约 17.7 倍。full-board 不可能照搬完整树和每轮 1,000
  个全量 batch。

## 7. 下一阶段：先证明 sampled regret，再迁移 full-board

### P2.1 External-sampling oracle 单元

在同一 exact tree 上实现 alternating traverser external sampling：chance 和非 traverser 动作按
当前策略采样，traverser 节点枚举全部动作。第一道测试不是训练胜率，而是固定策略下大量样本的
平均 regret 是否在置信区间内逼近 `counterfactual_regret_deltas()`，同时审计每个信息集的访问率、
方差和 importance scale。

### P2.2 Sampled Deep CFR 门槛

只在 P2.1 无偏后训练 sampled 版本，冻结 `K=64/256/1024` traversals-per-player 的单变量预算
曲线。仍要求三种子、memory/deployed exploitability `<=0.01`、draw `<30%`，并与 full-tree
H-CF-02 比较 wall time、regret MSE、低 reach coverage 和独立坏拟合频率。

### P2.3 Full-board public-belief 迁移

sampled 单元通过后，才把 traverser 分支扩展到 reachable self-play public beliefs。终局回报和
learned range value 提供反事实值；recovered/oracle search 只作为 proposal 与压力测试，不再作为
主要学习标签。优先保留每轮或周期性 fresh retraining、reservoir memory 和独立 average-policy
审计，不恢复多 teacher 或普通 on-policy 追加预算。

## 8. 产物

- 实现：`junqi/train/reduced_neural_cfr.py`
- 训练入口：`scripts/train_reduced_neural_cfr.py`
- 精确接口：`junqi/game/reduced_benchmark.py`
- 协议：`runs/reduced_full_tree_neural_cfr_hcf01_protocol.md`、
  `runs/reduced_full_tree_neural_cfr_hcf02_protocol.md`
- 机器可读汇总：`runs/reduced_neural_cfr_2026-07-23_summary.json`
