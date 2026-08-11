# External-Regret / Deep CFR 实验记录（2026-07）

## 1. 研究问题

本轮研究不再把 recovered search 当作候选动作排序器，而是尝试学习 sampled CFR 的
counterfactual regret，并把学习结果最终接回同一个 public-belief h2 resolver。核心要求是：

1. recovered search 是主要学习对象；
2. OracleSearch 只作为单独的 hard benchmark；
3. 数据必须非泄漏、belief-consistent、按完整 game 做 holdout；
4. 离线指标必须对应 resolver 中实际执行的更新；
5. 离线 gate 未通过时，不进入在线 100-game 筛选。

## 2. 数据工程 P0

### 2.1 问题

原生成器把所有 worker 的 observation 和 legal mask 在父进程拼成单个 NPZ；原训练器又同时
常驻原始盘面、canonicalized 盘面和 frozen backbone feature。seed1650 的 60,416 行解压后仅
observation 与 mask 就约 2 GiB，继续扩大 accepted states 会先触发内存瓶颈。

### 2.2 实现

- `scripts/shard_cfr_dataset.py`
  - 按完整 game 切分，禁止一个 game 跨 shard；
  - 使用临时 `.npy` staging，每个源数组只解压一次；
  - 为 shard 与 source 记录 SHA-256；
  - 输出 `public-belief-cfr-shards-v1` manifest。
- `scripts/generate_public_belief_cfr_dataset.py`
  - 新增 `--shard-dir`；
  - worker 直接压缩自己的 shard，只向父进程返回轻量 summary；
  - 避免跨进程传输和父进程全量拼接。
- `scripts/train_cfr_advantage.py`
  - 逐 shard canonicalize；
  - GPU 分批生成 frozen feature；
  - feature、action、target、game id 写入 `.npy` memmap；
  - 训练时只把当前 batch 搬到 GPU。
- `scripts/audit_public_belief_cfr_dataset.py`
  - 检查 leaky、legal action、padding、iteration weight、sampling reach；
  - 检查当前 strategy 加权的 instantaneous regret 近似为 0；
  - 检查 game 跨 shard 重复；
  - 可执行完整 canonicalization；
  - 输出带文件 hash 的 JSON 报告。

### 2.3 工具缺陷及修复

第一次切分发现 Windows 上最后一个 memmap 句柄未关闭，临时目录清理失败。修复为逐个显式
关闭 `_mmap` 并执行 GC。第一次审计又发现 `0 * NaN` 会污染 regret residual；修复为先把
padding target 显式归零，并添加带 padding 的单测。这两份首次失败结果不作为有效报告。

### 2.4 回归

完成数据层改造后执行完整测试：

```text
276 passed, 2 warnings in 298.95s
```

两条 warning 均来自 protobuf 对 Python 3.14 的前瞻性弃用提示，与当前算法及数据无关。

## 3. External-regret v1 数据

### 3.1 seed1650

Artifact：

```text
runs/policy_dataset/external_regret_h2_seed1650_shards_v2/manifest.json
runs/policy_dataset/external_regret_h2_seed1650_shards_v2/audit.json
```

正式审计：

| 项目 | 数值 |
|---|---:|
| games | 50 |
| rows | 60,416 |
| candidate labels | 216,434 |
| root rows | 35,826 |
| response rows | 24,590 |
| positive / negative / zero | 5.38% / 41.88% / 52.74% |
| current-strategy zero-probability candidates | 约 56% |
| max strategy-weighted regret residual | 4.02e-8 |

零概率动作仍保留完整 regret label。这一点是必要的，因为正 counterfactual regret 可以在后续
iteration 重新激活动作。

### 3.2 seed1750

Artifact：

```text
runs/policy_dataset/external_regret_h2_seed1750_shards/manifest.json
runs/policy_dataset/external_regret_h2_seed1750_shards/audit.json
```

正式审计：50 games、65,280 rows、233,546 candidate labels，结果 24/26/0，最大
strategy-weighted residual 1.12e-8。该数据与 seed1650 独立，但仍属于 v1 schema，不含每个
iteration 更新前的 cumulative regret。

## 4. v1 离线实验

### 4.1 静态 root regret 模型

```text
runs/cfr_external_instant_root_seed1650_e30_seed1760/
```

| 指标 | Backbone baseline | 最佳模型 |
|---|---:|---:|
| heldout pair accuracy | 53.66% | 54.98% |
| balanced sign accuracy | 50.00% | 50.59% |
| hard regret-matching KL | 0.171 | 5.098 |

结论：拒绝。pair gain 只有 1.32pp，sign 未超过随机平衡水平，hard RM KL 大幅恶化。

### 4.2 静态 response regret 模型

```text
runs/cfr_external_instant_response_seed1650_e30_seed1761/
```

| 指标 | Backbone baseline | 最佳模型 |
|---|---:|---:|
| heldout pair accuracy | 53.92% | 54.39% |
| balanced sign accuracy | 50.00% | 50.95% |
| hard regret-matching KL | 0.0063 | 8.880 |

训练 pair accuracy 达到 99.96%，holdout 只有 54.39%，是明确的按 game 过拟合。结论：拒绝。

### 4.3 Solver-context v1 模型

新增当前 CFR strategy 和 iteration fraction 后：

```text
runs/cfr_external_context_root_seed1650_e30_seed1762/
```

heldout pair accuracy 提升到 70.95%，top1 为 57.00%，说明 solver context 是必要条件，而不是
增加普通网络容量。但是 balanced sign 只有 53.81%，把预测 delta 单独做 regret matching 时
KL 为 13.10。训练集校准的 uniform blend 最终选择 0，即完全不采用预测 update。

结论：context 解决了排序条件缺失，但 v1 的离线 policy 定义仍错误。

### 4.4 显式 sign / policy loss

```text
runs/cfr_external_context_policy_root_seed1650_e30_seed1763/
```

加入 balanced sign logistic loss 和 policy cross-entropy 后，训练 balanced sign 约 80%，但
game holdout 约 54%，仍然过拟合。训练集选出的 blend 为 0.05，heldout KL 0.143，未优于
baseline 0.1425。结论：拒绝。不能用 loss 权重掩盖 target/deployment 语义错误。

## 5. 标签一致性上界

工具：

```text
scripts/analyze_external_regret_consistency.py
runs/cfr_external_instant_root_seed1650_e30_seed1760/label_consistency.json
```

将同一个精确信息集跨 local iteration 的 label 压成最优静态加权均值，得到：

| Scope | Pair 上界 | Balanced sign 上界 | RM KL 下界 | Sign flip |
|---|---:|---:|---:|---:|
| root, all iterations | 86.40% | 61.51% | 2.331 | 39.84% |
| root, iterations 49-64 | 89.50% | 66.67% | 0.945 | 30.36% |
| all roles | 86.40% | 65.45% | 1.898 | 18.66% |

这是静态模型的 oracle 上界，不是某个网络的结果。它证明：local iteration 被丢弃后，目标本身
存在大量符号翻转；即使精确记住信息集，v1 的 hard RM KL gate 也不可能通过。因此不得再以
“增大网络”或“多跑 epoch”作为主方向。

## 6. 关键语义修正：v2 pre-update cumulative regret

### 6.1 v1 的错误

v1 比较：

```text
RM(predicted instantaneous regret)
vs
RM(true instantaneous regret)
```

但 CFR 实际执行：

```text
RM(CFRPlus(pre-update cumulative regret + sampled delta))
```

instantaneous delta 可以为负，也可以给当前零概率动作正 regret。把 delta 单独 ReLU 会制造
错误的稀疏支持，并完全忽略已有 cumulative regret 的尺度。

### 6.2 v2 schema

`SampledCFRRegretSample` 和导出数据新增：

```text
cfr_preupdate_cumulative_regrets
external_regret_schema = preupdate_cumulative_v2
```

每条样本现在包含：

1. 当前 public observation 与 legal mask；
2. candidate actions；
3. 当前 regret-matching strategy；
4. local iteration；
5. 更新前 cumulative regrets；
6. external-sampling instantaneous regret delta；
7. chance/opponent sampling reach。

审计新增两个不变量：

1. `strategy == RM(pre-update cumulative regrets)`；
2. 可直接计算 no-update policy 与 true sampled update policy 的 KL。

v2 smoke：

```text
runs/policy_dataset/external_regret_preupdate_smoke_seed1861/
```

209 rows，strategy reconstruction 最大误差 3.06e-8，instantaneous residual 5.59e-9，审计通过。

### 6.3 v2 模型与 gate

`CFRContextRegretNetwork` 的输入为：

- frozen R-NaD spatial feature；
- candidate action spatial feature；
- backbone action probability；
- 当前 CFR strategy probability 与 log probability；
- normalized pre-update cumulative regret；
- iteration fraction。

输出仍是 instantaneous regret delta。部署一致的核心指标改为：

```text
KL(
  RM(CFRPlus(pre + true_delta))
  ||
  RM(CFRPlus(pre + predicted_delta))
)
```

baseline 是 `predicted_delta = 0`，即保持当前 solver strategy。blend 只在训练 games 上校准，
validation games 只评估一次。pair、balanced sign、update KL 三项仍需共同通过，不能只凭排序晋级。

## 7. v2 数据与正确性结果

### 7.1 seed1850 development shard

```text
runs/policy_dataset/external_regret_preupdate_h2_seed1850_shards/manifest.json
runs/policy_dataset/external_regret_preupdate_h2_seed1850_shards/audit.json
```

50 games、66,464 rows、237,835 candidate labels，结果 24/26/0。root 38,968 行，response
27,496 行；正/负/零标签占比 5.95%/42.98%/51.07%。更新前 strategy reconstruction 最大
误差 4.89e-8，instantaneous weighted residual 最大 3.41e-8，审计通过。

第一次正式 root 运行因 padding 中的 NaN 在 `log1p` 前没有 mask 而产生 NaN。该运行属于
`FAILED_CORRECTNESS`，不得当成模型失败。修复后增加了 NaN-padding backward 测试，以及 loss、
metric、gradient 的 finite guard。

### 7.2 seed1950 independent shard

```text
runs/policy_dataset/external_regret_preupdate_h2_seed1950_shards/manifest.json
runs/policy_dataset/external_regret_preupdate_h2_seed1950_shards/audit.json
```

50 games、64,992 rows、232,395 candidate labels，结果 23/27/0。root 37,689 行，response
27,303 行；正/负/零标签占比 6.29%/43.50%/50.21%。pre-update strategy residual 最大
4.92e-8，weighted regret residual 最大 4.24e-8，所有 shard hash、game-disjoint 和 schema
检查通过。

## 8. v2 G1 结果

### 8.1 目标函数消融

只用 regression + pairwise 的 root 模型虽然 heldout pair 达到 71.08%，但 uncalibrated
update KL 恶化。加入 post-update policy cross-entropy、temperature 0.1 和 sign coefficient
0.1 后，校准 KL 从 2.360 降到 1.348，但 balanced sign 只有 54.05%，仍按规则拒绝。

唯一变量消融把 sign coefficient 从 0.1 调到 0.25，其余数据、split、seed、网络和优化器
全部不变：

```text
runs/cfr_external_preupdate_root_policy_sign025_seed1850_e30_seed1860/
```

原 evaluator 曾把 batch 内 weighted metric 再按行数平均。修复为按真实 row/pair/sign 分母累计
后，用不同 batch partition 的回归测试验证不变性，并重新计算全部 G1 指标：

| Root 指标 | Zero-update baseline | Frozen model |
|---|---:|---:|
| update KL | 2.3623 | 1.4163 |
| pair accuracy | 0%（全 tie） | 71.77% |
| balanced sign | 0%（全 zero） | 56.02% |
| top1 accuracy | 79.72% | 58.75% |

top1 baseline 高是因为大量 late-CFR state 的当前策略已经稳定，不能替代 update KL。root 在
game-level holdout 上通过预注册 G1。

### 8.2 完全冻结的外部复评

seed1950 不参与 epoch 选择、loss 权重或 blend 校准。直接使用 seed1850 选出的 checkpoint、
target scale 0.12384094 和 blend 0.8：

```text
runs/cfr_external_preupdate_root_policy_sign025_seed1850_e30_seed1860/
  external_seed1950_evaluation.json
```

| Root 指标 | Zero-update baseline | Frozen model |
|---|---:|---:|
| update KL | 2.3267 | 1.5362 |
| pair accuracy | 0% | 70.68% |
| balanced sign | 0% | 56.14% |

四个 iteration quartile 的 update KL 均改善；balanced sign 在 q3/q4 分别为 54.44%/53.88%，
因此这些分层只作为诊断，不事后改变 aggregate gate。独立 replication 通过。

但在部署真正使用的 `iteration_1` 切片上，结论相反：zero-update KL 为 0.48724，冻结模型为
0.64286，pair accuracy 只有 53.60%，balanced sign 为 50.95%。因此这里的“独立 replication
通过”仅证明网络能在已有 solver context 下近似中后期更新，不能证明它能从全零 regret table
生成有效 warm start。该 checkpoint 对“从零 root prior”假设的状态改为 `REJECTED_OFFLINE`；
aggregate 指标保留为后续 learned in-solver update 的研究证据，不再作为 G2 晋级依据。

### 8.3 response 的负结果

```text
runs/cfr_external_preupdate_response_policy_sign025_seed1850_e30_seed1860/
```

response holdout 的 zero-update KL 只有 0.000801，说明累计 regret 在该分布上已经几乎给出
更新后策略。训练模型即使 blend 降到 0.005，KL 仍为 0.004053，且 balanced sign 50.24%。
结论为 `REJECTED_OFFLINE`。这不是放宽阈值的理由，而是证据支持 response 保持 tabular CFR，
不注入网络。

## 9. G2 实现合同

新增 `CFRContextRootRegretPrior`，只在每次 solve 开始时：

1. 使用 root public observation、既有 K4 candidate support、uniform initial strategy、零累计
   regret 和 iteration 1/64 预测一次 delta；
2. 乘回训练 target scale；
3. 对正 regret 做 matching，并按冻结 blend 与 uniform 混合；
4. 保持预测正 regret 总质量，把混合策略转换成非负 initial regret；
5. 继续原有 64 次同步 CFR+，最终动作仍来自 exact-iteration average strategy。

未改变 candidate generator、K4/K3 abstraction、recovered heuristic leaf、response regret、CFR
update、平均策略或动作采样。resolver 额外记录 prior mass 与 final-policy KL。默认 prior 为 null，
原 h2 行为不变。

底层 `solve_sampled_cfr` 的 `initial_regrets` 会验证 key、shape、finite 和 non-negative；相关
resolver/网络测试与两个核心测试文件共 88 项通过。

## 10. 当前在线实验

```text
runs/eval_cfr_root_warmstart_g2_seed200/protocol.md
```

在此前未记录使用的 seed200 上，并行运行原 h2 与 root-prior h2，各 100 games；布局、座位、
opponent、leaf 和 solver 参数完全一致。正式 gate：实验组 score 至少 55/100、draw <30%、
illegal=0；结果完成前状态保持 `INCOMPLETE`。

### 10.1 第一轮专用 external 模型

为排除 aggregate 训练被后期样本主导，使用完全相同的数据只保留 `cfr_iteration == 1`：

```text
runs/cfr_external_preupdate_root_iteration1_policy_sign025_seed1850_e30_seed1860/
```

50 个 games 只产生 626 个第一轮 root 样本，其中 512 行训练、114 行 game-level validation。
到 epoch 30，训练 pair/balanced-sign 达到 95.94%/92.05%，validation 却只有
50.24%/48.22%，validation update KL 从 no-update 的 0.3943 恶化到 9.2324。按训练 games
校准出的最优 blend 为 0，最终 artifact 为 `rejected.pt`。这是一项明确的
`REJECTED_OFFLINE`：问题不是模型还不够大，而是第一轮 external traversal 标签方差高、独立
状态数太少，网络可以记忆训练局却不能跨局泛化。

## 11. 新方向：同步 CFR 更新标签

下一阶段不再把单条 external-sampling traversal 当作 root warm-start 真值。solver 新增可选的
`synchronous_regret_iterations` 记录，在 CFR+ clipping 前保存完整同步遍历实际写入 regret table
的更新量。第一阶段严格限定：

1. 只记录 `iteration = 1`；
2. 训练只使用 root 信息集；
3. `preupdate cumulative regrets = 0`，当前策略为 uniform regret matching；
4. 标签为同一 solve 内全部 belief roots 和完整候选子树加权后的 `regret_delta`；
5. schema 为 `synchronous_full_traversal_preupdate_v1`，不得与 external v2 混训；
6. game-disjoint validation 和独立 seed 复评仍是硬门槛。

该标签仍会受到 sampled belief roots 与 leaf evaluator 的随机性影响，但去除了单条 chance root、
单条 opponent branch 带来的额外 Monte Carlo 方差，并且与 online resolver 的真实第一次更新
逐项一致。最小棋盘真实导出冒烟结果：11 个 root rows、22 个候选标签、正负各 50%，
strategy-weighted residual 为 0，preupdate strategy residual 为 9.53e-10，审计和
canonicalization 均通过：

```text
runs/smoke_cfr_synchronous_root_seed197.npz
runs/smoke_cfr_synchronous_root_seed197.audit.json
```

### 11.1 与公开成功方法的关系

- [Deep CFR](https://proceedings.mlr.press/v97/brown19b/brown19b.pdf) 使用 external-sampling
  traversal、按 iteration 加权的 advantage memory，并让网络拟合 sampled instantaneous regret。
  v2 external 路线遵循了这一数据语义，但当前任务只给每个第一轮 root 很少的独立样本，不能照搬
  大规模 poker 实验中海量 traversal 的统计前提。
- [VR-MCCFR](https://ojs.aaai.org/index.php/AAAI/article/view/4048) 与
  [DREAM](https://arxiv.org/abs/2006.10410) 都把 Monte Carlo regret/value estimate 的高方差视为
  核心瓶颈，并通过 baseline 降方差。我们拥有完整 simulator，因此第一步直接枚举当前抽象子树，
  在给定 sampled belief roots 后消除 branch-sampling 方差，比再训练一个 baseline 更简单且可审计。
- [ReBeL](https://proceedings.neurips.cc/paper/2020/hash/c61f571dbd2fb949d3fe5ae1608dd48b-Abstract.html)
  证明了 imperfect-information RL+search 应在 public belief state 上定义训练和推理问题。当前 resolver
  与同步标签遵循同一信息边界，但候选动作截断、启发式 leaf 和有限 belief samples 破坏了论文的理论
  条件，因此这里只借鉴工程原则，不宣称 Nash 收敛或等价复现。

这三类工作共同支持当前决策：先提升 target 的条件一致性和方差性质，再讨论更大的网络；同时保持
训练搜索与部署搜索的 state/action/strategy contract 一致。

后续顺序固定为：生成大规模 game-disjoint 同步 root 数据；训练较小的第一轮模型；在独立 seed
数据上冻结复评；只有 iteration-1 update KL、pair 与 balanced sign 同时通过，才重新进入
不少于 100 局的在线评测。response 继续使用 tabular CFR+。

## 12. H-EXT-02 最终结果

seed200 的两组各 100 局均已完成：

| Arm | W/L/D | Score | Draw | Illegal |
|---|---:|---:|---:|---:|
| 原 tabular h2 | 51/49/0 | 51/100 | 0% | 0 |
| aggregate external root prior | 46/54/0 | 46/100 | 0% | 0 |

prior 的平均注入 regret mass 为 0.10123，但胜率比同 seed baseline 低 5pp，也未达到预注册的
55/100 gate。单独 100 局不足以宣称一个精确的效应量；不过本实验不是依赖在线结果孤立判定：
同一 checkpoint 已在独立 seed1950 的部署切片上把 update KL 从 0.48724 恶化到 0.64286。
两条证据方向一致，因此 H-EXT-02 最终状态为 `REJECTED_GAMEPLAY`，不再追加 seeds，也不进入
GUI 或模型候选注册。

## 13. H-SYNC-01 数据与训练结果

正式同步数据：

| Split | Games | Rows | Labels | 正/负/零 | Baseline update KL |
|---|---:|---:|---:|---:|---:|
| seed2050 development | 200 | 8,326 | 33,202 | 40.31%/44.16%/15.53% | 0.79290 |
| seed2250 independent | 100 | 4,102 | 16,382 | 38.97%/43.43%/17.60% | 0.78347 |

两份数据的 label distribution 和 baseline KL 接近，全部为 role0/depth0/iteration1；最大 regret
residual 分别为 1.12e-8 和 7.45e-9，审计通过。同步记录每次 resolver call 都保留一条 root
update，不再受 external reservoir 32 条上限影响，因此 development 第一轮状态数是旧 626 行的
13.3 倍。

预注册的 9,713 参数 h16b1 模型仍未通过 game holdout：

| 指标 | Zero update | Calibrated model | Gate |
|---|---:|---:|---:|
| update KL | 0.79394 | 0.78773 | gain >= 0.05 |
| pair accuracy | 0% | 51.49% | >=55% |
| balanced sign | 0% | 50.32% | >=55% |

训练 games 选出的 blend 为 0.1，KL 只改善 0.0062。epoch30 的 train pair/sign 为
74.02%/64.49%，validation 为 54.44%/52.16%，说明更小模型和更多数据减轻但没有消除跨局过拟合。
artifact 状态为 `REJECTED_OFFLINE`，只写出 `rejected.pt`；按两级晋级合同，不运行 seed2250
模型复评，也不允许 root-prior loader 加载。

新的工作假设是：完整 branch traversal 已消除树内采样方差，但 target 仍依赖单次抽到的 3 个
hidden belief roots、leaf samples 与 response candidate abstraction。它们不在 public observation
中，因此确定性网络最多只能学习条件均值。下一步先在固定盘面和固定 root support 上做 8 次独立
重解，直接测量 1/2/4 次均值的 pair、sign 和 update-KL 一致性；只有可靠性随平均次数明显提升，
才生成更昂贵的 averaged teacher 数据。

## 14. H-SYNC-02：固定支持的四次共识标签

seed2450 重复性诊断已完成，共覆盖 8 局中的 30 个公开状态，每个状态独立重解 8 次。每次重解
仍使用 3 个 hidden belief roots；root action support 在同一公开状态内保持不变，belief sampler、
leaf evaluator 与 response abstraction 的随机流相互独立。

| 每组平均求解数 | Pair | Balanced sign | 最佳 blend | Zero-update KL | 校准 KL | KL 改善 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61.61% | 59.63% | 0.2 | 0.9119 | 0.8467 | 0.0652 |
| 2 | 69.47% | 64.88% | 0.4 | 0.9499 | 0.8298 | 0.1200 |
| 4 | 70.44% | 69.92% | 0.4 | 0.9692 | 0.7904 | 0.1787 |

平均次数增加时，三个关键指标同步改善；这支持“单次标签方差是 H-SYNC-01 的主瓶颈”，但 30 个
状态仍不足以直接证明模型会泛化。结果与原始逐次 delta 保存在：

```text
runs/cfr_synchronous_root_repeatability_seed2450/report.json
```

因此新增 `synchronous_consensus_preupdate_v2` 协议。生成器先运行原 64-iteration resolver，固定其
root K4 support 并用于轨迹动作；随后用三个独立的一轮 resolver 重解相同公开状态。存储四次 regret
均值、逐动作总体标准差、重复次数及总 hidden-root 样本数。审计器验证 root/role0/depth0/iteration1、
固定 support、有限非负 dispersion、NaN padding、`label_samples = root_samples * repeats`，并继续验证
strategy-weighted zero residual。训练缓存拒绝混合 v1 与 v2，部署 loader 也只允许通过独立门禁的 v2
checkpoint。

最小端到端 smoke 产生 10 行、20 个标签，最大 weighted residual 为 0，schema 与 canonicalization
审计通过：

```text
runs/smoke_cfr_synchronous_consensus2_seed2461.npz
runs/smoke_cfr_synchronous_consensus2_seed2461.audit.json
```

正式 H-SYNC-02 冻结协议位于
`runs/cfr_synchronous_consensus4_root_iteration1_protocol.md`。开发 seed2550（200 局）与独立
seed2750（100 局）均已分离生成并通过审计。开发集为 8,396 行/33,533 个候选标签，结果
102/98/0；正/负/零为 45.77%/52.12%/2.11%，zero-update KL 为 0.94375，四次共识均值的平均
standard error 为 0.01229。独立集为 4,327 行/17,298 个标签，结果 54/46/0；对应 KL 为
0.93965，平均 standard error 为 0.01223。两份数据的量级与分布接近，最大 regret residual 均低于
1.2e-8。模型结构、loss、split 和 gate 全部保持 H-SYNC-01 不变，训练已按冻结命令启动，只检验
四次共识标签这一项变化。

该实验仍不是完全 benchmark-independent：它没有模仿 recovered 的动作，但 depth-2 截断叶节点仍由
recovered static value 估值。因此 H-SYNC-02 只回答“降低 belief/leaf sampling variance 后，网络能否
复用同一 public-belief solver 的更新”，不能据此声称能力已摆脱 recovered 上限。若该机制通过，
下一项独立变量应是用 reachable self-play public beliefs、终局回报和 solver consistency 训练 range
value，再替换 recovered leaf；Oracle/recovered 只保留 proposal 与压力测试角色。
