# 二人军棋 AI 研究复盘与下一阶段路线图

日期：2026-07-21  
范围：仓库实验日志、模型注册表、现有运行产物、当前代码状态，以及本轮对 Deep CFR、ReBeL、R-NaD、NFSP、PSRO 和强化学习评测规范的复核。

> 本文是研究决策文档，不是模型宣传材料。所有结论按 `已证实`、`已否决`、`待验证` 三种状态记录。早期 v2/v3 的 heuristic/oracle 分数与修正规则后的 v4 recovered benchmark 不可横向拼接；规则、信息集、部署策略或对手不同的结果，只能用于各自阶段内的比较。

## 1. 执行摘要

当前项目最重要的结论不是“某个网络已经很强”，而是已经找到了真正限制进展的层级：

1. **规则和信息集正确性高于一切训练指标。** 线路拓扑、非法动作 modulo 映射、阵亡信息泄漏、地雷战斗规则等问题都曾让训练分数失去研究含义。现在 v4 才是可继续研究的统一信息合同。
2. **和棋率是硬约束，不是可用 reward mean 掩盖的副指标。** v57 及后续一批 92% 到 100% 和棋的模型已经被正确地标记为失败。任何和棋率不低于 30% 的候选都没有晋级价值。
3. **RecoveredBeliefSearch 是当前主要学习对象；OracleSearch 是独立的泄漏式 hard benchmark。** 两者不能混成 teacher，也不能用 Oracle 的全信息标签直接训练可部署策略。
4. **在线信息集求解目前比任何静态学生更可信。** 已实现的两层 sampled CFR+ resolver 对 corrected recovered benchmark 取得 `161/138/1`、score `53.83%`，但其 95% 区间仍跨过 50%，所以它是当前最好的研究 teacher，而不是已证明优于基准的部署模型。
5. **过去最稳定的失败模式是“离线更好，实战更差”。** Transformer、value leaf、IQL/FQI、DPO/GRPO、KL 蒸馏、support reranker、累计 CFR regret ranker 都出现过 held-out 指标改善却无法转化为在线胜率的情况。主瓶颈是目标和部署语义，不是参数量。
6. **下一主线应是基于外部采样即时反事实 regret 的迭代学习。** 不再拟合一次求解结束后的累计 CFR+ 状态，不再把 CFR 平均策略做一次性行为克隆；而是让 advantage 网络、regret matching、reservoir 和平均策略网络进入同一个迭代闭环。
7. **ReBeL 风格的 range/PBS value 是第二阶段，而不是立即替代主线。** 当前 belief v4 主要是边缘概率；它没有完整表达棋子计数导致的联合相关性。此前的标量 value leaf 已经证明“更准的胜负值”不等于“更好的局内动作排序”。
8. **当前 GUI 默认模型保持不变。** `rnad_v4_residual_gate_v3_oof5` 只是连续性默认项和 provisional matchup algorithm，不应被描述为已确认的全局最强模型。

一句话判断：**项目已经走过“继续调 PPO、加 reward、换大网络”的阶段；下一步应把实验资源集中到训练目标与在线求解过程一致的外部采样 Deep CFR 路线，同时升级评测与实验治理。**

## 2. 研究目标与不可破坏的合同

### 2.1 最终目标

目标不是得到一个专门克制某个脚本的 deterministic best response，而是得到一个在二人军棋不完全信息条件下：

- 严格只使用玩家可见信息；
- 合法动作错误为零；
- 和棋率低于 30%；
- 对 recovered 主基准有稳定提升；
- 对历史模型、搜索模型和未知策略保持鲁棒；
- 能通过可复现自博弈继续改进；
- 最终可部署为单一策略或有限预算在线 resolver；

的完整算法。

### 2.2 信息合同

v3/v4 阶段澄清了几条不能再回退的规则：

- 玩家只能知道**自己的阵亡棋子**；敌方阵亡棋子的真实身份不公开。
- 敌方某棋子阵亡仍会通过候选集合和总数约束，改变其他存活未知棋子的后验分布；不能把每个未知棋子当成独立分类问题。
- 最近战斗信息按 viewer 过滤，不能从编码侧信道泄漏敌方真实身份。
- observation、legal mask 和 action label 必须来自同一个真实信息集。
- 人类棋谱导入必须包含 `initial_owner` 和 `initial_piece`，不能用随机开局套用真实走法。
- `OracleSearchAgent` 明确读取隐藏真值，因此只能做 hard benchmark 或分析上界。
- `RecoveredBeliefSearchAgent` 和 public-belief resolver 必须从玩家观察构造一致的 sampled truth，训练数据必须带 `leaky=false` 并 fail closed。

这组合同的重要性超过任何网络结构。只要信息合同改变，旧 checkpoint 就不再是同一任务上的可比较候选。

### 2.3 规则合同

当前 v4 规则中：

- 地雷不可移动；
- 工兵攻击地雷时工兵胜；
- 炸弹与地雷同归于尽；
- 其他非炸弹棋子攻击地雷时攻击方阵亡、地雷保留；
- `mine_kills_both` 仅为旧配置兼容字段，不能恢复错误语义；
- 铁路、公路、行营、大本营、工兵铁路转弯和布阵限制必须由规则图和单测决定；
- 环境执行层必须再次拒绝非法动作，不能依赖模型 mask，也不能把非法 action 用 modulo 映射成另一个合法 action。

### 2.4 晋级合同

当前仓库已采用 fail-closed 思路，下一步应正式固化为四级门槛：

| 层级 | 用途 | 最低要求 |
|---|---|---|
| G0 正确性 | 判断结果是否有研究含义 | 规则、信息集、隐藏真值置换、合法动作和序列化测试全通过；非法 fallback 为 0 |
| G1 离线有效性 | 决定是否值得进行对局 | game-level holdout；预注册指标全部通过；不能只看 train loss 或单一 accuracy |
| G2 研究筛选 | 决定是否扩展 seed | 每个候选至少 100 局；和棋率 <30%；不得用 5/10 局决定方向 |
| G3 正式晋级 | 决定模型注册表和 GUI | `100 games x 3 seeds`，交替先后手；对 incumbent 直接 cross-play 的 95% 下界 >50%，并通过对手群体鲁棒性检查 |

`seed0` 的 100 局可以作为预注册的开发筛选，但不能再被反复用于阈值、epoch、温度和结构调参后仍当作独立证据。

## 3. 研究历史

### 3.1 阶段总览

| 阶段 | 主要假设 | 代表工作 | 结论 |
|---|---|---|---|
| 早期 NFSP | 修正 replay、双 agent、CNN 可突破平台 | BR-only replay、dual NFSP、CNN、Dueling DQN | CNN 有正向信号，但 NFSP/DQN 没突破固定 heuristic；静态评测模式会显著影响结论 |
| PPO curriculum | actor-critic 加固定对手课程比纯自博弈可靠 | ladder7 PPO、SB3、RLlib | PPO curriculum 明显优于早期 NFSP；但小棋盘经验不能直接外推完整军棋 |
| 完整棋盘 v2 | 更大 MLP 和更长训练可持续提升 | RLlib action mask、大 MLP、Transformer | 一度提高 heuristic 分数，但随后发现线路、布阵和非法动作执行错误，部分旧结果作废 |
| Oracle teacher | 明棋搜索可提供战术上界 | OracleSearch depth2/3、BC、PPO 对手 | OracleSearch 比 greedy oracle 强，但标签泄漏；直接 BC 和混合微调不稳定 |
| Belief v3 | count-aware 概率平面能修正信息建模 | v19 Big MLP、Transformer、自博弈 | v19 Big MLP 在当时 primary anchor 上达到 combined `0.535`；Transformer 更稳定但不更强 |
| 人类/假人类数据 | 搜索棋谱可弥补无真人记录 | 严格导入器、深 search 数据、DAgger | 数据管道成立；固定布局和投降需要单独建模；单次 search imitation 仍不足 |
| R-NaD v4 | 正确 R-NaD 可从头避免策略循环 | 两阶段网络、V-trace、NeuRD、完整 episode | 数值稳定不代表策略有效；大量候选进入高和棋吸引域，旧 v57 系列全部失败 |
| 反和棋与规则修复 | 增加惩罚、修正地雷后重训可恢复主动性 | anti-stall reward、mine fix、scratch retraining | 地雷修复是必要正确性修复；仅加惩罚不能创造长期策略信号 |
| Recovered teacher | 强搜索是最接近人类的可用 teacher | recovered belief search、7179-row DAgger、residual gate | 得到低和棋的可用 backbone；但 gate 对 backbone 的直接优势未获统计确认 |
| 离线策略改进 | KL/PPO/DPO/GRPO/IQL/value 可压缩 teacher | explicit KL、deployment-exact、FQI、reranker、Transformer | 多次出现离线提升、在线回退；发现 raw policy 与部署 policy、支持集与标签池不一致 |
| Public-belief re-solving | 信息集 CFR 比固定 determinization rollout 更合理 | ReBeL-style resolver、sampled CFR+ | h2 CFR 在线 point estimate 首次超过 recovered；更深树和 neural leaf 未带来收益 |
| CFR 压缩 | 累计 regret 可作为监督目标 | root/all-info/wide-pool regret ranker | held-out 排序提升但在线仅 48 至 54/100；累计 regret 不是稳定的跨状态监督目标 |
| 当前阶段 | traversal-time regret 才是 Deep CFR 对象 | external sampling、signed targets、reservoir 字段 | 代码和 50 局数据已生成；尚未完成正式模型训练和在线评测，状态为待验证 |

### 3.2 从 NFSP 到 PPO：第一个方法论转折

早期 NFSP 研究做对了两件事：

- 发现 average policy 的 stochastic 与 greedy 执行不是同一策略；在不完全信息零和博弈中，混合策略不能随意 argmax 化。
- 用 A/B 实验检查 BR-only replay、dual-agent dynamics 和 CNN 空间归纳偏置，而不是只调 reward shaping。

结果也很清楚：BR-only replay 和双 agent 没有稳定收益；CNN 比 MLP 更适合局部棋盘模式，但仍没有突破 heuristic。随后 PPO 在固定 opponent curriculum 下迅速超过 NFSP/DQN 路线，说明当时的瓶颈不是“PPO 天生不适合”，而是纯自博弈分布、对手质量和长期 credit 太弱。

这一阶段的教训是：**算法名不是变量，数据流和对手分布才是变量。**

### 3.3 完整棋盘：环境错误会污染整条研究链

完整棋盘扩展后，大 MLP 一度在 heuristic 上得到显著提升。但后续 GUI 观察和规则审计发现：

- 路网生成过宽；
- 铁路拓扑曾被错误修改又撤回；
- 布阵限制不完整；
- 模型非法动作曾通过 `legal[action % len(legal)]` 被静默映射；
- 环境执行层没有始终作为最终合法性防线。

这些错误意味着一部分旧 checkpoint 学到的是错误游戏。修复之后重训取得的提升才有意义。这是整个项目最昂贵也最有价值的教训：**环境错误不能通过更多训练平均掉，只会被模型更高效地利用。**

### 3.4 Belief v3/v4：从局部标签到全局计数约束

belief v3 不再简单追加与 v2 重叠的通道，而是替换旧摘要通道，引入逐棋子候选概率，并对敌方未知阵亡建立 viewer-specific posterior。v4 进一步加入部署和长期过程所需的观测语义。

正确点包括：

- revealed piece 不再同时出现在 identity 和 candidate probability 中；
- 敌方阵亡真值不公开；
- 阵亡候选集合通过期望计数影响所有剩余未知棋子；
- player-1 观察和动作做 canonical orientation；
- v2/v3/v4 checkpoint 按 observation contract 隔离。

局限也必须承认：当前概率平面主要表达单棋子的边缘后验。棋子总数、互斥分配和历史动作会产生联合相关性，仅靠每格独立概率不能完整表达 public range。这正是后续 ReBeL-style range state 的入口。

### 3.5 Oracle、Recovered 与人类数据的角色边界

`OracleSearchAgent(depth=2)` 在早期 50 局 smoke 中以 `35/15` 击败 greedy oracle，证明 alpha-beta 搜索能够构成更强战术基准。但 Oracle 读取真值，因此：

- 适合检查模型离全信息战术上界有多远；
- 不适合作为可部署策略的硬标签；
- 任何涉及未揭示敌子身份的 action label 都必须标记 leaky。

Recovered search 来自对强专家方法的重建。其 full-information search 同样需要 belief wrapper 才能成为非泄漏 teacher。后续的 corrected recovered-belief `depth1/samples3` 被选为主要学习对象，是因为它同时具备：

- 明确的领域战术偏置；
- 比旧 heuristic/oracle 更强的一致性；
- 可生成大量伪人类状态；
- 可作为固定外部对手，避免自博弈指标自我循环。

人类棋谱仍有价值，但价值不只在 action imitation：

- 真实布阵先验；
- 开局和中盘可达状态分布；
- 信息交换、试探和牺牲的长期模式；
- 对搜索 heuristic 和 belief calibration 的反例；
- 对最终模型的外部分布评测。

严格导入器要求 `initial_owner` 和 `initial_piece` 是正确设计。对投降棋谱，应记录 `winner` 和 `termination_reason=resign`，停止生成 action label，不伪造“投降动作”。投降结果可以作为带不确定性的 value/sequence label，但不能与规则终局完全等价；当前导入器能接收独立 `winner`，但尚未把 termination reason 持久化，这是待补技术债。

### 3.6 R-NaD v4 与高和棋失败

R-NaD v4 重建了：

- player-centric observation；
- 顺序动作价值而不是错误的 3600 维 joint Q；
- full-episode replay；
- V-trace、NeuRD、target/reference policy；
- probability threshold、16-bin deployment 和 eagerness；
- draw gate 和非法动作 gate。

但数值稳定的两阶段 R-NaD 并没有形成主动取胜能力。v57、v78-v80、v82、v84-v87、v89 等模型出现 `92%` 到 `100%` 镜像和棋。增加 anti-stall penalty、重复惩罚或固定对手 best response 没有解决问题，原因是：

- 长局 sparse terminal signal 太弱；
- 双方都能通过低风险等待避免立即损失；
- 对单一冻结对手的 response 不会自动转化为 mirror strength；
- reward shaping 改变局部行为，却不保证学习动力学朝低 exploitability 方向移动；
- 从小规模 warm start 复现 R-NaD 形式，不等于复现 DeepNash 的数据量和固定点迭代。

因此，高 reward mean 或 hard score 不能挽救高和棋策略。把 draw <30% 设为先验门槛是正确的。

### 3.7 Corrected recovered 数据、backbone 与 residual gate

修复地雷规则后，重新生成的 teacher-selfplay 和 on-policy DAgger 共形成 7179-row 训练集。当前 standalone backbone：

```text
runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
mirror draw gate: 0/300
vs corrected recovered: 34/41/37 = 112/300 wins, 0 draws
```

OOF residual gate 在约 7% 的决策上覆盖 backbone：

```text
runs/rnad_v4_residual_gate_v3_oof5_seed864/gate.pt
mirror draw gate: 0/300
vs corrected recovered: 118/300 wins, 0 draws
direct gate-vs-backbone: 148/152
Wilson 95% score interval: [43.72%, 54.96%]
```

这意味着 gate 的外部 point estimate 略高，但直接 cross-play 没有证明其优于 backbone。它保留为 GUI 默认是工程连续性决定，不是统计上确认的“最强模型”。

### 3.8 部署合同修复：raw policy 不是实际 policy

项目随后发现一个关键差异：网络输出的 masked softmax、阈值策略、16-bin discrete 策略和 budgeted 策略不是同一个行为分布。微小 raw KL 可能跨过离散支持边界，在部署侧形成大变化。

修复工作包括：

- exact deployment policy；
- frozen/anchored support；
- support-exact rollout；
- raw KL 与 deployed KL 同时报表；
- support change、top1 change 和 target coverage gate；
- line search 在实际部署分布上 fail closed。

这一修复是成功的工程成果，但没有自动产生更强策略。budgeted deployment 在不改权重时达到 `118/300`，而多种 anchored DPO、GRPO、IQL/AWR 和 support reranker 仍然回退。结论是：**trust region 能阻止灾难性漂移，却不能把错误或局部的学习方向变成正确方向。**

### 3.9 Value、Transformer 和静态 reranking 为什么失败

有代表性的结果包括：

- 3.40M 参数 spatial Transformer 的 validation policy loss 优于卷积 backbone，但 recovered 实战仅 `97/300`。
- game-balanced outcome value head 的 holdout MSE、explained variance、sign accuracy 都改善，resolver 仍只有 `43/100`。
- sibling ranking pair accuracy 从 `51.52%` 提升到 `54.15%`，实战 `46/100`。
- support ranker held-out pair accuracy约 `66%`，实战分别 `27/100` 和 `36/100`。
- action-context FQI 的独立 1000 局 holdout treatment effect 为正，动态 gate 最终仅 `97/300`。

共同原因不是单纯过拟合，而是监督问题本身发生了变化：

- terminal value 是全局校准目标，根动作需要同一局面内的精细相对排序；
- one-step treatment effect 不等于重复应用同一个 gate 后的新状态分布效果；
- teacher 的多个 determinization 投票不是行为采样分布；
- 静态支持内排序无法修复候选动作召回；
- 更低 imitation loss 可能只意味着更好地复制有限 teacher，而非更高的长期效用。

因此目前没有证据表明参数量不足是首要瓶颈。早期 Big MLP 约 10.65M 参数；3.40M Transformer 已显示更好离线拟合却更差实战；规划中的约 10.10M ResNet 也不应在目标未验证前大规模训练。

### 3.10 Public-belief resolver：第一次真正的在线信息集改进

`PublicBeliefCFRResolverAgent` 使用：

- count-consistent chance roots；
- 由 acting-player observation 和 legal mask 定义的信息集；
- 相同信息集共享 action abstraction、CFR+ regret 和 average strategy；
- terminal exact value；
- 非泄漏 recovered heuristic boundary；
- root average strategy 采样，而非简单 argmax。

预注册配置：

```text
horizon=2
root truths=3
root K=4
deeper K=3
CFR+ iterations=64
leaf=recovered heuristic, belief samples=3, normalization=3000
```

正式结果：

```text
seed0:   51/49/0
seed50:  57/43/0
seed100: 53/46/1
total:   161/138/1
score:   161.5/300 = 53.83%
illegal: 0
decisive Wilson 95%: [48.18%, 59.41%]
```

这证明 public-belief information-set CFR 是正确方向，但还没有证明统计显著的部署优势。h3/deeper-K2 只到 `52/100` 且成本超过两倍；network leaf 为 `49/100`，均被正确停止。

### 3.11 CFR 行为蒸馏和累计 regret 压缩

在线 teacher 更强并不代表容易压缩：

```text
CFR behavior scratch distillation: support change 94.4%, 32/100
frozen-support forward-KL: deployed KL约0.001, 28/100
CFR-only scratch: train top1 87.3%, validation top1 18.0%
```

随后把累计 regret 暴露到所有信息集：

```text
narrow all-info dataset: 31,237 rows, 8.35x amplification
pair accuracy: 54.07% -> 58.58%
all-layer online: 53/45/2, score 54/100
non-root online: 53/47/0
```

full-legal audit 发现训练和部署的支持集严重错位：

- root expert-support recall `22.7%`；
- depth1 expert-support recall `18.7%`；
- best-regret action recall仅 `34.4%` 和 `31.2%`；
- learned top-K 几乎总会改变原搜索支持。

扩大 proposal pool 后，role-specific held-out pair accuracy 继续提高，但在线 full compression 为 `49/51/0`，保留 recovered top2 加 learned slot 为 `48/52/0`。这关闭了“继续调累计 regret ranker”的路线。

根本教训：**最终累计 CFR+ regret 是某次局部求解器的内部状态，不是跨状态、跨求解、跨策略分布的稳定监督标签。**

## 4. 当前状态快照

### 4.1 已证实

- v4 规则、私有阵亡信息和 count-aware belief 是当前唯一主线合同。
- standard mine survival 规则已修正并有 combat 单测。
- 高和棋模型已从候选集退休。
- formal strength evaluation 最少 100 局；晋级采用 3 seeds x 100 games。
- corrected recovered-belief search 是主要外部基准。
- OracleSearch 是单独的 leaky hard benchmark。
- exact deployment/support 语义已进入训练和评测基础设施。
- h2 sampled information-set CFR 是当前最有价值的在线研究 teacher。
- 一次性 CFR behavior distillation、静态 support reranking 和累计 regret candidate prior 已被实验否决。

### 4.2 当前 GUI 默认

```text
config: configs/junqi_full_belief_v4_rnad.yaml
checkpoint: runs/rnad_v4_residual_gate_v3_oof5_seed864/gate.pt
backbone: runs/rnad_v4_minefix_joint7179_value01_e10_seed720/best.pt
status: ACTIVE_PROVISIONAL_MATCHUP_ALGORITHM
```

它不应作为下一轮训练 teacher，也不应覆盖 public-belief CFR 的研究地位。

### 4.3 外部采样即时 regret：已实现、待完成验证

当前代码已经加入：

- traverser 节点展开全部动作；
- opponent 节点按当前策略采样；
- 记录 signed instantaneous regret、iteration、chance reach、opponent reach；
- resolver 将样本映射回 non-leaky information-state record；
- 数据生成器支持 `--regret-target external`；
- 训练器支持未中心化 signed target、balanced sign accuracy 和 regret-matching KL gate；
- 默认关闭 external collection，保证原在线 resolver 的 RNG/行为不变。

已生成正式 bootstrap 数据：

```text
runs/policy_dataset/
public_belief_cfr_external_regret_h2_s3_rootk4_actionk3_i64_g50_seed1650_nonleaky.npz
```

本轮只读语义审计结果：

```text
games: 50
rows: 60,416
result: 26/24/0
steps/combats: 3,775 / 1,415
role/depth 0: 35,826
role/depth 1: 24,590
iteration: 1..64
sample_weight == iteration: true
external rows: 100%
leaky rows: 0
valid instantaneous targets finite: true
cumulative target present: false（按设计全 NaN）
positive / negative / near-zero target: 5.38% / 41.88% / 52.74%
strategy probability sum: [0.99999997, 1.00000004]
max |sum_a pi(a) * regret(a)|: 4.03e-8
chance sampling reach: 1/3
opponent sampling reach: 0.01347..1.0
```

这说明即时 regret 的基本代数不变量成立，但也暴露了两个训练风险：

1. role/depth 分布约为 `59.3% / 40.7%`，不是全局平衡；terminal path 和信息集数量使单次 role-balanced 选择仍产生总体偏差。
2. 正 regret 只占 5.38%，必须使用 role、iteration 和 sign-aware sampler/metric，不能让“全预测为非正”得到虚假高 accuracy。

状态必须记为 **待验证**：尚未训练正式 external-regret 模型，也没有任何 external-regret 在线 100 局结果。当前 `.npz` 的 `obs + action_mask` 解压后约 2.00 GiB，训练入口还会创建 canonicalized copies；正式训练前应先做按 game shard 的流式读取，避免把数据管道的内存行为误认为模型问题。

还要注意，当前 `iteration=1..64` 是**每次局部 CFR solve 内部**的迭代号，`sample_weight=iteration` 只表达局部 linear-CFR weighting；它不是跨自博弈数据收集的 Deep CFR outer iteration。这个文件是 bootstrap/calibration shard，不能替代跨 outer iteration 的全局 reservoir。

### 4.4 测试和警告状态

最近一次 external-sampling 改动前的完整测试基线为：

```text
270 passed, 2 warnings
```

最新 external-sampling 相关 targeted tests 已复跑为 `5 passed`，但改动后的完整 suite 尚未重跑，因此不能在本文中写成“全部验证完成”。

当前剩余常见警告主要是：

- protobuf/google upb 的未来弃用提示；
- RLlib 旧 API 和 `compute_single_action`/multi-GPU 路径的兼容性提示；
- Transformer nested tensor 与 `norm_first` 提示；
- 可选 GPUtil 监控缺失。

这些警告当前不会直接改变对局语义。历史上真正必须立即修复的 warning/异常包括 mask overflow、NaN/Inf、非法动作 fallback、形状不匹配和规则分歧。以后按以下策略处理：

- **P0：** 数值 overflow、NaN、非法动作、数据泄漏、mask/action 不一致、API 已改变行为。
- **P1：** 即将影响升级或 checkpoint 加载的 deprecation。
- **P2：** 可选监控和不影响结果的第三方未来提示。

## 5. 哪些工作做对了

### 5.1 建立了 fail-closed 研究文化

项目不再把“能运行”当成“有价值”：高和棋、低样本、非法 fallback、支持集漂移、leaky label、旧 observation contract 都会阻止晋级。对博弈 AI 来说，这比继续增加模型版本更重要。

### 5.2 把规则、信息、训练和部署拆成可检查合同

规则测试、hidden-truth permutation 测试、exact deployment distribution、support checkpoint 和数据 `leaky` 标记，让失败能定位到具体边界，而不是全部归因于“RL 不稳定”。

### 5.3 形成了有层次的对手体系

- corrected recovered：主要学习对象；
- h2 public-belief CFR：在线研究 teacher；
- OracleSearch depth2：全信息 hard benchmark；
- backbone/residual gate：低和棋 learned baselines；
- 历史 failed checkpoints：用于回归和反例，不再参与晋级叙事。

### 5.4 愿意关闭看似有希望但证据不够的路线

Transformer、value leaf、gate、IQL、DPO、GRPO、cumulative regret 都曾有漂亮的离线读数。没有因为投入成本而继续扫参数，而是在 100 局门槛下停止，这是正确的研究决策。

### 5.5 Public-belief CFR 把问题从“猜一个真值”推进到“共享信息集策略”

这是算法层面的实质进步。它避免让后续玩家在一个固定 sampled truth 上获得不真实条件信息，并开始在同一 acting-player information set 中共享 regret。

## 6. 主要失误与经验教训

### 6.1 早期过度相信代理分数

reward mean、heuristic score、hard score、BC loss、pair accuracy 都曾被当作能力提升的替代物。它们最多是诊断信号。最终必须回到同规则、同信息合同、同部署语义下的 W/L/D 和对手群体结果。

### 6.2 反复在同一个 seed0 上做自适应筛选

seed0 被用于多个 gate threshold、model epoch、candidate scope 和 leaf 设计。即使每次都是 100 局，经过大量自适应选择后也会产生 benchmark overfitting。seed50/100 的明显差异不只来自训练，还来自：

- 每个 seed 对应不同的随机初始布局区间；
- 对手、belief sampling、resolver 和模型动作采样 RNG 同时变化；
- 长局中小概率动作差异会累积成完全不同的状态分布；
- 100 局对接近 50% 的候选仍有约数个百分点的自然波动；
- 多次挑选“最好 checkpoint”会放大幸运结果。

后续必须保留未用于开发的 sealed seed blocks，并使用 paired initial layouts、交替先后手和区间估计。

### 6.3 把 teacher label 当成真实最优动作

Recovered vote、dense expected value、CFR average policy、cumulative regret 分别表达不同对象。把它们混成统一 action target 会造成所谓“左右脑互搏”。用户此前否决多 teacher 是正确的；下一步只能有一个核心求解目标，即同一 public-belief CFR 过程产生的反事实 regret。

候选提议器可以使用多个工程来源扩大动作覆盖，但它们不能同时提供互相冲突的价值标签。

### 6.4 训练支持与部署支持不一致

在 expert top-K 内训练 pair ranker，再把它用于全 legal top-K，是典型的 distribution shift。后来扩大 pool 只修复了召回合同，却没有修复累计 regret 目标本身。这说明每个模型必须明确写出：

- 输入状态分布；
- 有标签的动作集合；
- 允许部署的动作集合；
- 遇到集合外动作时的行为；
- target 是 value、advantage、regret、policy 还是 treatment effect。

### 6.5 过早尝试 learned leaf

ReBeL 的 value 是 public belief state 上、按 infostate/range 定义的 value vector；项目早期 leaf 大多是单个 observation 的标量 outcome value。即使 MSE 下降，也不能保证同一个 root 下 sibling action 的相对误差足够小。先完成 advantage/regret 闭环，再做 range value 更合理。

### 6.6 把局部 R-NaD pilot 与 DeepNash 规模混为一谈

DeepNash 使用完整固定点迭代、full-game trajectory、复杂 U-Net/LSTM 系统和极大规模分布式训练。论文报告最终训练使用 768 个 learner TPU nodes 和 256 个 actor TPU nodes。当前本地 warm-start R-NaD 可以验证实现和梯度方向，但不能仅凭几次 update 判断 R-NaD 理论本身无效。

反过来，也不能因为 DeepNash 成功就无限投入本地 R-NaD。项目已证明当前预算和数据下它不是最有效主线，应保留实现，不继续盲目扩展。

### 6.7 实验记录完整，但还不够可审计

当前 docs 和 run 目录保留了大量命令、结果和拒绝原因，这是优点。问题在于工作区包含大量未提交修改和 untracked 文件，单一 git commit 不能唯一重建实验。下一步每个正式 run 需要自动保存：

- hypothesis/experiment ID；
- 完整 command line；
- config 内容及 SHA256；
- parent checkpoint 和 SHA256；
- dataset manifest 和 SHA256；
- git commit、dirty 状态和 diff hash；
- Python、PyTorch、Ray、CUDA 版本；
- train/eval seed 与 initial-layout seed；
- warning/error 摘要；
- 离线、在线和统计区间；
- `accepted/rejected/aborted` 及唯一原因。

## 7. 与公开优秀项目和业界规范的对照

### 7.1 NFSP

[NFSP](https://arxiv.org/abs/1603.01121) 将 approximate best response 网络与历史平均策略网络分开，并使用 reservoir sampling 保存历史 best-response 行为。其经验直接解释了本项目的两类问题：

- 单一当前策略不能代表博弈平均策略；
- sliding window 或只保留近期 teacher 会让策略分布发生 windowing/divergence。

本项目不应重启早期 DQN-NFSP 主线，但应继承“当前 advantage/BR 与平均策略分离”的结构。

### 7.2 Deep CFR

[Deep CFR](https://arxiv.org/abs/1811.00164) 的关键不是“用神经网络预测 CFR”，而是以下完整组合：

1. external-sampling MCCFR；
2. traverser 节点展开全部动作，chance/opponent 节点采样一个分支；
3. 保存每轮 traversal-time instantaneous regrets；
4. 每个玩家有 advantage memory，并用 reservoir 保留跨迭代历史；
5. advantage 网络从这些即时样本学习；
6. 另有 strategy memory 和 average-policy 网络；
7. 论文实践中每轮从头训练 advantage 网络，且 reservoir 优于 sliding window。

当前 external-regret 实现终于对齐了第 1 至第 3 项，但样本来自每个局部 tabular CFR+ solve 内附加的 external traversals，尚未完成跨 outer iteration 的第 4 至第 7 项。因此它应被称为 Deep CFR 的数据与目标单元，而不是“完整 Deep CFR 已完成”。

### 7.3 ReBeL

[ReBeL](https://arxiv.org/abs/2007.13544) 把状态扩展为由公共观察和双方策略决定的 public belief state，在 self-play 中用搜索生成可达 PBS 的 value/policy target，并在训练和测试都使用同一搜索框架。

与本项目的差异是：

- 当前 belief v4 是边缘概率张量，不是完整 joint PBS；
- 当前 leaf 多为 scalar value，而 ReBeL value 按可能 infostate/range 输出向量；
- 当前训练数据主要来自固定 teacher 或局部 solver，不是持续的 reachable-PBS self-play；
- ReBeL 明确指出随机生成 belief state 的 value 数据效率很低；这支持从当前策略/solver 可达状态采样。

所以 ReBeL-lite 应建立在已验证的 external-regret loop 上，而不是现在就训练另一个更大的标量 value head。

### 7.4 R-NaD / DeepNash

[DeepNash/R-NaD](https://arxiv.org/abs/2206.15378) 证明大型 Stratego 可以通过 model-free self-play 学到专家水平，也证明 regularized learning dynamics、完整轨迹、部署概率过滤和大规模 actor/learner 解耦的重要性。

项目已正确借鉴：

- regularization policy；
- full episode；
- V-trace/NeuRD；
- threshold/discretized deployment；
- actor、learner、evaluator 职责分离。

但当前资源和训练规模不足以直接复刻其结论。下一步不应在 external CFR 与 R-NaD 之间反复切换；R-NaD 保留为长期 model-free 对照，主线采用当前更有在线证据的 public-belief CFR。

### 7.5 PSRO、league 与对手群体

[PSRO](https://arxiv.org/abs/1711.00832) 强调对策略混合求 approximate best response，并通过 empirical game 分析策略群体，避免独立 RL 过拟合训练对手。[AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) 也使用持续变化的策略和 counter-strategy league，而不是只对最新自身版本训练。

本项目已经有 cross-play 和 historical checkpoint 基础，但 promotion 仍过度依赖单个 recovered 对手。正确做法不是重新引入多个互相冲突的 teacher label，而是：

- 学习目标保持单一 public-belief CFR；
- 评测对手扩展为冻结 population；
- 报告 payoff matrix、worst-case score 和混合对手 score；
- 训练后期再考虑对 population mixture 的 best response 或 PSRO expansion。

### 7.6 评测与可复现性

[Deep RL That Matters](https://arxiv.org/abs/1709.06560) 强调随机性、实现细节和缺少 significance metric 会让 RL 改进难以复现。[Statistical Precipice/rliable](https://arxiv.org/abs/2108.13264) 建议报告区间估计、performance profile、IQM 和 probability of improvement，而不是只给点估计。[OpenSpiel](https://arxiv.org/abs/1908.09453) 则提供了 extensive-form game、CFR、best response、exploitability 和学习动力学的统一研究接口。

映射到本项目：

- 100 局是最低实验单位，不是充分统计保证；
- 300 局 aggregate 必须带 CI；
- 多 checkpoint/多阈值选择后必须使用 untouched confirmation set；
- 对局需要成对初始布局和交替座位；
- point estimate 超过 50% 只能叫“研究信号”，不能叫“证明更强”；
- 在无法计算完整 exploitability 时，用 recovered、Oracle、CFR、历史模型和近似 best response 组成 exploitability proxy panel。

## 8. 当前核心诊断

### 8.1 瓶颈优先级

按当前证据，瓶颈从高到低是：

1. **监督目标是否对应正确的博弈量。** 即时 counterfactual regret 优先于最终累计 regret、terminal value 或 teacher action。
2. **训练和在线求解是否同分布、同支持、同部署语义。** 任何一处不一致都会放大成策略回退。
3. **是否在策略变化后重新收集可达状态。** 静态数据无法覆盖 student 改变后的状态分布。
4. **对手和策略群体是否足够多样。** 单一 recovered benchmark 适合主优化，但不能证明普适鲁棒性。
5. **长时 credit 与联合 belief 表达。** 这是后续 range value 和 full-episode self-play 的任务。
6. **模型容量。** 只有前五项成立且 train/validation 同时显示 underfit 时，才应扩大参数量。

### 8.1.1 弱基准条件下的优化合同

如果 OracleSearch、recovered search 和历史模型都明显弱于人类专家，它们不能继续同时承担
teacher、训练对手和最终裁判三种角色。后续按以下边界拆分：

- **规则模拟器是真值源。** 合法动作、终局效用、belief update 和 belief-consistent
  counterfactual return 不依赖任何基准强度。
- **public-belief solver 是改进算子。** 网络学习同一信息集内的 regret/value improvement，
  不学习 Oracle 或 recovered 的动作标签；搜索器可以暂时提供 candidate proposal，但不能定义
  policy target 的正确性。
- **snapshot population 是状态分布。** 历史策略和脚本策略用于产生非传递、反策略和分布外状态，
  不把多个 opponent/teacher 的冲突动作混成一个监督目标。
- **重新训练的攻击者是可利用性探针。** 每个冻结候选都从多个独立初始化训练 attacker，训练 seat、
  layout 和 policy RNG 分离；在 untouched games 上报告最强 attacker score。攻击者本身弱时，该指标
  只是 exploitability 下界，不能证明候选接近 Nash。
- **小型精确游戏是算法单元测试。** 在 reduced board/action abstraction 上计算 tabular CFR、best
  response 和 NashConv，验证学习更新确实降低 exploitability；全尺寸棋局则使用 proxy panel。
- **人类水平是外部主张。** 没有人类棋谱或真人对局时，可以证明相对改进、低可利用性和跨群体
  稳健性，但不得声称达到专家水平。

这与既往“多 teacher 蒸馏”不同：population 只改变对手混合和 reachable public beliefs，每次
actor/regret 更新仍有一个统一博弈目标。也与 v86 固定对手 best response 不同：攻击者用于冻结后的
评测，不能把“克制当前版本”直接晋升为新的默认策略。若攻击者只会诱导高和棋或不能在训练/留出
间复现，其结果标记为 `ATTACKER_FAILED`，而不是把候选误判为不可利用。

### 8.2 为什么 seed0、seed50、seed100 经常差很多

这既与训练有关，也与评测过程有关，但不能简单归因于“某个 seed 更难”：

- 当前 evaluator 使用 `200000 + seed*10000 + game_index` 生成不同布局，三组 seed 实际是三段不同的开局样本。
- opponent、resolver、belief sampling 和 policy sampling 也使用 seed 派生 RNG，差异同时包含布局难度和行为随机性。
- 每局数百步，小概率动作会造成路径级放大；相同模型在不同 seed 上不是独立同分布的简单 Bernoulli 重复。
- 多次在 seed0 上调参后，seed0 已成为开发集，seed50/100 更像半独立验证集，因此差距本身也可能是开发过拟合信号。

改进方案：

- 固化 initial-layout tapes，并让两个候选使用完全相同的布局和座位；
- 把 policy/search RNG 与 layout seed 分离并记录；
- `{0,50,100}` 保留为 legacy regression set；
- 新增未调参的 sealed promotion set，例如 `{1000,1050,1100}`；
- 报告每个 seed 的 W/L/D、paired difference、bootstrap/Wilson CI，而不是只报 mean；
- 每次实验预先声明唯一 primary endpoint，避免结果出来后更换指标。

### 8.3 参数量判断

当前没有证据支持“主要因为参数不够大”：

- 更大的早期 MLP 能提高错误/旧任务上的拟合，不代表修正规则后的策略更强；
- 3.40M Transformer 已取得更低 validation loss，但 recovered 实战回退；
- frozen torso 小 head 能改善 value calibration，却不能改善 action ordering；
- Deep CFR 论文也显示模型规模只有在采样目标和训练闭环正确后才影响最终 exploitability。

下一次扩容必须满足：

1. 外部即时 regret 的 train 与 validation loss 都在高位平台，而不是 train 好、validation 差；
2. 增加数据后 validation 仍改善，说明不是标签噪声上限；
3. 小模型已在线转化成功；
4. 扩容比较使用相同数据、相同优化步数、相同部署和相同 300 局协议。

### 8.4 真人棋谱的预期作用

真人数据会有帮助，但不是当前主线的前置条件。最有价值的使用顺序是：

1. 训练/校准真实布阵 prior；
2. 检查 synthetic policy 的状态覆盖和 belief calibration；
3. 提供 opening、中盘计划和牺牲模式的 sequence-level auxiliary target；
4. 作为最终外部分布评测；
5. 最后才是低权重 action imitation。

真实人类布阵非随机会造成明显 distribution shift。应分别报告：

- random-setup test；
- human-layout test；
- layout held-out test；
- mixed setup test。

不能因为 human-layout 上升就替代 random-setup 主协议；也不能把同一玩家重复使用的布局拆到 train/validation 两侧。

## 9. 下一阶段主线：迭代 external-sampling regret learning

### 9.1 方法定义

下一阶段采用单一 teacher：当前 accepted h2 public-belief CFR。核心 target 是每次 external traversal 的：

```text
r_t(I, a) = v_t(I, a) - v_t(I)
```

对 player 1 按零和符号转换。策略由 predicted positive regret 做 regret matching；没有正 regret 时使用预注册 fallback。所有 target 都来自同一 solver、同一候选动作抽象和同一非泄漏 leaf，不混入 heuristic、Oracle、recovered vote 或 terminal outcome action label。

必须明确：当前 h2、K4/K3 和 recovered heuristic leaf 是深度限制与动作抽象，因此完整游戏的 Nash 收敛保证不成立。下一阶段目标是先证明“正确的 Deep CFR 学习单元能稳定复现并加速当前 resolver”，再逐步扩大抽象。

### 9.2 P0：完成数据与目标闭环

按顺序执行：

1. 为 external dataset 增加正式 audit script，验证 shape、legal、leak、role、iteration、reach、padding、strategy-regret residual、重复键和 manifest。
2. 把 generator 输出按 game shard 保存；训练器按 shard/mini-batch 流式 canonicalize，避免 60k 行一次性复制 2 GiB 以上数组。
3. 重跑完整测试套件，并将结果写入实验日志。
4. 按 role/depth 分层 split 和 sampler；保证每个 batch 同时包含 root/response、正/负/零 regret，而不是简单按行均匀抽样。
5. 训练 root 和 response 的 role-conditioned advantage estimator。它们可以共享 frozen torso，但必须有独立统计和输出 head；这不是多 teacher，而是同一 teacher 下不同 reach distribution 的建模。
6. 每轮 advantage 网络默认从头初始化；warm-start 只作为预注册 ablation，因为 Deep CFR 发现变化目标下持续 fine-tune 容易陷入旧局部最优。
7. 仅当 G1 全通过时，才把网络放回 resolver。

当前训练器已有的 G1 阈值可以保留为第一版：

```text
pair accuracy >= 55%
pair accuracy gain over baseline >= 2 percentage points
balanced sign accuracy >= 55%
regret-matching KL improves by >= 0.05
game-level holdout only
```

还应新增：

- root/response 分别过门；
- iteration quartile 分别报表；
- positive-regret recall；
- regret-matched top action recall；
- calibration 不依赖同一 game 的重复 external samples。

停止条件：如果两个独立 50-game shard 上任一 role 连续两次不能通过 G1，不做 learning-rate/model-size sweep，回到 target/reach weighting 审计。

### 9.3 P1：把 advantage 网络放回同一 solver

第一版集成不应把网络当全 legal candidate ranker。它只在 solver 已标注的 action abstraction 内提供 regret/strategy warm start：

1. 对当前 information state 预测每个 candidate action 的 signed advantage；
2. 通过 regret matching 得到 prior strategy；
3. 继续执行相同 external-sampling/local CFR；
4. 在线动作仍取 solver average strategy；
5. 记录网络 prior 与最终 solver strategy 的 KL、top-action change 和 solve iterations；
6. 生成下一轮 reachable-state regret reservoir。

这样测试的是“是否能 amortize/改善 solver”，而不是再次把离线 ranker误用为全局 proposal model。

G2 评测：

- 首先用新的 development seed 跑 100 局；
- 对手固定 corrected recovered；
- h2 tabular resolver 是直接 incumbent；
- 要求和棋 <30%、illegal=0；
- score 至少 `55/100` 才扩展，不使用 52/53/54 的点估计继续扫参；
- 同时报平均搜索节点、策略 KL 和 candidate support recall。

通过后才运行 `3 x 100` legacy regression 和 sealed promotion。

### 9.4 P2：建立真正的跨迭代 reservoir 与平均策略

单个 50-game 文件仍只是 bootstrap。完整迭代单元应是：

1. 用当前 advantage 网络定义 traversal policy；
2. 对两方分别做 external traversal；
3. 将 instantaneous regrets 写入 per-role/per-player reservoir；
4. 使用 uniform reservoir sampling 保留所有历史迭代，而不是滑动窗口；
5. 使用 iteration weight 实现 linear CFR weighting；
6. 每个 outer iteration 从 reservoir 重新训练 advantage 网络；
7. opponent traversal 时把 information-state strategy 写入独立 strategy memory；
8. 训练 average-strategy network，或保存若干历史 advantage 网络并在部署时混合；
9. 只以 average strategy 作为 equilibrium-style 主输出，当前 policy 只用于继续采样。

建议先做 3 个 outer iterations 的小闭环，每轮使用相同预算和预注册 checkpoint，而不是一次生成百万行再判断。观察：

- reservoir 中状态覆盖是否扩大；
- advantage approximation error 是否按迭代下降；
- online score 是否单调或至少不系统回退；
- average strategy 是否维持低和棋；
- solver iterations 是否可减少而不损失强度。

停止条件：3 个 outer iterations 后，若 sealed 100-game development score 没有超过原 h2 resolver，关闭当前动作抽象下的 Deep CFR 压缩，不继续扩参数。

### 9.5 P3：动作抽象与 proposal recall

只有 P1/P2 成功后才扩大动作池。候选生成器是 proposal，不是第二 teacher。可用集合并集：

- recovered top-K；
- 当前 average policy top-K；
- 强制加入所有 capture/flag-pressure/tactical actions；
- 少量均匀 legal exploration。

每个候选仍由同一 public-belief CFR target 评估。扩大条件：

- labelled best-regret action recall 达到预注册阈值；
- root/response 分开统计；
- 固定计算预算下收益高于节点成本；
- 100 局不低于原 K4/K3 resolver。

不能再次在窄池内训练后直接部署到全 legal。

## 10. 第二阶段：ReBeL-style range value

当 external-regret loop 在线成立后，再实现 range-conditioned value：

1. public state 不只保存每格边缘概率，还保存一组 count-consistent particles/assignments 及权重；
2. belief update 对公开 action、战斗结果、阵亡候选集合做 Bayes/constraint 更新；
3. value 输出按 acting-player possible infostates/range 分解，而不是一个 scalar outcome；
4. target 来自当前 resolver 在 self-play 可达 PBS 上的 root counterfactual values；
5. train/validation 按 game 和 public-state lineage 分组；
6. 先作为 h2 boundary A/B，不直接替代 policy；
7. 只有 network leaf 在 100 局上超过 recovered heuristic leaf，才增加 horizon。

这条路线直接吸取此前 value leaf 的失败：验证目标必须是 within-root action ordering 和 resolver strength，不只是 global MSE/EV。

## 11. 对手群体与正式评测协议

### 11.1 冻结评测面板

主指标仍是 corrected recovered，但正式晋级至少覆盖：

| 对手 | 作用 |
|---|---|
| corrected RecoveredBeliefSearch | 主要学习目标和 primary endpoint |
| accepted h2 PublicBeliefCFR | 信息集策略强对手 |
| OracleSearch depth2 | leaky full-information tactical ceiling，不进入综合 teacher score |
| standalone 7179 backbone | learned baseline |
| residual gate v3 | 当前 GUI baseline |
| 两到三个历史低和棋 checkpoint | 检查策略循环和局部过拟合 |
| uniform/heuristic | 仅做规则和明显退化 sanity check |

### 11.2 每次正式报告

必须包含：

- W/L/D、score、draw rate；
- 先后手分解；
- 100 局/seed 和 300 局 aggregate；
- Wilson 或 paired bootstrap 95% CI；
- probability of improvement；
- mean/median episode length；
- combat rate、重复步数、no-combat termination；
- illegal fallback；
- 每步 wall time、search nodes 和 peak memory；
- 对手和 checkpoint SHA；
- 所有未完成/中断局的处理。

若形成多个任务切片，可增加 IQM 和 performance profile；单一对手上的 mean 不能替代逐 seed 报告。

### 11.3 晋级规则

建议在现有合同上增加 sealed set：

```text
Regression gate:
  seeds 0/50/100, each 100 games
  draw < 30% for every seed and aggregate
  illegal fallback = 0

Sealed promotion gate:
  untouched seeds 1000/1050/1100, each 100 games
  paired initial layouts, alternating seats
  direct cross-play vs incumbent
  95% lower confidence bound > 50%

Population gate:
  no material regression on frozen opponent panel
  report worst-opponent and mixture score
```

旧 `{0,50,100}` 不删除，因为它们提供历史可比性；但不再承担唯一的“未知数据”角色。

## 12. 实验治理与留存规范

每个研究问题只允许一个 primary hypothesis，例如：

```text
H-EXT-01:
Traversal-time instantaneous regret can be learned on held-out games and,
when used through regret matching inside the same h2 resolver,
improves 100-game score over tabular h2 CFR without increasing draws.
```

每个实验目录至少包含：

```text
manifest.json
config.yaml
command.txt
environment.json
dataset_manifest.json
metrics.jsonl
summary.json
evaluation.jsonl
decision.md
warnings.log
```

`decision.md` 只能使用以下状态：

- `ACCEPTED_FOR_NEXT_GATE`
- `REJECTED_OFFLINE`
- `REJECTED_GAMEPLAY`
- `FAILED_CORRECTNESS`
- `ABORTED_RESOURCE`
- `INCOMPLETE`

不能把 offline accepted 的 `best.pt` 命名方式误读为 gameplay accepted。模型注册表只登记通过 G2/G3 的 checkpoint，其他 artifact 保留在实验日志。

## 13. 具体执行顺序

### 立即执行

1. 完成 external dataset audit/streaming loader。
2. 重跑完整 tests，修复任何语义类 warning/error。
3. 生成第二个独立 50-game external shard，避免只在 seed1650 上决定可学习性。
4. 训练 role-conditioned instantaneous-regret estimators并执行 G1。
5. G1 通过后，将其接入 h2 resolver 的 regret matching，而不是 candidate top-K。
6. 在未使用过的 development seed 上跑 100 局。

### 第一里程碑

满足以下条件才进入多 seed：

- 两个独立 shard 的 root/response G1 全通过；
- non-leaky、legal、strategy-regret invariant 全通过；
- online development 至少 `55/100`；
- draw <30%；
- illegal=0；
- 相对 tabular h2 没有不可接受的计算成本增长。

### 第二里程碑

完成三轮 reservoir outer loop，并在 sealed 300 局上：

- point estimate 高于 tabular h2；
- 对 recovered 的 CI 明显收窄；
- 对 learned baseline/population 无显著回退；
- 仍保持低和棋。

### 失败后的唯一合理 pivot

如果即时 regret 离线可学但网络接入 solver 仍回退，优先检查：

1. reach/iteration weighting；
2. role distribution；
3. candidate abstraction recall；
4. average strategy训练缺失；
5. 网络被当作 proposal 而不是 regret-matching policy；

而不是立即回到 PPO reward sweep 或扩大 Transformer。

如果这些合同均正确且三轮 outer loop仍失败，再进入 ReBeL-style joint range value；不是回到累计 regret、static vote 或单 teacher BC。

## 14. 最终研究判断

过去工作的最大收获不是产生了很多 checkpoint，而是逐步排除了四种常见幻觉：

- reward 变好等于棋力变好；
- imitation loss 变好等于长期策略变好；
- 单一 seed 的 100 局等于稳定提升；
- 更大模型能弥补错误目标。

当前最可信的事实是：

- corrected recovered 仍是最重要的学习对象；
- h2 public-belief CFR 已显示在线改进信号；
- 静态压缩路线尚未成功；
- external-sampling instantaneous regret 是与 Deep CFR 规范最一致、且尚未被本项目否决的下一步；
- 参数扩容、ReBeL leaf 和人类棋谱都应服务于这个闭环，而不是与它竞争方向。

因此，下一阶段的研究北极星应改为：

> **先证明网络能够在同一 public-belief solver 内学习并复用反事实 regret，再扩大搜索范围、引入 range value 和对手 population；所有提升必须在低和棋、零非法、100/300 局和未污染 seed 上成立。**

## 15. 参考资料

- Brown et al., [Deep Counterfactual Regret Minimization](https://arxiv.org/abs/1811.00164), ICML 2019.
- Brown et al., [Combining Deep Reinforcement Learning and Search for Imperfect-Information Games (ReBeL)](https://arxiv.org/abs/2007.13544), 2020.
- Perolat et al., [Mastering the Game of Stratego with Model-Free Multiagent Reinforcement Learning](https://arxiv.org/abs/2206.15378), Science 2022.
- Heinrich and Silver, [Deep Reinforcement Learning from Self-Play in Imperfect-Information Games (NFSP)](https://arxiv.org/abs/1603.01121), 2016.
- Lanctot et al., [A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning (PSRO)](https://arxiv.org/abs/1711.00832), NeurIPS 2017.
- Lanctot et al., [OpenSpiel: A Framework for Reinforcement Learning in Games](https://arxiv.org/abs/1908.09453), 2019.
- Henderson et al., [Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560), AAAI 2018.
- Agarwal et al., [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264), NeurIPS 2021.
- Vinyals et al., [Grandmaster level in StarCraft II using multi-agent reinforcement learning](https://www.nature.com/articles/s41586-019-1724-z), Nature 2019.

## 16. 仓库内证据索引

- `docs/model_registry.md`：当前默认、退休模型、晋级状态。
- `docs/rnad_v4_experiment_log.md`：v4 逐实验结果和拒绝原因。
- `docs/next_research_without_human_records.md`：无真人棋谱条件下的方向演进。
- `docs/belief_v3_notes.md`：私有阵亡信息和 count-aware belief 设计。
- `docs/belief_v3_training_runs.md`：v3 Big MLP/Transformer 多 seed 结果。
- `docs/oracle_search_and_legacy_notes.md`：OracleSearch 与老项目借鉴。
- `docs/expert_record_format.md`：严格棋谱导入格式。
- `docs/rnad_v4_rebuild.md`：v4 非妥协门槛和 R-NaD 重建计划。
- `junqi/agents/public_belief_search.py`：sampled CFR+、external traversal 和信息集记录。
- `scripts/generate_public_belief_cfr_dataset.py`：CFR 数据生成与 external reservoir selection。
- `junqi/train/cfr_advantage.py`：instantaneous/cumulative target canonicalization 和 loss。
- `scripts/train_cfr_advantage.py`：离线 gate 与 checkpoint 状态。
