# 全盘 Deep CFR：后继 baseline、chance 分层与 root prior 结论

## 1. 本阶段问题

缩小棋盘上，external-sampling Neural CFR 已通过精确 exploitability 检验；全盘迁移的主要风险不是网络参数量，而是：

1. 终局回报能否提供有用的 value control variate；
2. full-board external regret 是否被隐藏真相抽样噪声淹没；
3. 降低 estimator 方差后，root regret 是否能被确定性网络跨局预测。

本阶段没有使用 OracleSearch、heuristic action 或 recovered action 作为训练标签。Recovered belief 只在需要时采样满足阵亡计数约束的隐藏真相；recovered static evaluator 仅沿用旧 CFR leaf 合同做可比实验。

## 2. H-FOB：终局 outcome baseline

新增 `full_board_outcome_baseline.py`，统一了三个约定：

- value 始终是当前行动方视角；切到对手后必须取负；
- 一步后继若终局，直接使用真实 `+1/0/-1`；
- 统计按 public root 等权，并按 root 做 paired bootstrap。

旧的 outcome 微调 value leaf 在 H-FOB-01 被再次否决：MSE `0.91346`，比原始 base head 的 `0.84349` 更差。旧训练集上的 MSE 改善没有迁移成控制变量质量。

原始 base head 在新鲜 H-FOB-03 上通过：20/20 roots、5,120 条终局回报、0% 和棋；残差 MSE `1.0000 -> 0.87512`，ratio 的 90% 区间为 `[0.79693, 0.95178]`，改善概率 `99.52%`。因此它可用于“部署策略终局回报”控制变量，但不是新的 action-Q teacher。

## 3. H-CVB：value baseline 不能直接迁入 CFR

实现了标准递归 action baseline：

`sum_a pi(a)b(a) + V(sampled_a) - b(sampled_a)`。

遍历方节点仍展开所有动作，终局 baseline 精确，默认关闭时旧行为不变。小树测试证明估计无偏，精确 baseline 可把方差降到零。

然而 horizon-3 全盘 H-CVB-01 的方差比为 `1.00286`，90% 上界 `1.11613`。原因不是公式错误，而是 continuation mismatch：base value 学到 deployed policy 的终局值，而 CFR continuation 随 regret table 改变。该 baseline 不得用于 CFR replay。

## 4. H-CVS：主要噪声来自二次 chance 抽样

resolver 已经为一次 solve 构建三个 count-consistent truth trees，旧 external traversal 却每次只随机选择其中一个。这会丢掉已有计算，并在少数盘面产生比常态高两个数量级的 regret 方差。

新增 `external_enumerate_chance`：

- 每个 repeat 遍历全部已构建 truth roots；
- 仅对共享 root information set 按 chance probability 聚合 regret；
- deeper information sets 保持分开；
- exact CFR+ update、support 和 average strategy 不变；
- 默认关闭，旧调用完全兼容。

H-CVS-01 的总体方差比为 `0.0008241`，90% 区间 `[0.0005145, 0.0017018]`，12/12 roots 均改善。这是本阶段最强的正结果，已作为 algorithm component 保留。

## 5. H-CST：干净 estimator 仍不等于可学习 target

正式生成器现在支持 root-only external scope；旧实现强制先从 all-info 样本截断，训练时再筛 root，浪费了大部分配额。新数据为 50 games、129,856 root rows、2,029 个 iteration-1 states，chance/opponent reach 均为 1，最大 regret residual `7.45e-9`，审计通过。

固定 h16/b1 context head 仍失败：

| 指标 | 结果 | 门槛 |
|---|---:|---:|
| validation pair | 51.41% | >=55% |
| balanced sign | 50.00% | >=55% |
| update KL | 0.69148 | 至少改善 0.05 |
| calibrated blend | 0 | >0 才有部署意义 |

训练 pair 达到 79.21%，验证保持随机，说明不是训练不足，而是固定数据上的 root warm-start 回归记忆了 sampled subgame。降低单次 estimator 方差是必要条件，但没有让 iteration-1 target 成为 observation-only 的稳定函数。

## 6. 决策与下一步

立即保留：

- chance-stratified root external regret；
- player-specific Algorithm-R advantage/strategy reservoirs；
- global Deep-CFR iteration 权重；
- 终局 outcome baseline 仅用于匹配 deployed continuation 的场景。

立即退役：

- outcome value leaf 作为 CFR action baseline；
- 固定离线数据训练一次性 root prior；
- 通过增加旧 teacher 标签或放宽 validation gate 继续该路线。

下一主线是交替在线 Deep CFR，而不是再做一个离线 prior：

1. 每个 global iteration 用当前 advantage networks 重新求解新鲜 public states；
2. chance-stratified root samples 写入对应玩家 advantage reservoir；
3. opponent infoset strategy visits 按真实 traversal multiplicity 写入 strategy reservoir；
4. advantage 网络从各自 reservoir 训练，不能共享一个左右互搏的 teacher；
5. 最终部署对象是 iteration-weighted average-strategy network，不是最后一轮 current policy 或 root regret head；
6. reduced game 继续用 exact exploitability 做算法回归；全盘只有通过离线独立门槛后才进行每组至少 100 局、draw <30% 的正式评测。

这一路线直接利用自博弈和 simulator，不要求 OracleSearch 或 recovered search 达到人类专家水平；搜索只定义当前 sampled subgame 的反事实更新，不再充当固定专家教师。

## 7. H-DCF-01/02：在线闭环成立，但 checkpoint 不泛化

H-DCF-01 首次把 chance-stratified resolver、玩家隔离 Algorithm-R replay、每轮重新初始化的 advantage 网络和线性加权 average-strategy 网络接成完整在线环。4 轮、24 局产生 3,860 条 advantage 与 13,912 条 strategy 记录；最终 replay pair 为 `86.54%/90.14%`，平均策略 KL 为 `0.01976`。这证明工程闭环和优化器能够拟合 replay。

冻结 iteration 4 后，H-DCF-02 在 20 个新游戏、188 个 solve 上不回写 replay 地复评。两位玩家的 fresh root pair 只有 `50.63%/51.94%`，balanced sign `50.21%/50.95%`，MSE 分别为零预测的 `1.341/1.489` 倍。因此 checkpoint 被拒绝，未运行对局评测。在线 replay 指标不能再作为能力 gate。

## 8. H-DCF-03：把过拟合变成训练时可见

新增并验证了以下基础设施：

- 每条样本持久化 source game/state id；
- validation game 由稳定 seed hash 指定，永不进入当前网络训练；
- 同一 root 的八次 external traversal 先平均，再用 `traversal_count=8` 保留线性 loss mass；
- advantage 与 average strategy 都用 game-disjoint early stopping；
- primary gate 只看 validation root，response 不能掩盖 root 失败；
- replay checkpoint 保存 Algorithm-R seen count、样本与 RNG state，可精确恢复后续流。

48 局运行在第一轮就重现 train/validation 分裂。最终结果为：

| validation root | player 0 | player 1 |
|---|---:|---:|
| rows | 24 | 42 |
| pair | 46.49% | 55.17% |
| balanced sign | 42.74% | 49.09% |
| model / zero MSE | 1.709 | 1.130 |

平均策略 validation full-legal KL 为 `2.7565`，目标 support 上的模型概率质量只有 `26.46%`。H-DCF-03 被拒绝，不做 fresh-label 或 100 局对局。

## 9. H-DCF-04：support 语义只解释部分失败

solver strategy target 只在记录的 K4/K3 support 内归一化，而旧 policy loss 使用全部合法动作 softmax。后验诊断把同一 checkpoint 的 validation KL 从 `2.7565` 降至 conditional KL `1.2166`，证明合同确有错配。

单变量 H-DCF-04 直接优化 support-conditioned loss。训练 conditional KL/top1 达到 `0.2881/69.00%`，固定 game holdout 仍只有 `0.8781/32.44%`。因此 support 修正被保留为语义结论，但该策略网络仍被拒绝。当前 full-board sampled subgame strategy/regret 主要按轨迹记忆，不能作为 observation-only 部署对象。

## 10. 主线调整：从动作摊销转向 truth-particle range value

至此应退役当前规模的 observation-only regret/strategy amortization，而不是继续增加网络或 epoch。仍保留：online resolver、chance enumeration、provenance replay 和 game gate，它们都是后续搜索训练的正确基础设施。

新 H-RV-00 实现了显式粒子 range value 表示：

- public observation 仍经过公开 torso；
- 每个 count-consistent hypothetical truth 编成 viewer-relative、canonical 的双方棋子身份平面；
- value head 对每个 truth 输出独立 continuation value，同时由粒子权重得到 public-range value；
- 粒子及权重共同换序时，逐粒子输出等变、range value 不变；
- truth planes 只能进入 sampled chance branch 的 value boundary，动作 policy 和候选排序不得访问。

现有 H-FOB/H-BI 文件只保存公开 observation，无法安全补造 truth particle。下一实验必须重新生成 reachable self-play public states、完整粒子 owner/piece plane、terminal continuation outcome 和 game provenance；先以 sealed-game particle-value calibration 为 gate，再替换 recovered leaf。最终能力仍需至少 100 局且 draw <30% 的正式评测。

## 11. H-RV-01：隐藏真相有信号，但随机粒子头没有学会使用

H-RV-01 新生成 60 个源游戏，收集 103 个公开根、每根 4 个 count-consistent truth particles、每个 truth 两次冻结 budgeted 策略终局 continuation。审计结果：

- 59 个源游戏进入文件，root collection rate `85.83%`；
- 824 条 continuation，`585/239/0` 胜/负/和；
- 粒子唯一率 `100%`；
- `66.99%` 的根具有非零粒子间 target variance，平均根内标准差 `0.4364`；
- 方差分解中约 `60.71%` 来自 truth 间差异，约 `39.29%` 来自同一 truth 的 rollout 随机性。

因此数据不是常数标签，隐藏真相确实影响冻结策略结局。但 53,409 参数的随机 particle encoder 在 84 个训练根上没有跨游戏泛化：验证 particle/scalar MSE ratio 为 `1.1063`，95% game-bootstrap 区间 `[0.9712, 1.3290]`；打乱 truth-label 对应后的 MSE ratio 为 `0.9914`，range MSE ratio 为 `1.2209`。H-RV-01 正式拒绝，不生成独立 holdout，也不进行 gameplay evaluation。

教训是：证明 hidden-state outcome variance 存在，不等于小样本随机编码器能够学习完整棋理。下一版若继续 particle value，应复用预训练语义、采用同参数量 control，并使用 paired/common-random-number continuation 降低 rollout 噪声。

## 12. 观察编码审计：v3/v4 的 revealed COMMANDER 与 turn plane 重叠

在把 truth 写回 belief probability planes 时发现，v3/v4 将最后一个已揭示敌方身份 plane 和 turn plane 都放在索引 `2P`。后写入的 turn 常数覆盖 COMMANDER 身份，导致历史模型无法区分“敌方司令已公开”。这是 schema 缺陷，不应静默修改历史版本。

新增 belief v5：

- observation 从 88 增至 89 channels；
- `P` 个 revealed identity planes 全部独立；
- turn 及后续 meta/belief/combat/history/progress planes 整体后移一位；
- v3/v4 编码和 checkpoint loader 保持兼容；
- v4→v5 迁移使用 88-channel legacy convolution 加独立零初始化 1-channel convolution，真实 checkpoint 的四类网络输出最大差异为精确 `0.0`；
- checkpoint 显式保存 `belief_version`，迁移产物标记为 initialization-only。

H-V5-01 已按冻结协议启动 45-update anchored R-NaD 训练。它不依赖 Oracle、Recovered evaluator 或 heuristic teacher；通过后才进行 3×100 局正式对抗。

## 13. H-V5-01/02：修复 observation 不等于自动获得更强策略

H-V5-01 完成 45 updates、1,440 局无和棋自博弈。新增 COMMANDER 通道权重从零增长到
L2 `0.001548`，但三 seed 对迁移初始模型仅 `142/300`；即使把双方统一为 budgeted 部署，
也只有 `163/300`，Wilson 下界 `48.68%`。H-V5-02 补完 reference alpha 后仍为
`142/300`。两者均拒绝。belief-v5 与 exact migration 作为基础设施保留，在线漂移模型不保留。

## 14. H-V5-03/04/05：司令公开信息有弱信号，但小数据适配不稳定

- H-V5-03 只训练 1,152 参数新 stem：policy loss 改善 `0.01457`，top-1 仅 `+1.29pp`。
- H-V5-04 使用 8,928 参数条件特征残差和独立 seed：loss 改善 `0.04868`，top-1
  `+1.82pp`；无公开敌方司令时四类输出逐位不变。
- H-V5-05 使用 hard top-1 与 `KL(base||adapter)`，训练/调参/最终测试三分离。调参集
  top-1 从 `30.65%` 到 `34.85%`，最终 seed 却从 `36.40%` 降到 `34.73%`；修复质量
  `8.02%` 小于破坏质量 `9.69%`。

三项都未进入 gameplay。结论不是 v5 通道无用，而是 2,096 条、263 局的晚盘相关样本不足以
稳定学习局部策略覆盖；不再围绕同一小数据更换 loss、阈值或 adapter 宽度。

## 15. 下一步：恢复已通过的 sampled counterfactual ladder

H-SCF-01 已在 720 信息集的 `forward_lateral` 精确游戏上 3/3 通过，部署 exploitability 为
`0.000108-0.000614`，说明 P2 的 external-sampling Neural CFR 单元已经成立。新层级只增加
一枚 COMPANY，并把三枚前线身份做六种隐藏排列：联合 chance support `16 -> 144`，完整树
为 72,852 节点、19,544 信息集。tabular CFR+ 100 轮 exploitability `0.000103`、draw
`22.23%`，证明该层级可解且满足和棋门槛。下一实验固定复用 H-SCF-01 optimizer，先检验
sampled counterfactual 方法是否跨过私有 chance-support 扩展，不依赖任何搜索动作 teacher。

## 16. H-SCF-02：平均策略通过，但固定 advantage-control gate 失败

random-chance 开发 seed 7800 完成 100 轮、每方 25,600 条 external traversals。结果：

- memory-average exploitability `0.004508`，deployed `0.007710`；
- deployed draw `22.09%`，weighted policy KL `0.009691`；
- deployment delta `0.003202`；
- sampled-memory regret matching `0.009838`，未达到冻结的 `<=0.005`。

因此 H-SCF-02 为 5/6 严格拒绝，不运行三个 sealed seeds。它证明时间平均策略和策略网络可以
跨过 144-chance 层级，但同预算下累计 advantage control 不够稳定。H-SCF-03 只把每轮 chance
roots 改为无放回分层覆盖；预训练诊断在 16 次重复中把两位玩家 regret RMSE 分别降到 random 的
`92.3%/88.4%`，没有改变 traversal 数、对手采样或网络。

## 17. H-SCF-03：外部断电不应改变随机训练轨迹

开发 seed 7840 的第一次进程在第 70 轮后被 Windows 外部关机终止，没有生成最终报告，不能
视作通过或失败。原目录与 `progress.jsonl` 保留为中断现场，不从日志近似重建 CFR 状态。

为长实验增加原子训练状态：完整累计 regret/average-strategy 内存、current strategy、最新
advantage networks、三组 NumPy generator、Torch CPU/CUDA RNG 和累计耗时均写入
`latest_state.pt`。seed 7990 的 CPU 端到端审计全部逐位一致；默认 CUDA 的 seed 7991 保持
样本数一致，但恢复后 advantage 参数最大差 `5.85e-4`，故不能声称严格复现。新增
`--deterministic` 后固定 cuBLAS workspace 并启用 PyTorch/cuDNN 确定性算法，seed 7992 的
CUDA 内存数组、优势网络、最终策略网络、历史和最终指标全部逐位一致。三份机器可读证据为
`runs/reduced_sampled_neural_cfr_resume_equivalence_seed7990.json`、
`runs/reduced_sampled_neural_cfr_resume_equivalence_cuda_seed7991.json` 和
`runs/reduced_sampled_neural_cfr_resume_equivalence_cuda_deterministic_seed7992.json`。

非确定性 `restart1` 在第 10 轮检查点后停止并留作诊断。因此 H-SCF-03 使用同一 seed、同一
预算和同一六项门槛再次从零重跑，输出为
`runs/reduced_chance_stratified_neural_cfr_hscf03_dev_seed7840_restart2`，启用 deterministic
CUDA 并每 10 轮保存一次。后端确定性与断点能力属于实验可靠性合同；下一次中断必须从最近
状态以相同参数精确续跑。

## 18. H-SCF-02/03 纠错：失败来自 evaluator fallback 错配

H-SCF-02/03 的训练合同均为 `nonpositive_fallback=argmax`，但训练脚本在记录
`sampled_memory_regret_matching` 时硬编码成了 `uniform`。最终累计 regret 中约 77% 的活跃
多动作信息集没有正 regret，因此这个看似局部的错配改变了大部分策略行。SHA-256 锁定的
后验审计先逐位复现原错误指标，再只替换 fallback：

| 实验 | legacy uniform | contract argmax | 纠正后六门槛 |
|---|---:|---:|---:|
| H-SCF-02 seed 7800 | 0.009838 | 0.0 | 6/6 |
| H-SCF-03 seed 7840 | 0.019097 | 0.0 | 6/6 |

原 `report.json` 均不覆盖；审计输出 corrected report 副本，并由原冻结 summarizer 重新判定。
这推翻的是“stratification 没有修复累计 regret”的错误解释，不是调整 `0.005` 门槛。代码已
改为 evaluator 与 learner 共用同一个 fallback 参数，并增加回归测试。H-SCF-03 因开发 seed
真实 6/6 通过，按预注册顺序进入 7850/7860/7870 三个 deterministic sealed seeds；仍要求
3/3 才把 144-chance sampled counterfactual 单元标记为成立。

## 19. H-SCF-03 确认：144-chance 层级 3/3 成立

deterministic sealed seeds 7850/7860/7870 全部完成，且每个 seed 六项门槛全通过：

- memory-average exploitability `0.002811-0.004614`；
- deployed exploitability `0.005407-0.008402`；
- 正确 argmax sampled-memory exploitability `0.000000-0.002779`；
- deployed draw `22.08%-22.25%`；
- weighted policy KL `0.007638-0.008608`；
- absolute deployment delta `0.002596-0.003788`。

最终 current advantage network 仍在 `0.0161-0.0329` 波动，继续只作诊断；稳定对象是线性延迟
平均策略及其 policy network。H-SCF-03 因此作为 reduced-game algorithm unit 正式接受，证明
不依赖 Oracle/recovered action teacher 的 sampled counterfactual 路线可以跨过 144 个隐藏布局、
19,544 信息集。它不是 full-board/GUI 模型晋级。下一层只增加 horizon，先测精确树规模、
重复深层信息集和同一六门槛，不同时引入特殊棋子、完整 belief coupling 或搜索 leaf。

## 20. Horizon-7 perfect recall 修复与精确控制

把最大步数从 6 增加到 7 后，旧树生成器触发 `own reach` 不一致。原因不是 CFR 公式，而是
信息集 key 只保存己方动作历史和当前观察，没有保存先前私有信息集；当过去观察消失时，本应
不同的历史被合并。现改为标准 sequence-form recall：己方历史记录
`(prior_infoset_id, action)`。horizon-6 的 72,852 节点、19,544 信息集及全部 ID 不变；
horizon-7 中恰有 40 个 depth-6 信息集被正确拆分。

horizon-7 精确树共有 157,750 节点、91,922 终局、59,268 信息集，144 个 chance roots。
tabular CFR+ 100 轮把 uniform exploitability `0.596508` 降到 `0.000191`，draw 从
`19.96%` 降到 `9.72%`。均衡 profile 的 player-0 value 为 `-0.31937`，这是奇数 horizon
与先手结构造成的座位偏差，不能解释为模型强弱。

## 21. H-SCF-04：生成器通过，原部署头失败

H-SCF-04 只把 H-SCF-03 的 horizon 6 改为 7，保留 100 轮、每方每轮 256 次分层 traversal、
相同 replay 与 c32 网络。中断后由原子 checkpoint 精确续跑。终点结果：

| 对象 | exploitability | draw / KL | 判定 |
|---|---:|---:|---|
| delayed memory average | 0.009327 | draw 9.63% | 通过 |
| direct cumulative-regret matching | 0.002182 | draw 9.72% | 通过 |
| c32 deployed average | 0.016943 | KL 0.012832 | 失败 |

因此 H-SCF-04 为 3/6，不能确认或晋级。它保留了一份很强的表格 direct strategy，但同时表明
19,544 -> 59,268 信息集后，旧部署头已成为独立瓶颈。输入别名审计发现 59,268 行只有
40 个重复 canonical observation+mask group，冲突组为 0，irreducible KL 为 0；失败不是
perfect-recall 历史在网络输入中不可表示。

## 22. H-SCF-05/06/07：普通拟合预算与容量不是完整答案

对同一不可变 average target 的三个 policy-only 控制如下：

| 实验 | 改动 | weighted KL | deployed exploitability | 结论 |
|---|---|---:|---:|---|
| H-SCF-05 | c32, 3000 steps | 0.008381 | 0.012173 | strength gate 失败 |
| H-SCF-06 | c64, 3000 steps | 0.005854 | 0.010362 | 仅差 0.000362，仍失败 |
| H-SCF-07 | c64, 6000 steps | 0.004593 | 0.012114 | KL 更低但最坏响应更差 |

coverage audit 显示 best-response 在零训练权重行上的质量仅 `0.50%/0.006%`，误差集中于
中深层而非 root。结论是 visitation-weighted KL 不是 exploitability 的单调代理；不能从
中间 checkpoint 或更低 KL 事后选模型，也不应继续给同一目标无条件增加 epoch。

## 23. H-SCF-08/09：更多 CFR 平均与纯 direct 蒸馏均失败

H-SCF-08 只把 H-SCF-04 从 100 轮安全 fork 到 150 轮。memory-average 在 110 轮短暂到
`0.007462`，最终反而为 `0.009952`，未过冻结的 `0.007` margin gate。当前网络噪声会进入
线性 average，增加迭代并不保证平均策略单调改善。

H-SCF-09 把累计 regret 以合同中的 argmax fallback 重建为 direct target，精确复现
exploitability `0.002182`。advantage/strategy-visit 证据各自按玩家归一后 1:1 混合，覆盖
`76.8%/89.5%` 信息集，best-response 零权重质量仅 `0.62%/0%`。但 direct target 加权熵只有
`0.2523`；c64 蒸馏最终 KL `0.03331`、deployed exploitability `0.01585`，仅 draw gate
通过。强而尖锐、由 regret-matching 产生的不连续 target 不适合直接交叉熵部署。

## 24. H-SCF-10/11：conservative target 有效，单纯扩容递减

H-SCF-10 在任何精确结果产生前固定逐行 `0.5 * average + 0.5 * direct`，不扫描系数。该表格
target exploitability `0.003846`、draw `9.71%`、加权熵 `0.4370`，40 个重复输入仍无冲突。
c64 从零拟合后 deployed exploitability `0.006548`、delta `0.002702`、draw `9.78%` 均通过，
但 KL `0.017078` 未过，故开发实验仍严格失败。

H-SCF-11 只把 c64 扩为 c128（325,540 -> 1,191,716 参数）。KL 仅降至 `0.015116`，
deployed exploitability `0.006643` 基本不变。分层审计显示最大 KL 贡献来自 P1 depth-5、
P0 depth-4/6，而根层只有 `0.00110/0.00218`；扩容有帮助但不是足够的优化方案。

## 25. H-SCF-12：两阶段 conservative distillation 3/3 成立

H-SCF-12 从固定 c128 stage-1 终点初始化，重置 Adam，以 `1e-4` 再训练 1,500 steps；只有
终点合法，禁止事后挑 checkpoint。开发 seed 7887 达到 KL `0.006574`、deployed
exploitability `0.003914`、delta `0.000068`、draw `9.70%`，4/4 通过。

随后冻结 target SHA-256
`1e384104fd8b89e436ebef70391db8eea82d8d7c027a2fd88c743135626e661d`，用三个全新
两阶段种子确认：

| continuation seed | weighted KL | deployed exploitability | delta | draw |
|---:|---:|---:|---:|---:|
| 7891 | 0.006801 | 0.004248 | 0.000402 | 9.73% |
| 7901 | 0.006525 | 0.003944 | 0.000098 | 9.70% |
| 7911 | 0.006563 | 0.003865 | 0.000019 | 9.71% |

三者均 4/4，通过自动合同与来源哈希校验。H-SCF-12 因此正式接受为
`horizon-7 fixed-target deployment component`。它证明 conservative policy iteration 的
目标平滑和分阶段学习率能把强表格策略近乎无损部署；不依赖 Oracle、recovered 或 heuristic
动作标签。

## 26. 当前能与不能声称的结论

可以声称：horizon-7 perfect recall、精确 evaluator、direct/average conservative target 和
c128 两阶段蒸馏均有可复验证据；同一 sealed target 的部署稳定跨过三个全新网络初始化。

不能声称：完整 horizon-7 sampled Neural CFR 已 3/3 成立。当前 conservative target 仍来自
单个 H-SCF-04 CFR seed；三个确认种子只重建 policy network，没有重新生成 advantage/strategy
memory。它不是 full-board/GUI 模型，也不能被描述为接近人类专家。

## 27. 下一主线

下一实验必须复制 target generation，而不是继续拟合同一 target：

1. 用完全相同的 horizon-7 CFR 合同生成 fresh memory；
2. 每个 memory 独立重建 direct target，并固定 1:1 conservative blend；
3. 先检查表格 target exploitability <=0.01、draw <30%、alias conflict = 0；
4. 再执行固定 c128 `3000@3e-4 + 1500@1e-4` 部署；
5. 只有三个 fresh CFR seeds 全链路通过，才把 horizon-7 sampled algorithm unit 标记成立；
6. 此前不增加 horizon-8、特殊棋子、完整 belief coupling，也不晋级 GUI。

这一区分把“部署随机性”与“反事实目标生成随机性”分开，避免用三个容易的 policy seeds
掩盖一个未经复制的昂贵 CFR target。

上述下一步已冻结为
`runs/reduced_chance_horizon7_fresh_target_hscf13_protocol.md`：generator seeds
7920/7930/7940，配对 policy seeds 7921/7931/7941 与 continuation seeds
7922/7932/7942。每条链不得共享 checkpoint 或 memory。

## 28. H-SCF-13：完整链 0/3，但失败只在旧 average 单项门槛

generator seeds 7920/7930/7940 在外部中断后均从各自 iteration-70 原子 checkpoint 精确
续跑到 100。三份 delayed memory-average exploitability 为 `0.010339/0.011681/0.013932`，
全部略高于预注册 `<=0.01`，因此 H-SCF-13 必须记录为 `family_pass=false, 0/3`。

其余链路结果完全一致地通过：

| 对象 | seed 7920 | seed 7930 | seed 7940 |
|---|---:|---:|---:|
| direct exploitability | 0.002059 | 0.001507 | 0.001759 |
| conservative target | 0.003756 | 0.005825 | 0.004247 |
| deployed exploitability | 0.004455 | 0.005968 | 0.003937 |
| deployed weighted KL | 0.006132 | 0.006314 | 0.005916 |
| deployment delta | 0.000699 | 0.000143 | 0.000309 |

三条 conservative/deployed draw 均约 9.6%-9.7%，40 个重复 canonical inputs 全部无冲突。
所以不能说“完整 H-SCF-13 已通过”，但可以定位：累计-regret direct、固定 1:1 conservative
target 和 c128 两阶段部署已经跨 fresh generator seeds 复现；唯一失败的是把 delayed average
作为独立强策略的旧门槛。

在 H-SCF-12 之后，delayed average 已不是部署对象，而是给尖锐 direct target 提供平滑的
正则分量。要求这个分量单独达到部署强度，不是 conservative policy iteration 的必要条件。
该解释属于 H-SCF-13 后验结论，不能回写其判定；必须在全新 seeds 上预注册验证。

## 29. H-SCF-14：部署对象对齐的 fresh-chain confirmation

H-SCF-14 保持 H-SCF-13 的训练、100 轮预算、direct 重建、0.5/0.5 混合与 c128 两阶段部署
全部不变，只把 delayed memory-average exploitability 从 family gate 降为报告诊断。正式能力
门槛只约束实际部署链：direct <=0.005、conservative target <=0.01、无 alias conflict、
deployed <=0.01、KL <=0.01、delta <=0.005、draw <30%。

全新 generator seeds 为 7950/7960/7970，stage1 为 7951/7961/7971，continuation 为
7952/7962/7972。只有这三条新链 3/3，才接受 horizon-7 conservative sampled-CFR pipeline；
H-SCF-13 的 0/3 永久保留。

## 30. H-SCF-14：正式 2/3 失败，部署对象 3/3 通过

100 轮 fresh seeds 7950/7960/7970 的 direct exploitability 为
`0.000829/0.004249/0.007128`；7970 未过预注册 `<=0.005`，因此 family
必须记录为 2/3。三条 1:1 conservative target 为
`0.004267/0.006078/0.004875`，最终部署为
`0.004403/0.006215/0.005594`，其余门槛全部通过。这是“组成件不稳定但组合对象稳定”的证据，
不是事后改判的理由。

## 31. H-SCF-15：六链比例开发与五小时确认

H-SCF-13/14 六链的冻结网格选择出 direct fraction 0.70；0.65/0.70/0.75
三点均使六链全部 `<=0.005`。随后使用三条全新 50 轮链、固定
`0.30 average + 0.70 direct`，在 4 小时 31 分内完成生成、审计和部署。

严格 target 结果为 `0.007435/0.008613/0.010378`，只通过 1/3；最终部署
`0.007329/0.008606/0.009228` 虽全部低于 0.01，也不能覆盖 target gate
失败。fresh post-hoc 网格的最优最坏值仍为 `0.010007`，没有任何比例能让
三链全部过 0.0075，故主要瓶颈是 50 轮 counterfactual 收敛预算，而非比例过拟合。

详细记录见
`docs/reduced_horizon7_fresh_chain_hscf14_hscf15_2026-08-04.md`。下一变量必须提高
单位墙钟的 advantage/counterfactual 拟合效率；不再追加 blend sweep、搜索 teacher、
网络宽度或 policy-only epochs。任何新长实验先用历史吞吐估算总墙钟，且不超过五小时。

## 32. H-SCF-16-dev: warm-started advantage fitting

The paired seed-8050 development screen retained each player's preceding
advantage network while resetting Adam every iteration. At the same 50
iterations, 256 stratified traversals, 100 fit steps, and effectively identical
runtime, the fixed 0.30-average/0.70-direct exact target improved from 0.071376
to 0.003914. Average/direct/current warm exploitability was
0.002500/0.005271/0.005044, draw stayed near 9.7%, and alias conflicts remained
zero. All registered development gates passed.

This isolates finite-budget representation relearning as a major failure mode
of per-iteration network reset. It is still one development seed and cannot
promote a model or rewrite H-SCF-13/14/15. The next step is a three-fresh-seed
warm confirmation with terminal exact audits. Intermediate exact reports may
be removed only after a deterministic no-training-drift check, because measured
wall time showed sampling and exact evaluation dominate fit-step cost.

## 33. H-SCF-17: terminal-only evaluation was not enough

Three fresh 256-traversal warm chains were started with terminal-only exact
reporting. The exact-evaluation no-drift test passed, but all three had reached
only iteration 20 after about 181 wall minutes; iteration 30 was still
unfinished. The family was stopped because measured generation plus audit time
no longer fit the registered five-hour bound. Checkpoints were valid and
stderr was empty, but no terminal strength result exists.

The next controlled variable is traversals/player/iteration. H-SCF-17 must not
be resumed in segments to manufacture a result outside its time contract.
