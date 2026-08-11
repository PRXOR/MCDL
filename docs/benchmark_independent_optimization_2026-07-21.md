# 弱基准条件下的模型优化：证据、失败模式与下一主线

## 1. 结论

可以在不强依赖 OracleSearch、RecoveredSearch 或 heuristic 强度的前提下继续优化模型，但必须改变它们的角色：

- 规则引擎、合法动作和真实终局胜负是 ground truth；
- 当前模型与历史 snapshot 只定义 reachable state 和 opponent population；
- public-belief solver 是可选的在线 improvement operator，不是真值来源；
- Oracle/recovered/heuristic 只作压力测试和行为诊断；
- 独立训练的 frozen-policy attacker 用于寻找 exploit；
- population cross-play 和 maximin mixture 用于相对鲁棒性审计；
- 没有真人专家数据时，不宣称达到或超过人类专家。

这条路线与 AlphaZero 式 outcome self-play、R-NaD/DeepNash、PSRO 和 ReBeL 的共同原则一致：训练信号最终回到博弈规则和对局结果，搜索或历史策略只负责产生状态、对手和改进候选。

## 2. 本轮完成的基础设施

### 2.1 精确终局反事实数据

新增完整链路：

- frozen policy top-K 加合法尾部探索产生候选动作；
- 只使用 count-consistent belief sampler，不使用 recovered 动作或估值；
- sibling 动作共享 hidden-state 和 continuation seed；
- 双方由冻结 checkpoint 续弈到真实终局；
- 记录 exact win/draw/loss、root observation、legal mask、action 和完整 provenance；
- schema v2 强制记录 root 收集率、原始组数、决定性组率和原始和棋率；
- schema action-return v1 保留所有 rollout，强制每个 public root/action 具有相同 belief/repeat 覆盖。

主要代码：

- `scripts/generate_public_belief_sibling_values.py`
- `scripts/audit_selfplay_public_belief_values.py`
- `junqi/train/sibling_value.py`
- `junqi/train/public_belief_action_value.py`
- `scripts/analyze_public_belief_action_returns.py`

### 2.2 独立攻击器与策略群体

新增或完善：

- PPO 可直接对冻结 R-NaD checkpoint 收集交替座位终局轨迹；
- 训练更新具有 behavior-KL、部署 support 和回滚审计；
- 连续策略训练后可额外记录 budgeted forward KL、TV、support/top1 change；
- checkpoint 对 checkpoint 的每 seed 至少 100 局交叉评测；
- 三 seed attacker qualification，失败明确记为 inconclusive；
- 完整反对称 payoff matrix、LP maximin mixture 和群体内 Nash gap。

主要代码：

- `scripts/train_rnad_teacher_ppo.py`
- `junqi/train/rnad_teacher_ppo.py`
- `scripts/eval_rnad_checkpoint_crossplay.py`
- `scripts/qualify_frozen_policy_attackers.py`
- `scripts/analyze_policy_population.py`
- `junqi/train/policy_population.py`

## 3. 已完成实验与严格结论

### 3.1 H-SYNC-02：更稳定的 solver 标签仍不可迁移

四次独立 solve 平均显著改善固定状态上的标签重复性，但正式 200 局开发训练仍失败：

- validation pair accuracy 52.77%；
- balanced sign accuracy 50.00%；
- positive-sign accuracy 0%；
- learned update KL 与 no-update baseline 相同；
- blend 选择 0。

结论：标签方差降低不等于网络能跨游戏学习 improvement operator。模型写为 `rejected.pt`，未查看独立 seed2750 模型指标，也未进入实战。

协议：`runs/cfr_synchronous_consensus4_root_iteration1_protocol.md`。

### 3.2 H-BI-01：exact terminal sibling 有信号，但绝对可预测性不足

开发/独立数据均通过强审计：

| Split | Root rate | Decisive groups | Decisive rate | Retained games | Raw draw |
|---|---:|---:|---:|---:|---:|
| seed2950 development | 90.0% | 900 | 41.67% | 198/200 | 0% |
| seed3150 independent | 91.0% | 473 | 43.32% | 98/100 | 0% |

冻结 value head 的验证结果：

- pair accuracy 47.14% -> 50.14%；
- pair loss 0.71223 -> 0.69419；
- relative gain 通过，但 absolute 55% gate 失败。

独立 seed3150 保持 sealed，未作模型预测。

协议：`runs/terminal_selfplay_sibling_hbi01_protocol.md`。

### 3.3 H-BI-02：更大空间头只会更快记忆 sampled trajectory

零初始化的 127,521 参数 spatial residual head 保留完整 12x5 geometry。结果：

- train pair accuracy 最终达到 74.72%；
- validation 最佳仅 50.71%；
- validation pair loss 0.71223 -> 0.69808；
- absolute gate 再次失败。

结论：主要瓶颈不是 global-average pooling，也不是简单增加 head capacity，而是单次 hidden-state/continuation outcome 的高方差和信息层级错位。

协议：`runs/terminal_selfplay_spatial_leaf_hbi02_protocol.md`。

### 3.4 Public-root action-return pilot：16 次 rollout/动作仍接近噪声

20 局、39 个 public roots、每动作 4 belief samples x 4 repeats：

- mean action-return SE 0.216；
- median SE 0.25；
- 以 0.25 为动作间隔的两半方向一致率 51.52%；
- 0.5 间隔的一致率仍没有可靠提升。

结论：直接把 Monte Carlo action return 扩成正式训练集会非常昂贵，且需要约百级 rollout/action 才可能稳定。停止该标签路线，避免条件化在偶然决定性结果上。

Artifacts：

- `runs/pilot_public_belief_action_returns_s4r4_seed3290.npz`
- `runs/pilot_public_belief_action_returns_s4r4_seed3290.audit.json`
- `runs/pilot_public_belief_action_returns_s4r4_seed3290.analysis.json`

### 3.5 H-POP-01：budgeted PPO 与离散部署边界不兼容

Attacker A 的 10 次更新全部被回滚：

- raw anchor KL 约 0.0028-0.0135；
- behavior KL 0.32-0.58；
- deployment support change 27.9%-43.7%。

结论：小的连续 logit 变化会跨越 threshold/bin 边界，不能直接在 budgeted 分布上做普通 PPO。该结果是 optimizer-contract failure，不是 exploitability 结论。

协议：`runs/frozen_policy_attacker_suite_hpop01_protocol.md`。

### 3.6 H-POP-02/H-POP-03：局部连续 PPO 未找到可复现强对手

三个 attacker 各训练 640 局，10/10 更新均通过连续 behavior-KL 门槛。每条随后独立评测 200 局：

| Attacker | W/L/D vs incumbent | Score | Status |
|---|---:|---:|---|
| seed3430 | 94/106/0 | 47% | rejected |
| seed3530 | 108/92/0 | 54% | rejected |
| seed3630 | 88/112/0 | 44% | rejected |

完整四策略群体的点估计 LP 给 seed3530 权重 1.0，但这是数据选择后的结果。新的 3 x 200 局确认得到：

- seed4150：90/110/0；
- seed4200：104/96/0；
- seed4250：103/97/0；
- aggregate：297/303/0，49.5%；
- Wilson 95%：45.52%-53.49%。

结论：原 54% 没有复现，不能把 seed3530 当强对手。H-POP-02 正确记为 `ATTACKER_FAILED`，含义是当前 attacker family 不充分，而不是 incumbent 低可利用。

Artifacts：

- `runs/frozen_policy_attacker_suite_hpop02_report.json`
- `runs/hpop02_empirical_policy_population.json`
- `runs/population_champion_confirmation_hpop03_protocol.md`

### 3.7 H-NASH-01/03：部署结果保留，机制结论因 repetition 合同失配作废

事后逐路径审计发现：标量 collector 使用了公开 repetition filter，但 H-NASH-01/03
实际走到的批量 collector 向网络传入原始 legal mask；部署评测则使用 filter。因此：

- 所有已保存 checkpoint 的 600 局部署 W/L/D 仍是有效测量；
- seed4300 outer3 为 287/313/0，seed4310 为 346/254/0，seed4320 为 292/308/0；
- 这些结果不能回答“训练与部署匹配时，三轮 R-NaD 是否改进”；
- seed4310 的 57.67% 不能晋级，因为它来自被作废的机制实验家族。

修复后新增回归状态，强制批量 provider 收到已移除 quiet reversal 的 mask；真正的
matched-distribution 复现实验是 H-NASH-04。

协议：`runs/benchmark_independent_rnad_outer3_hnash01_protocol.md`。

### 3.8 H-NASH-02：存在弱循环迹象，但 population LP 不确定性很大

incumbent 与 outer1/2/3 的六个完整配对各评测 200 局，共 1,200 局：

| Candidate | vs incumbent | vs outer1 | vs outer2 | vs outer3 |
|---|---:|---:|---:|---:|
| incumbent | - | 50.0% | 48.5% | 52.0% |
| outer1 | 50.0% | - | 49.5% | 46.5% |
| outer2 | 51.5% | 50.5% | - | 47.0% |
| outer3 | 48.0% | 53.5% | 53.0% | - |

点估计出现 incumbent > outer3 > outer2 > incumbent 的小循环，LP 权重为
incumbent 46.15%、outer2 30.77%、outer3 23.08%、outer1 0%。但新增的 2,000
次 pairwise-multinomial bootstrap（seed4780）显示：

- 四个策略的权重 95% 区间全部为 0%-100%；
- 进入 1% support 的概率为 59.85%、33.30%、45.95%、66.55%；
- 固定点估计混合的最坏收益中位数 -3.46pp，95% 为 -8.69pp 至 -0.62pp；
- bootstrap 还未覆盖训练 seed 和未见对手不确定性，真实不确定性只会更大。

结论：保留 outer2/outer3 作为后续对手群体成员，但没有新最优单模型，也没有
稳健 population improvement。有限比赛 LP 必须同时报告权重稳定性，不能只报告
一个看似精确的均衡解。

协议：`runs/benchmark_independent_outer_population_hnash02_protocol.md`；结果：
`runs/hnash02_empirical_outer_population.json`。

### 3.9 H-NASH-04：修正 repetition 后，普通三轮自博弈 0/3

三个独立种子 4330/4340/4350 均完成 45 次有限更新和三个 outer；训练、collection、
suffix 和棋均为 0，非法动作 0。outer3 对 incumbent 的正式 600 局结果为：

| Seed | W/L/D | Score | Wilson 95% |
|---|---:|---:|---:|
| 4330 | 312/288/0 | 52.00% | 48.00%-55.97% |
| 4340 | 310/290/0 | 51.67% | 47.67%-55.64% |
| 4350 | 319/281/0 | 53.17% | 49.17%-57.13% |

没有一个同时通过 52.5% 点估计和 Wilson 下界高于 50% 的门槛，家族 0/3。该结果
正式否定当前预算下普通单轨 R-NaD 的可复现 full-board 改进，不否定算法在更小博弈
或更大样本预算下的正确性。

### 3.10 H-NASH-05：候选方专属群体训练产生配对折衷，不产生鲁棒提升

实现了每局固定一个冻结对手、候选座位严格平衡、仅候选步产生梯度的 R-NaD。
对手步的 target/behavior ratio 严格为 1，KL transform 为 0，输出梯度测试覆盖 source、
destination 和两个 value head。三个 outer3 各对三个归档成员打 600 局：

| Seed | Incumbent | outer2 | outer3 | 1,800 局群体均值 |
|---|---:|---:|---:|---:|
| 4360 | 50.50% | 46.83% | 50.00% | 49.11% |
| 4370 | 52.83% | 43.17% | 47.17% | 47.72% |
| 4380 | 49.50% | 51.67% | 47.17% | 49.44% |

5,400 局全部决胜且零非法动作，但家族仍为 0/3。均匀混合多个 frozen opponent 的
终局梯度会形成 matchup trade-off；它不是 action teacher 冲突，却仍没有优化 worst case。

### 3.11 H-PSRO-01：固定单一难对手仍学不到可复现 response

为排除群体内目标折衷，三个候选每局、每次更新只面对同一个 H-NASH-01 outer2。
三者均完成 45 次更新，正式对目标各 600 局：

| Seed | W/L/D | Score | Wilson 95% lower |
|---|---:|---:|---:|
| 4390 | 311/289/0 | 51.83% | 47.84% |
| 4400 | 307/293/0 | 51.17% | 47.17% |
| 4410 | 306/294/0 | 51.00% | 47.01% |

连点估计 52.5% 门槛都未达到，家族 0/3；全部 5,400 局零和棋、零非法动作。由此退役
candidate-only R-NaD 作为 full-board response oracle，不再通过增加同类更新预算追逐噪声。

### 3.12 H-ALG-01：精确缩小游戏证明核心 R-NaD 可以收敛

新增 4x5 belief-v4 子博弈：每方一旗、工兵、排长，前线两个棋子私下交换军衔；
训练与评测共享公开的强制接触动作抽象。完整枚举得到 16 个 chance outcomes、378 个
节点、220 个信息集。uniform exploitability 为 0.0625，tabular CFR+ 100 次后为 1.24e-5。

三条随机初始化 R-NaD 各训练 300 updates、六个 reference outer：

| Seed | Initial | outer3 | outer6 | outer6 exact draw |
|---|---:|---:|---:|---:|
| 6000 | 0.068982 | 0.000334 | 0.000265 | 12.52% |
| 6010 | 0.085776 | 0.000134 | 5.91e-15 | 12.50% |
| 6020 | 0.031314 | 0.001062 | 0.000270 | 12.51% |

三个种子都远超“相对 initial 降低 25%”的门槛，且 outer6 均低于 outer3，家族 3/3。
因此目前最准确的定位是：R-NaD/reference transition 的基本实现可以在受控不完全信息
博弈逼近均衡；full-board 负结果主要指向覆盖、样本复杂度、动作支持和函数逼近。

### 3.13 H-LADDER-01：只增加横向安静移动即出现首个扩展失败

保持棋子、16 个 chance outcomes、六步 horizon、观测、网络和每种子 38,400 局不变，
仅把动作抽象从“强制接触，否则前进”扩为“强制接触，否则前进或横移”。精确树由
378 节点/220 信息集增至 1,990 节点/720 信息集。三个种子的 exploitability 为：

| Seed | Initial | outer6 | 降幅 | Exact draw |
|---|---:|---:|---:|---:|
| 6030 | 0.275967 | 0.070037 | 74.62% | 17.69% |
| 6040 | 0.233557 | 0.079534 | 65.95% | 11.31% |
| 6050 | 0.234228 | 0.052245 | 77.69% | 14.98% |

曲线都向下且和棋全部合格，但无人达到预注册的 0.01，家族 0/3。这是单变量复杂度
ladder 的第一个可定位失败点。

### 3.14 H-LADDER-02/03：四倍数据进入平台，均匀探索反而退化

第一协议种子 6030 从 38,400 局继续到 153,600 局，冻结点 exploitability 依次为
0.070037、0.061307、0.060507、0.058044。四倍总数据只再改善 17.12%，最后 38,400
局只改善 4.07%，满足预注册的逼近/优化平台条件。

精确 best-response 覆盖审计显示，player0/player1 分别有 33.54%/26.10% 的响应决策质量
经过当前自博弈到达概率不超过 1% 的动作边。由同一个 outer18 分叉做 epsilon=0.10
采集探索 A/B 后，treatment 为 0.078254，matched control 为 0.058044，退化 34.82%。
importance ratio 最大 1.09374、完整 38,400 局、draw 14.00%，因此这是有效负结果：
更多均匀 behavior coverage 不能替代正确的反事实目标。

### 3.15 H-REP-01：原 95K 网络可 3/3 表示近均衡策略

使用 tabular CFR+ 只做容量诊断，把完整 720 信息集策略拟合到完全相同的 32-channel、
one-block、rank-16 policy network。720 个 canonical observation+mask 全部唯一，无 target
冲突。三种子最终 exploitability 为 3.81e-5、7.55e-5、5.85e-5，full-data KL 均低于
1.0e-4，exact draw 约 24.99%。

所以平台不能归因于参数量不足、factorized head rank 或 observation aliasing。当前最窄的
故障定位是：采样式 R-NaD 在动作支持扩大后，没有学到足够准确的反事实策略。

## 4. 本轮最重要的经验

1. **exact outcome 仍可能是高方差标签。** “来自真实终局”只保证无 teacher bias，不保证单条样本可预测。
2. **不能先筛决定性轨迹再假装它代表期望 Q。** 这会条件化在随机性较大的事件上；必须保留原始覆盖和不确定性。
3. **增加参数不能修复错误统计目标。** H-BI-02 的 train/validation 分裂已直接证明这一点。
4. **部署变换必须进入算法合同。** 连续 KL 很小不代表 thresholded/budgeted 行为变化小。
5. **短训练胜率不能选 checkpoint。** 三条 attacker 的 64 局训练批次胜率来回波动，独立 200/600 局才揭示真实方向。
6. **population LP 也会过拟合有限比赛。** 点估计 maximin champion 必须使用全新 seeds 复核。
7. **攻击失败不是安全证明。** 只有发现 exploit 时才提供单向证据；未发现通常说明搜索族或预算不够。
8. **机制完成不等于能力提升。** H-NASH-01 证明三轮 reference transition 可稳定运行，同时否定了该 seed 上的单调增强假设。
9. **非传递性要求保留群体，但不能绕过 direct gate。** 一个策略可以克制其他新策略却仍弱于 incumbent；它适合作为训练对手，不自动适合作为部署模型。
10. **经验 payoff matrix 必须带不确定性。** H-NASH-02 的点估计权重看似明确，bootstrap 后却完全不稳定。
11. **合同作废必须覆盖算法叙述。** H-NASH-01/03 可保留部署分数，但不能再支持 matched-training 结论。
12. **小型精确博弈能区分公式错误与扩展失败。** H-ALG-01 的 3/3 收敛排除了“核心 R-NaD 完全失效”。
13. **环境步数而不是 update 数才是预算。** full-board 实验每条只收集约 1,440-1,620 局；H-ALG-01 每条收集 38,400 局，不能把两者的 45/300 updates 直接比较。
14. **单变量 ladder 比 full-board 猜参更快定位故障。** 只新增横向动作就把可利用性从 1e-4 量级推到 5e-2 以上。
15. **更多 on-policy 数据不会自动修复反事实盲区。** 四倍预算进入平台，均匀探索还显著退化。
16. **容量审计必须与优化审计分开。** 同一 95K 网络能拟合到 6e-5，不能再用“模型太小”解释 R-NaD 平台。

## 5. 下一主线：显式反事实优化，而不是再加普通自博弈预算

H-NASH-04/05 和 H-PSRO-01 说明当前 full-board 小预算无法产生可复现改进；H-ALG-01
又证明相同核心算法在可精确审计的子博弈上 3/3 收敛。下一步应定位性能从哪一维开始
崩溃，而不是回到多 teacher、搜索动作标签、reward sweep 或参数量竞赛。

### P0：精确算法单元已经成立

状态：完成。保留 `junqi/game/reduced_benchmark.py`、CFR+、perfect-recall best response、
NashConv、精确 W/L/D 与三种子轨迹作为回归门槛。未来任何 R-NaD 核心改动都必须先
复现 H-ALG-01，不得只看 full-board reward mean。

### P1：单变量复杂度 ladder 已定位首个失败点

状态：第一项已完成并失败。新增横向 quiet-action support 后，R-NaD 在 720 信息集处进入
约 0.058 的平台；继续增加私有布局、horizon 或特殊棋子暂停，直到新 optimizer 重新通过本级。

原顺序保留为后续恢复条件：

1. 增加 quiet-action support，但保留同一隐藏布局和终局规则；
2. 增加私有军衔/布局数，测 chance support 扩展；
3. 增加 horizon 和可重复信息集；
4. 增加 belief count coupling 与特殊棋子；
5. 记录每一级的环境局数、信息集覆盖、outer 数和 exploitability 曲线。

每一级仍要求三种子、draw <30%、精确或高置信 best-response gate。H-LADDER-02/03 和
H-REP-01 已排除单纯追加样本、均匀探索和表示容量，下一变量必须是反事实优化方法。

### P2：先建立显式反事实优化单元

状态更新（2026-07-27）：已由 H-SCF-01 完成。external-sampling Neural CFR 在
`forward_lateral` 720 信息集层级上三 seed 全部通过，部署 exploitability 为
`0.000108-0.000614`，draw 约 25%，且 average-policy KL 均低于 `0.00025`。下一阶不再改
optimizer，而只把每方私有布局从 4 扩到 12、联合 chance outcomes 从 16 扩到 144，检验
同一反事实语义的样本复杂度边界。

状态补充（2026-07-28）：H-SCF-02 的 random-chance 开发运行通过平均策略、部署策略、和棋率、
蒸馏与部署差距五项门槛，但 sampled-memory regret matching 为 `0.009838`，高于冻结的
`0.005`，故严格拒绝。H-SCF-03 只改 chance-root 分层调度。首次 seed 7840 在第 70 轮后因
外部关机中断；在逐张量恢复等价性通过后，以不变合同从零重跑并启用原子检查点。中断日志
不是结果，也不得用于调参。进一步的设备审计发现默认 CUDA 恢复有微小参数漂移，因此正式
重跑显式启用 deterministic CUDA；独立 seed 7992 已验证连续与恢复路径逐张量相同。

纠错更新（2026-07-30）：H-SCF-02/03 的唯一失败项来自 evaluator 把合同中的 `argmax`
fallback 硬编码成 `uniform`。两份不可变原报告都可由错误路径精确复现；使用训练合同恢复
累计 regret 后 exploitability 均为 `0.0`，六项门槛均通过。H-SCF-03 现按原预注册协议进入
7850/7860/7870 三个 deterministic confirmation seeds。该纠错不改变任何训练参数或门槛。

确认更新（2026-07-30）：seeds 7850/7860/7870 全部 6/6 通过。部署 exploitability
`0.005407-0.008402`、draw `22.08%-22.25%`、正确 sampled-memory exploitability
`0.000000-0.002779`。H-SCF-03 现作为 144-chance/19,544-infoset algorithm unit 接受；
不晋级 GUI。复杂度 ladder 的下一单变量是 horizon，不同时增加特殊棋子与 full-board belief。

在同一 720 信息集 exact game 上实现不依赖终局胜率挑选的 sampled-CFR/Deep-CFR 单元：

1. 用 traverser 分支值产生 action-level instantaneous regret，保留 iteration weighting；
2. advantage reservoir 按信息集和 iteration 审计覆盖，不筛决定性轨迹；
3. 训练策略只能由 regret matching/average strategy 导出，不能直接蒸馏最终 CFR policy；
4. 三种子必须在固定预算内达到 exploitability <=0.01、draw <30%；
5. 与 tabular CFR+ 比较 regret residual、coverage 和收敛斜率。

只有这个单元通过，才把同样语义迁移到 full-board public-belief subgame。既有 H-SYNC-01/02
说明 recovered leaf 与少量 belief roots 会制造不可泛化标签；因此 full-board 版本必须优先用
reachable self-play public beliefs 和终局回报训练 range value，再把 recovered/oracle 降为
proposal 与压力测试，而不是 leaf 真值。

### P3：full-board 样本效率曲线暂缓

H-NASH-04 每种子只收集 1,440 局，H-NASH-05 为 1,620 局，而 H-ALG-01 为 38,400 局。
新 optimizer 通过 P2 后，full-board 实验再以 collected games 和 learner-controlled decisions 为横轴，至少设置
约 1.5k/6k/24k 三个冻结预算点；保持同一 corrected repetition、完整终局、无 outcome
subsampling、单一自博弈目标。开发 seed 只判断曲线是否持续下降，随后用三个独立 seed
和每配对至少 600 局确认。不能从中途 checkpoint 事后挑最高胜率。

同时把 `q_abs_max/p99`、gradient tail、状态访问频率和 action-support entropy 写入硬报表。
H-ALG-01 的稀疏 Q 尖峰没有破坏小博弈策略，但 full-board 不应默认它无害。

### P4：群体只保留为评测面板

H-NASH-05 证明在一个 update 内平均三个对手没有形成 robust response，H-PSRO-01 又证明
固定单一对手也没有学到 exploit。因此当前 archive 用于检测循环和 worst case，不再作为
同一梯度批次的训练目标。只有新的 response optimizer 在至少 2/3 独立种子上通过固定对手
门槛后，才恢复 PSRO 扩张和 meta-mixture 求解。

### P5：更强搜索、真人棋谱和 ReBeL range value

range value 现提升为 P2 向 full-board 迁移时的必要基础设施；更强搜索和真人棋谱仍后置。
真人棋谱继续要求真实 initial_owner /
initial_piece，并将投降作为截尾终局而非伪造落子；Oracle 继续只作 leaky hard benchmark。

## 6. 晋级标准

任何新模型至少满足：

- 每个正式 matchup 至少 100 局，关键确认至少 300-600 局；
- 每 seed 和 aggregate draw <30%；
- illegal fallback = 0；
- 报告 alternating seats、W/L/D、Wilson 或 game-bootstrap CI；
- sealed seeds 上 direct cross-play 不低于 incumbent；
- frozen population 的 worst-opponent value 不退化；
- 至少一族 fresh attackers 的结果被正确解释；
- Oracle/recovered 结果只进入附加压力测试，不覆盖上述决策。

## 7. 能与不能声称的内容

现在可以声称：项目已经具备不依赖弱搜索动作标签的终局数据、独立 attacker、完整 population 和严格确认基础设施；本轮多个失败被门槛正确拦截，没有产生新的最优模型。

现在不能声称：incumbent 接近 Nash、低可利用、达到人类专家、或者 7179 backbone 是绝对最优。缺少真人棋谱时，最可信的进步定义只能是相对于冻结策略群体的、经过 fresh attackers 审计的 game-theoretic 改善。

## 8. 2026-08-01 更新：horizon-7 conservative deployment

horizon ladder 已完成下一层表示与部署验证。perfect-recall key 修复后，horizon-7 精确树为
157,750 节点、59,268 信息集；CFR+ 100 轮 exploitability `0.000191`、draw `9.72%`。
H-SCF-04 的 sampled memory-average 为 `0.009327`，累计-regret direct strategy 为
`0.002182`，但原 c32 部署为 `0.016943`。

普通加 epoch、c64 扩容、继续 CFR linear average 和直接蒸馏尖锐 regret-matching target 均被
预注册门槛拒绝。固定 1:1 direct/average conservative target 的表格 exploitability 为
`0.003846`。c128 两阶段拟合 `3000@3e-4 + 1500@1e-4` 在开发 seed 和三个确认 seed 上全部
4/4 通过；确认部署 exploitability `0.003865-0.004248`、KL `0.006525-0.006801`、draw
约 `9.7%`。

该结论只接受为固定 target 的部署组件，不接受为完整 horizon-7 generator。三个确认 seed
共享同一 H-SCF-04 memory；下一步必须对 fresh CFR memory 做全链路复制。通过前不回到搜索
teacher，不增加 full-board 复杂度，也不把 reduced checkpoint 设为 GUI 默认。
