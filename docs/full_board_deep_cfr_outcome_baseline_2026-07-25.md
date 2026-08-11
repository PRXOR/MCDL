# 全盘 Deep CFR 迁移与 Outcome Baseline 研究记录（2026-07-25）

## 1. 本轮问题

缩小棋盘 H-SCF-01 已证明 external-sampling Neural CFR、独立玩家 advantage 网络、
延迟平均策略和最终策略蒸馏可以在精确 exploitability 下 3/3 通过。本轮研究回答两个迁移
问题：

1. 全盘能否用冻结策略的真实终局回报，摆脱 recovered/oracle 的 action/value label；
2. external sampling 在全盘无法展开 traverser 的所有后续分支时，能否改为单轨迹
   outcome sampling，并用可学习 baseline 控制方差。

## 2. Terminal Public-Belief Action Return 的失败

### 2.1 修复统计契约

旧 `split_half_action_return_agreement` 用 `(belief_sample + repeat) % 2` 切分，
同一个隐藏真值会同时进入两半，因而不是独立复验。新 v2 诊断分别做：

- belief split：隐藏真值按奇偶切半，保留每个真值的全部 continuation；
- continuation split：续局随机坐标切半，保留全部隐藏真值；
- nested bootstrap：先重采样 belief cluster，再在 cluster 内重采样 continuation；
- 成对动作差：候选动作共享 hidden truth 和 continuation seed。

重新分析旧 16-rollout pilot 后，0.25 差值下 belief/continuation 一致率只有
46.81%/51.40%；98 个表面 decisive pair 中只有 1 个 95% 区间排除零。

### 2.2 H-PBV-01 高采样消融

冻结 `rnad_v4_minefix_joint7179_value01`，使用 15 个可达 public root、每根 4 个动作、
16 个 belief sample x 16 个 continuation repeat，即每动作 256 个精确终局结果。动作来自
策略 top3 + uniform legal tail；recovered 类只提供 count-consistent hidden-state sample。

结果：

| 指标 | 16 rollouts | 256 rollouts |
| --- | ---: | ---: |
| mean paired bootstrap SE | 0.3030 | 0.0778 |
| mean root spread | 0.3494 | 0.1052 |
| mean best-action margin | 0.1186 | 0.0370 |
| mean difference >= 0.25 | 98 pairs | 0 pairs |
| reliable pair | 1 | 0 |

H-PBV-01 通过 5/10 gate，状态 `REJECTED_TARGET_SIGNAL`。增加样本成功消除了方差，
同时证明旧大 margin 主要是噪声；冻结策略下真实 action value 太平，不适合作为普通 Q
回归或 policy-improvement label。不得继续扩大这类数据。

## 3. Deep CFR 数据契约

新增 `junqi/train/deep_cfr_reservoir.py`：

- `DeepCFRAdvantageSample`：observation、legal support、instantaneous regret、
  behavior strategy、实际玩家、相对角色、全局 iteration、局部 solver iteration 和
  sampling reach；
- `DeepCFRStrategySample`：同一信息边界上的平均策略监督；
- `AlgorithmRReservoir`：严格有界、流式 uniform reservoir；
- `DeepCFRReplay`：advantage/strategy x player 四个独立 memory；
- `iteration_loss_weights`：显式 mean-one 线性 CFR 权重。

public-belief external traversal 现在还会记录对手信息集策略访问。访问不去重：traverser
展开多个动作并再次到达同一信息集时，strategy memory 保留访问 multiplicity。这与 Deep
CFR 平均策略 memory 的采样语义一致。局部 resolver 的 1..64 iteration 与全局训练
iteration 分开，避免旧数据的时间语义混淆。

## 4. Outcome-Sampling CFR

### 4.1 估计器

新增缩小棋盘单轨迹 estimator。traverser sampling policy 为：

```text
xi(a|I) = (1 - epsilon) * sigma(a|I) + epsilon / |A(I)|
```

opponent/chance 服从 target profile。反向递归对选中动作使用 likelihood correction，
并在到达 traverser 信息集时乘 counterfactual target reach / sampled prefix reach。
因此 target probability 为 0 的 traverser 动作仍可获得 regret；每条轨迹只访问约 4.7
个节点，不再展开所有 traverser 分支。

### 4.2 Baseline control variate

对每个节点动作使用递归控制变量：

```text
v_hat(h,a) = b(h,a)
v_hat(h,A) += (v_hat(hA) - b(h,A)) / xi(A|h)
v_hat(h) = sum_a sigma(a|h) * v_hat(h,a)
```

baseline 可以是任意有限函数，不改变期望。exact hidden-node baseline 在 5k 样本把
P0/P1 RMSE 从 0.00842/0.000830 降到 0.00204/0.000294；按信息集共享的 exact
baseline 为 0.00207/0.000294，几乎没有损失，证明所需控制变量可由 information-state
网络表示。

## 5. 严格复验结果

### 5.1 H-OS 系列

- H-OS-01：exact information-set baseline 的 matched RMSE 在 3/3 seed 降至 zero
  baseline 的 25.1%-41.2%，但 seed6360 的 Wald coverage 为 85.66%，家族失败 2/3；
- H-OS-02：200k heavy-tail calibration，严格 per-seed coverage/max-z gate 只过 1/3；
- H-OS-03：改用 fresh-seed pooled coverage，P0 为 825/858=96.15%，P1 为
  345/384=89.84375%，比预注册 90% 少一个 action，仍按规则拒绝。

这些失败不得改写为 accepted；同时，全部运行的 RMSE/standard-error RMS 均保持合理，
误差随样本量下降，未发现固定 bias。结论是 estimator/control-variate 机制有强证据，
但逐 action Wald coverage 在重尾和相关样本下不是稳定的模型晋级 gate。

### 5.2 H-LOB 系列

使用现有 95,204 参数 R-NaD 网络拟合 actor-perspective information-set action
baseline。

- H-LOB-01：fit-RMSE <=0.020 gate 失败 0/3；但 downstream 方差 gate 3/3 通过，
  说明 value MSE 是错位 surrogate；
- H-LOB-02：fresh seeds 6490/6500/6510，只以 matched regret estimator 为主终点，
  正式 3/3 通过。

| Train seed | fit RMSE（诊断） | learned/zero RMSE P0/P1 | learned/exact P0/P1 |
| --- | ---: | ---: | ---: |
| 6490 | 0.00675 | 28.58% / 34.48% | 100.18% / 99.81% |
| 6500 | 0.00892 | 30.84% / 29.14% | 100.25% / 99.80% |
| 6510 | 0.04110 | 27.90% / 37.87% | 100.55% / 104.81% |

三组 learned p99 weight 均低于 zero baseline 的 34%，coverage 全为 100%。即使
seed6510 的 scalar fit 较差，它仍保留几乎全部 exact baseline 方差收益。以后 baseline
checkpoint 必须按 counterfactual-estimator variance 选择，不能按 value MSE 单独选择。

## 6. 下一步全盘路线

1. **训练状态 baseline，而非 action-Q teacher。** 从冻结/迭代策略真实自博弈轨迹学习
   actor-perspective state value。对当前信息集的候选动作 clone env、执行一步，再批量评估
   successor value，从而得到所有动作的 `b(h,a)`；这不需要 recovered/oracle 排序。
2. **单轨迹 public-belief outcome traversal。** 使用 count-consistent belief sampler 产生
   hidden truth；所有玩家只采样一个动作，终局真实结果作为递归边界，baseline 仅作零均值
   控制变量。
3. **写入本轮 Deep CFR replay。** traverser regret 进入 player-specific advantage
   reservoir；非 traverser 的每次实际访问进入 strategy reservoir；loss 使用全局 linear
   iteration weight。
4. **先做 matched variance gate。** 同一轨迹 seed 比较 zero/current learned baseline，
   要求 regret second moment、p99 weight 和 gradient norm 同时下降；value MSE 仅诊断。
5. **能力评估仍 fail-closed。** 只有训练稳定后才运行至少 100 局/seed 的 frozen-policy
   cross-play、population opponent 和 independent attacker；draw 必须低于 30%。缩小棋盘
   artifact 不进入 GUI。

主要方法依据：[Deep CFR](https://proceedings.mlr.press/v97/brown19b/brown19b.pdf)、
[VR-MCCFR](https://ojs.aaai.org/index.php/AAAI/article/view/4048)、
[DREAM](https://arxiv.org/abs/2006.10410)。当前实现借鉴其 external/outcome sampling、
iteration-weighted memory 和 baseline control variate 原则，但不宣称复现论文的扑克规模
收敛结论。
