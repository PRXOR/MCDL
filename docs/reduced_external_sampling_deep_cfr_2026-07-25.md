# Reduced external-sampling 与 Deep CFR 研究记录

日期：2026-07-23 至 2026-07-25

## 1. 本阶段回答的问题

此前 full-tree H-CF-02 已证明：95K 参数网络能够从当前策略的 action-level
counterfactual regret 出发，在 720 信息集的精确横向移动子博弈上得到稳定的低可利用度策略。
但完整遍历树和每轮全量监督都不能迁移到 full board。本阶段依次验证三个更严格的问题：

1. external sampling 产生的稀疏 regret 是否对精确 full-tree regret 无可检测偏差；
2. 同一估计器在策略不断变化时，能否驱动 tabular linear CFR 收敛；
3. 加入每轮重置的神经函数逼近和平均策略蒸馏后，是否仍能稳定通过精确 exploitability 门禁。

所有训练只使用当轮 external-sampling traversal，没有读取最终 CFR 策略标签。精确树只用于
受控 benchmark 的误差审计和最终评估。

## 2. 实现合同

### 2.1 Regret traversal

`ReducedJunqiTree.sample_external_regrets()` 对每个 traverser 单独运行：

- chance root 按真实概率采样；
- 非 traverser 动作按当前策略采样；
- traverser 节点枚举全部合法动作；
- 返回当前玩家效用约定下的稀疏 instantaneous regret；
- 同时保留沿途每一次对手信息集访问，供 average-policy memory 使用。

chance 和对手分支的采样频率已经提供 counterfactual reach，因此不再重复做 importance
correction。固定策略审计把未访问的信息集视为该次 traversal 的零贡献，并始终除以总 traversal
数，而不是只除以访问信息集的次数。

### 2.2 Unbounded sufficient-statistic replay

`SampledLinearCFRMemory` 保存每个信息集的加权和、权重与访问次数。对平方损失而言，按信息集
训练加权均值与重放全部历史样本严格等价；在 reduced benchmark 上因此不需要引入 reservoir
抽样误差。advantage 样本按 CFR iteration `t` 加权。平均策略样本按
`max(t - delay, 0) * visit_multiplicity` 加权，其中访问频率估计行动玩家自己的 realization
reach。

新增测试显式验证了两轮不同策略、不同访问次数下的线性加权结果，不再只检查均匀策略。

### 2.3 Neural update and deployment

- player0/player1 使用独立 advantage 网络，避免不对称位置间的梯度互扰；
- 每个 CFR iteration 都重新初始化网络和 Adam；
- regret 先乘 chance support 16，再按玩家 RMS 做一个正比例缩放；
- 所有预测 regret 非正时使用 `argmax` 选择最大值动作；
- delayed average 从 iteration 26 开始；
- 最终用独立策略网络拟合 average-policy memory。

这遵循 [Deep CFR](https://proceedings.mlr.press/v97/brown19b/brown19b.pdf) 的 external sampling、
线性加权记忆和每轮重训原则。单独蒸馏 average policy 会引入第二层近似误差，
[Single Deep CFR](https://arxiv.org/abs/1901.07621) 通过保留历史 advantage 网络避免该误差；本项目
暂时保留策略蒸馏以兼容现有 GUI/评测接口，但必须同时报告蒸馏前后的精确 exploitability。

## 3. H-ES-01：严格中途全覆盖门槛失败

H-ES-01 预注册要求两个玩家在 10k 和 50k 都达到 100% 信息集覆盖。结果如下：

| Seed | 10k coverage P0/P1 | 50k coverage P0/P1 | Final RMSE P0/P1 | Gate |
|---:|---:|---:|---:|---|
| 6150 | 100% / 100% | 100% / 100% | 2.79e-4 / 9.55e-5 | pass |
| 6160 | 100% / 100% | 100% / 100% | 3.19e-4 / 8.86e-5 | pass |
| 6170 | 100% / 99.79% | 100% / 100% | 2.68e-4 / 1.00e-4 | fail |

6170 在 10k 时只漏掉 player1 的 1/480 信息集；到 50k 已全覆盖，所有 RMSE decay、最终误差、
最大 z-score 和 profile utility 门槛都通过。尽管这不是偏差证据，冻结规则不能事后修改，故
H-ES-01 必须永久记录为 `FAILED 2/3`。

## 4. H-ES-02：统计覆盖协议通过

H-ES-02 使用全新种子，只把 10k 的全或无门槛改为 coverage >=99.5%，最终 50k 仍要求
100%；其余误差门槛完全不变。

| Seed | 10k coverage P0/P1 | Final RMSE P0/P1 | Final max error P0/P1 | Final max z P0/P1 | Gate |
|---:|---:|---:|---:|---:|---|
| 6210 | 100% / 100% | 2.92e-4 / 9.42e-5 | 0.001782 / 0.001485 | 2.43 / 2.81 | pass |
| 6220 | 100% / 100% | 3.15e-4 / 8.28e-5 | 0.002330 / 0.001026 | 2.50 / 2.28 | pass |
| 6230 | 100% / 100% | 3.76e-4 / 9.26e-5 | 0.002976 / 0.001140 | 3.30 / 3.80 | pass |

三种子全部通过，平均最终 RMSE 为 player0 `3.28e-4`、player1 `8.99e-5`。三个预算点的
profile utility 全部位于 3 个标准误内。结论是：在该精确博弈与审计动作族上，没有检测到
external-sampling regret estimator 的系统偏差。

## 5. 动态 tabular control

固定策略无偏不等于动态优化一定正确，因此 seed5995 额外运行 100 轮 sampled linear CFR，
每轮每玩家 `K=100`，delay=25：

| Endpoint | Exploitability | Draw |
|---|---:|---:|
| Sampled tabular current | 0.0 | 25.00% |
| Sampled tabular average | 8.41e-5 | 24.98% |
| Full-tree CFR+，同为 100 轮 | 1.09e-4 | 24.98% |

这把“采样公式正确”和“神经网络是否拟合成功”分离开来：动态 sampled optimizer 本身达到与
full-tree CFR+ 同量级的结果。

## 6. Sampled Neural CFR development

seed5996 使用 `K=100`、每轮每玩家 250 个 SGD steps、100 轮和 1,500 步策略蒸馏：

| Object | Exploitability | Draw |
|---|---:|---:|
| Sampled memory regret matching | 0.0 | 25.00% |
| Delayed memory average | 0.000728 | 24.88% |
| Deployed policy | 0.000852 | 24.87% |
| Final advantage-network current | 0.062500 | 25.00% |

weighted policy KL 为 `0.000168`，但 unweighted KL 为 `0.1084`。末轮 current 恰好是一次坏拟合，
而线性平均与部署模型均接近均衡；这复现了 H-CF-02 的核心经验：每轮独立近似错误可以被时间
平均吸收，最后一个 current 不是部署对象。低 reach 信息集仍有明显非加权误差，full-board 迁移
必须继续报告 off-policy coverage，而不能只看 weighted KL。

## 7. H-SCF-01 正式协议

正式设置将 traversal budget 提高到 `K=256`，其余保持 development 固定。封存种子为
6240/6250/6260，逐种子要求：memory 与 deployed exploitability <=0.01、draw <30%、weighted
policy KL <=0.01、sampled tabular memory <=0.005、蒸馏前后绝对差 <=0.005。最终 current 只作
诊断，不设门槛。

| Seed | Memory exploit. | Deployed exploit. | Final current | Draw | Weighted KL | Gate |
|---:|---:|---:|---:|---:|---:|---|
| 6240 | 0.000000 | 0.000183 | 0.055374 | 24.99% | 0.000250 | pass |
| 6250 | 0.000000 | 0.000108 | 0.000000 | 24.99% | 0.000158 | pass |
| 6260 | 0.000504 | 0.000614 | 0.031250 | 24.91% | 0.000133 | pass |

家族正式 `3/3 PASS`。三种子平均 memory/deployed exploitability 为 `0.000168/0.000301`，
平均运行时间约 612 秒。所有 sampled-memory regret-matching endpoint 都是 `0.0`，部署增量最大
仅 `0.000183`。

6260 是最有信息量的种子：memory average 在 iteration50 曾达到 `0.01116`，随后依次降至
iteration60 `0.00805`、iteration70 `0.00143`、iteration100 `0.000504`。这说明有限
average-policy visits 会产生可见 Monte Carlo 波动，但继续按冻结预算累积样本可以收敛；若做
checkpoint picking 反而会破坏该结论。三个种子也都出现过坏 current，而平均策略没有同步退化。

## 8. 与旧 full-board external 路线的边界

本结果没有推翻旧 H-EXT/H-SYNC 的失败。旧 full-board 标签依赖 sampled hidden belief roots、
启发式 leaf value 和候选动作截断；这些随机变量不完全包含在公开 observation 中，确定性网络会
面对不可约条件噪声。reduced exact benchmark 没有该混淆，因此只证明采样优化器与函数逼近流程
可工作，不证明现有 full-board leaf target 已可靠。

迁移顺序仍应是：

1. 从真实 reachable self-play public beliefs 构造 traversal；
2. 用终局回报与 solver consistency 学习 range/public-belief value；
3. recovered/oracle search 只作为 action proposal 与强对手，不作为唯一 value teacher；
4. full-board 使用有界 reservoir，而不是当前 reduced game 的无限充分统计；
5. 保留每轮 fresh retraining、独立玩家 advantage memory、平均策略审计和不少于 100 局的正式评测。

## 9. 产物

- traversal 与 exact oracle：`junqi/game/reduced_benchmark.py`
- memory 与 tabular control：`junqi/train/reduced_neural_cfr.py`
- sampled Neural CFR：`scripts/train_reduced_sampled_neural_cfr.py`
- estimator audit：`scripts/analyze_reduced_external_sampling.py`
- 自动门禁：`scripts/summarize_reduced_external_sampling.py`、
  `scripts/summarize_reduced_sampled_neural_cfr.py`
- 协议：`runs/reduced_external_sampling_hes01_protocol.md`、
  `runs/reduced_external_sampling_hes02_protocol.md`、
  `runs/reduced_sampled_neural_cfr_hscf01_protocol.md`
- 机器汇总：`runs/reduced_external_sampling_hes01_summary.json`、
  `runs/reduced_external_sampling_hes02_summary.json`、
  `runs/reduced_sampled_neural_cfr_hscf01_summary.json`、
  `runs/reduced_sampled_cfr_2026-07-25_summary.json`

本轮完整回归：`334 passed, 2 warnings`。两条 warning 均来自 protobuf 对未来 Python 3.14 的
弃用提示；当前环境为 Python 3.12，不影响训练和评测。
