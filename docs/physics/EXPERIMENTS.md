# 实验入口与最小矩阵

所有设置从固定源 bundle 开始，同一数据、输入、seed、中心和预算下比较。正式阶段使用 PEMS08/04、seed11/22/33；主 Backbone STAEformer/STID/Graph WaveNet。先做 PEMS08/STAEformer/seed11 的验证实验。

## 前期判断

1. 比较 Base 和高维 q/o/v 中心；可将 config 的 center.channels 改为 [flow] 做输入对照。
2. `analyze-residuals`：PCA 维度4/8/16/32/64，训练拟合、验证重构。
3. 比较固定/训练后物理字典、同维 random/PCA/自由模板；M=8/16/32/64。
4. manual / residual 聚类拟合 / physics 引导聚类拟合；固定算子、参数边界和训练预算。C=8/16/32 与 M 分开。
5. 历史系数 mean/linear/MLP probe，报告中心/连续投影/部署误差。表达不足先改字典，投影好但预测差先诊断，不直接把 Oracle 当收益。

## 主对照和消融

一键参数示例（每条需加相同 data-root/output/device；不同设置使用独立 output）：

| 问题 | 参数 |
|---|---|
| 完整物理检索多未来 | 默认参数 |
| 同输入单点 Adapt | `--candidates 1 --energy-weight 0` |
| 无检索 | `--neighbors 0` |
| 非物理 learned-only | `--dictionary learned` |
| 物理+自由互补 | `--dictionary hybrid` |
| 固定随机方向 | `--dictionary random` |
| PCA方向 | `--dictionary pca` |
| 静态残差原型 | `--dictionary cluster` |
| 手工物理初值 | `--initialization manual` |
| 残差引导初值 | `--initialization residual` |
| 固定物理字典 | `--initialization manual --dictionary-epochs 0` |
| 点损失单独 | `--energy-weight 0` |
| 分布损失单独 | `--point-weight 0` |
| 固定混合权重 | `--uniform-weights` |
| 锚点对照 | `--anchors sobol` 或 `--anchors random` |
| K曲线 | `--candidates 1/2/4/8/16`，分别重训；不是单模型前缀 Oracle |
| M曲线 | `--atoms 8/16/32/64` |
| 检索量 | `--neighbors 0/4/16/32` |

物理/learned × 有/无检索的2×2先做，确认哪部分有贡献。相同中心的阶段复用命令见 RUNS；不要用独立训练中心的微小差异归因字典模块。K=1 与 K>1 的头参数量并不严格相等；用 `--hidden`（分阶段 train-forecast）调整单点容量并记录参数量，另做计算预算匹配。

检索可解释性/反证可通过 Python API 在训练库上操作：打乱 memory.coefficients（固定 seed）、随机合法邻居、直接迁移邻居系数均值；更改 memory 后需要重新保存工件并训练对应 Adapt，不能替换已有模型的 bank 假装同一实验。CLI 默认保持严格因果 top-R 距离检索。

图/机制消融通过 dynamics.manual_dynamics 的 families、字典 DynamicsConfig 原子列表以及 PhysicalGraphContext 的 P_down/P_up/P_ctx 进行，必须在重新构建字典/工件前完成。记录删掉机制后的实际 M；同维对照需补齐其他族而非仅删除参数。使用 `--regions 2/4` 比较区域字典与同维全局字典；atoms 是区域展开后的总 M，需整除 regions。区域 learned 对照使用相同 regions，其模板训练保持区域支持。默认不区域化。

## 衡量什么

- 点预测：raw MAE/RMSE/MAPE，各 horizon 和负预测/包络违反率。
- 分布：加权 CRPS、RMS轨迹 ES、固定坐标对采样 VS、WIS、50/80/90% coverage 与宽度。采样 VS 坐标规则固定。
- 多未来：候选熵、有效支持点、混合方差、Oracle 赢家使用、固定模型前缀 Oracle@K（仅诊断）。不同 K 重训后的部署质量另比较。
- 表达：连续投影和字典秩/条件数/活动原子。秩与条件数来自未正则化活动 Gram，条件数上限1e30；同时看活动列和重构曲线。
- 成本：相同模型/权重显式候选均值与解析均值；误差目标相对 L2≤1e−5，同时报告绝对差。GPU按batch1/64测速，预热后记录p50/p95、显存。检索也计入。

## 汇总与显著性

```bash
python scripts/summarize_experiments.py --root ./runs --output ./summary.csv --split val
```

汇总器排除 scientific=false，按数据集、Backbone、M/K/R、字典与初始化、损失、锚点及权重协议分组，报告逐seed值和均值/样本标准差。它不把不同设定当成重复试验，也不把 val/test 混在一起。

需要配对时间块统计时，对已保存 predictions_*.npz 按 origins 对齐，计算每原点误差，使用 `evaluation.statistics.paired_moving_block_bootstrap`；块长至少覆盖预测重叠，并检查日尺度敏感性。节点×时间点不作为独立重复；bootstrap 不能替代至少3个训练seed。

预期只是假设：物理方向可能更稳、检索可能只帮助状态转换、多未来可能只提升概率评分。若只有 Oracle 改善而部署和概率指标不改善，应报告多未来未证实有效；不预填任何正结果。

静态簇原型的每个簇对应一列：一键脚本按总 M/区域数设置其 C；物理路线的 C 与 M 独立。
