# 工作一补实验

本轮固定 seed=11，不做 Bootstrap 和显著性检验。优先使用 PEMS04、PEMS08、12 步，复用同一模型的预测缓存。24/48 步和跨基座使用相同入口。新功能不会修改模型的训练目标或覆盖已有运行目录。

## 已实现的对照

| 实验 | 报告中的名称 |
|---|---|
| 全局、仅步长、仅节点 | global / horizon / node |
| 节点与小时、节点与步长、节点与步长与小时 | node_hour / node_horizon / node_horizon_hour |
| 审计选组 | audit |
| 审计选组关闭安全回退 | audit_no_guard |
| 固定联合分组启用回退 | node_horizon_guarded |
| 验证集直接按 WIS 选组 | validation_wis |
| 原始残差校准，sigma=1 | raw_node_horizon |
| 未校准混合分布 | uncalibrated，需要保存 support |
| 基座、确定性中心、最终均值 | point 与 CSV 的 base/center/mean MAE、RMSE |

自动选组可以输出任一候选分组。先用 fit 段拟合分组幅度，在 audit 段评价均值和幅度 R²。达到最小单元样本量且幅度 R²>0 的候选中选最高者。没有可行候选时回退为 horizon。WIS 选组用相同 fit/audit 段，但不限制样本量，用来检验审计和样本门槛的独立价值。

最小样本量默认 1000，可用 --min-count 改变。局部回退沿用原稿的三个经验条件，单元样本不足 50、基础标准差中位数低于 0.05、分位数最大绝对值超过 50 时，使用对应步长的表。它们是经验规则。R² 不代表平稳性检验，程序不声称严格的保形覆盖保证。

## 时间划分

外层仍为模型数据包的 6/2/2 时间划分。将验证缓存按时间分为 fit 20%、audit 20%、calibration 40%、开发 holdout 20%，各段边界丢弃目标时间跨界的窗口。

默认只评价最后的开发 holdout，完全不读取 predictions_test.npz。加 --test 才评价外层测试集。fit/audit/calibration 三段在两种模式下完全相同，测试标签不会改变选择。

基础模型原有早停仍可能用过整个验证集。这里隔离的是后处理的拟合和选择，不能据此声称验证集对整个训练流程完全独立。开发阶段也可能已看过旧测试结果，报告时需要说明。

## 快速运行

在项目根目录安装原项目及依赖。

```bash
python -m pip install -e '.[dev,physics]'
```

从已有 R=0、seed=11 运行目录出发。--run 指向包含 forecast/ 的目录。

```bash
python scripts/run_calibration.py \
  --run runs/pems08_learned_r0 \
  --output outputs/calibration/dev
```

正式冻结设计后评价测试集。测试缓存不存在时，入口会用已有模型导出，不重新训练。

```bash
python scripts/run_calibration.py \
  --run runs/pems08_learned_r0 \
  --test --device cuda:0 \
  --output outputs/calibration/test
```

默认要求 forecast/forecast.json 中 seed=11、neighbors=0，拒绝把 R=16 结果当作 R=0 结果。候选数从训练记录读取，矩阵模式固定 K=8。

旧版原生缓存可读取，但缺少 limited/model_sha256/bundle_fingerprint 信息时会标为 full_run=false。推荐重新导出缓存，补齐模型和数据身份核对信息。

```bash
python -m sbona.cli evaluate \
  --config runs/pems08_learned_r0/config.yaml \
  --run runs/pems08_learned_r0/forecast \
  --split val --save-support --device cuda:0
```

--save-support 同时保存混合候选及其权重，用于共同分位数网格上的未校准指标。基础缓存还会新增 base、center、seed、neighbors、split、limited、model_sha256、bundle_fingerprint。support 可能较大，可仅在核心对比上开启。缺少 support 时报告明确标记未校准指标不可用，不会用高斯近似代替。

### 从头跑矩阵

以下命令默认只用验证集，不导出测试结果。已有同名完整运行会校验配置后复用，缺少的运行会从头训练。已有不完整目录会报错，避免静默覆盖。

```bash
python scripts/run_calibration.py \
  --matrix runs/calibration_matrix \
  --data-root ./data_physics \
  --datasets PEMS08 PEMS04 \
  --backbones staeformer stid graph_wavenet \
  --horizons 12 \
  --output outputs/calibration/matrix-dev \
  --device cuda:0
```

长步长使用 --horizons 24 48。方差退化压力对照使用 --dictionaries learned physics。相同矩阵加 --test 并使用新的 --output 路径即可生成测试报告。

当前从头训练入口只支持已有 PEMS04/08 数据链路。PEMS03/07 的训练适配没有在本次新增。单独 --run 可以评价已有同格式缓存，前提是五分钟采样和训练记录完整。

两批次 CPU 连通性验证可用以下命令。少量缓存不足以完成四段拆分时请增加批次数。

```bash
python scripts/run_calibration.py \
  --matrix outputs/smoke-runs --data-root ./data_physics \
  --datasets PEMS08 --backbones stid \
  --smoke-batches 2 --device cpu \
  --output outputs/calibration/smoke
```

--smoke-batches 的训练与评测结果标为 full_run=false。已有 smoke 运行不能混入默认的完整矩阵。

## 指标与文件

- report.json 保存选组、每组 R²/样本量、原模型身份、分段起止时间、逐节点覆盖率和全部指标。
- scores.csv 和多运行汇总 summary.csv 保存每种方法的 CRPS、WIS、PICP/MPIW/Winkler@50/80/90/95、节点覆盖率标准差、平均绝对覆盖偏差、最差 10% 节点覆盖率和点预测 MAE/RMSE。
- audit_table.npz 保存实际选中的校准表、回退表、分位数网格和源身份，可直接加载部署。
- 不输出 p 值、显著性星号或多种子均值。

49 点网格明确含 .025/.975、.05/.95、.10/.90、.25/.75 和 .5。CRPS 是同一网格上的加权 pinball 积分近似，使用中点分割的积分权重，尾部质量合并至两端网格点。WIS 使用 50/80/90% 区间和中位数，除以 3.5。95% 区间直接使用 .025/.975 两端。

这些 CRPS 数值不能直接与旧版未知网格积分或原始离散混合精确 CRPS 混表。程序会在 report.json 输出网格。外部方法若只提供一个区间，只计算共同支持的指标，缺少完整网格时不填 CRPS，缺少 50/80/90% 与中位数时不填 WIS。

节点覆盖率汇总该节点所有有效步长和样本。Worst-10% 取每个方法自身覆盖最差的 ceil(N/10) 个有效节点。这反映传感器编号上的经验分组覆盖，不能等同于给定完整历史 X 的条件覆盖。

## 外部基线

新增适配入口见 [BASELINES.md](BASELINES.md)。代码提供 SCALE、CoRel、DeepSTUQ 官方模型组件的 PEMS 适配和冻结 QRF 滞后基线。适配协议明确记录在输出内，论文应使用适配版本名称。HopCPT 的官方训练管线尚未接入。

## 部署计时

用同一批历史输入分别测原前向、前向加校准、纯查表。GPU 上用 CUDA Event，CPU 上用 perf_counter。原模型完整前向包含基座、中心、描述符、系数头和解析矩。

```bash
python scripts/profile_calibration.py \
  --run runs/pems08_learned_r0 \
  --table outputs/calibration/dev/pems08_learned_r0/audit_table.npz \
  --data-root ./data_physics --batch-size 1 \
  --device cuda:0 --warmup 20 --iterations 100 \
  --output outputs/calibration/profile-b1.json
```

表来源于 --test 报告时，计时命令也加 --test。它只核对同一运行和协议，不使用未来标签构建在线输出。正式时延比较需固定硬件、batch、预热和精度，避免同时运行训练任务。此入口尚不计外部基线时延。

## 验证

```bash
python -m pytest tests/calibration tests/physics/test_forecast_pipeline.py tests/physics/test_full_cli.py -q
```

测试覆盖独立数值公式、分块一致性、非交叉、缺失值、自动选组、时间隔离、缓存身份、部署一致性。全项目测试命令为 python -m pytest -q。

## 正式实验报告归档

[2026-12-29 用户提供的完整报告](RESULTS_20261229.md)与[结果复核及论文调整建议](ANALYSIS_20261229.md)已归档。前者保留原文，后者区分表内支持的结论与尚需核实的主张。

[第二轮离线核查、护栏公平对比、绘图与离线依赖包](FOLLOWUP.md)覆盖后续实验。
