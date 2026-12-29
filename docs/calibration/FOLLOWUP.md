# 第二轮校准补实验与离线包

本轮固定 seed=11，不做 Bootstrap。代码读取已有原始流量尺度的预测缓存，正式结果由开发机运行产生。本地只完成 CPU 小样本验证。官方基线优先 SCALE 和 DeepSTUQ，不加入 CoRel 及 PyG 的编译依赖。

**安装与上传**

GitHub 交付分支为 `codex/calibration-followup-offline-py314`。可直接下载[该分支 ZIP](https://github.com/Axdye/flow_forcast_1/archive/refs/heads/codex/calibration-followup-offline-py314.zip)，解压后进入含 `pyproject.toml` 的目录，执行：

```bash
python scripts/install_calibration_offline.py
```

该分支已经将 `offline/wheels/` 的 19 个额外依赖 wheel 纳入 Git，两个官方源码压缩包也在仓库内。下载 ZIP 即包含所需文件，不需要额外下载交付 tar.gz；下述 tar.gz 是另一种等价交付方式。基础环境与目标平台要求相同。

交付包为 deliveries/flow_forcast_calibration_followup_linux314.tar.gz，附有 SHA256 校验文件。包内包括本分支代码、两个完整的官方源码压缩包、锁定版本的额外依赖 wheel、绘图脚本和本说明。目标为 Linux x86_64、CPython 3.14.4（cp314，非自由线程构建），glibc 至少 2.28。

PyTorch、NumPy、SciPy、PyYAML 使用现有环境。安装器检查基础依赖版本，额外 wheel 的版本约束与依赖闭包已经核对。NumPy 需 >=2.0，SciPy 需 >=1.12。离线包包含 setuptools/wheel，项目安装过程不访问网络。

```bash
tar -xzf flow_forcast_calibration_followup_linux314.tar.gz
cd calibration-followup
python scripts/install_calibration_offline.py
```

所有安装包使用 SHA256 验证，源码解包到 .baseline_sources/scale 和 .baseline_sources/deepstuq，不需要 git、git clone 或在线 pip。上游源码保留原有文件和许可说明，来源与提交版本见 third_party/calibration_archives/sources.lock.json。

如果使用已迁移的 flow_forcast_calib 项目，请先保留该项目的数据加载与数值兼容修正。本包的离线脚本依赖已有接口 inputs(run,test) 和原生 mean/variance/target/valid/origins 缓存。当前基础代码与开发机未提供的迁移版本不能视为逐文件一致。可在新目录执行本包、用绝对路径指向原运行目录。若 bundle 身份或 schema 不兼容，应继续使用迁移项目中已核对的数据加载桥，不得跳过身份核对。

**第一档实验的一键入口**

以下命令扫描所有包含 forecast/forecast.json 的原运行目录，分别处理开发 holdout 与测试集。输入与输出目录分开，输出应使用新路径。--reference-all 会在 physics 的全部非空单元上用 Python 标量算法复算，可能耗时较长。省略该参数则只复算宽度或 WIS 贡献最大的单元。

```bash
python scripts/run_calibration_followup.py \
  --matrix-root /path/to/flow_forcast_calib/runs/matrix \
  --output outputs/followup-all \
  --reference-all \
  --source-csv /path/to/outputs/calibration/matrix/dev-summary.csv \
               /path/to/outputs/calibration/matrix/test-summary.csv
```

也可以只指定一两个运行。

```bash
python scripts/run_calibration_followup.py \
  --run /path/to/runs/PEMS08_staeformer_T12_physics_K8_R0_s11 \
        /path/to/runs/PEMS04_staeformer_T12_physics_K8_R0_s11 \
  --segments dev test --reference-all --top 12 \
  --output outputs/followup-physics
```

输入必须是 R=0、seed=11。默认仅对 physics 做异常核查，--forensics all 可核查所有字典，--forensics none 可跳过这一步。fit/audit/calibration 的时间边界与上一轮相同，不改变选组协议。

每个运行、每个评价段输出如下文件。

| 文件 | 用途 |
|---|---|
| report.json / scores.csv / audit_table.npz | 新增护栏公平对照后的全部结果和校准表 |
| cell_contributions.csv | 所有节点与步长的宽度/WIS/CRPS 贡献、有效计数与护栏触发标志 |
| top_cells.csv | 按宽度或 WIS 贡献选出的异常单元、校准/评价 sigma 分布和极端分位数 |
| independent_reference.csv | Python sorted、标量插值和 math.fsum 独立复算结果及误差检查 |
| forensics.json | 总体分数、few/tiny_scale/extreme/并集计数和复核状态 |
| node_picp90.csv | 逐节点 PICP90，可画 ECDF、箱线图或节点散点 |
| daily_picp90_width.csv | 按相对目标日统计的覆盖率与宽度 |
| min_count_sensitivity.csv | 50/200/500/1000/2000/5000 的选择与指标 |

异常单元的 node_index 从 0 开始，horizon_step 从 1 开始。sigma 统计只包含该单元有效标签。贡献是对总体均值的加和贡献，有效计数不相同时也保持正确权重。三项护栏会重叠，合计次数不能直接相加。

独立复算用 Python 排序和标量分位数插值，不调用生产 grouped_quantiles 或 score。默认比较允许 float32 分位表与 float64 参考的差异，相对误差阈值 1e-5、累计分数绝对误差阈值 1e-4。检查失败会保留明细并抛错。它能定位数值差异，尺度退化漂移的解释仍应结合 cal/eval 的 sigma 分布和大分位值。

**护栏与选组的公平比较**

原有 audit、audit_no_guard、validation_wis 保留，新增三行。

| 方法 | 选择候选时 | 最终输出时 |
|---|---|---|
| validation_wis_post_guard | 候选不加护栏，按 WIS 选择 | 给原选择追加护栏 |
| validation_wis_guarded | 每个候选都先加同一护栏，再按 WIS 选择 | 使用有护栏的已选候选 |
| validation_wis_guarded_no_guard | 沿用有护栏候选评估得到的选择 | 关闭最终输出护栏 |

核心公平对比为 audit 与 validation_wis_guarded，两者最终都启用同一护栏。固定选择下的护栏开关分别看 audit/audit_no_guard，以及 validation_wis_guarded/validation_wis_guarded_no_guard。

这里仍没有把 R² 解释为平稳性检验，也不声称存在严格覆盖保证。若两种选择仍然完全一致，应据实保留结果。

**全精度原始 CSV**

程序复制原始数值字符串，并使用 Decimal 计算改善百分比，避免先转为二进制 float 再舍入。文件为 full_precision_source.csv 和 relative_improvements_full_precision.csv。

只做原始表格提取时，无需任何预测缓存。

```bash
python scripts/run_calibration_followup.py --csv-only \
  --source-csv /path/to/dev-summary.csv /path/to/test-summary.csv \
  --output outputs/full-precision
```

若不提供 --source-csv，默认从本次重新评分的 summary.csv 计算。字段名使用本仓库原生格式，如 crps、wis、mpiw90、winkler90、node_gap90。脚本会拒绝同一文件、同一配置中重复的方法行。

**三张核心图**

每个 run/segment 目录都有三类可直接绘图的 CSV。

```bash
python scripts/plot_calibration_data.py \
  --input outputs/followup-all/PEMS08_staeformer_T12_learned_K8_R0_s11/dev \
  --output outputs/figures/pems08-learned-dev
```

输出逐节点覆盖 ECDF、每日覆盖与宽度曲线、min_count 敏感性图，均有 PNG 与 PDF。test 目录同理。也可以把 --input 指向上一级运行目录，自动合并 dev/test，在同一张日曲线里用虚线和实线区分两个时段。日轴为 floor((origin+horizon_index)/288)，没有真实日期时只标相对天。每日计数包含多个预测起点和步长对同一观测时刻的预测，不应解释为独立观测数。

阈值扫描由预先给定的六个值构成。每个阈值只根据 fit/audit 选择方案，dev/test 用于描述表现。不能在测试曲线里挑最优阈值后再作为无偏测试结论。结果若平坦，也不能据此声称 1000 是唯一最优阈值。

现有完整 Markdown 能直接画 CRPS/WIS/MPIW、整体覆盖和节点覆盖汇总图。本包已保存两张汇总图于 docs/calibration/figures/report-20261229/，图注明确标为四舍五入的报告值。它不包含逐节点、逐天数据，不能恢复这些分布。

**QRF 与查表的同机计时**

QRF 的旧 NPZ 只有预测结果，没有可计时的模型。首次命令用相同缓存和固定 seed 训练 CPU 森林一次，保存 qrf_model.pkl；这部分拟合不计入在线时延。后续可用 --qrf-checkpoint 指向可信的本脚本模型文件复用，加载时会核对源运行及树数。

```bash
python scripts/profile_calibration_paired.py \
  --run /path/to/runs/PEMS08_staeformer_T12_learned_K8_R0_s11 \
  --table outputs/followup-all/PEMS08_staeformer_T12_learned_K8_R0_s11/dev/audit_table.npz \
  --data-root /path/to/data_physics --device cuda:0 \
  --qrf --trees 32 --batch-size 1 \
  --rounds 5 --iterations 100 --warmup 30 \
  --output outputs/followup-timing
```

两组计时分别解释。

- pipeline_raw_timings.csv 在同一设备上交替测原模型前向与前向加校准，每轮采用 AB/BA 顺序。
- cpu_postprocess_raw_timings.csv 在同一 CPU 上测 QRF 和 NumPy 查表，二者使用同一 mean、sigma、节点、步长和已准备的历史上下文，均返回 49 分位。该比较排除共享神经前向和上下文准备，包含各自的分位数构建及反变换。
- timings.json 保存每轮与合并 p50/p95、均值和原始计时说明，不输出显著性检验。

--qrf-only 只做 CPU 后处理比较，不加载神经权重，也不需要 --data-root。--test 表示使用 test 来源的校准表。CPU 后处理比值不能与 GPU 纯查表时延混算。

**两个官方模型基线**

上传包内已有完整源码压缩包。以下入口使用作者组件和统一的 PEMS 划分，输出方法名明确注明 PEMS 协议移植，不能称作原论文所有设置的逐项复现。

SCALE 调用作者的 SpectralExchangeablescale.fit 和 predict_residual_quantiles，保留其网络、pinball 加交叉惩罚、AdamW、调度器和早停。fit 段训练、audit 段早停，calibration 与评价标签不进入训练。作者训练器不接收 mask，因此不完整样本会被过滤并记录。训练器的硬编码 seed 改为 11，并绕过未使用但缺失的模块导入。

DeepSTUQ 使用作者 AGCRN_UQ、其组合损失、初始化和 Adam，采用 audit 早停，然后调用作者 awa_train_combined。该函数存在未定义 model、未使用已搬到设备的输入和 .cuda() 写死三处问题。本入口仅修正这些名称/设备问题，逐条记录到 protocol.json。温度只在 calibration 段拟合。输入归一化和时间切分适配本项目，源码 main.py 的未定义变量和硬编码数据路径不直接使用。

```bash
python scripts/run_official_calibration_baseline.py \
  --method scale \
  --run /path/to/runs/PEMS08_staeformer_T12_learned_K8_R0_s11 \
  --data-root /path/to/data_physics --device cuda:0 \
  --output outputs/official-scale-dev

python scripts/run_official_calibration_baseline.py \
  --method deepstuq \
  --run /path/to/runs/PEMS08_staeformer_T12_learned_K8_R0_s11 \
  --data-root /path/to/data_physics --device cuda:0 \
  --output outputs/official-deepstuq-dev
```

SCALE 默认至多 250 轮，DeepSTUQ 预训练至多 100 轮、AWA 20 轮、MC 20 次。可显式改 --epochs、--batch、--awa-epochs、--draws。先跑 dev，再冻结设置。最终 test 命令增加 --test 并使用新输出目录，重新拟合的选择段和种子保持相同，测试标签不参与模型选择。

```bash
python scripts/run_calibration.py \
  --run /path/to/runs/PEMS08_staeformer_T12_learned_K8_R0_s11 \
  --external outputs/official-scale-dev/baseline.npz \
             outputs/official-deepstuq-dev/baseline.npz \
  --output outputs/official-comparison-dev
```

所有来源版本、代码修正、训练轮次和移植说明保存在 protocol.json。正式论文应保留该说明。SCALE 是共享基座的后处理模型，DeepSTUQ 是独立端到端模型，应在表格或正文中解释点预测器差异。

**本地验证与范围**

新增代码已通过 CPU 数值和协议测试。现有两批次 PEMS08 缓存已验证 followup 的 dev/test、独立参考、图表导出、QRF/查表和交替计时。两个作者组件入口都完成一轮 CPU 小样本训练和推理，DeepSTUQ 另完成两轮 AWA。没有在本地运行报告中的 8 个完整配置，也没有实际执行 Linux Python 3.14 wheel 中的二进制库。交付包对 wheel 的版本、依赖闭包、完整性和目标标签作了检查。

```bash
python -m pytest tests/calibration -q
```

如果现有环境的 NumPy 大数组错误仍然存在，先运行异常单元独立复算。新工具不会把匹配失败的结果静默认定为真实尺度漂移。
