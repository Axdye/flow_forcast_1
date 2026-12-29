# 外部基线适配

统一入口为 scripts/run_calibration_baseline.py，输出可由 run_calibration.py --external 共同评分。固定 seed=11。每个模型单独运行一个进程，防止不同官方仓库的 lib/model 模块同名冲突。

## 当前覆盖

| 输出名称 | 实现来源 | 本轮适配 |
|---|---|---|
| scale_adapted | IRMVLab/SCALE 的 SpectralExchangeableQuantileNet | 12 个已观测一步残差作为输入，多步 49 分位输出，固定轮次训练，分位排序 |
| corel_adapted | andreacini/corel 的 CoRelEncoder 与 MultiQuantileDecoder | 同样的历史残差输入和分位损失，使用官方可微图学习网络，离线训练 |
| deepstuq_adapted | WeizhuQIAN/DeepSTUQ_Pytorch 的 AGCRN_UQ | 原数据包重新训练，后半训练权重平均，MC Dropout，calibration 段拟合温度 |
| spci_qrf_adapted | 本仓库实现条件分位数森林的叶节点经验 CDF | 每节点一个多输出滞后森林，固定模型、等尾区间，不重训基础预测器 |
| HopCPT | 尚未接入训练入口 | 可用下述外部分位缓存接口统一评分 |

这些是为当前多节点、多步任务实现的适配版本。SCALE/CoRel 没有复现官方全部训练调度、在线自适应或超参数搜索。DeepSTUQ 使用固定学习率 Adam 和后半轮次权重平均，没有复现官方 AWA 学习率循环。QRF 没有使用 SPCI 官方的 bootstrap ensemble、在线森林重拟合或最短区间 beta 搜索，因此不能直接标为原版 SPCI。对应正式方法的完整复现仍需进一步核对原论文协议。

每份输出记录 epoch、batch、MC 次数、seed、来源仓库、源码哈希、Git revision（如果可用）、适配说明和输入数据身份。SCALE 某些官方版本导入缺失的 low_freq_spatial.py，本入口只绕过这个未使用模块的包初始化，仍调用官方实际提供的 LowFreqIdentityBackbone。

## 安装与来源

在隔离 Python 环境安装本项目。SCALE/DeepSTUQ 可使用原项目依赖，QRF 还需要 physics extra 中的 scikit-learn。

```bash
python -m pip install -e '.[dev,physics]'
git clone https://github.com/IRMVLab/SCALE outputs/baseline-sources/SCALE
git clone https://github.com/andreacini/corel outputs/baseline-sources/corel
git clone https://github.com/WeizhuQIAN/DeepSTUQ_Pytorch outputs/baseline-sources/DeepSTUQ
```

CoRel 依赖 torch-spatiotemporal、PyG、torch-scatter、torch-sparse、einops、pandas 和 PyTorch Lightning，推荐单独环境，参照官方 conda_env.yml。应先安装目标 CPU/CUDA 对应的 PyTorch/PyG 构建。本地验证使用 PyTorch 2.2.2、tsl 0.9.5、torch-geometric 2.6.1、torch-scatter 2.1.2、torch-sparse 0.6.18、einops 0.8.1、pytorch-lightning 2.4.0、torchmetrics 1.5.2。macOS SDK 与旧 PyTorch 编译兼容问题可参照本轮 [VALIDATION.md](VALIDATION.md)，开发机优先使用匹配的预编译 PyG 包。

第三方源码不随本次提交分发，也不自动安装或修改。--source 应指向可信的官方仓库。仓库公开可访问不代表具有明确的软件再分发许可，使用时请核对各自许可证。

## 运行

以下示例在已有 R=0 运行的开发验证集上训练和评价。--run 指向包含 forecast/ 的目录，且已有预测缓存。

```bash
python scripts/run_calibration_baseline.py \
  --method scale --source outputs/baseline-sources/SCALE \
  --run runs/pems08_learned_r0 --data-root ./data_physics \
  --epochs 60 --batch 16 --device cuda:0 \
  --output outputs/baselines/pems08-scale-dev.npz

python scripts/run_calibration_baseline.py \
  --method corel --source outputs/baseline-sources/corel \
  --run runs/pems08_learned_r0 --data-root ./data_physics \
  --epochs 60 --batch 16 --device cuda:0 \
  --output outputs/baselines/pems08-corel-dev.npz

python scripts/run_calibration_baseline.py \
  --method deepstuq --source outputs/baseline-sources/DeepSTUQ \
  --run runs/pems08_learned_r0 --data-root ./data_physics \
  --epochs 60 --batch 16 --draws 20 --device cuda:0 \
  --output outputs/baselines/pems08-deepstuq-dev.npz

python scripts/run_calibration_baseline.py \
  --method spci_qrf --run runs/pems08_learned_r0 --trees 32 \
  --output outputs/baselines/pems08-qrf-dev.npz
```

把结果放入同一张表，保存每种方法的节点覆盖率。

```bash
python scripts/run_calibration.py \
  --run runs/pems08_learned_r0 \
  --external outputs/baselines/pems08-scale-dev.npz \
             outputs/baselines/pems08-corel-dev.npz \
             outputs/baselines/pems08-deepstuq-dev.npz \
             outputs/baselines/pems08-qrf-dev.npz \
  --output outputs/calibration/with-baselines-dev
```

最终测试时，生成基线缓存和共同评分两个命令都加 --test，并使用新的输出文件。此版本从相同 seed 重新拟合，训练折和超参数保持不变。

## 信息可用时间与公平性

SCALE、CoRel、QRF 从模型预测的一步残差中构建 12 步历史。在预测起点 t，只允许访问真实时间严格早于 t 的一步误差。切分之间缺失的历史残差填零。评价期间可以更新已发生的一步误差上下文，模型参数保持冻结。多步标签不会提前进入历史上下文。

这三种模型使用 fit/audit/calibration 三段标签拟合，预测开发 holdout 或独立测试集。分组方法使用相同三段中的 fit/audit 做选择、calibration 建表。DeepSTUQ 直接使用原 train 段训练，在 calibration 段拟合温度。数据包身份与主模型不同会报错。

时序特征使用数据起点计算的相对日内时间和相对七天周期，不假定具有真实日期。原模型若用了整个验证集早停，也要一并披露。

论文中建议分两层报告。内部后处理对照共享预测均值和基础尺度，研究分组效应。DeepSTUQ 等端到端模型单列，报告自身点预测质量及完整训练流程。不要据此把差异全部归因于校准方法。

## 其他方法的分位缓存

可以导入官方完整流程生成的结果，例如 HopCPT。NPZ 文件必须包含以下字段。

| 字段 | 内容 |
|---|---|
| source | 该运行 inputs(run,test) 返回的字典，JSON 字符串 |
| origins | 评估起点，必须与公共 evaluation 段逐项相同 |
| quantiles | 原始流量尺度，形状 [B,T,N,Q]，不交叉 |
| levels | 严格递增的分位水平，位于 (0,1) |
| method | 不与已有名称冲突的字符串 |
| protocol | 训练、调参与在线更新说明，JSON 字符串 |
| mean | 可选，自身点预测，形状 [B,T,N] |

数据对齐、原模型身份、任务和分位数组形状不符时立即报错。只导出单区间的方法可以只给两个分位数，程序不会为它补造完整分布。

## 第二轮离线入口

SCALE 与 DeepSTUQ 新增作者组件训练入口 scripts/run_official_calibration_baseline.py，完整源码压缩包随交付提供。Python 3.14.4 的离线安装、作者代码修正和公平比较协议见 [FOLLOWUP.md](FOLLOWUP.md)。CoRel 旧适配入口保留，本轮离线包不提供它的源码或 PyG 依赖。
