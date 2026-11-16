# 开发机运行说明

## 1. 安装与验证

在仓库根目录，Python 3.11，PyTorch ≥2.2。先按开发机 CUDA 版本安装 PyTorch，再执行：

```bash
pip install -e '.[dev,physics]'
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
python -m ruff check src tests scripts/run_experiment.py scripts/summarize_experiments.py
python -m unittest discover -s scripts/physics_data_v1 -p 'test_rebuild_pems_data.py' -v
```

通用历史原始数据 golden 测试需要额外旧数据，因此可能跳过；新物理链路测试自行构造原始 q/o/v bundle，不需要下载。

## 2. 重建原始数据

```bash
python scripts/physics_data_v1/rebuild_pems_data.py \
  --datasets PEMS08 PEMS04 --out-root ./data_physics --fetch
python scripts/physics_data_v1/rebuild_pems_data.py \
  --out-root ./data_physics --verify-only
```

固定下载来源、字节数、SHA256、节点顺序、train/val/test 和训练统计。默认生成 L12/T12、24、48 的窗口。已有 bundle 设置不同会报错；使用新目录重建。只有相对日相位，不启用未认证 weekday。

旧实验只复用代码，不用旧权重、scaler、残差、系数或 memory。

## 3. 先跑 smoke

```bash
python scripts/run_experiment.py \
  --data-root ./data_physics --output ./runs/smoke \
  --smoke-batches 2 --clusters 2 --skip-diagnostics --device cuda:0
```

这会完成 Base→中心→残差→字典初始化/训练→系数 probe→memory→多未来训练→验证→测速。smoke 报告固定标成 `scientific=false`。先确认所有工件和输出可读取，再跑全量。

## 4. 全量实验

```bash
python scripts/run_experiment.py \
  --data-root ./data_physics --output ./runs/pems08_stae_s11 \
  --dataset PEMS08 --backbone staeformer --seed 11 --device cuda:0
```

默认 L=T=12、M=16、C=16、K=8、R=16；共享训练参数 batch32、eval64、lr1e−3、epochs60、patience10。字典初始化拟合和后续全局训练分别20轮。它们是首版默认值，不是已验证最佳参数。默认先评估 val；协议锁定后加 `--evaluate-test`，或对已冻结模型单独执行 test 评估。

输出目录必须为空。每种设置单独目录。首轮只用 seed11 和验证集；正式确认至少11/22/33，并跑 PEMS04。支持9个已注册 Backbone，主推荐 STAEformer/STID/Graph WaveNet；其余架构的上游差异见 `third_party/`，不能只因接口通过就声称逐数值官方复现。

先不要同时扫描全部超参数。具体最小矩阵见 [EXPERIMENTS](EXPERIMENTS.md)。一键脚本每次重新训练 Base/中心；要共享同一中心做字典或多未来消融，使用下面的分阶段命令。

## 5. 分阶段命令

设 C 为本次 `config.yaml`；B/Z 为本次 Base/中心 `checkpoint_best.pt`；TR/VA 为导出的 train/val 缓存。

```bash
sbona train-base --config "$C" --run-id default --device cuda:0
sbona train-center --config "$C" --base-checkpoint "$B" --run-id default --device cuda:0
sbona export-residuals --config "$C" --base-checkpoint "$B" \
  --center-checkpoint "$Z" --residual-id default --device cuda:0
sbona analyze-residuals --train-dir "$TR" --val-dir "$VA" --output ./analysis
sbona init-dictionary --config "$C" --train-dir "$TR" --val-dir "$VA" \
  --kind physics --initialization physics --atoms 16 --clusters 16 --output ./dict_init --device cuda:0
sbona fit-dictionary --config "$C" --dictionary ./dict_init --train-dir "$TR" \
  --val-dir "$VA" --output ./dict --device cuda:0
sbona project-residuals --config "$C" --dictionary ./dict --residuals "$VA" --output ./projection --device cuda:0
sbona train-coefficients --config "$C" --dictionary ./dict --train-dir "$TR" \
  --val-dir "$VA" --predictor mlp --output ./probe --device cuda:0
sbona build-memory --config "$C" --dictionary ./dict --train-dir "$TR" --output ./memory --device cuda:0
sbona train-forecast --config "$C" --base-checkpoint "$B" --center-checkpoint "$Z" \
  --dictionary ./dict --memory ./memory --train-dir "$TR" --val-dir "$VA" \
  --output ./forecast --device cuda:0
sbona evaluate --config "$C" --run ./forecast --split val --save-predictions --device cuda:0
sbona evaluate --config "$C" --run ./forecast --split test --save-predictions --device cuda:0
sbona profile --config "$C" --run ./forecast --batch-size 1 --device cuda:0
```

字典初始化可用 manual/residual/physics；kind 可用 physics/random/pca/cluster。`cluster` 是静态原型对照，物理参数拟合使用 `kind=physics + initialization=physics/residual`。学习模板和 hybrid 的一键入口见实验文档。

Base、中心和多未来训练支持 `--resume <checkpoint_latest.pt>`。恢复时保持相同配置、数据和输出目录；多未来用 `--max-epochs` 扩展总轮数。smoke 不能转为正式训练工件。字典变更后须重建系数/memory；中心变更后须重新导出残差及所有后续工件。

## 6. 仅给历史的预测

准备 NPZ，只包含 `traffic_raw: [B,12,N,3]` 和 `origins: [B]`；节点顺序同 bundle，通道依次 flow/occupancy/speed。原点 t 是第一个预测时间步，提供的最后一步为 t−1。单位与原始数据一致，NaN 按训练统计填补并 mask；0 不直接视为缺失。原点可以超过原 bundle 末尾。

```bash
sbona predict --config ./runs/pems08_stae_s11/config.yaml \
  --run ./runs/pems08_stae_s11/forecast --history ./history.npz \
  --output ./prediction.npz --device cuda:0
```

输出 mean、variance、coefficients、weights、origins，不要求未来真实值。Python 接口见 `forecast.input_from_history` 和 `TrafficForecaster.forward`。方差是离散候选混合的方差，尚未做额外 conformal 校准。

## 7. 检查结果

- `projection/projection.json`：中心与连续 Oracle 投影，判断表示容量。
- `coefficient_probe/coefficients.json`：中心/Oracle/历史预测三列。
- `dictionary*/dictionary.json` 与 `initialization.json`：η、簇拟合、来源和活动机制。
- `forecast/forecast.json`：训练曲线、验证选择、模型和数据身份。
- `forecast/metrics_val.json`：MAE/RMSE、CRPS/ES/VS/WIS、coverage/width、候选熵/方差及 Oracle 前缀曲线。
- `forecast/profile.json`：解析与显式均值误差、包括检索在内的端到端时延；CPU 不称 GPU 结果。

全量训练未在本地执行。没有合法历史邻居时回退到 history-only Adapt 是预期行为。检索耗时、低秩表示瓶颈、多未来坍缩或物理机制不增益，均应如实报告。
