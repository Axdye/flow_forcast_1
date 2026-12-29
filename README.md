# SBoN-Adapter：物理字典与检索多未来预测

本分支为补实验离线交付分支：直接下载 ZIP 即包含 SCALE/DeepSTUQ 官方源码与 Linux x86_64 / Python 3.14 的额外依赖。解压后执行 `python scripts/install_calibration_offline.py`，实验命令见[第二轮补实验说明](docs/calibration/FOLLOWUP.md)。

当前唯一主线：**原始 q/o/v 数据 → 新 Backbone → 高维确定性中心 → 可学习物理字典 → Retrieve–Adapt → 系数多未来 → 混合均值与解析矩**。

旧五维动作、事件解码器、Router、GRPO/Oracle 加权候选训练及其命令已删除。历史实现可从 Git 历史查看，不作为当前实验入口。当前代码完成本地 CPU/synthetic 验证；真实数据训练、GPU 性能及论文结论需要运行后确认。

- [运行说明](docs/physics/RUNS.md)：开发机安装、下载数据、一键运行、部署和恢复。
- [方法与接口](docs/physics/METHOD.md)：物理机制、监督边界、检索清洗、概率损失与矩计算。
- [第二轮补实验与 Python 3.14 离线包](docs/calibration/FOLLOWUP.md)：异常单元复算、护栏公平对比、正文图数据、QRF 计时和 SCALE/DeepSTUQ 作者组件。
- [工作一单种子补实验](docs/calibration/EXPERIMENTS.md)：分组消融、审计选组、原始残差对照、外部适配与部署计时。
- [实验矩阵](docs/physics/EXPERIMENTS.md)：前期诊断、主对照、消融及结果汇总。
- [来源锁](scripts/physics_data_v1/pems_sources.lock.json)与[数据脚本](scripts/physics_data_v1/README.md)：PEMS04/08 固定源数据与重建规则。

```bash
pip install -e '.[dev,physics]'
python scripts/physics_data_v1/rebuild_pems_data.py \
  --datasets PEMS08 PEMS04 --out-root ./data_physics --fetch
python scripts/run_experiment.py \
  --data-root ./data_physics --output ./runs/pems08_stae_s11 \
  --device cuda:0
```

默认使用 PEMS08、STAEformer、seed=11、L=T=12、M=16、C=16、K=8、R=16。运行目录必须为空。所有阶段从本次训练得到的工件继续，不搜索或复用历史 checkpoint。先跑 smoke：

```bash
python scripts/run_experiment.py \
  --data-root ./data_physics --output ./runs/smoke \
  --smoke-batches 2 --clusters 2 --skip-diagnostics --device cuda:0
```

`sbona`、`python -m sbona.cli` 和 `python -m sbona.physics.cli` 是同一套新命令。
