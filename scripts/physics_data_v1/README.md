# PEMS04/08 从源文件重建

完整说明见 [07_原始数据下载与预处理_从零训练.md](../07_原始数据下载与预处理_从零训练.md)。

需要 Python≥3.11、NumPy。四个核心文件为 `rebuild_pems_data.py`、`pems_physics.py`、`pems_sources.lock.json`、`test_rebuild_pems_data.py`。

```bash
python -m unittest discover -s . -p 'test_rebuild_pems_data.py' -v
python rebuild_pems_data.py --out-root /path/to/new_data_root --fetch --leakage-check
python rebuild_pems_data.py --out-root /path/to/new_data_root --verify-only --leakage-check
```

从固定作者版本原件启动，不需要旧数据和checkpoint。默认PEMS08/04，历史12步、预测12/24/48步；默认窗口与提交仓库一致，目标不跨分区、历史可访问边界前过去观测。数据输出包含flow-only兼容文件、q/o/v原值与标准化文件、图、训练统计、窗口和禁用未核验weekday的旧接口配置。

`PhysicsWindows`返回分离的历史输入与flow目标，供新物理模块接入；当前旧ModelInput不会自动变成三变量。原始数据是作者发布的5分钟benchmark，不是未经处理的Caltrans逐站原件。

已有不匹配文件拒绝覆盖，改变代码/参数后使用新的输出根目录。所有模型基于本轮数据从随机初始化训练，旧权重和旧残差不复用。
