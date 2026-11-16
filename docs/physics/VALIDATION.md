# 本次代码交付验证（2026-11-16）

本地环境：Python3.11、PyTorch2.2、CPU，单线程。没有运行完整 PEMS04/08 训练，没有 GPU 精度或耗时结论。

干净检出验证：

- `pytest -q`：224 passed、8 skipped。7项需要历史原始数据 golden 文件，1项需要未纳入版本的旧辅助脚本；不影响新物理路线自行构建的 q/o/v 端到端测试。
- `unittest discover -s scripts/physics_data_v1 -p test_rebuild_pems_data.py -v`：12项通过。
- `ruff check src tests scripts/run_experiment.py scripts/summarize_experiments.py` 通过。
- `git diff --check` 通过。

端到端测试实际训练了小样本 Base/中心，拟合物理字典、构建 memory、训练分布头，随后重载模型评估和仅历史在线预测；同时运行 learned-only K=1/R=0/区域模式与 hybrid 模式。

关键检查：有界形状参数的梯度、已知衰减率回收、零/退化方向、训练未来仅用于监督、严格因果检索与重叠清洗、同源工件校验、冻结中心、第一/第二矩一致、权重归一、全mask、checkpoint恢复、预测延伸至数据末尾之后、smoke身份传播及跨seed汇总排除smoke。

已删除旧五维动作/事件解码器/Router、对应训练器、目标函数、命令、配置和专用测试。新入口 `sbona` 的完整默认方法见 METHOD 和 RUNS；没有把旧 UnstructuredDecoder 改名当成新方法。

下一步在开发机先运行 RUNS 的 smoke 命令，再进行单seed验证实验。所有真实精度、分布质量、可解释性、容量选择和部署收益仍是待检验假设。
