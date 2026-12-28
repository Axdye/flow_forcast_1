# 本地验证记录

验证日期为 2026-12-28。基础环境为 Python 3.11、NumPy 1.26.4、PyTorch 2.2.2、scikit-learn 1.5.2，设备为 CPU。当前任务使用原有工作一仓库的独立 worktree，运行输出位于 outputs/，不会进入 Git。

## 测试

- 新增校准测试 28 项，包含独立逐标量评分公式、NumPy 分位数参考、分块一致性、原始残差对照、选组真正使用节点分组、时间隔离、无未来残差、缓存对齐及 Torch 部署一致性。
- 原库完整测试 252 项通过、8 项跳过。7 项需要未提供的原始数据，另 1 项需要历史未跟踪的数据脚本。
- 改动文件通过 Ruff 和 git diff --check。

## 实际数据连通性

- PEMS08，STAEformer，learned，K=8，R=0，seed=11，每个训练和预测阶段仅 2 个 batch。
- PEMS04，STID 和 Graph WaveNet，同样为 2 个 batch，矩阵入口生成校准报告。
- PEMS08 已验证开发 holdout、测试集、选组表保存和纯历史输入部署计时。
- SCALE、CoRel、DeepSTUQ 适配与冻结 QRF 使用同一 PEMS08 缓存完成训练/推理并统一生成 17 种方法或消融的评分。神经基线仅 1 个 epoch。DeepSTUQ 仅 1 个训练 batch、2 次 MC 前向，森林仅 2 棵树。
- 实验全部标记 full_run=false，数值不作为论文结论。时延仅用于 CPU 接口验证。

正式 GPU 训练、长期运行的显存峰值及 24/48 步整模型实验尚未执行。矩阵入口支持这些配置，但不能把接口支持等同于已得到实验结果。HopCPT 原始训练入口尚未接入。

## 本机 CoRel 依赖

CoRel 在官方组件上验证通过。PyG 的 torch-scatter 2.1.2 和 torch-sparse 0.6.18 在本机需要源码构建。PyTorch 2.2.2 的头文件与当前 Clang 标准库检查冲突，使用 CFLAGS/CXXFLAGS=-Wno-invalid-specialization 后编译成功。

依赖安装在 outputs/corel-deps，未修改项目原有 Python 环境。Linux/CUDA 开发机应使用匹配自身 PyTorch/CUDA 版本的依赖，避免照搬本机二进制文件。

沙箱内部分 NumPy/PyTorch 进程无法创建 OpenMP 共享内存，完整验证在获准的沙箱外 CPU 环境完成。
