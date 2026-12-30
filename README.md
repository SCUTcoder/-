# CUDA 并行规约中的两个经典硬件陷阱：Warp 分化与 Bank Conflict

AI Infra 组内 10 分钟技术分享资料，聚焦并行规约（Reduce）算子中 **Warp Divergence** 与 **Shared Memory Bank Conflict** 的硬件成因及消除方法（V0 → V1 → V2）。

## 文件说明

- `CUDA并行规约-Warp分化与Bank-Conflict-10分钟精简版.pptx`：8 页正式分享 PPT（含每页演讲备注，适配约 10 分钟节奏）
- `CUDA并行规约-10分钟分享讲义.md`：配套逐页讲义、时间分配与常见 Q&A

## 核心内容脉络

1. **算子定义与业务场景**：Reduce 数学定义、树形并行规约及 LLM 推理中的高频场景（`RMSNorm` / `Softmax` / `ArgMax`）
2. **前置概念：什么是 Warp**：32 线程硬件固定编组、SIMT 锁步执行，以及 Warp 分化 vs 按 Warp 对齐的直观对比
3. **V0 基线（15% / 300 GB/s）**：朴素取模分支导致全 Block 8 个 Warp 持续分化
4. **V1 交错寻址（32% / 653 GB/s）**：`index = 2 * s * tid` 消除前 3 轮分化，但暴露 Shared Memory Bank Conflict
5. **Bank Conflict 机理**：32-Bank 编址规则与 V1 在 Warp 0 逐轮触发 2x → 4x → 8x 冲突的量化追踪
6. **V2 步长反转（40% / 816 GB/s）**：步长从 `blockDim.x / 2` 递减，同时实现全程 1-Way 无冲突与零分化
7. **核心结论与工程延伸**：生产环境选型（Warp Shuffle / `float4` / NVIDIA CUB）与 Nsight Compute (`ncu`) 排查命令
