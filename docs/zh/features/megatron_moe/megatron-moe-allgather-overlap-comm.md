# Megatron MoE AllGather Dispatcher 分支通信隐藏优化

## 背景与挑战

MoE 训练中，router 把 token 分配到不同专家，专家分布在多个 EP/TP 卡上；每一层都要做 token AllGather、专家计算和结果 ReduceScatter。这部分通信如果不能与计算重叠，等待时间会直接叠加到每一步训练耗时上，EP 通信因此成为端到端瓶颈。

`--moe-allgather-overlap-comm` 针对 `allgather` dispatcher，将专家 TP×EP 组的通信与专家计算重叠。共享专家使用稠密 TP 组。它只改变 MoE 的通信与计算调度，不改变 router 路由规则、专家数量和模型结构。

## 解决方案

前向：用异步通信句柄（昇腾 HCCL AllGather / ReduceScatter）在专家计算的同时发起通信；反向：对计算流程做子图切分，使反向阶段同样通算并行。共享专家计算是主要的"可重叠对象"。

```mermaid
flowchart LR
    A[Router] --> B[异步 AllGather]
    B --> C[Token Permutation]
    C --> D[Grouped GEMM 专家计算]
    D --> E[异步 ReduceScatter]
    B -.并行.-> F[共享专家计算]
    F --> E
    E --> G[MoE 输出]
```

实现位于 `mindspeed/core/transformer/moe/moe_feature/overlap/`，用自定义 autograd 图接管整个 MoE forward。为减少通信等待，实现上还做了两处调度调整：前向预算 permute 规模并缓存（避免反向中途做设备同步）、`masked_select` 前移到专家 GEMM 入队之前。

## 使用场景

- megatron-moe 的 dropless 分支，EP 通信成为瓶颈、需要通信隐藏；
- 收益来自可重叠的共享专家计算量：共享专家与 `moe_ffn_hidden_size` 同量级时收益最明显，共享专家很小时收益有限（见"使用效果"）；
- 推荐 bf16；fp16 可运行但早期迭代存在 loss-scale 跳步；CP 可运行（已在 CP=2 缩放配置下验证，大模型配置需评估显存）。

**后端限制：** 必须设置 `--transformer-impl transformer_engine`，不支持 `local`。

**昇腾支持情况：** 支持 Ascend 910B、Ascend 950DT 和 Ascend 950PR 系列产品。本文的八卡训练数据来自 Ascend 910B3。软硬件配套版本见[安装指南](../../user-guide/install_guide.md)。

## 使用方法

启用本特性需要同时配置：

- `--moe-allgather-overlap-comm`：打开本特性；
- `--moe-token-dispatcher-type allgather`；
- `--moe-permutation-async-comm`：token 重排的异步通信；
- `--moe-grouped-gemm`：专家走 grouped GEMM；
- `--transformer-impl transformer_engine`：`--moe-grouped-gemm` 在 0.18 上的前提；
- 稠密 TP、专家 TP 与 EP 中至少一个大于 1。稠密 TP>1 时必须开启 `--sequence-parallel`。TP1/ETP2/EP1 在专家 TP 组中执行 AllGather，无需开启序列并行。
- `--disable-bias-linear`：grouped-GEMM 专家不支持 bias，0.18 默认开启。

```bash
--moe-allgather-overlap-comm \
--moe-permutation-async-comm \
--moe-token-dispatcher-type allgather \
--moe-grouped-gemm \
--transformer-impl transformer_engine \
--disable-bias-linear \
--sequence-parallel \
--tensor-model-parallel-size 2 \
--expert-model-parallel-size 2
```

开启本特性会自动关闭默认的 `moe-npu-fast-ops`；性能对比时两侧应使用相同设置。

在 `--recompute-granularity selective` 下，`--recompute-modules moe` 重算整个 MoE 层，`shared_experts` 重算共享专家，`moe_act` 重算路由专家的激活函数。这些选项可以组合使用。选择 `shared_experts` 时，共享 FC1 在前向和反向重算时分别从本地序列分片收集输入。

## 使用约束

以下配置与本特性不兼容：

- dispatcher 非 `allgather`（`alltoall` / `flex`）；
- 缺少 `--moe-permutation-async-comm` 或 `--moe-grouped-gemm`；
- `--quick-geglu`（当前 overlap 路由专家的门控激活使用 SwiGLU）；
- 专家 TP 大于 1 且开启 `--moe-tp-extend-ep`（此组合会同时切分专家数量和每个专家的权重）；
- `--moe-apply-probs-on-input`（allgather 路径不向专家传递 probs）；
- 未加 `--disable-bias-linear`；
- 使用共享专家时，TP>1 且开启 `--moe-shared-expert-gate`（共享专家输出尚未 ReduceScatter，与本地 gate 维度不一致；TP=1 可用）；
- `--variable-seq-lengths`（Megatron 的 AllGather dispatcher 不支持变长序列）；
- `--recompute-activation-function` 与 `--hybrid-layer-pattern` 同开（混合层编号无法可靠确定 VPP chunk）；
- `--moe-zero-memory` 非 `disable`；
- `--use-ascend-mc2`（与本特性互斥）；
- 开启 `--gemm-gradient-accumulation-fusion` 但未开 bf16/fp16。

本特性用单个自定义 autograd 图接管整个 MoE forward，**不支持分阶段捕获 MoE 的 CUDA Graph**。`--cuda-graph-impl local` 或 `transformer_engine` 配合 `moe_router`/`moe_preprocess` 的 scope 会在参数校验期被拒绝。Megatron 0.18 默认 `--cuda-graph-impl none`，不受影响。

## 使用效果

在 8 张 Ascend 910B3 上，用相同初始权重分别关闭、开启本特性，各训练 2000 步。模型使用 BF16、4 层、hidden size 12288、序列长度 2048、全局 batch size 4，TP2、ETP2、PP2、EP2，未配置共享专家。以下是 CANN 9.1.0、TorchNPU 2.9.0、Megatron Core 0.18.0 上的一次实测。

| 指标 | 关闭 | 开启 |
| --- | ---: | ---: |
| 第 201～2000 步平均耗时（ms/步） | 1321.57 | 1273.88 |
| 八卡最大 allocated 峰值（MiB） | 53953 | 50206 |
| 八卡最大 reserved 峰值（MiB） | 54312 | 52610 |

2000 步 loss 的平均相对误差为 0.3561%，两侧均无跳步或 NaN。平均步耗时下降约 3.61%。可使用仓内 MoE 精度用例复现权重对齐和显存测量。[精度看护使用说明](../../../../tests_extend/system_tests/feature_precision_guarding/README.md)

收益与共享专家规模相关：共享专家与 `moe_ffn_hidden_size` 同量级时收益最明显；共享专家很小时可重叠窗口不足、收益有限。

## 注意事项

- 吞吐对比不要用几十步的短窗口：本特性开启侧需要约 600~1000 迭代进入稳态，建议用 ≥1000 步、同迭代号区间、中位数；
- 精度对比应确认两侧数据、tokenizer、batch、学习率一致，且逐步迭代号对齐；严格对比应加载同一份权重；
- 显存对比时同时记录 allocated 与 reserved 峰值；reserved 可能上升（分配器缓存池），接近显存上限部署时需要关注；

## 旧版 MoE 断点续训

使用 grouped GEMM 且 EP=1、稠密 TP 与专家 TP（ETP）不同时，稠密参数和专家参数分别归约梯度，并使用独立的优化器。即使关闭 `--moe-allgather-overlap-comm`，升级后也会采用这一分组。TP 与 ETP 相同或 EP 大于 1 时，沿用原有加载流程。

旧版 BF16、非分布式 Adam 单优化器断点可在加载时自动拆分。保持原模型、并行配置、参数冻结范围、优化器和 overlap 开关不变，通过 `--load` 指向原断点目录，并指定保存时的 `--ckpt-format`。建议将 `--save` 指向新目录，保留原断点。

| 格式 | 续训条件与处理方式 |
| --- | --- |
| `torch_dist` | 按参数名恢复分片，按新分组还原 Adam 超参数和步数。适用于 TP4/ETP2、TP2/ETP1、TP1/ETP2 等配置。 |
| `torch` | 稠密 TP 必须是 ETP 的整数倍，例如 TP4/ETP2、TP2/ETP1。按原参数组内的模型注册顺序恢复 FP32 主权重和 Adam 一阶、二阶矩。 |

旧版 `torch` 的同一专家分片可能存在多个已经分叉的副本。恢复时，每个专家数据并行组统一使用该组内 rank 0 的模型权重、主权重及两种矩，并输出提示。各稠密分片保持独立。若旧副本已经分叉，续训无法同时保留多份不同的更新轨迹。

`torch` 的文件名不包含 ETP rank。TP1/ETP2 等配置下，不同专家分片可能写入同一个文件，已被覆盖的分片无法还原，请使用完整的 `torch_dist` 断点。分布式优化器等不适用自动拆分的旧布局，请用原版本和原训练配置续训或导出兼容断点。
