# Virtual Optimizer

## 背景与挑战

Adam 为每个参数维护一阶和二阶动量。大模型训练中，这部分优化器状态占用较多显存，
流水线各 stage 的参数量不同也会造成显存压力不均衡。

## 解决方案

Virtual optimizer 将 Adam 的一阶动量 `exp_avg`、二阶动量 `exp_avg_sq` 放在 Host 内存，
通过昇腾驱动的虚拟地址映射让 NPU 算子直接访问这些张量。参数、梯度和前向激活继续使用 HBM。
若当前数据并行分片包含 \(P\) 个参数，两个 FP32 动量约占 \(8P\) 字节；交换这部分状态可释放相应的 HBM，
同时增加等量的 Host 内存占用。

算子通过 MTE2/MTE3/Vector 流水访问 Host 映射地址，无需额外安排动量换入、换出的通信流。

![虚拟内存与显式 swap 对比](../figures/virtual-optimizer.png)

## 使用场景

适用于优化器状态占比较大、流水线各 stage 显存压力不均衡，以及有较多梯度累积微批的训练。
使用 Adam 和 FP32 动量。模型可采用 FP32，或由 MCore 管理 FP32 主参数的 BF16/FP16 路径。

## 昇腾支持与版本配套

运行环境需要提供 `torch_npu.empty_with_swapped_memory`，并由配套 Driver/CANN 支持 Host 映射内存和优化器算子。
历史最低配套为 Driver 25.0.RC1、CANN 8.1.RC1 及 2025 年 Q2 商发 PTA。
完整训练环境按 [版本配套表](../release_notes_core.md#相关产品版本配套说明) 安装 MA、TransformerEngineNPU 和 MindSpeed。

## 使用方法

在现有训练命令中增加以下一种配置，容量单位为 GiB，即 \(2^{30}\) 字节。

| 参数 | 行为 |
| --- | --- |
| `--virtual-optimizer all` | 为每个 PP stage 设置 65 GiB 动量交换预算，适用于交换该 stage 的全部动量 |
| `--virtual-optimizer 2.0` | 为每个 PP stage 设置 2 GiB 预算 |
| `--virtual-optimizer 6 5 4 3` | 为 4 个 PP stage 依次设置 6、5、4、3 GiB 预算 |

一个数值应用到所有 PP stage；多个数值的数量应等于 PP stage 数量。
同一进程内 chained optimizer 和模型各部分共享当前 PP rank 的预算。
按完整动量张量依次分配，预算用完后，其余动量使用普通 HBM；最后一次完整张量分配可能超过剩余预算。

首次更新会输出当前 rank 的实际交换量：

```text
[Swap virtual-optimizer Summary: Rank 0] Swap ... MB
```

接口缺失时，参数校验要求更新 PTA；运行中分配失败会输出失败原因，并为对应动量分配普通 HBM。
验证特性生效时，同时检查日志中的实际交换量与训练 HBM 占用。

推荐在启动训练前启用与 NPU 对应的 NUMA CPU 绑核：

```bash
export CPU_AFFINITY_CONF=1,lazy_bind:0
```

### 状态保存与恢复

MindSpeed 在 MCore 工厂返回后将 virtual step 绑定到原始优化器实例，兼容 FP32、混合精度、
分布式包装、chained optimizer 和 `(optimizer, init_state_fn)` 返回形态。
已初始化的动量迁入交换内存，延迟初始化的动量在首次更新时分配。
每组参数复用设备端 step 张量；有梯度的参数组在一次更新中将 step 增加一次。

保存和恢复继续使用 MCore 的标准命令：

```bash
# 保存完整 checkpoint（模型、优化器、调度器、RNG）
... --virtual-optimizer all --save /path/to/checkpoints --save-interval 1000

# 在新的进程恢复训练
... --virtual-optimizer all --load /path/to/checkpoints
```

原始优化器的 `state_dict()` 将虚拟动量逐个导出为普通 CPU 张量，供序列化读取 storage，
训练中的动量继续保留在交换内存。逐个导出只需暂存当前张量，避免同时在 HBM 复制整套动量。
分配器保存在进程上下文中，训练参数仅保存配置值。

`load_state_dict()` 在原始优化器自身完成 dtype/device 恢复后，将动量重新放入交换内存。
这同时覆盖 FP32、混合精度和 raw optimizer 的恢复；分布式参数加载沿用相应适配路径。
在同一优化器上重复加载形状、类型和设备一致的动量时，复用已有交换张量及预算。
分析动量数值时，先用 `tensor.cpu()` 取得普通 CPU 张量，再打印或计算统计量。

## 使用影响

动量从 HBM 转移到 Host 后，Host 内存占用随交换量增加。优化器更新阶段通过映射地址访问 Host，
训练耗时取决于动量大小、梯度累积和 NUMA 访问距离；梯度累积越多，这部分开销在整步训练中的占比越小。
checkpoint 导出时使用普通 CPU 张量，加载后按当前 PP stage 的预算恢复交换状态。

## 兼容性说明

配置 CPU offload、precision-aware optimizer、swap optimizer、quant states、quant grads 或 fused EMA AdamW 时，
参数校验会报告与 virtual optimizer 冲突。
