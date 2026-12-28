# Swap Optimizer

## Background and Challenges

In large model training, forward and backward computations are typically performed in BF16 format, while gradient updates use FP32 format,
as a result, the optimizer needs to retain one FP32 copy of the weights and two FP32 momentum, leading to a memory footprint of `parameter_count * 12` Byte.
This portion of memory is not used during the forward and backward phases, yet it increases peak memory usage and can cause OOM during model training.
Although techniques such as distributed optimizers can reduce this memory footprint, they cannot eliminate it entirely, and the reduction ratio heavily depends on the degree of data parallelism (DP).

## Solution

This feature, by offloading optimizer states to host-side memory during the forward and backward phases, retaining only a logical view on the device side,
and then loading them back to the device side during the step update phase, reduces peak memory usage.

## Implementation

1. During optimizer initialization in `shard_fp32_from_float16_groups`, weights are copied from model weights (BF16) to optimizer weights (FP32),
in order not to impact peak memory usage, each copied weight must be swapped to the host side immediately. The same applies during weight loading: a swap operation is performed each time a weight is loaded,
since this only occurs during the initialization phase, the performance impact is negligible.
2. During the step phase, to enable parallelism between h2d and d2h, approximately `numel(shard_fp32_from_float16_groups) // swap_optimizer_times`
parameters are first issued for h2d operations in one batch, followed by AdamW computation and copying to model weights (bf16), and finally d2h to release memory.
3. Since d2h and h2d are asynchronous copies, to ensure correct timing, the second round of d2h must wait for the previous round's h2d operation to complete before being issued.

![Swap Optimizer process](../figures/swap-optimizer_en.png)

## Application Scenario

Model training scenarios that use the distributed optimizer `--use-distributed-optimizer` and where `--optimizer-selection` is set to `fused_adamw`.

## Usage

For Adam, enable it with `--swap-optimizer --use-distributed-optimizer`; for Muon, use `--optimizer muon --use-distributed-optimizer --swap-optimizer`, adopting the layer-wise distributed optimizer.

`--swap-optimizer-times`: Default value is 16. Sets the number of swap operations during the step update phase. A larger value increases parallelism, which can reduce performance degradation but will increase peak memory usage.

Recommended Configuration

```bash
export CPU_AFFINITY_CONF=1,lazy_bind:0
```

This configuration enables the coarse-grained core binding mode, binding tasks to the NUMA CPU cores corresponding to NPU. This effectively avoids cross-NUMA memory access and reduces scheduling overhead, thereby improving computational stability and performance.

## Notes

1. Supports saving and loading of the `fully_reshardable` optimizer state.
