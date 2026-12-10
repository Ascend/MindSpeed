# Virtual Optimizer

## Background

Adam maintains first and second moments for every parameter. These optimizer states consume a large part of HBM
in large-model training, while uneven parameter counts can also create memory imbalance across pipeline stages.

## Solution

Virtual optimizer stores Adam's first and second moments (`exp_avg`, `exp_avg_sq`) in Host memory.
Ascend virtual addressing lets NPU optimizer operators access those tensors directly.
Parameters, gradients and activations remain in HBM. For a local data-parallel shard containing \(P\) parameters,
the two FP32 moments occupy approximately \(8P\) bytes. Swapping them frees that amount of HBM and uses corresponding Host memory.

The operator uses its MTE2/MTE3/Vector pipeline instead of additional streams for explicit moment transfers.

## Comparison with Swapping

![Virtual memory and explicit swapping](../figures/virtual-optimizer_en.png)

## Use cases

This feature is useful for large optimizer states, uneven pipeline-stage memory pressure, and gradient accumulation.
Use Adam with FP32 moments. FP32 models and MCore-managed BF16/FP16 models with FP32 master parameters use this path.

## Ascend support and dependencies

The runtime must provide `torch_npu.empty_with_swapped_memory`, with matching Driver/CANN support for Host mappings
and optimizer operators. The historical minimum is Driver 25.0.RC1, CANN 8.1.RC1 and the Q2 2025 commercial PTA.
Select the release-matched Driver, CANN, PTA, MA and TransformerEngineNPU versions from the
[compatibility table](../release_notes_core.md).

## Usage

Add one option to the existing training command. Capacity is in GiB (\(2^{30}\) bytes).

| Option | Behavior |
| --- | --- |
| `--virtual-optimizer all` | A 65 GiB moment budget per PP stage, for swapping all moments in that stage |
| `--virtual-optimizer 2.0` | A 2 GiB budget for every PP stage |
| `--virtual-optimizer 6 5 4 3` | Budgets of 6, 5, 4 and 3 GiB for four PP stages |

A single value applies to every stage; a list has one value per stage.
Chained optimizers and model components share the current PP rank's budget.
Whole moment tensors are allocated in order. Once the budget is exhausted, subsequent moments use ordinary HBM;
the final whole-tensor allocation can exceed the remaining budget.

The first update reports the actual swapped size:

```text
[Swap virtual-optimizer Summary: Rank 0] Swap ... MB
```

A missing API fails argument validation. Allocation failures report their cause and allocate the affected moment in HBM.
Check both actual swapped size and HBM usage when validating activation of the feature.

Bind CPU work to the NPU's NUMA node before starting training:

```bash
export CPU_AFFINITY_CONF=1,lazy_bind:0
```

### Saving and restoring state

MindSpeed binds virtual updates to the raw optimizer returned by the MCore factory, including FP32/mixed-precision
and distributed wrappers, chained optimizers and `(optimizer, init_state_fn)` results.
Existing moments migrate immediately; lazy moments are allocated during the first update.
Each active parameter group reuses a device step tensor and advances once per update.

Use standard MCore checkpoint options:

```bash
... --virtual-optimizer all --save /path/to/checkpoints --save-interval 1000
... --virtual-optimizer all --load /path/to/checkpoints
```

The raw optimizer's `state_dict()` materializes virtual moments one at a time as ordinary CPU tensors before serialization accesses storage.
Live states remain swapped; staging one tensor avoids copying the entire moment set into HBM.
The runtime allocator lives in the process context, while training arguments contain configuration values.

After the raw optimizer finishes restoring dtype/device, `load_state_dict()` restores virtual moments.
This covers FP32, mixed-precision and raw optimizer loading; distributed parameter loading retains its adapted paths.
Repeated loads reuse existing swapped storage and budget when shape, dtype and device match.
For inspection, obtain a normal CPU tensor using `tensor.cpu()` before printing or computing statistics.

## Impact

Moving moments from HBM to Host increases Host memory usage by the swapped amount. Optimizer updates access Host
through mapped addresses; virtual memory does not support on-the-fly computation. The observed cost depends on state size, gradient accumulation and NUMA placement;
more accumulation microbatches reduce this cost as a fraction of a full training step.
Checkpoint export uses ordinary CPU tensors, and loading restores swapped states within the current PP stage's budget.

## Compatibility

Argument validation reports conflicts with optimizer CPU offload, precision-aware optimizer, swap optimizer,
quant states, quant grads and fused EMA AdamW.
