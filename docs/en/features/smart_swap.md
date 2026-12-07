# SmartSwap

## Background and Challenges

For OOM issues encountered during user training, existing memory solutions primarily consist of two approaches: recomputation and swap. Recomputation increases computational overhead, while the swap approach requires users to manually write and control the timing of asynchronous swap-in/swap-out and memory management, significantly increasing usage costs.

## Solution

To maximize the utilization of computing device memory while improving model training performance, we support generating swap policies through adaptive iteration, a feature known as SmartSwap.

This feature iterates through data sampling, policy generation, and policy execution in a loop, selecting the optimal policy under a limited number of validation attempts.
The iteration is divided into three phases.

- WarmUp phase: Only data sampling is performed. Tensor lifecycle information is collected for subsequent analysis. During this phase, OOM events are handled by overriding the underlying memory exception, allowing the model to continue running.
- SearchPolicy phase: Both data sampling and policy execution are performed. Policy generation includes steps such as candidate memory filtering, memory policy generation, and memory simulation layout.
- Stable phase: Only policy execution is performed. During policy execution, memory swap is executed asynchronously via multiple streams to mask the time overhead on the computation stream.

![smart_swap_flowchart](../figures/smart_swap_flowchart.png)

## Application Scenario

1. OOM scenario: When an OOM error occurs under the current training configuration, you can enable this feature to intercept the OOM error and automatically generate a Swap policy, allowing training to run within the maximum available video memory.
2. Non-OOM scenario: When no OOM error occurs under the current training configuration, you can enable this feature to automatically generate a Swap policy based on the video memory reduction value in the configuration file, allowing training to run within the specified video memory.
3. Recomputation alternative scenario: Reduce the effective scope of recomputation in the model code, saving the recomputation process.

## Usage

1. Add the enable parameter for this feature in the training script: `--smart-swap`.
2. (Optional) Modify the configuration file `mindspeed/core/memory/smart_swap/swap_policy_config.py` for this feature to debug.
3. Added v2 version to simplify user usage.

```python
self.policy_v2 = True  # True enables it, False disables it
self.policy_pref = SwapPolicyPref.BETTER_PERFORMANCE  # BETTER_PERFORMANCE selects activation, BETTER_MEMORY_SAVING selects both activation and optimizer
self.swap_bucket_size = -1  # Controls the size of each layer's tensor during swap, in bytes. Default is -1, meaning all are selected if less than zero.
self.num_attn_layers_per_stage = 1  # Specifies the granularity of SwapStage partitioning. Default is 1, meaning each SwapStage contains one attention layer.
```

## Effects

1. Performance gains are achieved by reducing the number of TP and PP; for example, in llama2 (8p, pp1, seqlen 8k, layer 32), changing tp8 to tp1 yields a 25% performance gain.
2. Performance gains are achieved by disabling or partially disabling full recomputation; for example, in llama2 (8p, pp1, seqlen 16k, layer 40), disabling full recomputation yields a 28% performance gain.

## Notes

1. SmartSwap is adapted for static sequence scenarios; it is not yet adapted for dynamic scenarios, such as MOE-type scenarios.
2. SmartSwap will occupy host memory. For example, on a single node with 8 cards, if each card swaps out `30 GB` to the host, the single node requires at least `8*30=240 GB` of host memory.
3. For custom-compiled cpp operators, a method for manually adding collection hooks is provided. Users need to manually modify the custom operator's cpp code and compilation code, and modify the `LD_LIBRARY_PATH` environment variable in the model training script. Examples are as follows.

- Add `#include "NPUSwapManager.h"` to [npu_grouped_mat_mul_all_reduce.cpp](../../../mindspeed/ops/csrc/cann/npu_grouped_mat_mul_all_reduce.cpp). In `npu_grouped_mat_mul_all_reduce`, replace the existing `ACLNN_CMD` call with the following code to record the inputs, optional bias, and output.

```cpp
auto &swap = c10_npu::swap::NPUSwapManager::GetInstance();
swap.BeginHook("npu_grouped_mat_mul_all_reduce");
swap.TensorHook(x_);
swap.TensorHook(weight_);
swap.TensorHook(new_bias_);

ACLNN_CMD(aclnnGroupedMatMulAllReduce, x_, weight_, new_bias_,
          group_list_real, split_item_value, hccl_group_value,
          reduce_op_value, comm_turn_value, stream_mode_value, result);

swap.TensorHook(result);
swap.PostHook();
swap.EndHook();
```

- In `GroupedMatMulAllReduceOpBuilder` in [npu_grouped_mat_mul_all_reduce_builder.py](../../../mindspeed/op_builder/npu_grouped_mat_mul_all_reduce_builder.py), update `include_paths` and add `extra_ldflags` so the extension can find the SmartSwap header and shared library.

```python
def include_paths(self):
    return super().include_paths() + [
        'ops/csrc/cann/inc',
        'ops/csrc/pluggable_allocator/smart_swap',
    ]

def extra_ldflags(self):
    import os
    lib_dir = os.path.join(os.environ['TORCH_EXTENSIONS_DIR'], 'smart_swap')
    return super().extra_ldflags() + [f'-L{lib_dir}', '-lsmart_swap']
```

- Environment variable modifications for the model training script

```bash
# Example: pretrain_xxx.sh
export TORCH_EXTENSIONS_DIR="/home/xxx/exts/"
export LD_LIBRARY_PATH=${TORCH_EXTENSIONS_DIR}/smart_swap/:${LD_LIBRARY_PATH}
```
