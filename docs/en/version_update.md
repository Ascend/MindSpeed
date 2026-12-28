# MindSpeed core_r0.18.0 Upgrade Compatibility Changes

## get_batch Repeated Configuration Construction Causes Increased Host Overhead

### Symptom

After upgrading to Megatron-LM core_r0.18.0, if training performance profiling shows high host-side latency in `get_batch` and `core_transformer_config_from_args` is called repeatedly, consider enabling `cache-get-batch-config`. This overhead accumulates with repeated micro-batch execution and may affect training throughput.

### Root Cause

The `get_batch` at the training entry point calls `core_transformer_config_from_args(args)` to construct a `TransformerConfig`, which is used to determine pipeline layout, the stage where MTP layers reside, and other information. Even if the model configuration has not changed, each call still repeatedly constructs and validates the configuration, adding host-side overhead. Some intermediate pipeline stages execute this step first even when no data needs to be read.

### Solution

Add the following to the training launch parameters of a script that has integrated MindSpeed:

```bash
--cache-get-batch-config
```

`--cache-get-batch-config` is disabled by default and is an optimization level 2 feature. The current default value of `--optimization-level` is `2`. If the script sets it to `0` or `1`, it must also be adjusted to `2`. To disable configuration caching, remove `--cache-get-batch-config`.

The core purpose of this feature is to reuse the configuration required by `get_batch`, reducing repeated construction overhead. The mechanism is as follows:

1. At the `pretrain` entry point, MindSpeed locates the training entry based on the passed-in `forward_step_func` and wraps the `core_transformer_config_from_args` within it. This entry must provide both a callable `get_batch` and `core_transformer_config_from_args`.
2. When `get_batch` directly initiates configuration construction for the first time, the configuration is created and cached normally. Subsequent calls with the same cache key reuse the cached configuration. The cache key includes the `args` object identity, configuration class, MLA switch, and heterogeneous layer configuration path.
3. When other functions call the configuration construction interface, the original logic is still executed. The cached object is a `TransformerConfig`, and data batches are still read through the original process.

If a custom training entry does not meet the above conditions, or constructs the configuration indirectly through other helper functions, the cache will not be hit. When using this feature, keep the relevant configuration stable by modifying fields in the same `args` object in place that are not included in the cache key will not automatically refresh the cached configuration.

During validation, keep other training parameters consistent. Compare the `get_batch` host-side latency, steady-state per-step time, and throughput before and after enabling the feature, and verify that the loss is normal. If the primary overhead comes from data reading or data transfer, continue to locate the corresponding bottleneck. For more details, see [get_batch Configuration Caching](features/cache-get-batch-config.md).

## RoPE Fusion Enabled by Default; Old Scripts Must Explicitly Use no-rope-fusion to Disable

### Symptom

After upgrading to the adapted core_r0.18.0 version, even if the training script does not add the old parameter `--use-fused-rotary-pos-emb`, RoPE may still use the fused computation path. Simply removing the old enable parameter can no longer guarantee restoration of the unfused implementation, and performance or numerical comparisons before and after migration may use different computation paths as a result.

For the current MindSpeed MLA YaRN adaptation path, when fusion is not disabled, the following error may also be encountered:

```text
AssertionError: MLA Yarn RoPE does not support RoPE fusion
```

### Root Cause

Control of RoPE fusion is unified into Megatron's `apply_rope_fusion` field, and the command line adopts a "enabled by default, explicitly disabled" approach. `--no-rope-fusion` sets this field to `False`. The old parameter `--use-fused-rotary-pos-emb` is retained as a compatibility alias that sets the same field to `True`, and the independent old field is no longer used to control fusion.

Therefore, the absence of the old enable parameter in the script does not mean that fusion is disabled. Whether fusion is applicable also depends on the model path. For example, the current MindSpeed MLA YaRN adaptation implementation requires `apply_rope_fusion=False`.

### Solution

**Keep the default fusion behavior**: In a training script that has integrated MindSpeed via `import mindspeed.megatron_adaptor`, simply use RoPE positional encoding without adding any extra fusion enable parameter:

```bash
--position-embedding-type rope
```

**Disable fusion**: If you need to preserve the unfused behavior of old scripts, perform fusion switch comparisons, or use the MLA YaRN path that requires fusion to be disabled (as described above), add the following to the existing training parameters:

```bash
--no-rope-fusion
```

This parameter disables RoPE fused computation; the model still uses the original positional encoding. To restore the default fusion behavior, remove this parameter.

When migrating old scripts, adjust according to the following table:

| Original Intent | Recommended Configuration |
| --- | --- |
| Enable RoPE fusion | Keep the RoPE positional encoding configuration; no need to add the old enable parameter |
| Do not use RoPE fusion | Explicitly add `--no-rope-fusion` |
| Keep the old parameter `--use-fused-rotary-pos-emb` | Still compatible, but new scripts are recommended to use the default enabled approach |

Do not pass both `--use-fused-rotary-pos-emb` and `--no-rope-fusion` at the same time: both write to the same field, and the parsing result is affected by the command-line order.

The core purpose of this change is to unify the fusion switch and provide a clear way to disable it. The mechanism is as follows:

1. MindSpeed's RoPE adaptation is an optimization level 0 basic patch that is registered under all supported levels (0/1/2). It does not need to be enabled via `--optimization-level 2`, and fusion cannot be disabled by lowering the optimization level.
2. Argument parsing writes the switch to `args.apply_rope_fusion`, which is then passed to the model configuration. Megatron's RoPE dispatch logic selects the fused or unfused path based on this field. MindSpeed's standard RoPE implementation also reads this field. When disabled, this implementation uses a combination of rotation, multiplication, and addition for computation.
3. The default-enabled state is still subject to applicability constraints: non-RoPE positional encoding disables fusion during Megatron argument validation, and EOD Reset scenarios with `--reset-attention-mask` enabled are also validated by MindSpeed to disable fusion.

During validation, check `apply_rope_fusion` in the final arguments and confirm that the model configuration is consistent with it. Fix the model, precision, and inputs, and compare the loss, gradients, and steady-state per-step time between the default configuration and the one with `--no-rope-fusion` added, to confirm the actual computation path and performance changes. For more details, see [Rotary Position Embedding Fusion Optimization](features/rotary-embedding.md).
