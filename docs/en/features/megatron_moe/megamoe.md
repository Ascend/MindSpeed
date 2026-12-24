# Ascend MegaMoe Fused MoE Operator

## Background and Challenges

In a MoE training step, token dispatch, expert computation and token combine are separate operators: dispatch and combine go through collective communication, while expert computation chains GroupedMatmul with element-wise operators. Intermediate results (permuted tokens, routing tables, communication buffers) are written and read between operators, which costs:

- **Activation memory**: the forward dispatch output has to be kept for the backward pass, `max_recv_tokens * hidden_size * 2` bytes (bf16) per layer.
- **Communication**: standalone dispatch/combine operators are hard to pipeline with expert computation and cannot use the symmetric-memory path.
- **Launch overhead**: several host-side launches per MoE layer per micro-batch, which dominates when the token count per expert is small.

## Solution

The MoE layer is replaced by the BF16 trainable fused operator in `deep_ep_experimental.megamoe`: one `SymmBuffer` owns the SHMEM runtime, the window capacity and the per-call backward state, `bf16_mega_moe(y, w1, w2, buffer)` writes y in place, and the package's own autograd function returns grad_x / grad_topk_weights / grad_w1 / grad_w2. Expert-parallel communication runs over SHMEM symmetric memory instead of collective operators.

- **Reuses the megatron MoE building blocks**: routing stays on `TopKRouter` (aux loss carried on `probs`) and the expert weights stay in megatron's TE grouped experts as per-expert parameters (`experts.linear_fc1.weight{i}` / `experts.linear_fc2.weight{i}`), which forward stacks into the operator's canonical `[E, 2FFN, H]` / `[E, H, FFN]` pair right before the call. The dense `[M, topk]` expert ids and weights that the operator needs are derived in one place from the router's public outputs.
- **Operator-held backward**: `bf16_mega_moe(y, w1, w2, buffer)` writes y in place, and the per-call backward state is kept by the operator package itself; backward runs through the package's own autograd function and returns grad_x / grad_topk_weights / grad_w1 / grad_w2. The default path runs no framework-side recompute and no extra All-to-All. gate/up are persisted in bf16 for that backward (`max_recv_tokens * ffn * 4` bytes per layer).
- **Optional dispatch recompute**: `--moe-megamoe-recompute-dispatch` stops retaining the dispatch output in forward and rebuilds it in backward as the packed buffer, by replaying permute -> EP All-to-All -> local regroup in the same row order the operator produced.
- **Process-wide singleton and window sizing**: one SHMEM session per process (bootstrap isolated per expert-parallel group) and one operator instance for the whole model. The symmetric window is rewritten by every call and holds no cross-call state, so its size does not grow with layer or micro-batch count. This side only bounds the maximum number of rows each expert-parallel rank can receive in one call and hands that bound to the operator package when the window is created; the capacity and required byte count come from the package's window planner.
- **Memory headroom**: the symmetric heap is registered while only parameters are allocated, before gradient buffers and optimizer state fragment the contiguous huge pages that the heap needs; the tp/dp/ep/dp_cp communicators are created at the same point instead of lazily during training.

## Application Scenario

- Dropless MoE pretraining with expert parallelism, where the fully fused dispatch-compute-combine chain removes intermediate activations and collective communication from the MoE layer.
- Fine-grained-expert models (many small experts per rank) where per-layer launch overhead and dispatch/combine traffic dominate.

## Usage

Add the following to the training command:

```bash
--moe-token-dispatcher-type alltoall \
--expert-model-parallel-size 8 \
--expert-tensor-parallel-size 1 \
--moe-megamoe \
--moe-megamoe-recompute-dispatch      # optional, rebuild the dispatch output in backward
```

- `--moe-megamoe`: run the MoE layer through the MegaMoe BF16 fused operator.
- `--moe-megamoe-recompute-dispatch`: trade one backward All-to-All plus two permutes for the per-layer residency of `dispatch_output`.
- `--moe-megamoe-gmm1-save`: what the operator keeps for the backward GMM1 input. `bf16` (default) persists gate/up; `none` persists nothing and lets the kernel recompute gate/up from the dispatch output in backward, which shrinks the framework-side workspace reserved for the operator (the operator's own symmetric heap is unchanged) at the cost of one extra GMM1 per layer per iteration.
- `DEEPEP_SHMEM_ENDPOINT` (environment variable, required): the address the SHMEM bootstrap listens on, `tcp://<NIC IP>:<unprivileged port>`. One base port is offset per expert-parallel group, so the value must be reachable from every rank of the group.

## Effects

- Per in-flight layer the MoE layer holds the `max_recv_tokens * hidden_size` bf16 dispatch buffer, the routing metadata, and the bf16 gate/up the operator keeps for backward; `--moe-megamoe-recompute-dispatch` removes the dispatch buffer from the backward window at the cost of one All-to-All.
- Dispatch and combine run on symmetric memory: no collective operators and no staged copies for the MoE token exchange, and the default backward adds no communication of its own.
- The receive-row bound is the number of rows one rank can receive per fused call, following the operator package rule (`tokens per forward * EP * min(topk, local experts)`); with `--fix-router` the (token, slot) pairs are routed round-robin over the experts, so the EP factor drops out. The symmetric-window size is produced by the operator package's window planner from that bound and the model shape, and grows with the bound and `hidden_size`; this side derives no layout and adds no headroom on top.

## Usage Constraints

- The operator package must provide `SymmBuffer` and `bf16_mega_moe` in `deep_ep_experimental.megamoe` (built with `DEEPEP_BUILD_MEGAMOE=ON`); BF16 training requires the MTE runtime, `mma_type="bf16xbf16"` and `need_grad=True`.
- The expert weights come from megatron's TE grouped experts, which need `transformer-engine>=1.9.0`; argument validation refuses to run when they are unavailable.
- The device must support the symmetric-memory runtime that `deep_ep` uses; verify it with the operator's own SHMEM smoke test before enabling the feature.
- Token dispatcher: `--moe-token-dispatcher-type alltoall` only.
- Parallelism: `--expert-model-parallel-size` > 1, `--expert-tensor-parallel-size` must be 1; **tensor parallelism is not supported** (`--tensor-model-parallel-size` must be 1). The fused operator is EP-only (its constraints and its window sizing are all in EP terms, and it dispatches whatever tokens a rank holds), while Megatron's dispatcher with TP>1 gathers across the TP group before the expert-parallel dispatch and scatters back afterwards, so that the expert weights replicated across TP keep consistent gradients. The fused operator has no such stage, so TP>1 would need the framework to add it (measured: a TP2+SP run fails on device, while the bare MoE of the same shape runs fine).
- When `--expert-tensor-parallel-size` is not given, megatron inherits it from `--tensor-model-parallel-size`, which collides with the ETP=1 requirement above, so a TP>1 configuration must pass `--expert-tensor-parallel-size 1` explicitly. TP itself is allowed (it shards the input sequence); what is forbidden is sharding expert weights, since the fused operator reads each expert weight whole.
- Baseline: validated against Megatron-LM `core_v0.18.0` (MindSpeed Core branch `26.2.0_core_r0.18.0`); the MoE spec and the shared-expert builder argument shapes are taken from that version.
- Dropless only: do not set `--moe-expert-capacity-factor`.
- Cannot be combined with `--moe-shared-expert-overlap`: shared-expert/dispatch overlap needs a dispatcher, and with the fused operator there is none.
- The shared expert is the module the model spec provides (`SharedExpertMLP`), so its linear implementation follows `--transformer-impl` like the rest of the model; masked mode wraps that module in megatron checkpoint on the masking side stream, so the forward retains no activations. The replay of its backward is launched framework-side by this feature, at the point where the re-dispatched expert-parallel All-to-All has been issued but before the first consumer synchronises, so the replayed work lands inside the peer wait window; the shared input gradient is added by a hook on the layer input, once the router and operator contributions have accumulated there -- exactly once, and in the same order as the unmasked path, so the bitwise result is unchanged. A gated shared expert is supported as well: the masked path wraps the shared-expert module itself into the checkpoint replay, so the gate applies there too (measured: with the gate, the rebuild arm and the non-rebuild arm agree bitwise on loss and grad norm). Its width is `moe-shared-expert-intermediate-size`, which `--n-shared-experts` converts to `count * ffn` -- that is one wider shared expert, not several modules.
- The model has to be a SwiGLU model (`--swiglu`).
- Selective MoE recompute is not supported: `--moe-layer-recompute` and `--recompute-granularity selective --recompute-modules moe` are applied inside the `MoELayer.forward` that this feature replaces, so they are refused at argument validation. Whole-layer recompute (`--recompute-granularity full`) is applied above the layer and stays effective.
- `--moe-megamoe-recompute-dispatch` can be combined with `--overlap-grad-reduce` on a model with shared experts: although the shared-expert replay is emitted framework-side, it still goes through `AccumulateGrad`, so the readiness hooks on the leaf parameters fire and the overlapped bucket is still marked ready. The unit test `test_replay_populates_param_grads_and_fires_their_hooks` pins that behaviour (both parameter gradients non-zero and the multi-grad hook observed). Argument validation does not refuse that combination.
- Shape limits are enforced in two places. Argument validation refuses: `--expert-model-parallel-size` <= 1, `--expert-tensor-parallel-size` != 1, a non-dropless routing (`--moe-expert-capacity-factor` set), a dispatcher other than `alltoall`, and the flags mutually exclusive with `--moe-megamoe` (including `--moe-megamoe-recompute-dispatch` without the main flag). `hidden_size % 256 == 0`, `2 * moe-ffn-hidden-size % 512 == 0`, the expert count, the `--moe-router-topk` ceiling, tokens per forward and local experts per rank are the operator's supported range: its SymmBuffer validation checks them when the session sizes the window and refuses before any kernel runs. Argument validation does not repeat those checks, so the two lists cannot drift apart.
- With `--moe-megamoe-recompute-dispatch`, the receive-row bound used to size the window must be the same bound used to rebuild the packed buffer in backward (both call one helper); otherwise the operator's backward rejects the rebuilt buffer with `dispatch_output must be UInt8 with at least N bytes`. The rebuild writes only the rows that actually arrived and leaves the rest of the bound untouched -- the operator's kernels read actualRows, and on the saved-dispatch path those rows hold no defined value either.
- Features that patch the MoE layer cannot be combined with this one: `--use-ascend-mc2`, `--moe-alltoall-overlap-comm`, `--moe-allgather-overlap-comm`, `--moe-fb-overlap`, `--moe-tp-extend-ep`, `--moe-alltoall-mc2`. They all patch the MoE layer, and the patch manager does not allow the same function to be patched twice, so with two of them the second one never takes effect.
- Switches that live inside the MoE layer, which this feature replaces, have no effect when combined with it: `--moe-grouped-gemm`, `--moe-permutation-async-comm`, `--moe-shared-expert-overlap`, `--overlap-dispatch-backward-with-experts-wgrad`, `--moe-single-grouped-weight`, `--moe-single-grouped-bias`, `--moe-mlp-glu-interleave-size`, `--glu-linear-offset`, `--activation-func-clamp-value`. This feature replaces the MoE layer and the fused operator owns the dispatch, the expert compute and the activation, so these switches are never executed (measured: loss and grad norm stay bitwise identical to a run without them). The run itself is unaffected, so they are not refused: argument validation only warns and asks for the option to be dropped from the training script.
- `--delay-wgrad-compute` is refused for a different reason: its path reads the `shared_experts_recompute` attribute that megatron sets on its own MoE layer, and this feature replaces that layer (measured: it fails with an AttributeError).
- Any non-`disable` level of `--moe-zero-memory` is refused as well: it only supports `--moe-alltoall-overlap-comm` or `--moe-fb-overlap`, and both of them patch the MoE layer.
- The expert weights are read as a per-expert BF16 gate|up pair without bias: this feature does not support FP8 / FP4 quantized expert weights, nor expert weights with bias (the 018 command line has no `--add-bias-linear`), so quantized or biased expert weights must not be combined with this feature.
- Model implementation: `--transformer-impl` selects the implementation the layers are built from -- `transformer_engine` (TE, the default), `local` (MCore local) or `inference_optimized` (the inference implementation: the dense layers use inference-only modules such as `InferenceColumnParallelLinear`, the MoE layer additionally sets up an inference token dispatcher, and the config requires RMSNorm only, no bias and ETP 1). This feature replaces the MoE layer, so the MoE part of that choice does not matter; `inference_optimized` does, because the whole model is built for inference while this feature is a training path (the fused operator provides the backward and the masked shared expert needs the gradient replay). The `local` variant is supported (measured: 10 steps run through, the fused-operator path is active, and the step time and loss are on the same scale as the bare MoE of that variant).
