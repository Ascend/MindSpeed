# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared helpers and saved graph segments for MoonEP FB overlap."""

import weakref


def is_non_identity_norm(norm):
    """Keep Identity storage out of MoonEP's discard/recompute path."""
    from megatron.core.transformer.identity_op import IdentityOp
    from torch.nn import Identity

    return not isinstance(norm, (Identity, IdentityOp))


def validate_forward_stream(stream):
    import torch

    current = torch.npu.current_stream()
    if current.device != stream.device or current.npu_stream != stream.npu_stream:
        raise ValueError("MoonEP caller must use the fixed Q1 device and stream")


def validate_shared_experts(layer, *, backward=False):
    """Canonical shared-expert Parameters with matched TP/SP on Q1."""
    module = getattr(layer.mlp, 'shared_experts', None)
    width = getattr(getattr(layer, 'config', None), 'moe_shared_expert_intermediate_size', None)
    if module is None:
        if width:
            raise ValueError('MoonEP shared config requires a SharedExpertMLP module')
        return ()
    import torch
    import torch.nn.functional as F

    config = module.config
    tp = getattr(config, 'tensor_model_parallel_size', 1)
    if (
        type(tp) is not int  # pylint: disable=too-many-boolean-expressions,unidiomatic-typecheck
        or tp < 1
        or tp != getattr(layer.config, 'tensor_model_parallel_size', 1)
        or bool(getattr(config, 'sequence_parallel', False)) != bool(getattr(layer.config, 'sequence_parallel', False))
        or (tp > 1 and not getattr(config, 'sequence_parallel', False))
        or (tp > 1 and getattr(module, 'tp_group', None) is None)
    ):
        raise ValueError('MoonEP shared experts require matched TP/SP and the actual shared TP group')
    if (
        getattr(config, 'moe_shared_expert_overlap', False)  # pylint: disable=too-many-boolean-expressions
        or getattr(config, 'add_bias_linear', False)
        or (not getattr(config, 'gated_linear_unit', False))
        or (getattr(config, 'activation_func', None) is not F.silu)
        or getattr(module, 'use_shared_expert_gate', False)
        or (getattr(module, 'gate_weight', None) is not None)
        or (getattr(config, 'glu_linear_offset', 0) != 0)
        or (getattr(config, 'activation_func_clamp_value', None) is not None)
        or (getattr(config, 'moe_mlp_glu_interleave_size', None) is not None)
        or getattr(config, 'fp8', None)
        or getattr(config, 'fp4', None)
    ):
        raise ValueError('MoonEP shared experts require bias-free SwiGLU without gate/legacy overlap/FP8')
    weights = (module.linear_fc1.weight, module.linear_fc2.weight)
    parameters = tuple(module.parameters())
    w1, w2 = weights
    if (
        len(parameters) != 2  # pylint: disable=too-many-boolean-expressions
        or any((not any((p is w for w in weights)) for p in parameters))
        or w1.ndim != 2
        or (w2.ndim != 2)
        or (w1.shape != (2 * w2.shape[1], w2.shape[0]))
        or (width and w2.shape[1] * tp != width)
        or any(
            (
                w.dtype not in (torch.bfloat16, torch.float32)
                or not w.is_contiguous()
                or w.device != w1.device
                or (w.dtype != w1.dtype)
                for w in weights
            )
        )
    ):
        raise ValueError('MoonEP shared experts have an unsupported Parameter schema/layout')
    if backward:
        for w in weights:
            target = getattr(w, 'main_grad', None)
            if (
                not w.requires_grad  # pylint: disable=too-many-boolean-expressions
                or target is None
                or target.shape != w.shape
                or (target.dtype != torch.float32)
                or (target.device != w.device)
                or (not target.is_contiguous())
            ):
                raise ValueError('MoonEP shared experts require canonical contiguous FP32 main_grad')
    return weights


def validate_forward_inputs(hidden, probs, indices, counts, step_plan, global_experts):
    import torch

    expected = (step_plan["input_shape"][0], step_plan["topk"])
    if (
        tuple(hidden.shape) != step_plan["input_shape"]
        or tuple(probs.shape) != expected
        or tuple(indices.shape) != expected
        or tuple(counts.shape) != (global_experts,)
    ):
        raise ValueError("MoonEP requires the frozen fixed-shape compact routing inputs")
    for tensor, dtype in (
        (hidden, torch.bfloat16),
        (probs, torch.float32),
        (indices, torch.int32),
        (counts, torch.int32),
    ):
        if tensor.dtype != dtype or not tensor.is_contiguous() or tensor.device != hidden.device:
            raise ValueError("MoonEP inputs must have the provider dtype/layout on one device")


def build_forward_group_counts(cu_seqlens, hidden, *, rank, local_experts, global_experts):
    return build_physical_counts(
        cu_seqlens,
        rank=rank,
        local_experts=local_experts,
        global_experts=global_experts,
        slots=local_experts,
        carrier_rows=int(hidden.shape[0]),
    )


def moonep_graph_key(graph):
    return graph.moonep_key if getattr(graph, 'backend', None) == 'a2a' else graph.key


def validate_overlap_parallel_config(config):
    """Common Dense/routed topology; sequence shards remain owned by FB linears."""
    tp, pp = (getattr(config, name, 1) for name in ('tensor_model_parallel_size', 'pipeline_model_parallel_size'))
    vpp = getattr(config, 'virtual_pipeline_model_parallel_size', None)
    vpp = 1 if vpp is None else vpp
    if (
        any(type(size) is not int or size < 1 for size in (tp, pp, vpp))  # pylint: disable=unidiomatic-typecheck
        or getattr(config, 'expert_tensor_parallel_size', 1) != 1
        or getattr(config, 'context_parallel_size', 1) != 1
        or (pp == 1 and vpp != 1)
    ):
        raise ValueError('MoonEP overlap requires positive TP/PP, regular VPP and ETP1/CP1')
    # TP1 normalization belongs to the original argument entrypoint. Consume
    # its actual config here; TP size does not determine whether SP is active.
    return tp, pp, vpp, bool(getattr(config, 'sequence_parallel', False))


def validate_dense_layer(layer):
    """Admit ordinary Dense FB math without constructing a native expert plan."""
    import torch

    config, mlp = layer.config, layer.mlp
    validate_overlap_parallel_config(config)
    if (
        not isinstance(mlp, torch.nn.Module)  # pylint: disable=too-many-boolean-expressions
        or hasattr(mlp, 'experts')
        or hasattr(mlp, 'hot_experts')
        or getattr(mlp, 'token_dispatcher', None) is not None
        or getattr(mlp, 'shared_experts', None) is not None
        or getattr(config, 'add_bias_linear', False)
        or getattr(config, 'fp8', None)
        or getattr(config, 'fp4', None)
        or getattr(layer, 'hidden_dropout', 0)
        or getattr(config, 'attention_dropout', 0)
        or getattr(layer, 'moonep_math_version', None) is not None
    ):
        raise ValueError('mixed Dense layer requires ordinary CP1 math without dropout')


def validate_forward_layer(layer):
    """Reject unsupported layer math before attention or native submission."""
    if getattr(layer, 'moonep_math_version', None) is not None:
        raise ValueError('Kimi/model-specific attention adapters are disabled in MoonEP overlap')
    import torch.nn.functional as F
    from ..config_validation import validate_recompute_config

    config = layer.config
    validate_recompute_config(config)
    manager = getattr(getattr(layer.mlp, 'token_dispatcher', None), '_comm_manager', None)
    if manager is None and not hasattr(layer.mlp, 'experts') and not hasattr(layer.mlp, 'hot_experts'):
        return validate_dense_layer(layer)
    experts = getattr(manager, 'virtual_experts', None)
    if experts is None or experts.gtp_enabled:
        raise ValueError('MoonEP layer requires a bound standard manager')
    validate_overlap_parallel_config(config)
    if (
        getattr(config, 'moe_expert_capacity_factor', None) is not None  # pylint: disable=too-many-boolean-expressions
        or getattr(config, 'moe_pad_expert_input_to_capacity', False)
        or getattr(config, 'moe_apply_probs_on_input', False)
        or getattr(config, 'moe_latent_size', None)
        or getattr(config, 'add_bias_linear', False)
        or (getattr(config, 'glu_linear_offset', 0) != 0)
        or (getattr(config, 'activation_func_clamp_value', None) is not None)
        or (getattr(config, 'moe_mlp_glu_interleave_size', None) is not None)
        or getattr(config, 'fp8', None)
        or getattr(config, 'fp4', None)
        or getattr(layer, 'hidden_dropout', 0)
        or getattr(config, 'hidden_dropout', 0)
        or getattr(config, 'attention_dropout', 0)
        or (getattr(config, 'moe_input_jitter_eps', None) is not None)
        or (not getattr(config, 'gated_linear_unit', False))
        or (getattr(config, 'activation_func', None) is not F.silu)
    ):
        raise ValueError(
            'MoonEP routed layer requires bias-free SwiGLU with post-activation probabilities, no drop/latent/FP8'
        )
    if (
        getattr(config, 'moe_token_dispatcher_type', None) != 'flex'
        or getattr(config, 'moe_flex_dispatcher_backend', None) != 'moonep'
    ):
        raise ValueError('MoonEP routed layer requires the MoonEP Flex backend')
    return manager


def validate_layer_cotangent(output, grad):
    import torch

    if (
        not isinstance(output, torch.Tensor)  # pylint: disable=too-many-boolean-expressions
        or not output.requires_grad
        or not isinstance(grad, torch.Tensor)
        or grad.shape != output.shape
        or grad.dtype != output.dtype
        or grad.device != output.device
    ):
        raise ValueError('MoonEP backward requires a training graph and matching output cotangent')


def compact_router_outputs(probs, routing_map, *, tokens, topk, global_experts):
    import torch

    if (
        routing_map.ndim != 2  # pylint: disable=too-many-boolean-expressions
        or probs.ndim != 2
        or routing_map.shape[0] != tokens
        or probs.shape != routing_map.shape
        or probs.device != routing_map.device
        or topk > global_experts
    ):
        raise ValueError("router output shape/device differs from frozen layout")
    if routing_map.dtype == torch.bool:
        if routing_map.shape[1] != global_experts:
            raise ValueError("dense router mask must be [tokens, global_experts]")
        _, indices = torch.topk(routing_map.to(torch.int32), topk, dim=-1, sorted=False)
        compact_probs = torch.gather(probs, 1, indices)
    elif routing_map.dtype in (torch.int32, torch.int64):
        if routing_map.shape[1] != topk:
            raise ValueError("compact router indices must be [tokens, topk]")
        indices, compact_probs = routing_map.to(torch.int64), probs
    else:
        raise TypeError("router must return bool dense mask or integer compact indices")
    counts = torch.zeros(global_experts, dtype=torch.int32, device=indices.device)
    flat = indices.reshape(-1)
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    return (compact_probs.to(torch.float32).contiguous(), indices.to(torch.int32).contiguous(), counts)


class MoonEPLayerGraph:
    def __init__(self, saved_graph_and_graph_inputs, layer, layer_input, expert_plan, checkpointed=False):
        if expert_plan.provider_plan is None or expert_plan.execution_key is None:
            raise ValueError('MoonEP LayerGraph requires an exact provider plan and generation key')
        self.backend = 'moonep'
        if not checkpointed:
            (
                self.attn_graph,
                self.pre_mlp_layernorm_graph,
                self.router_graph,
                self.dispatch_graph,
                self.grouped_mlp_graph,
                self.combine_graph,
                self.mlp_bda_graph,
                self.shared_experts_graph,
            ) = saved_graph_and_graph_inputs
        else:
            self.mlp_bda_graph = (None, None)
        self.layer = layer
        self.layer_input = layer_input
        self.checkpointed = checkpointed
        if expert_plan.exact_graph_ref is not None:
            raise RuntimeError('MoonEP plan is already bound to an exact graph')
        self.expert_plan = expert_plan
        self.is_moe_layer = True
        expert_plan.exact_graph_ref = weakref.ref(self)

    def validate_exact(self, manager, *, forward=False):
        expert_plan = self.expert_plan
        if (
            expert_plan.manager_cookie is not manager._cookie  # pylint: disable=too-many-boolean-expressions
            or not expert_plan.admitted
            or expert_plan.retired
            or expert_plan.execution_key is None
            or expert_plan.exact_graph_ref is None
            or expert_plan.exact_graph_ref() is not self
            or (forward and manager._plan is not expert_plan)
        ):
            raise RuntimeError('MoonEP call received a foreign or retired exact plan')
        return expert_plan

    @property
    def key(self):
        return self.expert_plan.execution_key

    def set_output_boundary(self, detached_output):
        self.mlp_bda_graph = (self.mlp_bda_graph[0], detached_output)

    def get_output_boundary(self):
        return self.mlp_bda_graph[1]


def clear_dispatch_padding(hidden, probs=None, *, cu_seqlens=None, padding_mask=None):
    """Zero framework-owned GMM padding after Dispatch and before its consumer.

    Cache the device mask in FBVirtualExpertPlan for Z3/R1 redispatches, which do
    not return new cumulative counts. Async callers use their existing Q1 wait;
    no host read, collective or additional completion event is introduced.
    """
    import torch

    with torch.no_grad():
        if padding_mask is None:
            if cu_seqlens is None:
                raise ValueError("Dispatch padding requires counts or its saved mask")
            rows = torch.arange(hidden.shape[0], dtype=torch.int32, device=hidden.device)
            padding_mask = rows >= cu_seqlens[-1]
            if hidden.device.type == 'npu':
                cu_seqlens.record_stream(torch.npu.current_stream())
        hidden.masked_fill_(padding_mask.unsqueeze(-1), 0)
        if probs is not None:
            probs.masked_fill_(padding_mask, 0)
        if hidden.device.type == 'npu':
            padding_mask.record_stream(torch.npu.current_stream())
    return padding_mask


def build_physical_counts(
    global_cu_seqlens,
    *,
    rank: int,
    local_experts: int,
    global_experts: int,
    slots: int,
    carrier_rows: int | None = None,
):
    """Return device counts ordered as this rank's L natives followed by B slots.

    MoonEP uses a fixed-capacity carrier.  A rank may receive fewer routed rows
    than that capacity, but grouped GMM must still partition every carrier row.
    Assign the framework-zeroed suffix to the final slot without a device-to-host
    synchronization. clear_dispatch_padding owns this zero-fill contract.
    Zero activation rows make this padding mathematically
    inert in forward, dgrad, and standard AddV2 wgrad.
    """
    import torch

    if global_cu_seqlens.dtype != torch.int32 or global_cu_seqlens.ndim != 1:
        raise TypeError("global_cu_seqlens must be a one-dimensional INT32 tensor")
    if not global_cu_seqlens.is_contiguous():
        raise ValueError("global_cu_seqlens must be contiguous")
    if slots != local_experts:
        raise ValueError("MoonEP FB requires B == L")
    if global_cu_seqlens.numel() != global_experts + slots:
        raise ValueError("global_cu_seqlens must describe E native groups followed by B slots")
    prefix = torch.zeros(1, dtype=global_cu_seqlens.dtype, device=global_cu_seqlens.device)
    global_counts = torch.diff(torch.cat((prefix, global_cu_seqlens))).to(torch.int64)
    begin = int(rank) * int(local_experts)
    end = begin + int(local_experts)
    if begin < 0 or end > int(global_experts):
        raise ValueError("rank/local expert range is outside the global expert axis")
    physical_counts = torch.cat((global_counts[begin:end], global_counts[global_experts:])).contiguous()
    if carrier_rows is not None:
        carrier_rows = int(carrier_rows)
        if carrier_rows <= 0:
            raise ValueError("carrier_rows must be positive")
        physical_counts[-1].add_(carrier_rows - physical_counts.sum())
    return physical_counts
