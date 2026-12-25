# Copyright 2026 Huawei Technologies Co., Ltd.
# pylint: disable=too-many-lines,used-before-assignment,possibly-used-before-assignment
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

from contextlib import nullcontext
import torch
from torch import Tensor

from megatron.core.utils import make_viewless_tensor
from megatron.core import parallel_state
from megatron.core.transformer.moe.moe_utils import permute

from mindspeed.args_utils import get_full_args
from mindspeed.core.transformer.moe.comm_utils import async_all_to_all
from mindspeed.core.tensor_parallel.random import CheckpointWithoutOutput
from ..modules.weight_grad_store import WeightGradStore
from ..modules.attention import (
    attention_forward,
    set_async_alltoall_inputs,
    get_async_alltoall_outputs,
    discard_attention_recompute_outputs_for_mhc_post,
    discard_mlp_mhc_pre_recompute_output,
)
from ..modules.utils import (
    detach_tensor,
    run_graph_backward,
    LayerGraph,
    is_p2p_comm_needed,
    p2p_comm_helper,
    P2PCommOutput,
    P2PCommParams,
)


def router_forward(self, hidden_states, input_ids):
    args = get_full_args()
    if getattr(args, 'n_hash_layers', 0) >= 1:
        probs, routing_map = self.mlp.router(hidden_states, input_ids)
    else:
        probs, routing_map = self.mlp.router(hidden_states)
    return probs, routing_map


def transformer_layer_forward_dense_backward_moe_overlaping(
    fwd_layer,
    hidden_states,
    attention_mask,
    bwd_layer_output_grad=None,
    bwd_layer_graph: LayerGraph = None,
    bwd_unperm_a2a_handle=None,
    next_bwd_layer_graph: LayerGraph = None,
    context=None,
    context_mask=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    attention_bias=None,
    inference_params=None,
    packed_seq_params=None,
    pp_comm_params: P2PCommParams = None,
    bwd_pp_comm_params: P2PCommParams = None,
    input_ids: Tensor = None,
    checkpoint=False,
):
    """
    Run a dense layer forward overlapped with the backward of a MoE layer.

    The forward of ``fwd_layer`` is issued while the backward of
    ``bwd_layer_graph`` (a MoE layer recorded earlier) is replayed, and MoE
    All-to-All communication is overlapped with the next forward computation.

    Args:
        fwd_layer: Layer whose forward pass is executed.
        hidden_states: Input hidden states of shape [s, b, h].
        attention_mask: Attention mask for the forward self-attention.
        bwd_layer_output_grad: Gradient w.r.t. the output of the backward layer.
        bwd_layer_graph: Recorded graph of the layer to backpropagate.
        bwd_unperm_a2a_handle: Pending async All-to-All handle from the previous layer.
        next_bwd_layer_graph: Graph of the next layer, used to prepare its backward.
        context: Encoder hidden states for cross-attention.
        context_mask: Mask for cross-attention.
        rotary_pos_emb: Rotary position embeddings.
        rotary_pos_cos: Cosine part of rotary embeddings in interleaved format.
        rotary_pos_sin: Sine part of rotary embeddings in interleaved format.
        attention_bias: Optional attention bias tensor.
        inference_params: Inference parameters used during generation.
        packed_seq_params: Packed sequence metadata for THD inputs.
        pp_comm_params: Pipeline-parallel communication parameters for forward.
        bwd_pp_comm_params: Pipeline-parallel communication parameters for backward.
        input_ids: Token ids forwarded to hash-routing routers.
        checkpoint: Whether the forward runs under activation checkpointing.

    Returns:
        Tuple of (output, context, recorded layer graph, next-layer backward
        state, pipeline communication output).
    """
    if checkpoint:
        checkpoint_context = torch.no_grad()
    else:
        checkpoint_context = nullcontext()
    args = get_full_args()
    use_shared_experts = (
        hasattr(bwd_layer_graph.layer.mlp, 'shared_experts') and bwd_layer_graph.layer.mlp.shared_experts is not None
    )
    bwd_shared_experts = bwd_layer_graph.layer.mlp.shared_experts if use_shared_experts else None
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    a2a_hooked_on_attention = getattr(fwd_layer.self_attention, 'a2a_hooked_on_attention', False)
    bwd_dispatcher = bwd_layer_graph.layer.mlp.token_dispatcher
    swap_unperm2 = getattr(args, 'moe_unperm2_mem_optim_swap', False)
    recomp_norm = getattr(args, 'recompute_norm', False)
    (bwd_dispached_input, bwd_probs, bwd_routing_map, bwd_num_global_tokens_per_local_expert_cpu) = (
        bwd_layer_graph.recompute_needed_tensors
    )

    # Launch swap-in at the beginning of the backward pass.
    if bwd_layer_graph.unperm2_swap_manager:
        bwd_layer_graph.unperm2_swap_manager.async_swap_in(wait_stream=torch.npu.current_stream())
    if bwd_layer_graph.attn_swap_managers:
        for manager in bwd_layer_graph.attn_swap_managers:
            manager.async_swap_in(wait_stream=torch.npu.current_stream())
    if bwd_layer_graph.fc1_swap_manager:
        bwd_layer_graph.fc1_swap_manager.async_swap_in(wait_stream=torch.npu.current_stream())
    if bwd_layer_graph.probs_swap_manager:
        bwd_layer_graph.probs_swap_manager.async_swap_in(wait_stream=torch.npu.current_stream())

    # shard experts backward grad Allgather
    last_comm_handle = None
    if use_shared_experts:
        bwd_dispatcher.overlap_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(bwd_dispatcher.overlap_stream):
            shared_experts_grad = (
                bwd_layer_output_grad if bwd_unperm_a2a_handle is None else bwd_layer_graph.shared_experts_graph[1].grad
            )
            bwd_shared_experts.pre_backward_comm(shared_experts_grad)
            last_comm_handle = bwd_shared_experts.pre_backward_handle
    # Unperm2 Bwd
    # check if backward unpermutation alltoall is launched at bwd layer before
    if bwd_unperm_a2a_handle is None:
        run_graph_backward(bwd_layer_graph.unperm2_graph, bwd_layer_output_grad, keep_grad=True)
        # Async Unperm A2A
        if tp_size > 1 and a2a_hooked_on_attention:
            set_async_alltoall_inputs(
                bwd_dispatcher.backward_async_combine_comm,
                bwd_layer_graph.unperm_a2a_graph[1].grad,
                input_splits=bwd_layer_graph.input_splits,
                output_splits=bwd_layer_graph.output_splits,
                output_splits_tp=bwd_layer_graph.output_splits_tp,
                wait_event=last_comm_handle,
            )
        else:
            unperm1_out_grad, bwd_unperm_a2a_handle = bwd_dispatcher.backward_async_combine_comm(
                bwd_layer_graph.unperm_a2a_graph[1].grad,
                input_splits=bwd_layer_graph.input_splits,
                output_splits=bwd_layer_graph.output_splits,
                output_splits_tp=bwd_layer_graph.output_splits_tp,
                wait_event=last_comm_handle,
            )
            last_comm_handle = bwd_unperm_a2a_handle
    else:
        unperm1_out_grad = bwd_layer_output_grad

    if args.moe_zero_memory != 'disable':
        with torch.no_grad():
            bwd_input_before_perm1 = bwd_layer_graph.pre_mlp_layernorm_graph[0]

            def recomp_token_permutation1(hidden_states, routing_map):
                hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
                permutated_local_input_tokens, _, _ = permute(
                    hidden_states,
                    routing_map,
                    num_out_tokens=bwd_dispatcher.num_out_tokens,
                    fused=args.moe_permute_fusion,
                )
                return permutated_local_input_tokens

            bwd_perm1_out = recomp_token_permutation1(bwd_input_before_perm1, bwd_routing_map)

    with checkpoint_context:
        # Atten Fwd
        detached_layer_input = hidden_states

        # Residual connection.
        residual1 = detached_layer_input

        # input_layernorm + AttentionForward
        hidden_states = attention_forward(
            fwd_layer,
            detached_layer_input,
            residual1,
            attention_mask=attention_mask,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=None,
            rotary_pos_sin=None,
            attention_bias=None,
            packed_seq_params=packed_seq_params,
            recompute_norm=recomp_norm,
        )
        if bwd_unperm_a2a_handle is None and tp_size > 1 and a2a_hooked_on_attention:
            unperm1_out_grad, bwd_unperm_a2a_handle = get_async_alltoall_outputs()

        attention_graph, detached_attention_out = (
            hidden_states,
            detach_tensor(hidden_states, checkpoint_forward=checkpoint),
        )

        # Residual connection.
        residual2 = detached_attention_out

        if recomp_norm:
            fwd_layer.norm_ckpt2 = CheckpointWithoutOutput()
            pre_mlp_layernorm_output = fwd_layer.norm_ckpt2.checkpoint(
                fwd_layer.pre_mlp_layernorm, False, detached_attention_out
            )
        else:
            pre_mlp_layernorm_output = fwd_layer.pre_mlp_layernorm(detached_attention_out)

    if args.moe_zero_memory != 'disable':
        (bwd_perm_a2a_out, bwd_recomp_perm_a2a_handle), _ = bwd_dispatcher.async_dispatch_comm(
            bwd_perm1_out,
            output_splits=bwd_layer_graph.output_splits,
            input_splits=bwd_layer_graph.input_splits,
            output_splits_tp=bwd_layer_graph.output_splits_tp,
        )
        last_comm_handle = bwd_recomp_perm_a2a_handle

    bwd_unperm_a2a_handle.wait()
    bwd_unperm_a2a_handle = None
    run_graph_backward(bwd_layer_graph.unperm1_graph, unperm1_out_grad)
    unperm1_out_grad.untyped_storage().resize_(0)

    # Shared Experts Backward
    if use_shared_experts:
        with torch.npu.stream(bwd_dispatcher.overlap_stream):
            WeightGradStore.start_decouple()
            bwd_shared_experts.linear_fc2_act_fc1_backward(bwd_layer_graph.shared_experts_graph, keep_grad=True)
            WeightGradStore.end_decouple()

    if bwd_layer_graph.fc1_swap_manager:
        bwd_layer_graph.fc1_swap_manager.wait_swap_in()
    if bwd_layer_graph.probs_swap_manager:
        bwd_layer_graph.probs_swap_manager.wait_swap_in()
    if bwd_layer_graph.act_ckpt_manager is not None:
        bwd_layer_graph.act_ckpt_manager.recompute(True)

    WeightGradStore.start_decouple()
    run_graph_backward(bwd_layer_graph.grouped_mlp_graph, keep_grad=True)  # keep for dw
    WeightGradStore.end_decouple()

    run_graph_backward(bwd_layer_graph.perm2_graph, keep_graph=True)  # keep for dw

    (perm1_out_grad, bwd_perm_a2a_handle), (perm1_prob_out_grad, bwd_prob_handle) = (
        bwd_dispatcher.backward_async_dispatch_comm(
            bwd_layer_graph.perm_a2a_graph[1][0].grad,
            bwd_layer_graph.perm_a2a_graph[1][1].grad,
            input_splits=bwd_layer_graph.output_splits,
            output_splits=bwd_layer_graph.input_splits,
            input_splits_tp=bwd_layer_graph.output_splits_tp,
            wait_event=last_comm_handle,
        )
    )
    last_comm_handle = bwd_prob_handle if bwd_prob_handle else bwd_perm_a2a_handle

    # launch shared experts post backward comm
    if use_shared_experts:
        with torch.npu.stream(bwd_dispatcher.overlap_stream):
            bwd_shared_experts.post_backward_comm(wait_event=last_comm_handle)

    if args.moe_zero_memory != 'disable':
        # restore fc1 input for dw computation
        with torch.no_grad():
            bwd_recomp_perm_a2a_handle.wait()
            bwd_recomp_perm_a2a_handle = None
            recompute_fc1_input, _ = bwd_dispatcher.token_permute2(
                bwd_perm_a2a_out, None, bwd_num_global_tokens_per_local_expert_cpu
            )
            bwd_perm_a2a_out.untyped_storage().resize_(0)
        bwd_dispached_input.untyped_storage().resize_(recompute_fc1_input.untyped_storage().size())
        bwd_dispached_input.untyped_storage().copy_(recompute_fc1_input.untyped_storage())
        recompute_fc1_input.untyped_storage().resize_(0)

    WeightGradStore.pop(experts_only=True)

    # Grouped MLP dw computation
    with checkpoint_context:
        # MLP Forward
        detached_mlp_input = detach_tensor(pre_mlp_layernorm_output, checkpoint_forward=checkpoint)
        mlp_output_with_bias = fwd_layer.mlp(detached_mlp_input)
        if recomp_norm:
            fwd_layer.norm_ckpt2.discard_output()
            mlp_output_with_bias[0].register_hook(fwd_layer.norm_ckpt2.recompute)

    bwd_perm_a2a_handle.wait()
    bwd_perm_a2a_handle = None
    if bwd_prob_handle:
        bwd_prob_handle.wait()

    if use_shared_experts:
        with torch.npu.stream(bwd_dispatcher.overlap_stream):
            shared_experts_grad = bwd_shared_experts.get_backward_grad()
            if shared_experts_grad is not None:
                bwd_layer_graph.pre_mlp_layernorm_graph[1].grad = shared_experts_grad

    torch.npu.current_stream().wait_stream(bwd_dispatcher.overlap_stream)
    run_graph_backward(bwd_layer_graph.perm1_graph, [perm1_out_grad, perm1_prob_out_grad])
    perm1_out_grad.untyped_storage().resize_(0)

    # router backward
    if bwd_layer_graph.unperm2_swap_manager:
        bwd_layer_graph.unperm2_swap_manager.wait_swap_in()
    probs_grad = None
    if swap_unperm2:
        # dprobs computation
        output_grad = bwd_layer_output_grad
        if hasattr(bwd_layer_graph, 'last_layer_input_grad'):
            output_grad = bwd_layer_graph.last_layer_input_grad
        H = bwd_layer_graph.unperm2_swap_manager.npu_tensor.shape[-1]
        K = args.moe_router_topk
        probs_dtype = bwd_probs.dtype
        probs_grad = bwd_layer_graph.unperm2_swap_manager.npu_tensor.reshape(-1, K, H).to(probs_dtype) * output_grad.to(
            probs_dtype
        )
        output_grad.untyped_storage().resize_(0)
        bwd_layer_graph.unperm2_swap_manager.npu_tensor.untyped_storage().resize_(0)
        probs_grad = probs_grad.sum(dim=-1)

    run_graph_backward(bwd_layer_graph.router_graph, probs_grad)

    run_graph_backward(bwd_layer_graph.pre_mlp_layernorm_graph, keep_graph=True)
    WeightGradStore.start_decouple()
    if bwd_layer_graph.attn_swap_managers:
        for manager in bwd_layer_graph.attn_swap_managers:
            manager.wait_swap_in()
    run_graph_backward(bwd_layer_graph.attn_graph, keep_grad=True)
    WeightGradStore.end_decouple()

    if next_bwd_layer_graph is not None and getattr(next_bwd_layer_graph, 'is_moe_layer', False):
        run_graph_backward(next_bwd_layer_graph.unperm2_graph, bwd_layer_graph.layer_input.grad, keep_graph=True)

    next_layer_output_grad, next_bwd_unperm_a2a_handle = (getattr(bwd_layer_graph.layer_input, 'grad', None), None)
    if next_bwd_layer_graph is not None and getattr(next_bwd_layer_graph, 'is_moe_layer', False):
        next_layer_output_grad, next_bwd_unperm_a2a_handle = (
            next_bwd_layer_graph.layer.mlp.token_dispatcher.backward_async_combine_comm(
                next_bwd_layer_graph.unperm_a2a_graph[1].grad,
                output_splits=next_bwd_layer_graph.output_splits,
                input_splits=next_bwd_layer_graph.input_splits,
                output_splits_tp=next_bwd_layer_graph.output_splits_tp,
            )
        )

    with checkpoint_context:
        with fwd_layer.bias_dropout_add_exec_handler():
            hidden_states = fwd_layer.mlp_bda(fwd_layer.training, fwd_layer.config.bias_dropout_fusion)(
                mlp_output_with_bias, residual2, fwd_layer.hidden_dropout
            )

    # Jit compiled function creates 'view' tensor. This tensor
    # potentially gets saved in the MPU checkpoint function context,
    # which rejects view tensors. While making a viewless tensor here
    # won't result in memory savings (like the data loader, or
    # p2p_communication), it serves to document the origin of this
    # 'view' tensor.
    output = make_viewless_tensor(inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True)
    discard_attention_recompute_outputs_for_mhc_post(fwd_layer, output)

    # handle fwd p2p communication
    next_iter_input_tensor, fwd_p2p_handles = None, None
    fwd_pp_comm_params = pp_comm_params
    if is_p2p_comm_needed(fwd_pp_comm_params):
        next_iter_input_tensor, fwd_p2p_handles = p2p_comm_helper(fwd_pp_comm_params, output)

    # handle bwd p2p communication
    next_iter_output_tensor_grad, bwd_p2p_handles = None, None
    if is_p2p_comm_needed(bwd_pp_comm_params):
        next_iter_output_tensor_grad, bwd_p2p_handles = p2p_comm_helper(
            bwd_pp_comm_params, bwd_layer_graph.layer_input.grad
        )

    WeightGradStore.pop()

    saved_tensors = (
        (attention_graph, detached_attention_out),
        (pre_mlp_layernorm_output, detached_mlp_input),
        (None, None),
        (None, None),
        (None, None),
        (None, None),  # perm2 graph
        (None, None),  # grouped mlp graph
        (None, None),  # unperm1 graph
        (None, None),
        (output, None),  # unperm2 graph
        (None, None),
        detached_layer_input,
    )

    # Dense layer don't need recompute, so recompute_needed_tensors is [].
    graph = LayerGraph(saved_tensors, [], fwd_layer, checkpointed=checkpoint)

    if hasattr(fwd_layer.self_attention, 'swap_managers'):
        graph.attn_swap_managers = fwd_layer.self_attention.swap_managers

    # save original layer output for probs_grad computation
    if swap_unperm2 and next_bwd_layer_graph is not None and getattr(next_bwd_layer_graph, 'is_moe_layer', False):
        next_bwd_layer_graph.last_layer_input_grad = bwd_layer_graph.layer_input.grad

    for tensor in bwd_layer_graph.recompute_needed_tensors:
        if tensor is not None:
            tensor.untyped_storage().resize_(0)

    return (
        output,
        context,
        graph,
        (next_layer_output_grad, next_bwd_unperm_a2a_handle),
        P2PCommOutput(
            next_iter_input_tensor,
            next_iter_output_tensor_grad,
            fwd_p2p_handles,
            bwd_p2p_handles,
            getattr(bwd_layer_graph.layer_input, 'grad', None),
        ),
    )


def transformer_layer_forward_moe_backward_dense_overlaping(
    fwd_layer,
    hidden_states,
    attention_mask,
    bwd_layer_output_grad=None,
    bwd_layer_graph: LayerGraph = None,
    bwd_unperm_a2a_handle=None,
    next_bwd_layer_graph: LayerGraph = None,
    context=None,
    context_mask=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    attention_bias=None,
    inference_params=None,
    packed_seq_params=None,
    pp_comm_params: P2PCommParams = None,
    bwd_pp_comm_params: P2PCommParams = None,
    input_ids: Tensor = None,
    checkpoint=False,
):
    """
    Run a MoE layer forward overlapped with the backward of a dense layer.

    Issues the MoE forward (permute, All-to-All dispatch/combine, experts) of
    ``fwd_layer`` while replaying the recorded backward graph of the dense
    ``bwd_layer_graph``.

    Args:
        fwd_layer: Layer whose forward pass is executed.
        hidden_states: Input hidden states of shape [s, b, h].
        attention_mask: Attention mask for the forward self-attention.
        bwd_layer_output_grad: Gradient w.r.t. the output of the backward layer.
        bwd_layer_graph: Recorded graph of the layer to backpropagate.
        bwd_unperm_a2a_handle: Pending async All-to-All handle from the previous layer.
        next_bwd_layer_graph: Graph of the next layer, used to prepare its backward.
        context: Encoder hidden states for cross-attention.
        context_mask: Mask for cross-attention.
        rotary_pos_emb: Rotary position embeddings.
        rotary_pos_cos: Cosine part of rotary embeddings in interleaved format.
        rotary_pos_sin: Sine part of rotary embeddings in interleaved format.
        attention_bias: Optional attention bias tensor.
        inference_params: Inference parameters used during generation.
        packed_seq_params: Packed sequence metadata for THD inputs.
        pp_comm_params: Pipeline-parallel communication parameters for forward.
        bwd_pp_comm_params: Pipeline-parallel communication parameters for backward.
        input_ids: Token ids forwarded to hash-routing routers.
        checkpoint: Whether the forward runs under activation checkpointing.

    Returns:
        Tuple of (output, context, recorded layer graph, next-layer backward
        state, pipeline communication output).
    """
    args = get_full_args()
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    use_shared_experts = hasattr(fwd_layer.mlp, 'shared_experts') and fwd_layer.mlp.shared_experts is not None
    fwd_shared_experts = fwd_layer.mlp.shared_experts if use_shared_experts else None
    a2a_hooked_on_attention = getattr(fwd_layer.self_attention, 'a2a_hooked_on_attention', False)
    fwd_dispatcher = fwd_layer.mlp.token_dispatcher
    swap_unperm2 = getattr(args, 'moe_unperm2_mem_optim_swap', False)
    recomp_norm = getattr(args, 'recompute_norm', False)

    if checkpoint:
        checkpoint_context = torch.no_grad()
    else:
        checkpoint_context = nullcontext()
    recomp_norm = getattr(args, 'recompute_norm', False)

    if bwd_layer_graph.attn_swap_managers:
        for manager in bwd_layer_graph.attn_swap_managers:
            manager.async_swap_in(wait_stream=torch.npu.current_stream())

    with checkpoint_context:
        # Atten Fwd
        detached_layer_input = hidden_states

        # Residual connection.
        residual1 = detached_layer_input

        # input_layernorm + AttentionForward
        hidden_states = attention_forward(
            fwd_layer,
            detached_layer_input,
            residual1,
            attention_mask=attention_mask,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
            recompute_norm=recomp_norm,
        )

        attention_graph, detached_attention_out = hidden_states, detach_tensor(hidden_states)

        # Residual connection.
        residual2 = detached_attention_out

        if recomp_norm:
            fwd_layer.norm_ckpt2 = CheckpointWithoutOutput()
            pre_mlp_layernorm_output = fwd_layer.norm_ckpt2.checkpoint(
                fwd_layer.pre_mlp_layernorm, False, detached_attention_out
            )
        else:
            pre_mlp_layernorm_output = fwd_layer.pre_mlp_layernorm(detached_attention_out)

        # MLP.
        detached_mlp_input = detach_tensor(pre_mlp_layernorm_output)
        if hasattr(fwd_layer.mlp.token_dispatcher, "num_tokens_per_expert") and (
            getattr(args, "enable_expert_placement", False) or getattr(args, "print_expert_load", False)
        ):
            fwd_layer.mlp.predict_expert_load(fwd_layer.mlp.token_dispatcher.num_tokens_per_expert)

        probs, routing_map = router_forward(fwd_layer, detached_mlp_input, input_ids)
        if use_shared_experts:
            fwd_dispatcher.overlap_stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(fwd_dispatcher.overlap_stream):
                fwd_shared_experts.pre_forward_comm(detached_mlp_input, wait_event=bwd_unperm_a2a_handle)
                share_expert_pre_event = fwd_dispatcher.overlap_stream.record_event()

        # Token Permutation Forward
        probs_detached = detach_tensor(probs, checkpoint_forward=checkpoint)
        perm1_out, perm1_probs, tokens_per_expert = fwd_dispatcher.token_permute1(
            detached_mlp_input, probs_detached, routing_map
        )

        if use_shared_experts:
            # Shared Experts Forward.
            torch.npu.current_stream().wait_event(share_expert_pre_event)
            fwd_shared_experts.linear_fc1_forward_and_act()
            fwd_shared_experts.linear_fc2_forward()

        if fwd_dispatcher.num_local_experts > 1:
            # launch synchronization here to wait for non-blocking mem copy in preprocess func.
            fwd_dispatcher.cuda_sync_point = "no_sync"
            torch.npu.current_stream().synchronize()

        torch.npu.current_stream().wait_stream(fwd_dispatcher.overlap_stream)

    last_comm_handle = None
    with checkpoint_context:
        # Async Perm A2A.
        from ..modules.token_dispatcher import PREMUTE_FINISH_EVENT

        if PREMUTE_FINISH_EVENT is not None:
            # Wait for permute1 finish.
            torch.npu.current_stream().wait_event(PREMUTE_FINISH_EVENT)
        (perm_a2a_out, perm_a2a_handle), (perm_prob_a2a_out, perm_prob_a2a_handle) = fwd_dispatcher.async_dispatch_comm(
            perm1_out, perm1_probs, wait_event=last_comm_handle
        )
        last_comm_handle = perm_prob_a2a_handle if perm_prob_a2a_handle else perm_a2a_handle

    WeightGradStore.start_decouple()
    run_graph_backward(bwd_layer_graph.unperm2_graph, bwd_layer_output_grad, keep_grad=True)  # keep for dw
    run_graph_backward(bwd_layer_graph.pre_mlp_layernorm_graph, keep_graph=True)
    WeightGradStore.end_decouple()

    with checkpoint_context:
        if use_shared_experts:
            with torch.npu.stream(fwd_dispatcher.overlap_stream):
                fwd_shared_experts.post_forward_comm(wait_event=last_comm_handle)
                last_comm_handle = fwd_shared_experts.fc2_output_comm_handle

    if recomp_norm:
        fwd_layer.norm_ckpt2.discard_output()

    # Grouped MLP dw computation
    with checkpoint_context:
        # Token Perm2 forward
        perm_a2a_handle.wait()
        perm_prob_a2a_handle.wait()
        perm1_out.untyped_storage().resize_(0)
        detached_perm_a2a_out = detach_tensor(perm_a2a_out)
        detached_perm_prob_a2a_out = detach_tensor(perm_prob_a2a_out, checkpoint_forward=checkpoint)
        dispached_input, dispached_input_probs = fwd_dispatcher.token_permute2(
            detached_perm_a2a_out, detached_perm_prob_a2a_out
        )
        perm_a2a_out.untyped_storage().resize_(0)

        # Grouped MLP Forward
        detached_dispached_input = detach_tensor(dispached_input)
        detached_dispached_input_probs = detach_tensor(dispached_input_probs, checkpoint_forward=checkpoint)
        (expert_output, act_ckpt_manager, fc1_swap_manager, probs_swap_manager), _ = fwd_layer.mlp.experts(
            detached_dispached_input, tokens_per_expert, permuted_probs=detached_dispached_input_probs
        )
        if args.moe_zero_memory != 'disable':
            dispached_input.untyped_storage().resize_(0)
            recompute_needed_tensors = [
                dispached_input,
                probs,
                routing_map,
                fwd_dispatcher.num_global_tokens_per_local_expert_cpu,
            ]
        else:
            recompute_needed_tensors = [None, None, None, None]
        detached_expert_output = detach_tensor(expert_output)

        # Token Unpermutaion Forward
        unperm1_out = fwd_dispatcher.token_unpermute1(detached_expert_output, None)
        expert_output.untyped_storage().resize_(0)
        if use_shared_experts:
            with torch.npu.stream(fwd_dispatcher.overlap_stream):
                shared_expert_output, share_experts_graph = fwd_shared_experts.get_output()
            torch.npu.current_stream().wait_stream(fwd_dispatcher.overlap_stream)

    with checkpoint_context:
        # launch async all2all in the middle of attention graph backward
        if tp_size > 1 and a2a_hooked_on_attention:
            set_async_alltoall_inputs(fwd_dispatcher.async_combine_comm, unperm1_out)
        else:
            unperm_a2a_out, unperm_a2a_handle = fwd_dispatcher.async_combine_comm(unperm1_out)

    WeightGradStore.start_decouple()
    if bwd_layer_graph.attn_swap_managers:
        for manager in bwd_layer_graph.attn_swap_managers:
            manager.wait_swap_in()
    run_graph_backward(bwd_layer_graph.attn_graph, keep_grad=True)
    WeightGradStore.end_decouple()

    if next_bwd_layer_graph is not None and getattr(next_bwd_layer_graph, 'is_moe_layer', False):
        run_graph_backward(
            next_bwd_layer_graph.unperm2_graph,
            bwd_layer_graph.layer_input.grad,
            keep_graph=True,
            keep_grad=swap_unperm2,
        )

    if tp_size > 1 and a2a_hooked_on_attention:
        unperm_a2a_out, unperm_a2a_handle = get_async_alltoall_outputs()

    unperm_a2a_handle.wait()
    unperm_a2a_handle = None
    unperm1_out.untyped_storage().resize_(0)

    next_layer_output_grad, next_bwd_unperm_a2a_handle = bwd_layer_graph.layer_input.grad, None
    if next_bwd_layer_graph is not None and getattr(next_bwd_layer_graph, 'is_moe_layer', False):
        next_layer_output_grad, next_bwd_unperm_a2a_handle = (
            next_bwd_layer_graph.layer.mlp.token_dispatcher.backward_async_combine_comm(
                next_bwd_layer_graph.unperm_a2a_graph[1].grad,
                output_splits=next_bwd_layer_graph.output_splits,
                input_splits=next_bwd_layer_graph.input_splits,
                output_splits_tp=next_bwd_layer_graph.output_splits_tp,
            )
        )

    with checkpoint_context:
        detached_unperm_a2a_out = detach_tensor(unperm_a2a_out, checkpoint_forward=checkpoint)
        route_expert_output, unperm2_swap_manager = fwd_dispatcher.token_unpermute2(detached_unperm_a2a_out)
        unperm_a2a_out.untyped_storage().resize_(0)

        if use_shared_experts:
            detached_shared_expert_output = detach_tensor(shared_expert_output)
            mlp_output = route_expert_output + detached_shared_expert_output
            shared_expert_output.untyped_storage().resize_(0)
        else:
            detached_shared_expert_output = None
            share_experts_graph = None
            mlp_output = route_expert_output

        if recomp_norm:
            mlp_output.register_hook(fwd_layer.norm_ckpt2.recompute)

        with fwd_layer.bias_dropout_add_exec_handler():
            hidden_states = fwd_layer.mlp_bda(fwd_layer.training, fwd_layer.config.bias_dropout_fusion)(
                (mlp_output, None), residual2, fwd_layer.hidden_dropout
            )

    # Jit compiled function creates 'view' tensor. This tensor
    # potentially gets saved in the MPU checkpoint function context,
    # which rejects view tensors. While making a viewless tensor here
    # won't result in memory savings (like the data loader, or
    # p2p_communication), it serves to document the origin of this
    # 'view' tensor.
    output = make_viewless_tensor(inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True)
    discard_attention_recompute_outputs_for_mhc_post(fwd_layer, output)

    # handle fwd p2p communication
    next_iter_input_tensor, fwd_p2p_handles = None, None
    fwd_pp_comm_params = pp_comm_params
    if is_p2p_comm_needed(fwd_pp_comm_params):
        next_iter_input_tensor, fwd_p2p_handles = p2p_comm_helper(fwd_pp_comm_params, output)

    # handle bwd p2p communication
    next_iter_output_tensor_grad, bwd_p2p_handles = None, None
    if is_p2p_comm_needed(bwd_pp_comm_params):
        next_iter_output_tensor_grad, bwd_p2p_handles = p2p_comm_helper(
            bwd_pp_comm_params, bwd_layer_graph.layer_input.grad
        )

    WeightGradStore.pop()

    saved_tensors = (
        (attention_graph, detached_attention_out),
        (pre_mlp_layernorm_output, detached_mlp_input),
        (probs, probs_detached),
        ((perm1_out, perm1_probs), (None, None)),  # perm1 graph
        (None, (detached_perm_a2a_out, detached_perm_prob_a2a_out)),
        (
            (dispached_input, dispached_input_probs),
            (detached_dispached_input, detached_dispached_input_probs),
        ),  # perm2 graph
        (expert_output, detached_expert_output),  # grouped mlp graph
        (unperm1_out, None),  # unperm1 graph
        (None, detached_unperm_a2a_out),
        (output, None),  # unperm2 graph
        (share_experts_graph, detached_shared_expert_output),
        detached_layer_input,
    )

    graph = LayerGraph(saved_tensors, recompute_needed_tensors, fwd_layer, checkpointed=checkpoint)

    graph.act_ckpt_manager = act_ckpt_manager
    graph.unperm2_swap_manager = unperm2_swap_manager
    graph.fc1_swap_manager = fc1_swap_manager
    graph.probs_swap_manager = probs_swap_manager

    if hasattr(fwd_layer.self_attention, 'swap_managers'):
        graph.attn_swap_managers = fwd_layer.self_attention.swap_managers

    for tensor in bwd_layer_graph.recompute_needed_tensors:
        if tensor is not None:
            tensor.untyped_storage().resize_(0)

    return (
        output,
        context,
        graph,
        (next_layer_output_grad, next_bwd_unperm_a2a_handle),
        P2PCommOutput(
            next_iter_input_tensor,
            next_iter_output_tensor_grad,
            fwd_p2p_handles,
            bwd_p2p_handles,
            getattr(bwd_layer_graph.layer_input, 'grad', None),
        ),
    )


def transformer_layer_forward_dense_backward_dense_overlaping(
    fwd_layer,
    hidden_states,
    attention_mask,
    bwd_layer_output_grad=None,
    bwd_layer_graph: LayerGraph = None,
    bwd_unperm_a2a_handle=None,
    next_bwd_layer_graph: LayerGraph = None,
    context=None,
    context_mask=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    attention_bias=None,
    inference_params=None,
    packed_seq_params=None,
    pp_comm_params: P2PCommParams = None,
    bwd_pp_comm_params: P2PCommParams = None,
    input_ids: Tensor = None,
    checkpoint=False,
):
    """
    Run a dense layer forward overlapped with the backward of a dense layer.

    Used when consecutive pipeline layers are both dense: the forward of
    ``fwd_layer`` is issued while the recorded backward graph of
    ``bwd_layer_graph`` is replayed.

    Args:
        fwd_layer: Layer whose forward pass is executed.
        hidden_states: Input hidden states of shape [s, b, h].
        attention_mask: Attention mask for the forward self-attention.
        bwd_layer_output_grad: Gradient w.r.t. the output of the backward layer.
        bwd_layer_graph: Recorded graph of the layer to backpropagate.
        bwd_unperm_a2a_handle: Pending async All-to-All handle from the previous layer.
        next_bwd_layer_graph: Graph of the next layer, used to prepare its backward.
        context: Encoder hidden states for cross-attention.
        context_mask: Mask for cross-attention.
        rotary_pos_emb: Rotary position embeddings.
        rotary_pos_cos: Cosine part of rotary embeddings in interleaved format.
        rotary_pos_sin: Sine part of rotary embeddings in interleaved format.
        attention_bias: Optional attention bias tensor.
        inference_params: Inference parameters used during generation.
        packed_seq_params: Packed sequence metadata for THD inputs.
        pp_comm_params: Pipeline-parallel communication parameters for forward.
        bwd_pp_comm_params: Pipeline-parallel communication parameters for backward.
        input_ids: Token ids forwarded to hash-routing routers.
        checkpoint: Whether the forward runs under activation checkpointing.

    Returns:
        Tuple of (output, context, recorded layer graph, next-layer backward
        state, pipeline communication output).
    """
    if checkpoint:
        checkpoint_context = torch.no_grad()
    else:
        checkpoint_context = nullcontext()
    args = get_full_args()
    ep_group = parallel_state.get_expert_model_parallel_group()
    recomp_norm = getattr(args, 'recompute_norm', False)
    if bwd_layer_graph.attn_swap_managers:
        for manager in bwd_layer_graph.attn_swap_managers:
            manager.async_swap_in(wait_stream=torch.npu.current_stream())

    with checkpoint_context:
        # Atten Fwd
        detached_layer_input = hidden_states
        # Residual connection.
        residual1 = detached_layer_input

        # input_layernorm + AttentionForward
        hidden_states = attention_forward(
            fwd_layer,
            detached_layer_input,
            residual1,
            attention_mask=attention_mask,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
            recompute_norm=recomp_norm,
        )

        attention_graph, detached_attention_out = (
            hidden_states,
            detach_tensor(hidden_states, checkpoint_forward=checkpoint),
        )

        # Residual connection.
        residual2 = detached_attention_out

        if recomp_norm:
            fwd_layer.norm_ckpt2 = CheckpointWithoutOutput()
            pre_mlp_layernorm_output = fwd_layer.norm_ckpt2.checkpoint(
                fwd_layer.pre_mlp_layernorm, False, detached_attention_out
            )
        else:
            pre_mlp_layernorm_output = fwd_layer.pre_mlp_layernorm(detached_attention_out)

        # MLP.
        detached_mlp_input = detach_tensor(pre_mlp_layernorm_output, checkpoint_forward=checkpoint)
        mlp_output_with_bias = fwd_layer.mlp(detached_mlp_input)
        if recomp_norm:
            fwd_layer.norm_ckpt2.discard_output()
            mlp_output_with_bias[0].register_hook(fwd_layer.norm_ckpt2.recompute)

        with fwd_layer.bias_dropout_add_exec_handler():
            hidden_states = fwd_layer.mlp_bda(fwd_layer.training, fwd_layer.config.bias_dropout_fusion)(
                mlp_output_with_bias, residual2, fwd_layer.hidden_dropout
            )

    # Jit compiled function creates 'view' tensor. This tensor
    # potentially gets saved in the MPU checkpoint function context,
    # which rejects view tensors. While making a viewless tensor here
    # won't result in memory savings (like the data loader, or
    # p2p_communication), it serves to document the origin of this
    # 'view' tensor.
    output = make_viewless_tensor(inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True)
    discard_attention_recompute_outputs_for_mhc_post(fwd_layer, output)

    # handle fwd p2p communication
    next_iter_input_tensor, fwd_p2p_handles = None, None
    fwd_pp_comm_params = pp_comm_params
    if is_p2p_comm_needed(fwd_pp_comm_params):
        next_iter_input_tensor, fwd_p2p_handles = p2p_comm_helper(fwd_pp_comm_params, output)

    # Detach backward into dx/dw
    WeightGradStore.start_decouple()
    run_graph_backward(bwd_layer_graph.unperm2_graph, bwd_layer_output_grad, keep_grad=True)  # keep for dw
    run_graph_backward(bwd_layer_graph.pre_mlp_layernorm_graph, keep_graph=True)
    if bwd_layer_graph.attn_swap_managers:
        for manager in bwd_layer_graph.attn_swap_managers:
            manager.wait_swap_in()
    run_graph_backward(bwd_layer_graph.attn_graph, keep_grad=True)
    WeightGradStore.end_decouple()

    if next_bwd_layer_graph is not None and getattr(next_bwd_layer_graph, 'is_moe_layer', False):
        run_graph_backward(next_bwd_layer_graph.unperm2_graph, bwd_layer_graph.layer_input.grad, keep_graph=True)

    next_layer_output_grad, next_bwd_unperm_a2a_handle = bwd_layer_graph.layer_input.grad, None
    if next_bwd_layer_graph is not None and getattr(next_bwd_layer_graph, 'is_moe_layer', False):
        _, next_layer_output_grad, next_bwd_unperm_a2a_handle = async_all_to_all(
            next_bwd_layer_graph.unperm_a2a_graph[1].grad,
            next_bwd_layer_graph.output_splits,
            next_bwd_layer_graph.input_splits,
            ep_group,
        )

    # handle bwd p2p communication
    next_iter_output_tensor_grad, bwd_p2p_handles = None, None
    if is_p2p_comm_needed(bwd_pp_comm_params):
        next_iter_output_tensor_grad, bwd_p2p_handles = p2p_comm_helper(
            bwd_pp_comm_params, bwd_layer_graph.layer_input.grad
        )

    WeightGradStore.pop()

    saved_tensors = (
        (attention_graph, detached_attention_out),
        (pre_mlp_layernorm_output, detached_mlp_input),
        (None, None),
        (None, None),  # perm1 graph
        (None, None),
        (None, None),  # perm2 graph
        (None, None),  # grouped mlp graph
        (None, None),  # unperm1 graph
        (None, None),
        (output, None),  # unperm2 graph
        (None, None),
        detached_layer_input,
    )

    graph = LayerGraph(saved_tensors, [], fwd_layer, checkpointed=checkpoint)
    for tensor in bwd_layer_graph.recompute_needed_tensors:
        if tensor is not None:
            tensor.untyped_storage().resize_(0)

    if hasattr(fwd_layer.self_attention, 'swap_managers'):
        graph.attn_swap_managers = fwd_layer.self_attention.swap_managers

    return (
        output,
        context,
        graph,
        (next_layer_output_grad, next_bwd_unperm_a2a_handle),
        P2PCommOutput(
            next_iter_input_tensor,
            next_iter_output_tensor_grad,
            fwd_p2p_handles,
            bwd_p2p_handles,
            getattr(bwd_layer_graph.layer_input, 'grad', None),
        ),
    )


def transformer_layer_forward_moe_backward_moe_overlaping(
    fwd_layer,
    hidden_states,
    attention_mask,
    bwd_layer_output_grad=None,
    bwd_layer_graph: LayerGraph = None,
    bwd_unperm_a2a_handle=None,
    next_bwd_layer_graph: LayerGraph = None,
    context=None,
    context_mask=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    attention_bias=None,
    inference_params=None,
    packed_seq_params=None,
    pp_comm_params: P2PCommParams = None,
    bwd_pp_comm_params: P2PCommParams = None,
    input_ids: Tensor = None,
    checkpoint=False,
):
    """
    Run a MoE layer forward overlapped with the backward of a MoE layer.

    The heaviest case of forward-backward overlap: both ``fwd_layer`` and
    ``bwd_layer_graph`` are MoE layers, so dispatch/combine All-to-All of the
    forward is issued alongside the graded communication of the backward.

    Args:
        fwd_layer: Layer whose forward pass is executed.
        hidden_states: Input hidden states of shape [s, b, h].
        attention_mask: Attention mask for the forward self-attention.
        bwd_layer_output_grad: Gradient w.r.t. the output of the backward layer.
        bwd_layer_graph: Recorded graph of the layer to backpropagate.
        bwd_unperm_a2a_handle: Pending async All-to-All handle from the previous layer.
        next_bwd_layer_graph: Graph of the next layer, used to prepare its backward.
        context: Encoder hidden states for cross-attention.
        context_mask: Mask for cross-attention.
        rotary_pos_emb: Rotary position embeddings.
        rotary_pos_cos: Cosine part of rotary embeddings in interleaved format.
        rotary_pos_sin: Sine part of rotary embeddings in interleaved format.
        attention_bias: Optional attention bias tensor.
        inference_params: Inference parameters used during generation.
        packed_seq_params: Packed sequence metadata for THD inputs.
        pp_comm_params: Pipeline-parallel communication parameters for forward.
        bwd_pp_comm_params: Pipeline-parallel communication parameters for backward.
        input_ids: Token ids forwarded to hash-routing routers.
        checkpoint: Whether the forward runs under activation checkpointing.

    Returns:
        Tuple of (output, context, recorded layer graph, next-layer backward
        state, pipeline communication output).
    """
    if checkpoint:
        checkpoint_context = torch.no_grad()
    else:
        checkpoint_context = nullcontext()
    args = get_full_args()
    use_shared_experts = hasattr(fwd_layer.mlp, 'shared_experts') and fwd_layer.mlp.shared_experts is not None
    fwd_shared_experts = fwd_layer.mlp.shared_experts if use_shared_experts else None
    bwd_shared_experts = bwd_layer_graph.layer.mlp.shared_experts if use_shared_experts else None
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    recomp_norm = getattr(args, 'recompute_norm', False)
    swap_unperm2 = getattr(args, 'moe_unperm2_mem_optim_swap', False)
    (bwd_dispached_input, bwd_probs, bwd_routing_map, bwd_num_global_tokens_per_local_expert_cpu) = (
        bwd_layer_graph.recompute_needed_tensors
    )
    a2a_hooked_on_attention = getattr(fwd_layer.self_attention, 'a2a_hooked_on_attention', False)
    fwd_dispatcher = fwd_layer.mlp.token_dispatcher
    bwd_dispatcher = bwd_layer_graph.layer.mlp.token_dispatcher
    fwd_layer.mlp.experts.layer_number = fwd_layer.layer_number

    # Launch swap-in
    if bwd_layer_graph.unperm2_swap_manager:
        bwd_layer_graph.unperm2_swap_manager.async_swap_in(wait_stream=torch.npu.current_stream())
    if bwd_layer_graph.attn_swap_managers:
        for manager in bwd_layer_graph.attn_swap_managers:
            manager.async_swap_in(wait_stream=torch.npu.current_stream())

    # shard experts backward grad Allgather
    last_comm_handle = None

    if bwd_layer_graph.fc1_swap_manager:
        bwd_layer_graph.fc1_swap_manager.async_swap_in(wait_stream=torch.npu.current_stream())
    if bwd_layer_graph.probs_swap_manager:
        bwd_layer_graph.probs_swap_manager.async_swap_in(wait_stream=torch.npu.current_stream())
    # mlp_mhc_post BWD and Unperm2 Bwd
    # check if backward unpermutation alltoall is launched at bwd layer before
    if bwd_unperm_a2a_handle is None:
        if getattr(args, 'enable_mhc', False):
            run_graph_backward(bwd_layer_graph.mlp_mhc_post_graph, bwd_layer_output_grad, keep_grad=True)
            run_graph_backward(bwd_layer_graph.unperm2_graph, keep_grad=True)
        else:
            run_graph_backward(bwd_layer_graph.unperm2_graph, bwd_layer_output_grad, keep_grad=True)

        if use_shared_experts:
            shared_experts_grad = bwd_layer_graph.shared_experts_graph[1].grad
            bwd_shared_experts.pre_backward_comm(shared_experts_grad)
            last_comm_handle = bwd_shared_experts.pre_backward_handle

        # Async Unperm A2A
        if tp_size > 1 and a2a_hooked_on_attention:
            set_async_alltoall_inputs(
                bwd_dispatcher.backward_async_combine_comm,
                bwd_layer_graph.unperm_a2a_graph[1].grad,
                input_splits=bwd_layer_graph.input_splits,
                output_splits=bwd_layer_graph.output_splits,
                output_splits_tp=bwd_layer_graph.output_splits_tp,
                wait_event=last_comm_handle,
            )
        else:
            unperm1_out_grad, bwd_unperm_a2a_handle = bwd_dispatcher.backward_async_combine_comm(
                bwd_layer_graph.unperm_a2a_graph[1].grad,
                input_splits=bwd_layer_graph.input_splits,
                output_splits=bwd_layer_graph.output_splits,
                output_splits_tp=bwd_layer_graph.output_splits_tp,
                wait_event=last_comm_handle,
            )
            last_comm_handle = bwd_unperm_a2a_handle
    else:
        if use_shared_experts:
            shared_experts_grad = bwd_layer_graph.shared_experts_graph[1].grad
            bwd_shared_experts.pre_backward_comm(shared_experts_grad)
            last_comm_handle = bwd_shared_experts.pre_backward_handle

        unperm1_out_grad = bwd_layer_output_grad

    if args.moe_zero_memory != 'disable':
        with torch.no_grad():
            bwd_input_before_perm1 = bwd_layer_graph.pre_mlp_layernorm_graph[0]

            def recomp_token_permutation1(hidden_states, routing_map):
                hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
                permutated_local_input_tokens, _, _ = permute(
                    hidden_states,
                    routing_map,
                    num_out_tokens=bwd_dispatcher.num_out_tokens,
                    fused=args.moe_permute_fusion,
                )
                return permutated_local_input_tokens

            bwd_perm1_out = recomp_token_permutation1(bwd_input_before_perm1, bwd_routing_map)

    with checkpoint_context:
        # Residual connection.
        detached_layer_input = hidden_states

        residual1 = detached_layer_input

        # input_layernorm + AttentionForward
        hidden_states = attention_forward(
            fwd_layer,
            detached_layer_input,
            residual1,
            attention_mask=attention_mask,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=None,
            rotary_pos_sin=None,
            attention_bias=None,
            packed_seq_params=packed_seq_params,
            recompute_norm=recomp_norm,
        )

        if bwd_unperm_a2a_handle is None and tp_size > 1 and a2a_hooked_on_attention:
            unperm1_out_grad, bwd_unperm_a2a_handle = get_async_alltoall_outputs()

        attention_graph, detached_attention_out = (
            hidden_states,
            detach_tensor(hidden_states, checkpoint_forward=checkpoint),
        )

        # Residual connection.
        residual2 = detached_attention_out

        if getattr(args, 'enable_mhc', False):
            # mlp mhc pre
            post, comb = None, None
            mlp_mhc_pre_output = fwd_layer.mlp_mhc(detached_attention_out, mhc_stage='pre')
            if isinstance(mlp_mhc_pre_output, tuple):
                mlp_mhc_pre_output, post, comb = mlp_mhc_pre_output[0], mlp_mhc_pre_output[1], mlp_mhc_pre_output[2]
                detached_mlp_mhc_pre_output = detach_tensor(mlp_mhc_pre_output, checkpoint_forward=checkpoint)
                detached_mlp_mhc_post = detach_tensor(post, checkpoint_forward=checkpoint)
                detached_mlp_mhc_comb = detach_tensor(comb, checkpoint_forward=checkpoint)

            if recomp_norm:
                fwd_layer.norm_ckpt2 = CheckpointWithoutOutput()
                pre_mlp_layernorm_output = fwd_layer.norm_ckpt2.checkpoint(
                    fwd_layer.pre_mlp_layernorm, False, detached_mlp_mhc_pre_output
                )
            else:
                pre_mlp_layernorm_output = fwd_layer.pre_mlp_layernorm(detached_mlp_mhc_pre_output)
        else:
            if recomp_norm:
                fwd_layer.norm_ckpt2 = CheckpointWithoutOutput()
                pre_mlp_layernorm_output = fwd_layer.norm_ckpt2.checkpoint(
                    fwd_layer.pre_mlp_layernorm, False, detached_attention_out
                )
            else:
                pre_mlp_layernorm_output = fwd_layer.pre_mlp_layernorm(detached_attention_out)

        # MLP.
        detached_mlp_input = detach_tensor(pre_mlp_layernorm_output)
        if hasattr(fwd_layer.mlp.token_dispatcher, "num_tokens_per_expert") and (
            getattr(args, "enable_expert_placement", False) or getattr(args, "print_expert_load", False)
        ):
            fwd_layer.mlp.predict_expert_load(fwd_layer.mlp.token_dispatcher.num_tokens_per_expert)

        probs, routing_map = router_forward(fwd_layer, detached_mlp_input, input_ids)
        if use_shared_experts:
            fwd_dispatcher.overlap_stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(fwd_dispatcher.overlap_stream):
                fwd_shared_experts.pre_forward_comm(detached_mlp_input, wait_event=bwd_unperm_a2a_handle)
                share_expert_pre_event = fwd_dispatcher.overlap_stream.record_event()

        # Token Permutation1 Forward
        probs_detached = detach_tensor(probs)
        perm1_out, perm1_probs, tokens_per_expert = fwd_dispatcher.token_permute1(
            detached_mlp_input, probs_detached, routing_map
        )

        if fwd_dispatcher.num_local_experts > 1:
            # launch synchronization here to wait for non-blocking mem copy in preprocess func.
            fwd_dispatcher.cuda_sync_point = "no_sync"
            torch.npu.current_stream().synchronize()

        if args.moe_zero_memory != 'disable':
            (bwd_perm_a2a_out, bwd_recomp_perm_a2a_handle), _ = bwd_dispatcher.async_dispatch_comm(
                bwd_perm1_out,
                output_splits=bwd_layer_graph.output_splits,
                input_splits=bwd_layer_graph.input_splits,
                output_splits_tp=bwd_layer_graph.output_splits_tp,
            )
            last_comm_handle = bwd_recomp_perm_a2a_handle

        if use_shared_experts:
            # Shared Experts Forward.
            torch.npu.current_stream().wait_event(share_expert_pre_event)
            fwd_shared_experts.linear_fc1_forward_and_act()
            fwd_shared_experts.linear_fc2_forward()

    bwd_unperm_a2a_handle.wait()
    bwd_unperm_a2a_handle = None
    run_graph_backward(bwd_layer_graph.unperm1_graph, unperm1_out_grad)
    unperm1_out_grad.untyped_storage().resize_(0)

    # Shared Experts Backward
    if use_shared_experts:
        with torch.npu.stream(bwd_dispatcher.overlap_stream):
            WeightGradStore.start_decouple()
            bwd_shared_experts.linear_fc2_act_fc1_backward(bwd_layer_graph.shared_experts_graph, keep_grad=True)
            WeightGradStore.end_decouple()

    with checkpoint_context:
        # Async Perm A2A.
        from ..modules.token_dispatcher import PREMUTE_FINISH_EVENT

        if PREMUTE_FINISH_EVENT is not None:
            # Wait for permute1 finish.
            torch.npu.current_stream().wait_event(PREMUTE_FINISH_EVENT)
        (perm_a2a_out, perm_a2a_handle), (perm_prob_a2a_out, perm_prob_a2a_handle) = fwd_dispatcher.async_dispatch_comm(
            perm1_out, perm1_probs, wait_event=last_comm_handle
        )
        last_comm_handle = perm_prob_a2a_handle if perm_prob_a2a_handle else perm_a2a_handle

    if bwd_layer_graph.fc1_swap_manager:
        bwd_layer_graph.fc1_swap_manager.wait_swap_in()
    if bwd_layer_graph.probs_swap_manager:
        bwd_layer_graph.probs_swap_manager.wait_swap_in()
    if bwd_layer_graph.act_ckpt_manager is not None:
        bwd_layer_graph.act_ckpt_manager.recompute(True)

    WeightGradStore.start_decouple()
    run_graph_backward(bwd_layer_graph.grouped_mlp_graph, keep_grad=True)  # keep for dw
    WeightGradStore.end_decouple()

    with checkpoint_context:
        if use_shared_experts:
            with torch.npu.stream(fwd_dispatcher.overlap_stream):
                fwd_shared_experts.post_forward_comm(wait_event=last_comm_handle)
                last_comm_handle = fwd_shared_experts.fc2_output_comm_handle

    if recomp_norm:
        fwd_layer.norm_ckpt2.discard_output()

    run_graph_backward(bwd_layer_graph.perm2_graph, keep_graph=True)

    (perm1_out_grad, bwd_perm_a2a_handle), (perm1_prob_out_grad, bwd_prob_handle) = (
        bwd_dispatcher.backward_async_dispatch_comm(
            bwd_layer_graph.perm_a2a_graph[1][0].grad,
            bwd_layer_graph.perm_a2a_graph[1][1].grad,
            input_splits=bwd_layer_graph.output_splits,
            output_splits=bwd_layer_graph.input_splits,
            input_splits_tp=bwd_layer_graph.output_splits_tp,
            wait_event=last_comm_handle,
        )
    )
    last_comm_handle = bwd_prob_handle if bwd_prob_handle else bwd_perm_a2a_handle

    # launch shared experts post backward comm
    if use_shared_experts:
        with torch.npu.stream(bwd_dispatcher.overlap_stream):
            bwd_shared_experts.post_backward_comm(wait_event=last_comm_handle)

    # Grouped MLP dw computation
    if args.moe_zero_memory != 'disable':
        # restore fc1 input for dw computation
        with torch.no_grad():
            bwd_recomp_perm_a2a_handle.wait()
            bwd_recomp_perm_a2a_handle = None
            recompute_fc1_input, _ = bwd_dispatcher.token_permute2(
                bwd_perm_a2a_out, None, bwd_num_global_tokens_per_local_expert_cpu
            )
            bwd_perm_a2a_out.untyped_storage().resize_(0)
        bwd_dispached_input.untyped_storage().resize_(recompute_fc1_input.untyped_storage().size())
        bwd_dispached_input.untyped_storage().copy_(recompute_fc1_input.untyped_storage())
        recompute_fc1_input.untyped_storage().resize_(0)

    WeightGradStore.pop(experts_only=True)

    with checkpoint_context:
        # Token Perm2 Forward
        perm_a2a_handle.wait()
        perm_prob_a2a_handle.wait()
        perm1_out.untyped_storage().resize_(0)
        detached_perm_a2a_out = detach_tensor(perm_a2a_out)
        detached_perm_prob_a2a_out = detach_tensor(perm_prob_a2a_out, checkpoint_forward=checkpoint)
        dispached_input, dispached_input_probs = fwd_dispatcher.token_permute2(
            detached_perm_a2a_out, detached_perm_prob_a2a_out
        )
        perm_a2a_out.untyped_storage().resize_(0)

        # Grouped MLP Forward
        detached_dispached_input = detach_tensor(dispached_input)
        detached_dispached_input_probs = detach_tensor(dispached_input_probs, checkpoint_forward=checkpoint)
        (expert_output, act_ckpt_manager, fc1_swap_manager, probs_swap_manager), _ = fwd_layer.mlp.experts(
            detached_dispached_input, tokens_per_expert, permuted_probs=detached_dispached_input_probs
        )
        if args.moe_zero_memory != 'disable':
            dispached_input.untyped_storage().resize_(0)
            recompute_needed_tensors = [
                dispached_input,
                probs,
                routing_map,
                fwd_dispatcher.num_global_tokens_per_local_expert_cpu,
            ]
        else:
            recompute_needed_tensors = [None, None, None, None]
        detached_expert_output = detach_tensor(expert_output)

        # Token Unpermutaion Forward
        unperm1_out = fwd_dispatcher.token_unpermute1(detached_expert_output, None)
        expert_output.untyped_storage().resize_(0)
        if use_shared_experts:
            with torch.npu.stream(fwd_dispatcher.overlap_stream):
                shared_expert_output, share_experts_graph = fwd_shared_experts.get_output()
            torch.npu.current_stream().wait_stream(fwd_dispatcher.overlap_stream)
        bwd_perm_a2a_handle.wait()
        bwd_perm_a2a_handle = None

    with checkpoint_context:
        # launch async all2all in the middle of attention graph backward
        if tp_size > 1 and a2a_hooked_on_attention:
            set_async_alltoall_inputs(fwd_dispatcher.async_combine_comm, unperm1_out)
        else:
            unperm_a2a_out, unperm_a2a_handle = fwd_dispatcher.async_combine_comm(unperm1_out)

    if bwd_prob_handle:
        bwd_prob_handle.wait()
    if use_shared_experts:
        with torch.npu.stream(bwd_dispatcher.overlap_stream):
            shared_experts_grad = bwd_shared_experts.get_backward_grad()
            if shared_experts_grad is not None:
                bwd_layer_graph.pre_mlp_layernorm_graph[1].grad = shared_experts_grad

    torch.npu.current_stream().wait_stream(bwd_dispatcher.overlap_stream)
    run_graph_backward(bwd_layer_graph.perm1_graph, [perm1_out_grad, perm1_prob_out_grad])
    perm1_out_grad.untyped_storage().resize_(0)

    # router backward
    if bwd_layer_graph.unperm2_swap_manager:
        bwd_layer_graph.unperm2_swap_manager.wait_swap_in()
    probs_grad = None
    if swap_unperm2:
        # dprobs computation
        output_grad = bwd_layer_output_grad
        if hasattr(bwd_layer_graph, 'last_layer_input_grad'):
            output_grad = bwd_layer_graph.last_layer_input_grad
        H = bwd_layer_graph.unperm2_swap_manager.npu_tensor.shape[-1]
        K = args.moe_router_topk
        probs_dtype = bwd_probs.dtype
        probs_grad = bwd_layer_graph.unperm2_swap_manager.npu_tensor.reshape(-1, K, H).to(probs_dtype) * output_grad.to(
            probs_dtype
        )
        output_grad.untyped_storage().resize_(0)
        bwd_layer_graph.unperm2_swap_manager.npu_tensor.untyped_storage().resize_(0)
        probs_grad = probs_grad.sum(dim=-1)
    run_graph_backward(bwd_layer_graph.router_graph, probs_grad)
    run_graph_backward(bwd_layer_graph.pre_mlp_layernorm_graph)

    if getattr(args, 'enable_mhc', False):
        # backward for mlp_mhc_pre
        run_graph_backward(
            bwd_layer_graph.mlp_mhc_pre_graph,
            (
                bwd_layer_graph.mlp_mhc_pre_graph[1][0].grad,
                bwd_layer_graph.mlp_mhc_pre_graph[1][1].grad,
                bwd_layer_graph.mlp_mhc_pre_graph[1][2].grad,
            ),
            keep_graph=True,
        )

    WeightGradStore.start_decouple()
    if bwd_layer_graph.attn_swap_managers:
        for manager in bwd_layer_graph.attn_swap_managers:
            manager.wait_swap_in()

    run_graph_backward(bwd_layer_graph.attn_graph, keep_grad=True)
    WeightGradStore.end_decouple()
    if tp_size > 1 and a2a_hooked_on_attention:
        unperm_a2a_out, unperm_a2a_handle = get_async_alltoall_outputs()

    if next_bwd_layer_graph is not None and getattr(next_bwd_layer_graph, 'is_moe_layer', False):
        if getattr(args, 'enable_mhc', False):
            run_graph_backward(
                next_bwd_layer_graph.mlp_mhc_post_graph,
                bwd_layer_graph.layer_input.grad,
                keep_grad=True,
            )
            run_graph_backward(next_bwd_layer_graph.unperm2_graph, keep_graph=True, keep_grad=swap_unperm2)
        else:
            run_graph_backward(
                next_bwd_layer_graph.unperm2_graph,
                bwd_layer_graph.layer_input.grad,
                keep_graph=True,
                keep_grad=swap_unperm2,
            )

    unperm_a2a_handle.wait()
    unperm_a2a_handle = None
    unperm1_out.untyped_storage().resize_(0)

    next_layer_output_grad, next_bwd_unperm_a2a_handle = getattr(bwd_layer_graph.layer_input, 'grad', None), None
    if next_bwd_layer_graph is not None and getattr(next_bwd_layer_graph, 'is_moe_layer', False):
        next_layer_output_grad, next_bwd_unperm_a2a_handle = (
            next_bwd_layer_graph.layer.mlp.token_dispatcher.backward_async_combine_comm(
                next_bwd_layer_graph.unperm_a2a_graph[1].grad,
                output_splits=next_bwd_layer_graph.output_splits,
                input_splits=next_bwd_layer_graph.input_splits,
                output_splits_tp=next_bwd_layer_graph.output_splits_tp,
            )
        )

    with checkpoint_context:
        detached_unperm_a2a_out = detach_tensor(unperm_a2a_out)
        route_expert_output, unperm2_swap_manager = fwd_dispatcher.token_unpermute2(detached_unperm_a2a_out)
        unperm_a2a_out.untyped_storage().resize_(0)

        if use_shared_experts:
            detached_shared_expert_output = detach_tensor(shared_expert_output)
            mlp_output = route_expert_output + detached_shared_expert_output
            shared_expert_output.untyped_storage().resize_(0)
        else:
            detached_shared_expert_output = None
            share_experts_graph = None
            mlp_output = route_expert_output

        if recomp_norm:
            mlp_output.register_hook(fwd_layer.norm_ckpt2.recompute)

        with fwd_layer.bias_dropout_add_exec_handler():
            hidden_states = fwd_layer.mlp_bda(fwd_layer.training, fwd_layer.config.bias_dropout_fusion)(
                (mlp_output, None), residual2, fwd_layer.hidden_dropout
            )

    # Jit compiled function creates 'view' tensor. This tensor
    # potentially gets saved in the MPU checkpoint function context,
    # which rejects view tensors. While making a viewless tensor here
    # won't result in memory savings (like the data loader, or
    # p2p_communication), it serves to document the origin of this
    # 'view' tensor.
    output = make_viewless_tensor(inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True)
    detached_output = detach_tensor(output, checkpoint_forward=checkpoint)

    with checkpoint_context:
        if getattr(args, 'enable_mhc', False):
            # mHC post
            mlp_mhc_output = fwd_layer.mlp_mhc(
                detached_output,
                mhc_stage='post',
                residual=residual2,
                post=detached_mlp_mhc_post,
                comb=detached_mlp_mhc_comb,
            )
            discard_attention_recompute_outputs_for_mhc_post(fwd_layer, mlp_mhc_output)
            discard_mlp_mhc_pre_recompute_output(fwd_layer, mlp_mhc_output)

    # handle fwd p2p communication
    next_iter_input_tensor, fwd_p2p_handles = None, None
    fwd_pp_comm_params = pp_comm_params
    if is_p2p_comm_needed(fwd_pp_comm_params):
        if getattr(args, 'enable_mhc', False):
            next_iter_input_tensor, fwd_p2p_handles = p2p_comm_helper(fwd_pp_comm_params, mlp_mhc_output)
        else:
            next_iter_input_tensor, fwd_p2p_handles = p2p_comm_helper(fwd_pp_comm_params, output)

    # handle bwd p2p communication
    next_iter_output_tensor_grad, bwd_p2p_handles = None, None
    if is_p2p_comm_needed(bwd_pp_comm_params):
        next_iter_output_tensor_grad, bwd_p2p_handles = p2p_comm_helper(
            bwd_pp_comm_params, bwd_layer_graph.layer_input.grad
        )

    WeightGradStore.pop()

    saved_tensors = [
        (attention_graph, detached_attention_out),
        (pre_mlp_layernorm_output, detached_mlp_input),
        (probs, probs_detached),
        ((perm1_out, perm1_probs), (None, None)),  # perm1 graph
        (None, (detached_perm_a2a_out, detached_perm_prob_a2a_out)),
        (
            (dispached_input, dispached_input_probs),
            (detached_dispached_input, detached_dispached_input_probs),
        ),  # perm2 graph
        (expert_output, detached_expert_output),  # grouped mlp graph
        (unperm1_out, None),  # unperm1 graph
        (None, detached_unperm_a2a_out),
        (output, detached_output),  # unperm2 graph
        (share_experts_graph, detached_shared_expert_output),
    ]

    if getattr(args, 'enable_mhc', False):
        saved_tensors.extend(
            [
                (mlp_mhc_output, None),  # mlp_mhc_post graph
                (
                    (mlp_mhc_pre_output, post, comb),
                    (detached_mlp_mhc_pre_output, detached_mlp_mhc_post, detached_mlp_mhc_comb),
                ),  # mlp_mhc_pre graph
            ]
        )

    saved_tensors.append(detached_layer_input)
    saved_tensors = tuple(saved_tensors)

    graph = LayerGraph(saved_tensors, recompute_needed_tensors, fwd_layer, checkpointed=checkpoint)
    graph.act_ckpt_manager = act_ckpt_manager
    graph.unperm2_swap_manager = unperm2_swap_manager
    graph.fc1_swap_manager = fc1_swap_manager
    graph.probs_swap_manager = probs_swap_manager

    if hasattr(fwd_layer.self_attention, 'swap_managers'):
        graph.attn_swap_managers = fwd_layer.self_attention.swap_managers

    # save original layer output for probs_grad computation
    if swap_unperm2 and next_bwd_layer_graph is not None and getattr(next_bwd_layer_graph, 'is_moe_layer', False):
        next_bwd_layer_graph.last_layer_input_grad = bwd_layer_graph.layer_input.grad

    for tensor in bwd_layer_graph.recompute_needed_tensors:
        if tensor is not None:
            tensor.untyped_storage().resize_(0)

    if getattr(args, 'enable_mhc', False):
        return (
            mlp_mhc_output,
            context,
            graph,
            (next_layer_output_grad, next_bwd_unperm_a2a_handle),
            P2PCommOutput(
                next_iter_input_tensor,
                next_iter_output_tensor_grad,
                fwd_p2p_handles,
                bwd_p2p_handles,
                getattr(bwd_layer_graph.layer_input, 'grad', None),
            ),
        )
    else:
        return (
            output,
            context,
            graph,
            (next_layer_output_grad, next_bwd_unperm_a2a_handle),
            P2PCommOutput(
                next_iter_input_tensor,
                next_iter_output_tensor_grad,
                fwd_p2p_handles,
                bwd_p2p_handles,
                getattr(bwd_layer_graph.layer_input, 'grad', None),
            ),
        )
