# Copyright 2025 Huawei Technologies Co., Ltd.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

import torch

from mindspeed.core.transformer.moe.moe_feature import MoELayer
from mindspeed.core.transformer.moe.moe_feature.overlap.token_dispatcher import cann_version_check
from mindspeed.core.transformer.moe.moe_feature.overlap.comm_utils import async_all_gather, async_reduce_scatter
from mindspeed.core.transformer.moe.moe_feature.overlap.moe_common import (
    AG_SHARED_EXPERTS_INPUTS,
    forward_func,
    backward_func,
    set_gemm_backward_need_tensors,
    get_rs_global_hidden_states_grad_with_handle,
)


class MoELayerOverlapAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, moe_layer: MoELayer, router_grad_enabled):
        config = moe_layer.config
        save_tensors = []
        ctx.input_shape = hidden_states.shape
        # input detach graph, leaf node
        hidden_states = hidden_states.detach()
        hidden_states.requires_grad = True
        ctx.routed_group = routed_group = moe_layer.pg_collection.tp_ep
        ctx.shared_group = shared_group = moe_layer.pg_collection.tp
        ctx.shared_and_routed_groups_match = False
        shared_experts_input = None
        shared_experts_allgather_handle = None
        if (config.n_shared_experts or config.moe_shared_expert_intermediate_size) and shared_group.size() > 1:
            # A gathered row represents the same token only if group ranks occur in the same order.
            ctx.shared_and_routed_groups_match = torch.distributed.get_process_group_ranks(shared_group) == (
                torch.distributed.get_process_group_ranks(routed_group)
            )
            # A checkpointed shared FC1 gathers its own input on forward and replay.
            # Its upstream gradient still uses the same dense TP group in backward.
            if not moe_layer.shared_experts_recompute:
                _, shared_experts_input, shared_experts_allgather_handle = async_all_gather(
                    hidden_states, shared_group, is_use_get_global_memory_buffer=not ctx.shared_and_routed_groups_match
                )
                AG_SHARED_EXPERTS_INPUTS.append(shared_experts_input)

        # The router uses grad mode to count auxiliary losses and expert tokens once.
        # A checkpoint's initial forward runs without grad, then replays with grad.
        with torch.set_grad_enabled(router_grad_enabled):
            probs, routing_map = moe_layer.router(hidden_states)

        # Routing metadata and hidden states follow the same expert TP × EP rank order.
        if isinstance(routing_map, tuple):
            global_routing_map_tuple = routing_map
        else:
            _, global_routing_map, gr_handle = async_all_gather(routing_map, routed_group)
            global_routing_map_tuple = (global_routing_map, gr_handle)
        _, global_probs, gp_handle = async_all_gather(probs, routed_group)
        global_probs_tuple = (global_probs, gp_handle)

        if ctx.shared_and_routed_groups_match and shared_experts_input is not None:
            # The dispatcher releases this storage after permutation, so it must be private.
            global_hidden_states, ghs_handle = shared_experts_input, shared_experts_allgather_handle
        else:
            _, global_hidden_states, ghs_handle = async_all_gather(hidden_states, routed_group)
        global_hidden_states = global_hidden_states.view(-1, global_hidden_states.shape[-1])
        global_hidden_states_tuple = (global_hidden_states, ghs_handle)

        # shared experts
        shared_experts_rs_handle = None
        share_experts_output = None
        rs_share_experts_output = None
        if config.n_shared_experts or config.moe_shared_expert_intermediate_size:
            if shared_experts_allgather_handle is not None:
                shared_experts_allgather_handle.wait()

            share_experts_output, _ = forward_func(  # pylint: disable=unbalanced-tuple-unpacking
                moe_layer.shared_experts_forward, hidden_states
            )

            if shared_group.size() > 1:
                # reduce scatter
                _, rs_share_experts_output, shared_experts_rs_handle = async_reduce_scatter(
                    share_experts_output, shared_group
                )
            else:
                rs_share_experts_output = share_experts_output
                shared_experts_rs_handle = None

        token_permutation_input = (global_routing_map_tuple, global_probs_tuple, global_hidden_states_tuple)

        # dispatch input
        save_tensors.append(probs)

        moe_layer.token_dispatcher.hidden_shape = hidden_states.shape
        (
            (dispatched_input, tokens_per_expert, local_map, reversed_local_input_permutation_mapping),
            *token_permutation_input,
        ) = forward_func(moe_layer.token_dispatcher.token_permutation, token_permutation_input)

        save_tensors.append(local_map)

        global_probs_detach, global_hidden_states_detach = token_permutation_input[1][0], token_permutation_input[2][0]

        global_hidden_states_detach.untyped_storage().resize_(0)
        if cann_version_check:
            global_probs_detach.untyped_storage().resize_(0)
        save_tensors.append(global_probs_detach)
        save_tensors.append(global_hidden_states_detach)

        expert_input = (dispatched_input, tokens_per_expert, None)

        def func(dispatched_input, tokens_per_expert, permuted_probs):
            expert_output, mlp_bias = moe_layer.experts(dispatched_input, tokens_per_expert, permuted_probs)
            output, mlp_bias = moe_layer.token_dispatcher.token_unpermutation(
                expert_output, mlp_bias, reversed_local_input_permutation_mapping
            )
            return output, mlp_bias, expert_output.dtype

        (output, mlp_bias, expert_dtype), *_ = forward_func(func, expert_input)

        _, output_rs, token_unpermutation_rs_handle = async_reduce_scatter(output, routed_group)

        ctx.token_unpermutation_output_shape = output.shape
        token_unpermutation_rs_handle.wait()
        output.untyped_storage().resize_(0)
        # Keep router precision through ReduceScatter, then restore the expert output dtype.
        output_rs = output_rs.view(ctx.input_shape).to(expert_dtype)

        save_tensors.append(dispatched_input)
        save_tensors.append(hidden_states)
        save_tensors.append(output)
        save_tensors.append(share_experts_output)
        ctx.save_for_backward(*save_tensors)

        if config.n_shared_experts or config.moe_shared_expert_intermediate_size:
            if shared_experts_rs_handle is not None:
                shared_experts_rs_handle.wait()
            output_rs = output_rs + rs_share_experts_output
            rs_share_experts_output.untyped_storage().resize_(0)
            share_experts_output.untyped_storage().resize_(0)
            return output_rs, mlp_bias

        return output_rs.detach(), mlp_bias

    @staticmethod
    def backward(ctx, *args):
        (
            scores,
            local_map,
            global_probs_detach,
            global_hidden_states_detach,
            dispatched_input,
            input_,
            output,
            share_experts_graph,
        ) = ctx.saved_tensors

        token_unpermutation_output_shape = ctx.token_unpermutation_output_shape

        if share_experts_graph is not None and ctx.shared_group.size() > 1:
            _, ag_share_experts_grad_input, ag_share_experts_handle = async_all_gather(args[0], ctx.shared_group)
        else:
            ag_share_experts_grad_input = args[0]
            ag_share_experts_handle = None

        if ctx.shared_and_routed_groups_match:
            ag_experts_grad_input, ag_experts_handle = ag_share_experts_grad_input, ag_share_experts_handle
        else:
            _, ag_experts_grad_input, ag_experts_handle = async_all_gather(args[0], ctx.routed_group)

        args = None
        if ag_share_experts_handle is not None:
            ag_share_experts_handle.wait()

        if share_experts_graph is not None:
            # shared_expert backward.
            share_experts_graph.backward(ag_share_experts_grad_input)
        ag_experts_handle.wait()
        ag_experts_grad_input = ag_experts_grad_input.view(token_unpermutation_output_shape)
        ag_share_experts_grad_input = None
        # permute backward prepare.
        set_gemm_backward_need_tensors(
            (dispatched_input, global_hidden_states_detach, local_map, input_, ctx.routed_group)
        )

        # token unpermute&expert backward.
        output.backward(ag_experts_grad_input)

        global_probs_grad = global_probs_detach.grad

        _, rs_global_probs_grad, rs_global_probs_grad_handle = async_reduce_scatter(global_probs_grad, ctx.routed_group)
        rs_global_probs_grad_handle.wait()
        global_probs_grad.untyped_storage().resize_(0)

        # router backward.
        backward_func(scores, rs_global_probs_grad)

        rs_global_hidden_states_grad, rs_handle = get_rs_global_hidden_states_grad_with_handle()  # pylint: disable=unpacking-non-sequence
        rs_handle.wait()

        rs_global_hidden_states_grad = rs_global_hidden_states_grad.view(ctx.input_shape)
        # expert grad + shared expert grad
        rs_global_hidden_states_grad += input_.grad
        return rs_global_hidden_states_grad, None, None
