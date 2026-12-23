# Copyright 2025 Huawei Technologies Co., Ltd.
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

from mindspeed.core.transformer.moe.grouped_matmul_util import GmmContext, get_gmm_op_cls
from mindspeed.core.transformer.moe.moe_feature import (
    parallel_state,
    permute,
    reduce_scatter_to_sequence_parallel_region,
    sort_chunks_by_idxs,
    tensor_parallel,
)
from mindspeed.core.transformer.moe.moe_feature.overlap.comm_utils import async_all_to_all
from mindspeed.core.transformer.moe.moe_feature.overlap.moe_common import (
    backward_func,
    forward_func,
    get_gemm_backward_need_tensors,
    only_recompute_activation_by_chunk,
    set_all2all_experts_output,
)
from mindspeed.model.transformer import should_recompute_activation


class GroupedMlpWithCompAndCommOverlapAll2All(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights1, weights2, args, moe_layer_ctx):
        original_weight1, original_weight2, activation_func, permuted_probs, group_list, layer_number, config = args
        ctx.config = config
        moe_zero_memory = config.moe_zero_memory
        ctx.layer_number = layer_number
        ctx.moe_zero_memory = moe_zero_memory
        ctx.activation_func = activation_func
        use_gmm = inputs.nelement() != 0
        ctx.use_gmm = use_gmm
        gmm_cls = get_gmm_op_cls()
        if use_gmm:
            ctx.gmm_ctx_1 = GmmContext()
            mm1_out = gmm_cls.op_forward(ctx.gmm_ctx_1, inputs, weights1, group_list)[0]
        else:
            mm1_out = torch.matmul(inputs, weights1)
        if moe_zero_memory != "disable":
            inputs.untyped_storage().resize_(0)

        def activation_func_with_probs_detach(x, probs):
            dtype = x.dtype
            act_without_probs = activation_func(x)
            fin_res = act_without_probs * (probs.unsqueeze(-1))
            return fin_res.to(dtype), act_without_probs

        # pylint: disable=unbalanced-tuple-unpacking
        (act_out, act_without_probs), detached_act_inputs, permuted_probs_inputs_detach = forward_func(
            activation_func_with_probs_detach, (mm1_out, permuted_probs)
        )

        is_only_recompute_activation = only_recompute_activation_by_chunk(config, layer_number)
        if moe_zero_memory == "level1" and not is_only_recompute_activation:
            # In zm1, recompute mm1_out and permuted_probs.
            mm1_out.untyped_storage().resize_(0)
            permuted_probs.untyped_storage().resize_(0)
        if use_gmm:
            ctx.gmm_ctx_2 = GmmContext()
            mm2_out = gmm_cls.op_forward(ctx.gmm_ctx_2, act_out, weights2, group_list)[0]
        else:
            mm2_out = torch.matmul(act_out, weights2)

        if moe_zero_memory == "level1" and not is_only_recompute_activation:
            act_without_probs.untyped_storage().resize_(0)
            act_out.untyped_storage().resize_(0)
            moe_layer_ctx.recompute_tensors = (inputs, mm1_out, permuted_probs, act_out, act_without_probs)

        is_recompute_activation = (
            moe_zero_memory == "level0"
            or should_recompute_activation(layer_number, config=config)
            or (moe_zero_memory == "level1" and is_only_recompute_activation)
        )
        if is_recompute_activation:
            act_without_probs.untyped_storage().resize_(0)
            act_out.untyped_storage().resize_(0)
        if moe_zero_memory != "level0" and not (moe_zero_memory == "level1" and is_only_recompute_activation):
            ctx.save_for_backward(
                inputs,
                permuted_probs_inputs_detach,
                detached_act_inputs,
                act_out,
                act_without_probs,
                weights1,
                weights2,
                original_weight1,
                original_weight2,
                group_list,
            )
        else:
            ctx.save_for_backward(
                permuted_probs_inputs_detach,
                detached_act_inputs,
                act_out,
                act_without_probs,
                weights1,
                weights2,
                original_weight1,
                original_weight2,
                group_list,
            )

        return mm2_out, None

    @staticmethod
    def backward(ctx, *grad_outs):
        grad_outs = grad_outs[0]
        config = ctx.config
        layer_number = ctx.layer_number
        moe_zero_memory = ctx.moe_zero_memory
        is_only_recompute_activation = only_recompute_activation_by_chunk(config, layer_number)
        if moe_zero_memory != "level0" and not (moe_zero_memory == "level1" and is_only_recompute_activation):
            (
                mm1_inputs,
                permuted_probs_inputs_detach,
                act_inputs,
                mm2_inputs,
                act_without_probs,
                weights1,
                weights2,
                original_weight1,
                original_weight2,
                group_list,
            ) = ctx.saved_tensors
        else:
            # pylint: disable=unpacking-non-sequence
            (
                permuted_probs_inputs_detach,
                act_inputs,
                mm2_inputs,
                act_without_probs,
                weights1,
                weights2,
                original_weight1,
                original_weight2,
                group_list,
            ) = ctx.saved_tensors
        # pylint: disable=unpacking-non-sequence
        (
            (detach_input, probs, routing_map, num_global_tokens_per_local_expert_cpu, sort_input_by_local_experts),
            permute2_input_detach,
            permute2_graph,
            permute2_prob_detach,
            permute2_prob_graph,
            output_splits,
            input_splits,
            output_splits_tp,
            num_out_tokens,
        ) = get_gemm_backward_need_tensors()

        gmm_cls = get_gmm_op_cls()
        # grad of mm2
        if ctx.use_gmm:
            grad_mm2_inputs = gmm_cls.op_dx(ctx.gmm_ctx_2, grad_outs, weights2, group_list)[0]
        else:
            grad_mm2_inputs = torch.matmul(grad_outs, weights2.t())
        act_graph = mm2_inputs
        is_recompute_activation = (
            moe_zero_memory == "level0"
            or should_recompute_activation(layer_number, config=config)
            or (moe_zero_memory == "level1" and is_only_recompute_activation)
        )

        if is_recompute_activation:
            dtype = act_inputs.dtype
            activation_func = ctx.activation_func
            act_without_probs_ = activation_func(act_inputs)
            mm2_inputs = act_without_probs_ * permuted_probs_inputs_detach.unsqueeze(-1)
            mm2_inputs = mm2_inputs.to(dtype)
            act_without_probs_size = act_without_probs_.untyped_storage().size()
            act_without_probs.untyped_storage().resize_(act_without_probs_size)
            act_without_probs.untyped_storage().copy_(act_without_probs_.untyped_storage())
            act_without_probs = None
            act_without_probs_.untyped_storage().resize_(0)

        if ctx.use_gmm:
            if config.gemm_gradient_accumulation_fusion:
                grad_weights2 = gmm_cls.op_gmm_add(mm2_inputs, weights2, grad_outs, group_list, original_weight2)
            else:
                grad_weights2 = gmm_cls.op_dw(ctx.gmm_ctx_2, mm2_inputs, grad_outs, group_list)[0]
        else:
            grad_weights2 = torch.matmul(mm2_inputs.t(), grad_outs)

        # grad of activation_func_with_probs.
        grad_outs.untyped_storage().resize_(0)
        mm2_inputs.untyped_storage().resize_(0)
        act_graph.backward(grad_mm2_inputs)
        permuted_probs_inputs_detach.untyped_storage().resize_(0)
        grad_mm2_inputs.untyped_storage().resize_(0)
        act_inputs.untyped_storage().resize_(0)

        if moe_zero_memory == "level0" or (moe_zero_memory == "level1" and is_only_recompute_activation):

            def alltoall_token_permutation1(hidden_states, routing_map, probs=None):
                hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
                permutated_local_input_tokens, permuted_probs_, _, _, _ = permute(
                    hidden_states,
                    routing_map,
                    probs,
                    num_out_tokens=num_out_tokens,
                    fused=ctx.config.moe_permute_fusion,
                )
                return permutated_local_input_tokens, permuted_probs_

            permutated_local_input_tokens, permuted_probs_ = alltoall_token_permutation1(
                detach_input, routing_map, probs
            )

            ep_group = parallel_state.get_expert_model_parallel_group()
            _, global_input_tokens, permute1_ep_all_to_all_handle = async_all_to_all(
                permutated_local_input_tokens,
                output_splits,
                input_splits,
                ep_group,
            )

            _, global_probs, permuted_probs_inputs_handle = async_all_to_all(
                permuted_probs_, output_splits, input_splits, ep_group
            )
        if not config.moe_permute_fusion:
            # Because the moe_permute_fusion fusion operator needs to save routing_map for backward
            routing_map.untyped_storage().resize_(0)
        if ctx.use_gmm:
            mm1_inputs_grad = gmm_cls.op_dx(ctx.gmm_ctx_1, act_inputs.grad, weights1, group_list)[0]
        else:
            mm1_inputs_grad = torch.matmul(act_inputs.grad, weights1.t())
        probs.untyped_storage().resize_(0)

        # backward for probs.
        backward_func(permute2_prob_graph, permuted_probs_inputs_detach.grad, retain_graph=True)

        permute2_prob_detach_grad = permute2_prob_detach.grad
        if parallel_state.get_expert_tensor_parallel_world_size() > 1:
            permute2_prob_detach_grad = reduce_scatter_to_sequence_parallel_region(
                permute2_prob_detach.grad,
                group=parallel_state.get_expert_tensor_parallel_group(),
                input_split_sizes=(output_splits_tp.tolist() if output_splits_tp is not None else None),
            )

        _, permute1_prob_backward_input, bw_permute1_prob_all2all_handle = async_all_to_all(
            permute2_prob_detach_grad,
            input_splits,
            output_splits,
            parallel_state.get_expert_model_parallel_group(),
        )

        # Max
        backward_func(permute2_graph, mm1_inputs_grad)
        mm1_inputs_grad.untyped_storage().resize_(0)
        ep_group = parallel_state.get_expert_model_parallel_group()

        if moe_zero_memory == "level0" or (moe_zero_memory == "level1" and is_only_recompute_activation):
            permute1_ep_all_to_all_handle.wait()
            permutated_local_input_tokens.untyped_storage().resize_(0)

        permute2_input_detach_grad = permute2_input_detach.grad
        if parallel_state.get_expert_tensor_parallel_world_size() > 1:
            permute2_input_detach_grad = reduce_scatter_to_sequence_parallel_region(
                permute2_input_detach.grad,
                group=parallel_state.get_expert_tensor_parallel_group(),
                input_split_sizes=(output_splits_tp.tolist() if output_splits_tp is not None else None),
            )

        _, permute1_backward_input, bw_permute1_ep_all2all_handle = async_all_to_all(
            permute2_input_detach_grad,
            input_splits,
            output_splits,
            ep_group,
        )
        # Async alltoall comm for permute 1 backward.
        set_all2all_experts_output(
            (
                permute1_backward_input,
                bw_permute1_ep_all2all_handle,
                permute1_prob_backward_input,
                bw_permute1_prob_all2all_handle,
            )
        )
        if moe_zero_memory == "level0" or (moe_zero_memory == "level1" and is_only_recompute_activation):
            if parallel_state.get_expert_tensor_parallel_world_size() > 1:
                global_input_tokens = tensor_parallel.gather_from_sequence_parallel_region(
                    global_input_tokens,
                    group=parallel_state.get_expert_tensor_parallel_group(),
                    output_split_sizes=(output_splits_tp.tolist() if output_splits_tp is not None else None),
                )
            if parallel_state.get_expert_tensor_parallel_world_size() > 1:
                global_probs = tensor_parallel.gather_from_sequence_parallel_region(
                    global_probs,
                    group=parallel_state.get_expert_tensor_parallel_group(),
                    output_split_sizes=(output_splits_tp.tolist() if output_splits_tp is not None else None),
                )

            permuted_probs_inputs_handle.wait()
            permuted_probs_.untyped_storage().resize_(0)

            mm1_inputs, permuted_probs_inputs_detach = sort_chunks_by_idxs(
                global_input_tokens,
                num_global_tokens_per_local_expert_cpu.ravel(),
                sort_input_by_local_experts,
                probs=global_probs,
            )

            global_probs.untyped_storage().resize_(0)
            permuted_probs_inputs_detach.untyped_storage().resize_(0)
            global_input_tokens.untyped_storage().resize_(0)

        if ctx.use_gmm:
            if config.gemm_gradient_accumulation_fusion:
                # pylint: disable=possibly-used-before-assignment
                mm1_weights_grad = gmm_cls.op_gmm_add(
                    mm1_inputs, weights1, act_inputs.grad, group_list, original_weight1
                )
            else:
                mm1_weights_grad = gmm_cls.op_dw(ctx.gmm_ctx_1, mm1_inputs, act_inputs.grad, group_list)[0]
        else:
            mm1_weights_grad = torch.matmul(mm1_inputs.t(), act_inputs.grad)
        act_inputs.grad.untyped_storage().resize_(0)
        permuted_probs_inputs_detach.untyped_storage().resize_(0)
        return mm1_inputs_grad, mm1_weights_grad, grad_weights2, None, None


def grouped_mlp_with_comp_and_comm_overlap_all2all(inputs, weights1, weights2, args, ctx):
    return GroupedMlpWithCompAndCommOverlapAll2All.apply(inputs, weights1, weights2, args, ctx)
