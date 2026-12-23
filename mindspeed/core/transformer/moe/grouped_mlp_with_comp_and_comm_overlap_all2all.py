# Copyright 2024 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

from megatron.core.parallel_state import get_expert_model_parallel_group, get_expert_tensor_and_model_parallel_group
from megatron.core.transformer.moe.moe_utils import permute, sort_chunks_by_idxs
from mindspeed.args_utils import get_full_args as get_args
from mindspeed.core.transformer.moe.comm_utils import async_all_to_all
from mindspeed.core.transformer.moe.grouped_matmul_util import GmmContext, get_gmm_op_cls
from mindspeed.core.transformer.moe.moe_utils import (
    backward_func,
    forward_func,
    get_gemm_backward_need_tensors,
    only_recompute_activation,
    set_all2all_experts_output,
)
from mindspeed.model.transformer import should_recompute_activation


class GroupedMlpWithCompAndCommOverlapAll2All(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights1, weights2, args, moe_layer_ctx, config=None):
        original_weight1, original_weight2, activation_func, group_list, layer_number = args
        global_args = get_args()
        moe_zero_memory = global_args.moe_zero_memory
        ctx.layer_number = layer_number
        ctx.config = config
        ctx.moe_zero_memory = moe_zero_memory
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
        act_out, detached_act_inputs = forward_func(activation_func, mm1_out)  # pylint: disable=unbalanced-tuple-unpacking

        is_only_recompute_activation = only_recompute_activation(layer_number, config=ctx.config)
        if moe_zero_memory == "level1" and not is_only_recompute_activation:
            mm1_out.untyped_storage().resize_(0)
        if use_gmm:
            ctx.gmm_ctx_2 = GmmContext()
            mm2_out = gmm_cls.op_forward(ctx.gmm_ctx_2, act_out, weights2, group_list)[0]
        else:
            mm2_out = torch.matmul(act_out, weights2)

        if moe_zero_memory == "level1" and not is_only_recompute_activation:
            act_out.untyped_storage().resize_(0)
            moe_layer_ctx.recompute_tensors = (inputs, mm1_out, act_out)
        is_recompute_activation = (
            moe_zero_memory == "level0"
            or should_recompute_activation(layer_number, config=ctx.config)
            or (moe_zero_memory == "level1" and is_only_recompute_activation)
        )
        if is_recompute_activation:
            act_out.untyped_storage().resize_(0)
            ctx.activation_func = activation_func
        if moe_zero_memory != "level0" and not (moe_zero_memory == "level1" and is_only_recompute_activation):
            ctx.save_for_backward(
                inputs, detached_act_inputs, act_out, weights1, weights2, original_weight1, original_weight2, group_list
            )
        else:
            ctx.save_for_backward(
                detached_act_inputs, act_out, weights1, weights2, original_weight1, original_weight2, group_list
            )

        return mm2_out, None

    @staticmethod
    def backward(ctx, *grad_outs):
        grad_outs = grad_outs[0]
        global_args = get_args()
        gmm_cls = get_gmm_op_cls()
        layer_number = ctx.layer_number
        moe_zero_memory = ctx.moe_zero_memory
        is_only_recompute_activation = only_recompute_activation(layer_number, config=ctx.config)
        if moe_zero_memory != "level0" and not (moe_zero_memory == "level1" and is_only_recompute_activation):
            mm1_inputs, act_inputs, mm2_inputs, weights1, weights2, original_weight1, original_weight2, group_list = (
                ctx.saved_tensors
            )  # pylint: disable=unpacking-non-sequence
        else:
            act_inputs, mm2_inputs, weights1, weights2, original_weight1, original_weight2, group_list = (
                ctx.saved_tensors
            )
        # pylint: disable=unpacking-non-sequence
        (
            (detach_input, routing_map, num_global_tokens_per_local_expert_cpu, sort_input_by_local_experts),
            permute2_input_detach,
            permute2_graph,
            output_splits,
            input_splits,
        ) = get_gemm_backward_need_tensors()

        # grad of mm2
        if ctx.use_gmm:
            grad_mm2_inputs = gmm_cls.op_dx(ctx.gmm_ctx_2, grad_outs, weights2, group_list)[0]
        else:
            grad_mm2_inputs = torch.matmul(grad_outs, weights2.t())
        act_graph = mm2_inputs
        is_recompute_activation = (
            moe_zero_memory == "level0"
            or should_recompute_activation(layer_number, config=ctx.config)
            or (moe_zero_memory == "level1" and is_only_recompute_activation)
        )
        if is_recompute_activation:
            activation_func = ctx.activation_func
            mm2_inputs = activation_func(act_inputs)

        if ctx.use_gmm:
            if get_args().gemm_gradient_accumulation_fusion:
                grad_weights2 = gmm_cls.op_gmm_add(mm2_inputs, weights2, grad_outs, group_list, original_weight2)
            else:
                grad_weights2 = gmm_cls.op_dw(ctx.gmm_ctx_2, mm2_inputs, grad_outs, group_list)[0]
        else:
            grad_weights2 = torch.matmul(mm2_inputs.t(), grad_outs)

        # grad of activation_func
        grad_outs.untyped_storage().resize_(0)
        mm2_inputs.untyped_storage().resize_(0)
        act_graph.backward(grad_mm2_inputs)
        grad_mm2_inputs.untyped_storage().resize_(0)
        act_inputs.untyped_storage().resize_(0)
        if moe_zero_memory == "level0" or (moe_zero_memory == "level1" and is_only_recompute_activation):

            def alltoall_token_permutation1(hidden_states, routing_map):
                hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
                permutated_local_input_tokens, _, _ = permute(hidden_states, routing_map)
                return permutated_local_input_tokens

            permutated_local_input_tokens = alltoall_token_permutation1(detach_input, routing_map)

            ep_group = get_expert_model_parallel_group()
            if global_args.moe_tp_extend_ep:
                ep_group = get_expert_tensor_and_model_parallel_group()
            _, global_input_tokens, permute1_ep_all_to_all_handle = async_all_to_all(
                permutated_local_input_tokens,
                output_splits,
                input_splits,
                ep_group,
            )
        if ctx.use_gmm:
            mm1_inputs_grad = gmm_cls.op_dx(ctx.gmm_ctx_1, act_inputs.grad, weights1, group_list)[0]
        else:
            mm1_inputs_grad = torch.matmul(act_inputs.grad, weights1.t())

        # Release the mm1 input storage after backward to lower peak memory.
        backward_func(permute2_graph, mm1_inputs_grad)
        mm1_inputs_grad.untyped_storage().resize_(0)
        ep_group = get_expert_model_parallel_group()
        if global_args.moe_tp_extend_ep:
            ep_group = get_expert_tensor_and_model_parallel_group()

        if moe_zero_memory == "level0" or (moe_zero_memory == "level1" and is_only_recompute_activation):
            permute1_ep_all_to_all_handle.wait()
            permutated_local_input_tokens.untyped_storage().resize_(0)

        _, permute1_backward_input, bw_permute1_ep_all2all_handle = async_all_to_all(
            permute2_input_detach.grad,
            input_splits,
            output_splits,
            ep_group,
        )

        set_all2all_experts_output((permute1_backward_input, bw_permute1_ep_all2all_handle))
        if moe_zero_memory == "level0" or (moe_zero_memory == "level1" and is_only_recompute_activation):
            # pylint: disable=possibly-used-before-assignment
            mm1_inputs, _ = sort_chunks_by_idxs(
                global_input_tokens,
                num_global_tokens_per_local_expert_cpu.ravel(),
                sort_input_by_local_experts,
            )

            global_input_tokens.untyped_storage().resize_(0)

        if ctx.use_gmm:
            if get_args().gemm_gradient_accumulation_fusion:
                # pylint: disable=possibly-used-before-assignment
                mm1_weights_grad = gmm_cls.op_gmm_add(
                    mm1_inputs, weights1, act_inputs.grad, group_list, original_weight1
                )
            else:
                mm1_weights_grad = gmm_cls.op_dw(ctx.gmm_ctx_1, mm1_inputs, act_inputs.grad, group_list)[0]
        else:
            mm1_weights_grad = torch.matmul(mm1_inputs.t(), act_inputs.grad)
        act_inputs.grad.untyped_storage().resize_(0)
        return mm1_inputs_grad, mm1_weights_grad, grad_weights2, None, None, None


def grouped_mlp_with_comp_and_comm_overlap_all2all(inputs, weights1, weights2, args, ctx, config=None):
    return GroupedMlpWithCompAndCommOverlapAll2All.apply(inputs, weights1, weights2, args, ctx, config)
