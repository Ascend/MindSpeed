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
from mindspeed.core.transformer.moe.moe_feature import permute
from mindspeed.core.transformer.moe.moe_feature.overlap.comm_utils import async_all_gather, async_reduce_scatter
from mindspeed.core.transformer.moe.moe_feature.overlap.moe_common import (
    backward_func,
    forward_func,
    get_gemm_backward_need_tensors,
    set_rs_global_hidden_states_grad_with_handle,
)
from mindspeed.model.transformer import should_recompute_activation


class GroupedMlpWithCompAndCommOverlapAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights1, weights2, args):
        (
            original_weight1,
            original_weight2,
            activation_func,
            group_list,
            layer_number,
            config,
            vp_stage,
            is_mtp_layer,
        ) = args
        ctx.config = config
        use_gmm = inputs.nelement() != 0
        ctx.use_gmm = use_gmm
        # `group_list` is the dispatcher's `tokens_per_expert` cumsum, so its last entry
        # is the total number of permuted (token, expert) pairs -- exactly the
        # `num_out_tokens` the backward needs for the re-permute. Read it here, while it
        # is still a host tensor. An earlier revision of this change recovered the same
        # number with `local_map.sum().item()` on the device tensor: that is a device
        # reduction plus a blocking device->host copy issued in the middle of the expert
        # backward, where it has to drain the whole in-flight pipeline before it returns.
        ctx.num_out_tokens = None
        if isinstance(group_list, torch.Tensor) and group_list.numel() > 0:
            ctx.num_out_tokens = int(group_list[-1].item())
        if isinstance(group_list, torch.Tensor):
            if group_list.device.type == 'cpu':
                group_list = group_list.npu()
        gmm_cls = get_gmm_op_cls()
        if use_gmm:
            ctx.gmm_ctx_1 = GmmContext()
            mm1_out = gmm_cls.op_forward(ctx.gmm_ctx_1, inputs, weights1, group_list)[0]
        else:
            mm1_out = torch.matmul(inputs, weights1)
        inputs.untyped_storage().resize_(0)
        ctx.recompute_activation = (
            config.recompute_granularity == 'selective' and 'moe_act' in config.recompute_modules
        ) or (not is_mtp_layer and should_recompute_activation(layer_number, config=config, vp_stage=vp_stage))
        if ctx.recompute_activation:
            # Save only the FC1 output. The activation graph will be built on replay.
            act_inputs, act_graph = mm1_out, None
            act_out = activation_func(act_inputs)
            ctx.activation_func = activation_func
        else:
            act_out, act_inputs = forward_func(activation_func, mm1_out)  # pylint: disable=unbalanced-tuple-unpacking
            act_graph = act_out
        if use_gmm:
            ctx.gmm_ctx_2 = GmmContext()
            mm2_out = gmm_cls.op_forward(ctx.gmm_ctx_2, act_out, weights2, group_list)[0]
        else:
            mm2_out = torch.matmul(act_out, weights2)
        ctx.save_for_backward(act_inputs, act_graph, weights1, weights2, original_weight1, original_weight2, group_list)
        return mm2_out, None

    @staticmethod
    def backward(ctx, *grad_outs):
        grad_outs = grad_outs[0]
        config = ctx.config
        # pylint: disable=unpacking-non-sequence
        act_inputs, act_graph, weights1, weights2, original_weight1, original_weight2, group_list = ctx.saved_tensors
        token_permutation_graph, global_hidden_states_detach, local_map, local_inputs, routed_group = (
            get_gemm_backward_need_tensors()
        )
        gmm_cls = get_gmm_op_cls()
        # grad of mm2
        if ctx.use_gmm:
            grad_mm2_inputs = gmm_cls.op_dx(ctx.gmm_ctx_2, grad_outs, weights2, group_list)[0]
        else:
            grad_mm2_inputs = torch.matmul(grad_outs, weights2.t())
        if ctx.recompute_activation:
            act_graph, act_inputs = forward_func(ctx.activation_func, act_inputs)  # pylint: disable=unbalanced-tuple-unpacking

        if not ctx.needs_input_grad[2]:
            grad_weights2 = None
        elif ctx.use_gmm:
            if config.gemm_gradient_accumulation_fusion:
                grad_weights2 = gmm_cls.op_gmm_add(
                    act_graph, weights2, grad_outs, group_list, original_weight2, defer_dummy_grad=True
                )
            else:
                grad_weights2 = gmm_cls.op_dw(ctx.gmm_ctx_2, act_graph, grad_outs, group_list)[0]
        else:
            grad_weights2 = torch.matmul(act_graph.t(), grad_outs)

        grad_outs.untyped_storage().resize_(0)

        # grad of activation_func
        act_graph.backward(grad_mm2_inputs)
        act_graph.untyped_storage().resize_(0)
        del grad_mm2_inputs
        act_inputs.untyped_storage().resize_(0)
        mm1_outs_grad = act_inputs.grad

        # re-gather mm1 forward inputs
        local_inputs = local_inputs.view(-1, local_inputs.shape[-1])
        _, ag_inputs_tp_ep, ag_handle = async_all_gather(local_inputs, routed_group)
        if ctx.use_gmm:
            # grad of mm1-inputs
            mm1_inputs_grad = gmm_cls.op_dx(ctx.gmm_ctx_1, act_inputs.grad, weights1, group_list)[0]
        else:
            mm1_inputs_grad = torch.matmul(act_inputs.grad, weights1.t())

        # token unpermute backward.
        backward_func(token_permutation_graph, mm1_inputs_grad)
        mm1_inputs_grad.untyped_storage().resize_(0)
        _, rs_global_hidden_states_grad, rs_handle = async_reduce_scatter(
            global_hidden_states_detach.grad, routed_group
        )
        rs_global_hidden_states_grad_with_handle = (rs_global_hidden_states_grad, rs_handle)
        ag_handle.wait()

        # token re-premute.

        # Cached by `forward` from the host-side `group_list`; see the comment there.
        # Recomputing it here with `local_map.sum().item()` would synchronise the device
        # in the middle of the expert backward.
        num_out_tokens = ctx.num_out_tokens
        if num_out_tokens is None:
            num_out_tokens = local_map.sum().item()
        # Must match the forward permute in `token_permutation`, which stays on the
        # non-fused path, so the re-permute has to produce the same row order.
        (mm1_inputs, _, _, _, _) = permute(
            ag_inputs_tp_ep,
            local_map,
            num_out_tokens=num_out_tokens,
        )

        local_map.untyped_storage().resize_(0)
        ag_inputs_tp_ep.untyped_storage().resize_(0)

        if not ctx.needs_input_grad[1]:
            mm1_weights_grad = None
        elif ctx.use_gmm:
            if config.gemm_gradient_accumulation_fusion:
                mm1_weights_grad = gmm_cls.op_gmm_add(
                    mm1_inputs, weights1, act_inputs.grad, group_list, original_weight1, defer_dummy_grad=True
                )
            else:
                mm1_weights_grad = gmm_cls.op_dw(ctx.gmm_ctx_1, mm1_inputs, act_inputs.grad, group_list)[0]
        else:
            mm1_weights_grad = torch.matmul(mm1_inputs.t(), act_inputs.grad)

        mm1_outs_grad.untyped_storage().resize_(0)

        set_rs_global_hidden_states_grad_with_handle(rs_global_hidden_states_grad_with_handle)
        return mm1_inputs_grad, mm1_weights_grad, grad_weights2, None


def grouped_mlp_with_comp_and_comm_overlap_allgather(inputs, weights1, weights2, args):
    return GroupedMlpWithCompAndCommOverlapAllGather.apply(inputs, weights1, weights2, args)
