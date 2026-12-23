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

# All rights reserved.
# This implementation is combined with Megatron's GroupedMLP through adaptor.py.
# pylint: disable=no-member
import torch
import torch.nn.functional as F
from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
from mindspeed.core.transformer.moe.moe_feature import parallel_state
from mindspeed.core.fusions.fused_bias_swiglu import fused_swiglu
from mindspeed.core.transformer.moe.moe_feature import grouped_gemm_util as gg
from mindspeed.model.transformer import should_recompute_activation
from mindspeed.core.tensor_parallel.random import CheckpointWithoutOutput


class TpExtendEpGmmExpertsImpl:
    """
    support gemm_fusion、 activation recompute、TpExtendEp
    """

    def __init__(self, num_local_experts, config=None, **kwargs):
        """adjust the logic for generate expert weight to avoid splitting by tp_size

        Args:
            num_local_experts: experts in device
            config: TransformerConfig
            **kwargs: Capture Megatron 0.18 new params (submodules, etc.)
        """
        self.num_local_experts = num_local_experts
        self.config = config

        self.activation_checkpoint_manager = None

        tp_size = parallel_state._MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE
        # set tp size to 1 before GMM init to avoid weight sharding
        parallel_state._MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE = 1
        if kwargs.get("pg_collection") is None:
            kwargs["pg_collection"] = get_default_pg_collection()
        super().__init__(num_local_experts, config, **kwargs)
        parallel_state._MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE = tp_size
        if self.config.gated_linear_unit:
            assert self.config.activation_func == F.silu, 'Activation function must be silu when using fused_swiglu.'
            self.activation_func = fused_swiglu
        self.layer_number = None
        self.set_recompute_activation_func = False
        self.activation_checkpoint_manager = CheckpointWithoutOutput()

        def activation_func_with_probs(x, probs):
            dtype = x.dtype
            res = self.activation_func(x) * probs
            return res.to(dtype)

        self.activation_func_with_probs = activation_func_with_probs

    def forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs):
        is_recompute_activation = (
            should_recompute_activation(self.layer_number, config=self.config)
            and not self.config.moe_alltoall_overlap_comm
            and not self.config.moe_allgather_overlap_comm
        )

        gemm_fusion = self.config.gemm_gradient_accumulation_fusion

        if self.config.moe_apply_probs_on_input:
            assert self.config.moe_router_topk == 1, "`moe_apply_probs_on_input` only works with `moe_router_topk`=1."
            original_dtype = permuted_local_hidden_states.dtype
            permuted_local_hidden_states = permuted_probs.unsqueeze(-1) * permuted_local_hidden_states
            permuted_local_hidden_states = permuted_local_hidden_states.to(original_dtype)
            # Probs already applied, so reset to 1.
            permuted_probs = torch.ones_like(permuted_probs)

        if permuted_local_hidden_states.nelement() != 0:
            w1 = self.weight1.view(self.num_local_experts, self.config.hidden_size, -1)
            w2 = self.weight2.view(self.num_local_experts, -1, self.config.hidden_size)

            fc1_output = gg.ops.gmm(
                permuted_local_hidden_states,
                w1,
                tokens_per_expert,
                trans_b=False,
                gemm_fusion=gemm_fusion,
                original_weight=self.weight1,
            )
            if not is_recompute_activation:
                intermediate_parallel = self.activation_func_with_probs(fc1_output, permuted_probs.unsqueeze(-1))
            else:
                intermediate_parallel = self.activation_checkpoint_manager.checkpoint(
                    self.activation_func_with_probs, False, fc1_output, permuted_probs.unsqueeze(-1)
                )
            fc2_output = gg.ops.gmm(
                intermediate_parallel,
                w2,
                tokens_per_expert,
                trans_b=False,
                gemm_fusion=gemm_fusion,
                original_weight=self.weight2,
            )
        else:
            assert torch.count_nonzero(tokens_per_expert) == 0
            w1 = self.weight1.view(self.config.hidden_size, -1)
            w2 = self.weight2.view(-1, self.config.hidden_size)
            h = torch.matmul(permuted_local_hidden_states, w1)
            if not is_recompute_activation:
                intermediate_parallel = self.activation_func_with_probs(h, permuted_probs.unsqueeze(-1))
            else:
                intermediate_parallel = self.activation_checkpoint_manager.checkpoint(
                    self.activation_func_with_probs, False, h, permuted_probs.unsqueeze(-1)
                )
            h = torch.matmul(intermediate_parallel, w2)
            fc2_output = h

        if is_recompute_activation:
            # discard the output of the activation function,
            # which will be restored by recomputation during backward.
            self.activation_checkpoint_manager.discard_output()

            # when backward to output of dense_4h_to_h,
            # recompute and restore the output of activation function.
            if fc2_output.requires_grad:
                fc2_output.register_hook(self.activation_checkpoint_manager.recompute)

        return fc2_output, None
