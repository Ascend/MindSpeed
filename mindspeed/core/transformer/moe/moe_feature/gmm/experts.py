# Copyright 2025 Huawei Technologies Co., Ltd.
# All rights reserved.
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
import torch.nn.functional as F
from mindspeed.core.fusions.fused_bias_swiglu import fused_swiglu
from mindspeed.core.tensor_parallel.random import CheckpointWithoutOutput
from mindspeed.core.transformer.moe.moe_feature import grouped_gemm_util as gg
from mindspeed.model.transformer import should_recompute_activation

from mindspeed.core.qat.w4a16_fake_quantization import W4A16FakeQuantization
from mindspeed.core.qat.w8a16_fake_quantization import W8A16FakeQuantization


class GmmExpertsImpl:
    """An efficient implementation of the Experts layer using GroupedGEMM.

    Executes multiple experts in parallel to maximize computational efficiency.
    support gemm_fusion and activation recompute.
    """

    # Supplied by the GroupedMLP base that follows this implementation mixin
    # in the concrete expert class's MRO.
    weight1: torch.Tensor
    weight2: torch.Tensor

    def __init__(
        self,
        num_local_experts,
        config=None,
        *,
        pg_collection=None,
        name=None,
        **kwargs,
    ):
        """adjust the logic for generate expert weight to avoid splitting by tp_size

        Args:
            num_local_experts: experts in device
            config: TransformerConfig
            **kwargs: Capture Megatron 0.18 builder params (submodules, etc.).
        """
        self.num_local_experts = num_local_experts
        self.config = config

        # Use MindSpeed GroupedMLP to initialize the active GMM parameters.
        self.layer_number = None
        self.activation_checkpoint_manager = None
        super().__init__(
            num_local_experts,
            config,
            pg_collection=pg_collection,
            name=name,
            **kwargs,
        )
        if self.config.gated_linear_unit:
            if self.config.activation_func != F.silu:
                raise ValueError('Activation function must be silu when using fused_swiglu.')
            self.activation_func = fused_swiglu

        def activation_func_with_probs(x, probs):
            dtype = x.dtype
            res = self.activation_func(x) * probs
            return res.to(dtype)

        self.activation_func_with_probs = activation_func_with_probs

    def forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs=None):
        """Forward of GroupedMLP

        Args:
            permuted_local_hidden_states (torch.Tensor): The permuted input hidden states of the
            local experts.
            tokens_per_expert (torch.Tensor): The number of tokens per expert.

        Return:
            output (torch.Tensor): The output of the local experts.
        """
        if permuted_probs is None:
            raise ValueError('permuted_probs must be provided for grouped MoE experts.')

        if getattr(self.config, 'moe_apply_probs_on_input', False):
            if self.config.moe_router_topk != 1:
                raise ValueError('moe_apply_probs_on_input requires moe_router_topk=1.')
            original_dtype = permuted_local_hidden_states.dtype
            permuted_local_hidden_states = (permuted_local_hidden_states * permuted_probs.unsqueeze(-1)).to(
                original_dtype
            )
            # The router probabilities have already been applied to the input.
            permuted_probs = torch.ones_like(permuted_probs)

        is_recompute_activation = (
            should_recompute_activation(self.layer_number, config=self.config, vp_stage=getattr(self, "vp_stage", None))
            and not getattr(self.config, 'moe_alltoall_overlap_comm', False)
            and not getattr(self.config, 'moe_allgather_overlap_comm', False)
        )

        gemm_fusion = getattr(self.config, 'gemm_gradient_accumulation_fusion', False)

        quant_w4a16_enable = False
        quant_w8a16_enable = False
        quant_qat_enable = False
        fakequant_func = None
        scheme = getattr(self.config, 'qat_scheme', None)
        if scheme in ("w4a16-mxfp4", "w4a16-mxfp4-moe-only"):
            quant_w4a16_enable = True
            quant_qat_enable = True
            fakequant_func = W4A16FakeQuantization.apply
        elif scheme in ("w8a16-mxfp8", "w8a16-mxfp8-moe-only"):
            quant_w8a16_enable = True
            quant_qat_enable = True
            fakequant_func = W8A16FakeQuantization.apply

        if permuted_local_hidden_states.nelement() != 0:
            from mindspeed.core.transformer.moe.grouped_matmul_util import get_gmm_quant_func

            w1 = self.weight1.view(self.num_local_experts, self.config.hidden_size, -1)
            w2 = self.weight2.view(self.num_local_experts, -1, self.config.hidden_size)
            quant_gmm_func = get_gmm_quant_func()
            if quant_gmm_func:
                fc1_output = quant_gmm_func.gmm_apply(
                    permuted_local_hidden_states, w1, None, tokens_per_expert, self.weight1
                )
            else:
                if quant_qat_enable:
                    w1 = self.weight1.view(-1, self.config.hidden_size)
                    w1 = fakequant_func(w1, [1, 32], False).reshape(self.num_local_experts, self.config.hidden_size, -1)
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
                self.activation_checkpoint_manager = CheckpointWithoutOutput()
                intermediate_parallel = self.activation_checkpoint_manager.checkpoint(
                    self.activation_func_with_probs, False, fc1_output, permuted_probs.unsqueeze(-1)
                )
            if quant_gmm_func:
                fc2_output = quant_gmm_func.gmm_apply(intermediate_parallel, w2, None, tokens_per_expert, self.weight2)
            else:
                if quant_qat_enable:
                    w2 = self.weight2.view(self.num_local_experts * self.config.hidden_size, -1)
                    w2 = fakequant_func(w2, [1, 32], False).reshape(self.num_local_experts, -1, self.config.hidden_size)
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
            if quant_w4a16_enable:
                w1 = fakequant_func(self.weight1.view(-1, self.config.hidden_size), [1, 32], False).reshape(
                    self.config.hidden_size, -1
                )
                w2 = fakequant_func(self.weight2.view(-1, self.config.hidden_size), [1, 32], False).reshape(
                    -1, self.config.hidden_size
                )
            elif quant_w8a16_enable:
                w1 = fakequant_func(self.weight1.view(-1, self.config.hidden_size), [1, 32], False).reshape(
                    self.config.hidden_size, -1
                )
                w2 = fakequant_func(self.weight2.view(-1, self.config.hidden_size), [1, 32], False).reshape(
                    -1, self.config.hidden_size
                )
            h = torch.matmul(permuted_local_hidden_states, w1)
            if not is_recompute_activation:
                intermediate_parallel = self.activation_func_with_probs(h, permuted_probs.unsqueeze(-1))
            else:
                self.activation_checkpoint_manager = CheckpointWithoutOutput()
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
