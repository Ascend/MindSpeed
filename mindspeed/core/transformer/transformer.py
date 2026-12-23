# Copyright 2024 Huawei Technologies Co., Ltd.
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reversed.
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

from functools import wraps
from typing import Optional

import torch
import torch.nn.functional as F

from megatron.core import tensor_parallel, mpu
from megatron.core.utils import make_viewless_tensor
from megatron.core.transformer.identity_op import IdentityOp
from mindspeed.args_utils import get_full_args as get_args
from mindspeed.model.transformer import should_recompute_activation
from mindspeed.core.tensor_parallel.random import CheckpointWithoutOutput
from mindspeed.core.fusions.fused_bias_swiglu import fused_swiglu
from mindspeed.core.transformer.moe.moe_utils import only_recompute_activation
from transformer_engine.pytorch.module.layernorm_linear import (  # pylint: disable=no-name-in-module
    LayerNormLinear as MindSpeedTELayerNormColumnParallelLinear,
)


def parallel_transformer_layer_init_wrapper(fn):
    """Wrap ``TransformerLayer.__init__`` to propagate ``vp_stage`` and attach layer metadata.

    Required by activation recomputation, which resolves recompute priority from layer number
    and virtual-pipeline stage for MLP modules (including MoE experts and shared experts).
    """

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        from megatron.core.transformer.moe.moe_layer import MoELayer
        from megatron.core.transformer.moe.experts import SequentialMLP
        from mindspeed.core.transformer.moe.grouped_mlp import GroupedMLP

        vp_stage = kwargs.get("vp_stage")
        if vp_stage is None and len(args) > 5:
            vp_stage = args[5]
        fn(self, *args, **kwargs)
        self.vp_stage = vp_stage
        self.mlp.vp_stage = vp_stage
        if self.mlp.__class__ is MoELayer:
            if isinstance(self.mlp.experts, GroupedMLP):
                self.mlp.experts.layer_number = self.layer_number
                self.mlp.experts.vp_stage = vp_stage
            if self.mlp.experts.__class__ is SequentialMLP:
                for expert in self.mlp.experts.local_experts:
                    expert.layer_number = self.layer_number
                    expert.vp_stage = vp_stage
            global_args = get_args()
            if global_args.n_shared_experts:
                self.mlp.shared_experts.layer_number = self.layer_number
                self.mlp.shared_experts.vp_stage = vp_stage
        else:
            self.mlp.layer_number = self.layer_number

    return wrapper


def parallel_transformer_checkpointed_forward_wrapper(forward_func):
    @wraps(forward_func)
    def row_parallel_forward(*args, **kwargs):
        global_args = get_args()
        if global_args.recompute_method != 'block' and not global_args.swap_attention:
            output = forward_func(*args, **kwargs)
        else:
            output = parallel_transformer_checkpointed_forward(*args, **kwargs)
        return output

    return row_parallel_forward


def parallel_transformer_checkpointed_forward(
    self, hidden_states, attention_mask, encoder_output, enc_dec_attn_mask, rotary_pos_emb, is_first_microbatch
):
    """Forward method with activation checkpointing."""

    def custom(start, end):
        def custom_forward(*args, **kwargs):
            x_, *args = args
            for index in range(start, end):
                layer = self._get_layer(index)
                x_ = layer(x_, *args, **kwargs)
            return x_

        return custom_forward

    global_args = get_args()
    num_layers_per_pipeline_rank = global_args.num_layers // global_args.pipeline_model_parallel_size
    if self.recompute_method == 'uniform':
        # Uniformly divide the total number of Transformer layers and
        # checkpoint the input activation of each divided chunk.
        # A method to further reduce memory usage reducing checkpoints.
        if not global_args.swap_attention:
            layer_idx = 0
            while layer_idx < num_layers_per_pipeline_rank:
                hidden_states = tensor_parallel.checkpoint(
                    custom(layer_idx, layer_idx + self.recompute_num_layers),
                    self.distribute_saved_activations,
                    hidden_states,
                    attention_mask,
                    encoder_output,
                    enc_dec_attn_mask,
                    None,
                    None,
                    None,
                    None,
                    rotary_pos_emb,
                )

                layer_idx += self.recompute_num_layers
        else:
            for layer_idx in range(num_layers_per_pipeline_rank):
                hidden_states = custom(layer_idx, layer_idx + 1)(
                    hidden_states,
                    attention_mask,
                    encoder_output,
                    enc_dec_attn_mask,
                    None,
                    None,
                    None,
                    None,
                    rotary_pos_emb,
                )
    elif self.recompute_method == 'block':
        # Checkpoint the input activation of only a set number of individual
        # Transformer layers and skip the rest.
        # A method fully use the device memory removing redundant re-computation.
        vpp_rank = mpu.get_virtual_pipeline_model_parallel_rank()
        vpp_size = global_args.virtual_pipeline_model_parallel_size
        if vpp_rank is None or not global_args.enable_recompute_layers_per_pp_rank:
            vpp_rank = 0
        if vpp_size is None or not global_args.enable_recompute_layers_per_pp_rank:
            vpp_size = 1
        for layer_idx in range(self.num_layers):
            # The number of layers each pipeline rank recomputes is self.recompute_num_layers.
            # If self.recompute_num_layers cannot divide exactly  the number of layers in each pp rank,
            # we try to balance the number of recomputed layers in each model chunk.
            # e.g. with 8 layers, 2 stages, and 2 virtual stages, the assignment of
            # layers to stages like (each list is a model chunk):
            # Stage 0: [0, 1]   [4, 5]
            # Stage 1: [2, 3]   [6, 7]
            # With self.recompute_num_layers = 2, we will recompute layers 0,4 for stage 0, and 2,6 for stage 1.
            # With self.recompute_num_layers = 3, we will recompute layers 0,1,4 for stage 0, and 2,3,6 for stage 1.
            def should_recompute(layer_idx=layer_idx):
                if global_args.reduce_recompute_for_last_chunk:

                    def is_last_layer(layer_idx=layer_idx):
                        return (layer_idx == self.num_layers - 1) and mpu.is_pipeline_last_stage()

                    return ((layer_idx * vpp_size + vpp_rank) < self.recompute_num_layers) and not is_last_layer()
                else:
                    return (layer_idx * vpp_size + vpp_rank) < self.recompute_num_layers

            if should_recompute() and not global_args.swap_attention:
                hidden_states = tensor_parallel.checkpoint(
                    custom(layer_idx, layer_idx + 1),
                    self.distribute_saved_activations,
                    hidden_states,
                    attention_mask,
                    encoder_output,
                    enc_dec_attn_mask,
                    None,
                    None,
                    None,
                    None,
                    rotary_pos_emb,
                )
            else:
                hidden_states = custom(layer_idx, layer_idx + 1)(
                    hidden_states,
                    attention_mask,
                    encoder_output,
                    enc_dec_attn_mask,
                    None,
                    None,
                    None,
                    None,
                    rotary_pos_emb,
                )
    else:
        raise ValueError("Invalid activation recompute method.")

    return hidden_states


def core_mlp_forward_wrapper(fn):
    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        if isinstance(args, tuple):
            args = list(args)

        if get_args().prof_file and not get_args().num_experts:
            from mindspeed.auto_settings.module.black.patch.hccl_operator import MOEOrMLPStartOp, MOEOrMLPEndOp

            args[0] = MOEOrMLPStartOp.apply(args[0])
            activation_func_1 = torch.nn.Softplus()
            args[0] = activation_func_1(args[0])

        self.layer_number = getattr(self, "layer_number", None)
        is_recompute_activation = should_recompute_activation(
            self.layer_number,
            config=self.config,
            vp_stage=getattr(self, "vp_stage", None),
        )
        moe_ctx = None
        if get_args().moe_alltoall_overlap_comm and not isinstance(args[-1], torch.Tensor):
            moe_ctx = args[-1]
            args = args[:-1]

        def activation_function(*function_args):
            intermediate, bias = function_args
            if bias is not None:
                intermediate = intermediate + bias
            if self.config.gated_linear_unit:
                assert self.config.activation_func == F.silu, 'Activation function must be silu when using fused_swiglu'
                if not hasattr(self, 'origin_activation_func'):
                    self.origin_activation_func = self.activation_func
                self.activation_func = fused_swiglu
                intermediate = self.activation_func(intermediate)
            else:
                intermediate = self.activation_func(intermediate)

            return intermediate

        moe_zero_memory = get_args().moe_zero_memory
        if not (is_recompute_activation or moe_zero_memory != "disable"):
            if hasattr(self, 'origin_activation_func'):
                self.activation_func = self.origin_activation_func
            output, output_bias = fn(self, *args, **kwargs)
        elif (
            moe_zero_memory == "level1"
            and not get_args().moe_fb_overlap
            and not only_recompute_activation(
                self.layer_number,
                config=self.config,
                vp_stage=getattr(self, "vp_stage", None),
            )
        ):
            if self.with_shared_expert:
                self.activation_function = activation_function
                hidden_states = args[0]
                fc1_out_parallel, bias_parallel = self.linear_fc1(hidden_states)
                act_out_parallel = activation_function(fc1_out_parallel, bias_parallel)
                output, output_bias = self.linear_fc2(act_out_parallel)
                fc1_out_parallel.untyped_storage().resize_(0)
                act_out_parallel.untyped_storage().resize_(0)
                moe_ctx.shared_fc1_out = fc1_out_parallel
                moe_ctx.shared_act_out = act_out_parallel
            else:
                output, output_bias = fn(self, *args, **kwargs)
        else:
            hidden_states = args[0]
            intermediate_parallel, bias_parallel = self.linear_fc1(hidden_states)
            self.activation_checkpoint_manager = CheckpointWithoutOutput()
            intermediate_parallel = self.activation_checkpoint_manager.checkpoint(
                activation_function, False, intermediate_parallel, bias_parallel
            )
            # [s, b, h]
            output, output_bias = self.linear_fc2(intermediate_parallel)

            # discard the output of the activation function,
            # which will be restored by recomputation during backward.
            self.activation_checkpoint_manager.discard_output()

            # when backward to output of dense_4h_to_h,
            # recompute and restore the output of activation function.
            if output.requires_grad:
                output.register_hook(self.activation_checkpoint_manager.recompute)

        if get_args().prof_file and not get_args().num_experts:
            activation_func_2 = torch.nn.Softshrink()
            output = activation_func_2(output)
            output = MOEOrMLPEndOp.apply(output)

        return output, output_bias

    return wrapper


def enable_recompute_norm_checkpoint(
    layer, norm_ckpt, submodule_name: Optional[str] = None, support_module_type=MindSpeedTELayerNormColumnParallelLinear
):
    if layer is None or norm_ckpt is None:
        raise ValueError("Please check your input!!!")

    if submodule_name is not None:
        target_layer = getattr(layer, submodule_name, None)
    else:
        target_layer = None

    if target_layer is None:
        raise AssertionError(
            f"Can't find submodule {submodule_name}, {type(layer)} does not support transformer_engine recompute norm."
        )

    if isinstance(target_layer, support_module_type):
        target_layer.enable_recompute_norm(norm_ckpt)
    else:
        raise NotImplementedError(f"Transformer_engine recompute norm does not yet support {type(target_layer)}.")


def norm_recompute_forward(
    self,
    hidden_states,
    attention_mask,
    context=None,
    context_mask=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    attention_bias=None,
    inference_context=None,
    inference_params=None,
    packed_seq_params=None,
):
    # hidden_states: [s, b, h]

    # Residual connection.
    """
    Run a transformer-layer forward with input/pre-MLP layer-norm recomputation.

    Wraps the layer norms with ``CheckpointWithoutOutput`` (or TE fused
    recompute-norm) so their outputs are discarded after forward and recomputed
    during backward, lowering activation memory.

    Args:
        self: Transformer layer being executed.
        hidden_states: Input hidden states of shape [s, b, h].
        attention_mask: Attention mask for self-attention.
        context: Encoder hidden states for cross-attention.
        context_mask: Mask for cross-attention.
        rotary_pos_emb: Rotary position embeddings.
        rotary_pos_cos: Cosine part of rotary embeddings.
        rotary_pos_sin: Sine part of rotary embeddings.
        attention_bias: Optional attention bias tensor.
        inference_context: Inference context for generation.
        inference_params: Inference parameters for generation.
        packed_seq_params: Packed sequence metadata for THD inputs.

    Returns:
        Tuple of (hidden_states, context): the layer output and updated
        cross-attention context.
    """
    residual = hidden_states

    # Optional Input Layer norm
    self.norm_ckpt1 = CheckpointWithoutOutput()
    if self.config.transformer_impl == "transformer_engine" and isinstance(self.input_layernorm, IdentityOp):
        enable_recompute_norm_checkpoint(self.self_attention, self.norm_ckpt1, 'linear_qkv')
        input_layernorm_output = self.input_layernorm(hidden_states)
    else:
        input_layernorm_output = self.norm_ckpt1.checkpoint(self.input_layernorm, False, hidden_states)

    # Self attention.
    attention_output_with_bias = self.self_attention(
        input_layernorm_output,
        attention_mask=attention_mask,
        inference_params=inference_params,
        rotary_pos_emb=rotary_pos_emb,
        rotary_pos_cos=rotary_pos_cos,
        rotary_pos_sin=rotary_pos_sin,
        attention_bias=attention_bias,
        packed_seq_params=packed_seq_params,
    )

    self.norm_ckpt1.discard_output()
    if self.training:
        attention_output_with_bias[0].register_hook(self.norm_ckpt1.recompute)

    with self.bias_dropout_add_exec_handler():
        hidden_states = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
            attention_output_with_bias, residual, self.hidden_dropout
        )

    # Residual connection.
    residual = hidden_states

    # Optional Layer norm after self-attention
    pre_cross_attn_layernorm_output = self.pre_cross_attn_layernorm(hidden_states)

    # Cross attention.
    attention_output_with_bias = self.cross_attention(
        pre_cross_attn_layernorm_output,
        attention_mask=context_mask,
        key_value_states=context,
        inference_params=inference_params,
    )

    if isinstance(attention_output_with_bias, dict) and "context" in attention_output_with_bias:
        context = attention_output_with_bias["context"]

    with self.bias_dropout_add_exec_handler():
        hidden_states = self.cross_attn_bda(self.training, self.config.bias_dropout_fusion)(
            attention_output_with_bias, residual, self.hidden_dropout
        )

    # Residual connection.
    residual = hidden_states

    # Optional Layer norm post the cross-attention.
    self.norm_ckpt2 = CheckpointWithoutOutput()
    if self.config.transformer_impl == "transformer_engine" and isinstance(self.pre_mlp_layernorm, IdentityOp):
        enable_recompute_norm_checkpoint(self.mlp, self.norm_ckpt2, 'linear_fc1')
        pre_mlp_layernorm_output = self.pre_mlp_layernorm(hidden_states)
    else:
        pre_mlp_layernorm_output = self.norm_ckpt2.checkpoint(self.pre_mlp_layernorm, False, hidden_states)

    # MLP.
    mlp_output_with_bias = self.mlp(pre_mlp_layernorm_output)

    if self.training:
        self.norm_ckpt2.discard_output()
        mlp_output_with_bias[0].register_hook(self.norm_ckpt2.recompute)

    with self.bias_dropout_add_exec_handler():
        hidden_states = self.mlp_bda(self.training, self.config.bias_dropout_fusion)(
            mlp_output_with_bias, residual, self.hidden_dropout
        )

    output = make_viewless_tensor(inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True)

    return output, context
