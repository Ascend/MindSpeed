# Copyright 2025 Huawei Technologies Co., Ltd.
#  Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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
"""Forward-backward MoE overlap feature.

Records each MoE transformer layer's forward as a graph, frees activations
early, and replays the graph during backward while overlapping All-to-All
communication with expert computation. Public patch entry points live in the
package ``__init__``.
"""

from contextlib import nullcontext
import torch
from torch import Tensor

from transformer_engine.pytorch.quantization.manager import FP8GlobalStateManager

from mindspeed.args_utils import get_full_args as get_args
from mindspeed.core.fp8_utils import get_fp8_context
from mindspeed.core.pipeline_parallel.noop_layers.adaptor import NoopTransformerLayer
from mindspeed.core.fp8_checkpoint import (
    FP8RecomputeState,
    activation_recompute_forward,
    get_fp8_autocast_context,
)
from mindspeed.core.transformer.moe.moe_feature import (
    InferenceParams,
    tensor_parallel,
    PackedSeqParams,
    make_viewless_tensor,
    all_gather_last_dim_from_tensor_parallel_region,
    scatter_to_sequence_parallel_region,
)
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import detach_tensor
from .modules.utils import NoopLayerGraph, LayerGraph, is_p2p_comm_needed, p2p_comm_helper, P2PCommOutput, P2PCommParams
from .overlap_funcs import (
    transformer_layer_forward_moe,
    transformer_layer_forward_dense,
    transformer_layer_forward_noop,
    transformer_layer_backward_moe,
    transformer_layer_backward_dense,
    transformer_layer_backward_noop,
    transformer_layer_forward_moe_backward_moe_overlaping,
    transformer_layer_forward_dense_backward_dense_overlaping,
    transformer_layer_forward_moe_backward_dense_overlaping,
    transformer_layer_forward_dense_backward_moe_overlaping,
)


def _record_fp8_recompute_state(layer_graph, recompute_state):
    layer_graph.fp8_autocast_state = FP8GlobalStateManager.get_fp8_autocast_state()
    layer_graph.fp8_activation_recompute_enabled = layer_graph.checkpointed
    layer_graph.fp8_recompute_state = recompute_state


def _get_fp8_recompute_context(layer_graph):
    fp8_state = getattr(layer_graph, 'fp8_autocast_state', None)
    if fp8_state is None:
        return nullcontext()
    return get_fp8_autocast_context(fp8_state)


def _get_activation_recompute_context(layer_graph, recompute_phase):
    if not getattr(layer_graph, 'fp8_activation_recompute_enabled', False):
        return nullcontext()
    return activation_recompute_forward(
        activation_recompute=True,
        recompute_phase=recompute_phase,
        state=layer_graph.fp8_recompute_state,
    )


def _run_overlap_with_recompute_state(fn, *args, **kwargs):
    """Record the forward microbatch even when it overlaps another backward."""
    checkpoint = kwargs.get('checkpoint', False)
    state = FP8RecomputeState() if checkpoint else None
    context = activation_recompute_forward(True, False, state=state) if checkpoint else nullcontext()
    with _layer_quantization_context(args[0]), context:
        out = fn(*args, **kwargs)
        if checkpoint:
            _record_fp8_recompute_state(out[2], state)
    return out


def _layer_quantization_context(layer):
    if getattr(getattr(layer, 'config', None), 'first_last_layers_bf16', False):
        return get_fp8_context(layer.config, layer.layer_number - 1)
    return nullcontext()


class bwd_synchronize_check(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor):
        return input_tensor

    @staticmethod
    def backward(ctx, grad):
        torch.cuda.synchronize()
        return grad


def transformer_layer_forward(*args, **kwargs):
    """Dispatch a transformer layer forward to its MoE, balanced-MoE, dense or noop implementation."""
    self = args[0]
    recompute_state = FP8RecomputeState()
    if kwargs['checkpoint']:
        checkpoint_context = torch.no_grad()
        activation_recompute_context = activation_recompute_forward(True, False, state=recompute_state)
    else:
        checkpoint_context = nullcontext()
        activation_recompute_context = nullcontext()

    with _layer_quantization_context(self), checkpoint_context, activation_recompute_context:
        layer_forward_func = None
        if isinstance(self, NoopTransformerLayer):
            layer_forward_func = transformer_layer_forward_noop
        elif hasattr(self.mlp, 'hot_experts'):
            from mindspeed.core.transformer.moe.moe_feature.balanced_moe.overlap_funcs.fwd import (
                transformer_layer_forward_balanced_moe,
            )

            layer_forward_func = transformer_layer_forward_balanced_moe
        elif hasattr(self.mlp, 'experts'):
            layer_forward_func = transformer_layer_forward_moe
        else:
            layer_forward_func = transformer_layer_forward_dense

        out = layer_forward_func(*args, **kwargs)
        if len(out) > 2 and kwargs['checkpoint']:
            _record_fp8_recompute_state(out[2], recompute_state)
    return out


def transformer_layer_backward(
    layer_output_grad,
    layer_graph,
):
    """Recompute a checkpointed layer when needed, then run its backward."""
    args = get_args()
    if layer_graph.checkpointed:
        with torch.enable_grad():
            if layer_graph.layer.layer_number > 1:
                layer_graph.layer_input = detach_tensor(layer_graph.layer_input)
            with (
                _get_fp8_recompute_context(layer_graph),
                _get_activation_recompute_context(layer_graph, recompute_phase=True),
            ):
                _, _, restored_layer_graph = transformer_layer_forward(
                    layer_graph.layer, layer_graph.layer_input, *layer_graph.layer_inputs, checkpoint=False
                )
            if getattr(args, 'enable_mhc', False):
                restored_layer_graph.mlp_mhc_post_graph = (
                    restored_layer_graph.mlp_mhc_post_graph[0],
                    layer_graph.mlp_mhc_post_graph[1],
                )
            else:
                restored_layer_graph.set_output_boundary(layer_graph.get_output_boundary())
            layer_graph = restored_layer_graph
    if isinstance(layer_graph, NoopLayerGraph):
        return transformer_layer_backward_noop(layer_output_grad, layer_graph)
    elif layer_graph.is_moe_layer:
        from mindspeed.core.transformer.moe.moe_feature.balanced_moe.overlap_funcs.bwd import (
            transformer_layer_backward_balanced_moe,
        )

        if hasattr(layer_graph.layer.mlp, 'hot_experts'):
            return transformer_layer_backward_balanced_moe(layer_output_grad, layer_graph)
        else:
            return transformer_layer_backward_moe(layer_output_grad, layer_graph)
    else:
        return transformer_layer_backward_dense(layer_output_grad, layer_graph)


def should_run_fb_overlap(fwd_layer, bwd_layer_graph: LayerGraph = None):
    """Return whether forward and backward layers can overlap; both must be MoE layers."""
    fwd_is_moe = (not isinstance(fwd_layer, NoopTransformerLayer)) and hasattr(fwd_layer.mlp, 'experts')
    bwd_is_moe = (bwd_layer_graph is not None) and bwd_layer_graph.is_moe_layer

    return fwd_is_moe and bwd_is_moe


def transformer_layer_forward_backward_overlaping(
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
    rotary_pos_cos_sin=None,
    attention_bias=None,
    inference_params=None,
    packed_seq_params=None,
    pp_comm_params: P2PCommParams = None,
    bwd_pp_comm_params: P2PCommParams = None,
    input_ids: Tensor = None,
    checkpoint=False,
):
    """Execute a layer forward and an optional backward graph with overlap where supported.

    MoE/dense/balanced-MoE combinations pick a matching overlap kernel; noop or
    missing backward graphs skip overlap and run forward (and backward when a graph
    exists) sequentially.
    """
    if (
        isinstance(fwd_layer, NoopTransformerLayer)
        or bwd_layer_graph is None
        or isinstance(bwd_layer_graph, NoopLayerGraph)
    ):
        # no f&w overlaping
        if bwd_layer_graph is None:
            out = transformer_layer_forward(
                fwd_layer,
                hidden_states,
                attention_mask,
                context,
                context_mask,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                attention_bias,
                inference_params,
                packed_seq_params,
                input_ids=input_ids,
                checkpoint=checkpoint,
            )
            if len(out) > 2 and checkpoint:
                out[2].record_layer_inputs(
                    attention_mask,
                    context,
                    context_mask,
                    rotary_pos_emb,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    attention_bias,
                    inference_params,
                    packed_seq_params,
                    input_ids,
                )
            return out
        else:
            output, context, graph = transformer_layer_forward(
                fwd_layer,
                hidden_states,
                attention_mask,
                context,
                context_mask,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                attention_bias,
                inference_params,
                packed_seq_params,
                input_ids=input_ids,
                checkpoint=checkpoint,
            )
            # handle fwd p2p communication
            next_iter_input_tensor, fwd_p2p_handles = None, None
            fwd_pp_comm_params = pp_comm_params
            if is_p2p_comm_needed(fwd_pp_comm_params):
                next_iter_input_tensor, fwd_p2p_handles = p2p_comm_helper(fwd_pp_comm_params, output)

            bwd_input_grad = transformer_layer_backward(bwd_layer_output_grad, bwd_layer_graph)
            next_iter_output_tensor_grad, bwd_p2p_handles = None, None
            if bwd_input_grad is not None:
                # handle bwd p2p communication
                if is_p2p_comm_needed(bwd_pp_comm_params):
                    next_iter_output_tensor_grad, bwd_p2p_handles = p2p_comm_helper(bwd_pp_comm_params, bwd_input_grad)

            if checkpoint:
                graph.record_layer_inputs(
                    attention_mask,
                    context,
                    context_mask,
                    rotary_pos_emb,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    attention_bias,
                    inference_params,
                    packed_seq_params,
                    input_ids,
                )
            return (
                output,
                context,
                graph,
                (bwd_input_grad, None),
                P2PCommOutput(
                    next_iter_input_tensor,
                    next_iter_output_tensor_grad,
                    fwd_p2p_handles,
                    bwd_p2p_handles,
                    bwd_input_grad,
                ),
            )

    else:
        fb_overlap_func = None
        fwd_is_balanced_moe = hasattr(fwd_layer.mlp, 'hot_experts')
        fwd_is_moe = hasattr(fwd_layer.mlp, 'experts') and not fwd_is_balanced_moe
        fwd_is_dense = not fwd_is_moe and not fwd_is_balanced_moe
        bwd_is_moe = bwd_layer_graph.is_moe_layer
        bwd_is_balanced_moe = bwd_is_moe and hasattr(bwd_layer_graph.layer.mlp, 'hot_experts')

        if fwd_is_dense and not bwd_is_moe:
            fb_overlap_func = transformer_layer_forward_dense_backward_dense_overlaping
        elif fwd_is_balanced_moe and not bwd_is_moe:
            from mindspeed.core.transformer.moe.moe_feature.balanced_moe.overlap_funcs.fwdbwd import (
                transformer_layer_forward_balanced_moe_backward_dense_overlaping,
            )

            fb_overlap_func = transformer_layer_forward_balanced_moe_backward_dense_overlaping
        elif fwd_is_moe and not bwd_is_moe:
            fb_overlap_func = transformer_layer_forward_moe_backward_dense_overlaping
        elif fwd_is_dense and bwd_is_moe:
            if bwd_is_balanced_moe:
                from mindspeed.core.transformer.moe.moe_feature.balanced_moe.overlap_funcs.fwdbwd import (
                    transformer_layer_forward_dense_backward_balanced_moe_overlaping,
                )

                fb_overlap_func = transformer_layer_forward_dense_backward_balanced_moe_overlaping
            else:
                fb_overlap_func = transformer_layer_forward_dense_backward_moe_overlaping
        elif fwd_is_balanced_moe and bwd_is_moe:
            from mindspeed.core.transformer.moe.moe_feature.balanced_moe.overlap_funcs.fwdbwd import (
                transformer_layer_forward_balanced_moe_backward_balanced_moe_overlaping,
            )

            fb_overlap_func = transformer_layer_forward_balanced_moe_backward_balanced_moe_overlaping
        elif fwd_is_moe and bwd_is_moe:
            fb_overlap_func = transformer_layer_forward_moe_backward_moe_overlaping
        else:
            raise AssertionError('Check Layer Spec, f&b overlap func is not supported!')

        if bwd_layer_graph.checkpointed:
            if bwd_layer_graph.layer.layer_number > 1:
                bwd_layer_graph.layer_input = detach_tensor(bwd_layer_graph.layer_input)
            with (
                _get_fp8_recompute_context(bwd_layer_graph),
                _get_activation_recompute_context(bwd_layer_graph, recompute_phase=True),
            ):
                _, _, bwd_layer_graph = transformer_layer_forward(
                    bwd_layer_graph.layer, bwd_layer_graph.layer_input, *bwd_layer_graph.layer_inputs, checkpoint=False
                )

        out = _run_overlap_with_recompute_state(
            fb_overlap_func,
            fwd_layer,
            hidden_states,
            attention_mask,
            bwd_layer_output_grad,
            bwd_layer_graph,
            bwd_unperm_a2a_handle,
            next_bwd_layer_graph,
            context,
            context_mask,
            rotary_pos_emb,
            rotary_pos_cos,
            rotary_pos_sin,
            attention_bias,
            inference_params,
            packed_seq_params,
            pp_comm_params,
            bwd_pp_comm_params,
            input_ids=input_ids,
            checkpoint=checkpoint,
        )

        if checkpoint:
            out[2].record_layer_inputs(
                attention_mask,
                context,
                context_mask,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                attention_bias,
                inference_params,
                packed_seq_params,
                input_ids,
            )

        return out


def hc_repeat(x: torch.Tensor, enable_mhc=False, hc_mult=1):
    """Repeat hidden states along the mHC stream dimension when mHC is enabled."""
    if enable_mhc:
        # x:[s, b, h]
        return x.unsqueeze(2).repeat(1, 1, hc_mult, 1)
    else:
        return x


def dualpipev_fb_overlap_mtp_layer_forward(
    self,
    input_ids: Tensor,
    position_ids: Tensor,
    hidden_states: Tensor,
    attention_mask: Tensor,
    padding_mask: Tensor = None,
    context: Tensor = None,
    context_mask: Tensor = None,
    rotary_pos_emb: Tensor = None,
    rotary_pos_cos: Tensor = None,
    rotary_pos_sin: Tensor = None,
    attention_bias: Tensor = None,
    inference_params: InferenceParams = None,
    packed_seq_params: PackedSeqParams = None,
    sequence_len_offset: Tensor = None,
    embedding=None,
    pre_process: Tensor = None,
    post_process: Tensor = None,
):
    """
    Perform the forward pass through the MTP layer with moe_fb_overlap.
    MTPTransformerLayer is used to overlap compute.

    Args:
        hidden_states (Tensor): hidden states tensor of shape [s, b, h] where s is the
            sequence length, b is the batch size, and h is the hidden size.
        decoder_input (Tensor): Input tensor of shape [s, b, h] where s is the
            sequence length, b is the batch size, and h is the hidden size.
            At the (k - 1)-th MTP module, the i-th element of decoder input is
            the embedding of (i + K)-th tocken.
        attention_mask (Tensor): Boolean tensor of shape [1, 1, s, s] for masking
            self-attention.
        context (Tensor, optional): Context tensor for cross-attention.
        context_mask (Tensor, optional): Mask for cross-attention context
        rotary_pos_emb (Tensor, optional): Rotary positional embeddings.
        attention_bias (Tensor): Bias tensor for Q * K.T of shape in shape broadcastable
            to [b, num_head, sq, skv], e.g. [1, 1, sq, skv].
            Used as an alternative to apply attention mask for TE cuDNN attention.
        inference_params (InferenceParams, optional): Parameters for inference-time
            optimizations.
        packed_seq_params (PackedSeqParams, optional): Parameters for packed sequence
            processing.

    Returns:
        Union[Tensor, Tuple[Tensor, Tensor]]: The output hidden states tensor of shape
        [s, b, h], and optionally the updated context tensor if cross-attention is used.
    """
    assert context is None, "multi token prediction + cross attention is not yet supported."
    input_ids, position_ids, padding_mask, decoder_input, hidden_states = self._get_embeddings(
        input_ids=input_ids,
        position_ids=position_ids,
        padding_mask=padding_mask,
        embedding=embedding,
        hidden_states=hidden_states,
        packed_seq_params=packed_seq_params,
    )
    hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)

    if self.config.sequence_parallel:
        rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
    else:
        rng_context = nullcontext()

    if self.config.fp8 or getattr(self.config, 'fp4', None):
        fp8_context = get_fp8_context(self.config)
    else:
        fp8_context = nullcontext()

    # MTP-layer only has one transformer layer.
    # With fb overlap, the transformer layer is MTPTransformerLayer.
    with rng_context, fp8_context:
        # recompute settings.
        if self.config.recompute_granularity == 'full' and self.training:
            if self.config.recompute_method == 'block':
                recompute_skip_num_layers = 0
                if self.config.fp8 and not hidden_states.requires_grad:
                    recompute_skip_num_layers += 1
            if self.config.recompute_method == 'uniform':
                assert self.config.recompute_num_layers == 1

        decoder_input = self.enorm(decoder_input)
        decoder_input = make_viewless_tensor(inp=decoder_input, requires_grad=True, keep_graph=True)
        hidden_states = self.hnorm(hidden_states)
        hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)
        # At the (k - 1)-th MTP module, concatenates the i-th tocken's hidden_states
        # and the (i + K)-th tocken's embedding, and combine them with linear projection.
        hidden_states = torch.cat((decoder_input, hidden_states), -1)
        hidden_states, _ = self.eh_proj(hidden_states)
        # For tensor parallel, all gather after linear_fc.
        hidden_states = all_gather_last_dim_from_tensor_parallel_region(hidden_states)
        # For sequence parallel, scatter after linear_fc and before transformer layer.
        if self.sequence_parallel:
            hidden_states = scatter_to_sequence_parallel_region(hidden_states)

        args = get_args()
        enable_mhc = getattr(args, 'enable_mhc', False)
        hc_head = getattr(self, 'hc_head', None)
        if enable_mhc and hc_head is None:
            raise AttributeError('enable_mhc requires MultiTokenPredictionLayer.hc_head.')
        if pre_process:
            hidden_states = hc_repeat(hidden_states, enable_mhc, getattr(args, 'hc_mult', 1))
        hidden_states, _, _ = MTPTransformerLayer.apply(
            self.mtp_model_layer,
            self.config,
            hidden_states,
            attention_mask,
            context,
            context_mask,
            rotary_pos_emb,
            rotary_pos_cos,
            rotary_pos_sin,
            attention_bias,
            inference_params,
            packed_seq_params,
            False,
            input_ids,
            hc_head,
            pre_process,
            post_process,
        )
        if post_process and hc_head is not None:
            hidden_states = hc_head(hidden_states, mhc_stage='head')
    # Layer norm before shared head layer.
    if self.final_layernorm is not None:
        hidden_states = self.final_layernorm(hidden_states)
    # TENorm produces a "viewed" tensor. This will result in schedule.py's
    # deallocate_output_tensor() throwing an error, so a viewless tensor is
    # created to prevent this.
    hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)

    return hidden_states, input_ids, position_ids, padding_mask


class MTPTransformerLayer(torch.autograd.Function):
    '''
    A transformer layer with MindSpeedFbOverlapMoELayer in MTP block.
    '''

    @staticmethod
    def forward(
        ctx,
        layer,
        mtp_config,
        hidden_states,
        attention_mask,
        context,
        context_mask,
        rotary_pos_emb,
        rotary_pos_cos,
        rotary_pos_sin,
        attention_bias,
        inference_params,
        packed_seq_params,
        checkpoint=False,
        input_ids=None,
        hc_head=None,
        pre_process: Tensor = None,
        post_process: Tensor = None,
    ):
        hidden_states = bwd_synchronize_check.apply(hidden_states)

        if checkpoint:
            checkpoint_context = torch.no_grad()
        else:
            checkpoint_context = nullcontext()

        with checkpoint_context:
            layer_forward_func = None
            if isinstance(layer, NoopTransformerLayer):
                layer_forward_func = transformer_layer_forward_noop
            elif hasattr(layer.mlp, 'experts'):
                layer_forward_func = transformer_layer_forward_moe
            else:
                layer_forward_func = transformer_layer_forward_dense

        with torch.enable_grad():
            hidden_states.requires_grad = True
            output, context, graph = layer_forward_func(
                layer,
                hidden_states,
                attention_mask,
                context,
                context_mask,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                attention_bias,
                inference_params,
                packed_seq_params,
                input_ids,
                checkpoint,
            )

        # Record MTP-layer input for backward recompute.
        if checkpoint:
            graph.record_layer_inputs(
                attention_mask,
                context,
                context_mask,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                attention_bias,
                inference_params,
                packed_seq_params,
                input_ids,
            )
        output = bwd_synchronize_check.apply(output)
        ctx.graph = graph
        return output, context, graph

    @staticmethod
    def backward(ctx, layer_output_grad, context, layer_graph):
        layer_graph = ctx.graph
        layer_output_grad = transformer_layer_backward(layer_output_grad, layer_graph)
        return (
            None,
            None,
            layer_graph.layer_input.grad,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
