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

"""MoonEP fwdbwd phases for the existing FB overlap selectors."""

from contextlib import nullcontext

import torch
from megatron.core.utils import make_viewless_tensor
from mindspeed.args_utils import get_full_args
from mindspeed.core.transformer.moe.moe_feature.moonep_fb_overlap import session as fb_session
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.attention import attention_forward
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import (
    LayerGraph,
    detach_tensor,
    run_graph_backward,
)
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.weight_grad_store import WeightGradStore
from .. import moonep_native as native
from ..modules.shared_experts import shared_fc1, shared_fc2
from ..modules.utils import is_non_identity_norm
from .fwd import _pre_mlp_norm, _prepare_moonep_attention_router


def forward_moe_backward_moe(
    fwd_layer, hidden_states, attention_mask, bwd_layer_output_grad, bwd_layer_graph, *, _forward_call, **kwargs
):
    from . import bwd, fwd

    try:
        context = kwargs.pop('context', None)
        kwargs.pop('context_mask', None)
        checkpoint = kwargs.get('checkpoint', False)
        if _forward_call is None:
            raise ValueError('MoonEP pair requires an admitted forward call')
        fwd_call = _forward_call
        checkpoint_context = torch.no_grad() if checkpoint else nullcontext()
        use_shared_experts = hasattr(fwd_layer.mlp, 'shared_experts') and fwd_layer.mlp.shared_experts is not None
        bwd_call = bwd.prepare_backward_call(bwd_layer_graph, bwd_layer_output_grad, session=fwd_call.session)
        combine_grad = bwd.run_mlp_bda_backward(bwd_call, bwd_layer_output_grad)
        expert_output_grad = bwd.submit_backward_combine(bwd_call, combine_grad)

        # Backward combine overlaps forward attention, norm and router.
        with checkpoint_context:
            prefix = _prepare_moonep_attention_router(
                fwd_layer, hidden_states, attention_mask, context, fwd_call.step_plan, **kwargs
            )
        b_weights = bwd.submit_backward_weight_prefetch(bwd_call)
        redispatched_input = bwd.submit_input_redispatch(bwd_call)
        if bwd_layer_graph.shared_experts_graph is not None:
            bwd.run_shared_backward(bwd_call)

        dispatch = fwd.submit_dispatch(fwd_call, prefix)
        f_weights = fwd.submit_forward_weight_prefetch(fwd_call, dispatch.expert_plan)
        q1 = fwd_call.q1

        # Forward dispatch and prefetch overlap the routed expert backward.
        native.wait(expert_output_grad.event, consumer_stream=q1)
        native.wait(b_weights.fc2_event, consumer_stream=q1)
        native.wait(b_weights.fc1_event, consumer_stream=q1)
        routed_grad, dw_tasks = bwd.run_routed_backward(bwd_call, expert_output_grad, b_weights)
        token_grad = bwd.submit_backward_dispatch(bwd_call, routed_grad)
        native.wait(redispatched_input.event, consumer_stream=q1)
        grad_banks = bwd.run_delayed_wgrad(bwd_call, expert_output_grad, redispatched_input, dw_tasks)
        native.wait(token_grad.event, consumer_stream=q1)
        reductions = bwd.submit_grad_reduce(bwd_call, grad_banks)

        native.wait(dispatch.event, consumer_stream=q1)
        fwd.build_expert_counts(fwd_call, dispatch)
        native.wait(f_weights.fc1_event, consumer_stream=q1)
        native.wait(f_weights.fc2_event, consumer_stream=q1)
        with checkpoint_context:
            routed = fwd.run_routed_experts(fwd_call, dispatch, f_weights)
        combined = fwd.submit_combine(fwd_call, dispatch.expert_plan, routed)

        # Forward combine overlaps backward prefix and forward shared experts.
        bwd.run_prefix_backward(bwd_layer_graph, token_grad)
        shared_output = None
        if use_shared_experts:
            with checkpoint_context:
                shared_activation = shared_fc1(prefix[1][1], fwd_layer, dispatch.expert_plan, fwd_call.shared_weights)
                shared_output = shared_fc2(shared_activation, fwd_layer, dispatch.expert_plan, fwd_call.shared_weights)
        native.wait(combined.event, consumer_stream=q1)
        with checkpoint_context:
            output, graph = fwd.build_output(fwd_call, prefix, dispatch.expert_plan, routed, combined, shared_output)

        for reduction in reductions:
            native.wait(reduction.event, consumer_stream=q1)
            native.record_final_use(reduction, consumer_stream=q1)
        bwd_input = bwd.release_and_retire(bwd_call)
        fwd.release_and_commit(fwd_call, graph)
        return output, context, graph, (bwd_input, None), None
    except BaseException as error:
        fb_session.poison_session(error)
        raise


def _prepare_dense_pair_forward(layer, hidden_states, attention_mask, kwargs):
    checkpoint = not torch.is_grad_enabled()
    recompute_norm = not checkpoint and getattr(get_full_args(), 'recompute_norm', False)
    attention_out = attention_forward(
        layer,
        hidden_states,
        hidden_states,
        attention_mask=attention_mask,
        inference_params=kwargs.get('inference_params'),
        rotary_pos_emb=kwargs.get('rotary_pos_emb'),
        rotary_pos_cos=kwargs.get('rotary_pos_cos'),
        rotary_pos_sin=kwargs.get('rotary_pos_sin'),
        attention_bias=kwargs.get('attention_bias'),
        packed_seq_params=kwargs.get('packed_seq_params'),
        recompute_norm=recompute_norm and is_non_identity_norm(layer.input_layernorm),
    )
    attention_leaf = detach_tensor(attention_out, checkpoint_forward=checkpoint)
    norm_out, norm_checkpoint = _pre_mlp_norm(layer, attention_leaf, recompute_norm)
    mlp_leaf = detach_tensor(norm_out, checkpoint_forward=checkpoint)
    return (layer, hidden_states, (attention_out, attention_leaf), (norm_out, mlp_leaf), norm_checkpoint)


def _finish_dense_pair_forward(prefix, checkpoint):
    layer, layer_input, attn_graph, norm_graph, norm_checkpoint = prefix
    mlp_output = layer.mlp(norm_graph[1])
    if norm_checkpoint is not None:
        norm_checkpoint.discard_output()
        mlp_output[0].register_hook(norm_checkpoint.recompute)
    with layer.bias_dropout_add_exec_handler():
        output = layer.mlp_bda(layer.training, layer.config.bias_dropout_fusion)(
            mlp_output, attn_graph[1], layer.hidden_dropout
        )
    output = make_viewless_tensor(inp=output, requires_grad=output.requires_grad, keep_graph=True)
    saved = (attn_graph, norm_graph, *((None, None),) * 7, (output, None), (None, None), layer_input)
    return output, LayerGraph(saved, [], layer, checkpointed=checkpoint)


def forward_dense_backward_moe(
    fwd_layer, hidden_states, attention_mask, bwd_layer_output_grad, bwd_layer_graph, **kwargs
):
    from . import bwd

    try:
        bwd_call = bwd.prepare_backward_call(bwd_layer_graph, bwd_layer_output_grad)
        combine_grad = bwd.run_mlp_bda_backward(bwd_call, bwd_layer_output_grad)
        expert_output_grad = bwd.submit_backward_combine(bwd_call, combine_grad)
        weights = bwd.submit_backward_weight_prefetch(bwd_call)
        redispatched_input = bwd.submit_input_redispatch(bwd_call)
        if bwd_layer_graph.shared_experts_graph is not None:
            bwd.run_shared_backward(bwd_call)
        checkpoint = kwargs.get('checkpoint', False)
        checkpoint_context = torch.no_grad() if checkpoint else nullcontext()
        with checkpoint_context:
            prefix = _prepare_dense_pair_forward(fwd_layer, hidden_states, attention_mask, kwargs)

        q1 = bwd_call.q1
        native.wait(expert_output_grad.event, consumer_stream=q1)
        native.wait(weights.fc2_event, consumer_stream=q1)
        native.wait(weights.fc1_event, consumer_stream=q1)
        routed_grad, dw_tasks = bwd.run_routed_backward(bwd_call, expert_output_grad, weights)
        token_grad = bwd.submit_backward_dispatch(bwd_call, routed_grad)
        native.wait(redispatched_input.event, consumer_stream=q1)
        grad_banks = bwd.run_delayed_wgrad(bwd_call, expert_output_grad, redispatched_input, dw_tasks)
        native.wait(token_grad.event, consumer_stream=q1)
        reductions = bwd.submit_grad_reduce(bwd_call, grad_banks)
        bwd.run_prefix_backward(bwd_layer_graph, token_grad)
        with checkpoint_context:
            output, graph = _finish_dense_pair_forward(prefix, checkpoint)

        for reduction in reductions:
            native.wait(reduction.event, consumer_stream=q1)
            native.record_final_use(reduction, consumer_stream=q1)
        bwd_input = bwd.release_and_retire(bwd_call)
        return output, kwargs.get('context'), graph, (bwd_input, None), None
    except BaseException as error:
        fb_session.poison_session(error)
        raise


def _require_idle_dense_wgrad(*, allow_cache=False):
    queue = getattr(WeightGradStore, 'weight_grad_queue', None)
    if (
        WeightGradStore.is_decoupleBlock  # pylint: disable=too-many-boolean-expressions
        or WeightGradStore.te_expert_cache
        or getattr(WeightGradStore, 'store_grad_cache', None)
        or (queue is not None and not queue.empty())
        or (not allow_cache and WeightGradStore.cache)
    ):
        raise RuntimeError('Dense backward cannot consume pending delayed-wgrad work from another phase')


def _dense_pair_wgrad(layer):
    """Drain the delayed dW from this pair's Dense backward."""
    parameters = {id(p): p for p in layer.parameters()}
    targets = {key: getattr(p, 'main_grad', None) for key, p in parameters.items()}
    yield
    _require_idle_dense_wgrad(allow_cache=True)
    for row in WeightGradStore.cache:
        parameter = row[2]
        if parameters.get(id(parameter)) is not parameter:
            raise RuntimeError('Dense pair cannot drain a foreign delayed-wgrad Parameter')
        if getattr(parameter, 'main_grad', None) is not targets[id(parameter)]:
            raise RuntimeError('Dense delayed main_grad target changed during pair')
    WeightGradStore.pop()
    _require_idle_dense_wgrad()


def forward_moe_backward_dense(
    fwd_layer, hidden_states, attention_mask, bwd_layer_output_grad, bwd_layer_graph, *, _forward_call, **kwargs
):
    from contextlib import contextmanager
    from . import fwd

    try:
        context = kwargs.pop('context', None)
        kwargs.pop('context_mask', None)
        _require_idle_dense_wgrad()
        checkpoint = kwargs.get('checkpoint', False)
        checkpoint_context = torch.no_grad() if checkpoint else nullcontext()
        if _forward_call is None:
            raise ValueError('MoonEP pair requires an admitted forward call')
        fwd_call = _forward_call
        use_shared_experts = hasattr(fwd_layer.mlp, 'shared_experts') and fwd_layer.mlp.shared_experts is not None
        with checkpoint_context:
            prefix = _prepare_moonep_attention_router(
                fwd_layer, hidden_states, attention_mask, context, fwd_call.step_plan, **kwargs
            )
        dispatch = fwd.submit_dispatch(fwd_call, prefix)
        if use_shared_experts:
            with checkpoint_context:
                shared_activation = shared_fc1(prefix[1][1], fwd_layer, dispatch.expert_plan, fwd_call.shared_weights)
        weights = fwd.submit_forward_weight_prefetch(fwd_call, dispatch.expert_plan)
        q1 = fwd_call.q1
        with contextmanager(_dense_pair_wgrad)(bwd_layer_graph.layer):
            WeightGradStore.start_decouple()
            try:
                run_graph_backward(bwd_layer_graph.unperm2_graph, bwd_layer_output_grad, keep_grad=True)
                run_graph_backward(bwd_layer_graph.pre_mlp_layernorm_graph, keep_graph=True)
            finally:
                WeightGradStore.end_decouple()
            native.wait(dispatch.event, consumer_stream=q1)
            fwd.build_expert_counts(fwd_call, dispatch)
            native.wait(weights.fc1_event, consumer_stream=q1)
            native.wait(weights.fc2_event, consumer_stream=q1)
            with checkpoint_context:
                routed = fwd.run_routed_experts(fwd_call, dispatch, weights)
            combined = fwd.submit_combine(fwd_call, dispatch.expert_plan, routed)
            WeightGradStore.start_decouple()
            try:
                run_graph_backward(bwd_layer_graph.attn_graph, keep_grad=True)
            finally:
                WeightGradStore.end_decouple()
        shared_output = None
        if use_shared_experts:
            with checkpoint_context:
                shared_output = shared_fc2(shared_activation, fwd_layer, dispatch.expert_plan, fwd_call.shared_weights)
        native.wait(combined.event, consumer_stream=q1)
        with checkpoint_context:
            output, graph = fwd.build_output(fwd_call, prefix, dispatch.expert_plan, routed, combined, shared_output)
        fwd.release_and_commit(fwd_call, graph)
        return output, kwargs.get('context'), graph, (bwd_layer_graph.layer_input.grad, None), None
    except BaseException as error:
        fb_session.poison_session(error)
        raise


def forward_dense_backward_dense(
    fwd_layer, hidden_states, attention_mask, bwd_layer_output_grad, bwd_layer_graph, **kwargs
):
    """Explicit PP1 entry reusing the existing dense/dense mathematics."""
    _require_idle_dense_wgrad()
    from mindspeed.core.transformer.moe.moe_feature.fb_overlap.overlap_funcs.fwdbwd import (
        transformer_layer_forward_dense_backward_dense_overlaping,
    )

    try:
        result = transformer_layer_forward_dense_backward_dense_overlaping(
            fwd_layer,
            hidden_states,
            attention_mask,
            bwd_layer_output_grad,
            bwd_layer_graph,
            **{
                name: kwargs[name]
                for name in ('rotary_pos_emb', 'inference_params', 'packed_seq_params', 'input_ids', 'checkpoint')
                if name in kwargs
            },
        )
        return (result[0], result[1], result[2], result[3], None)
    except BaseException as exc:
        WeightGradStore.end_decouple()
        fb_session.poison_session(exc)
        raise
