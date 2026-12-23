# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""Layer entrypoints installed only for MoonEP + moe-fb-overlap."""

import torch
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.transformer_layer import (
    transformer_layer_forward,
    transformer_layer_backward,
    _run_overlap_with_recompute_state,
    _get_fp8_recompute_context,
    _get_activation_recompute_context,
)


def register_dense_graph(graph, layer, key, step_plan):
    """Bind an ordinary FB Dense graph to exact logical work, with no DSO ticket."""
    import weakref
    from . import session as fb_session

    session = fb_session.get_session(step_plan)
    checkpointed = key in step_plan.get('replay_of', {}).values()
    if (
        session['forward_completed'] >= len(step_plan['keys'])  # pylint: disable=too-many-boolean-expressions
        or step_plan['keys'][session['forward_completed']] != key
        or key.layer_key not in step_plan.get('dense_layers', ())
        or session['layers'].get(key.layer_key) is not layer
        or graph.layer is not layer
        or (hasattr(graph, 'backend') and graph.backend != 'a2a')
        or graph.is_moe_layer
        or graph.checkpointed != checkpointed
        or hasattr(graph, 'moonep_key')
        or key in session.setdefault('dense_graphs', {})
    ):
        raise ValueError('foreign Dense graph registration')
    # Tag only the Dense graph admitted by this FB session; saved graphs stay strict.
    graph.backend = 'a2a'
    graph.moonep_key = key
    if checkpointed or key in step_plan['backward_keys']:
        session['dense_graphs'][key] = weakref.ref(graph)


def validate_dense_graph(graph, layer, key, step_plan, *, checkpointed=False):
    from . import session as fb_session

    session = fb_session.get_session(step_plan)
    reference = session.get('dense_graphs', {}).get(key)
    if (
        key.layer_key not in step_plan.get('dense_layers', ())  # pylint: disable=too-many-boolean-expressions
        or session['layers'].get(key.layer_key) is not layer
        or getattr(graph, 'backend', None) != 'a2a'
        or graph.layer is not layer
        or graph.is_moe_layer
        or graph.checkpointed != checkpointed
        or getattr(graph, 'moonep_key', None) != key
        or reference is None
        or reference() is not graph
        or (not checkpointed and graph.unperm2_graph[0].untyped_storage().nbytes() == 0)
        or getattr(graph, 'attn_swap_managers', None)
        or getattr(graph, 'unperm2_swap_manager', None)
    ):
        raise ValueError('foreign MoonEP paired block work: saved Dense graph')


def replay_dense_forward(original, hidden, step_plan, index, **kwargs):
    from . import session as fb_session

    output, context, graph = transformer_layer_forward(original.layer, hidden, checkpoint=False, **kwargs)
    register_dense_graph(graph, original.layer, step_plan['keys'][index], step_plan)
    session = fb_session.get_session(step_plan)
    del session['dense_graphs'][original.moonep_key]
    session['forward_completed'] += 1
    return output, context, graph


def retire_dense_backward(graph):
    from . import session as fb_session

    session = fb_session.get_session()
    index, step_plan = session['backward_completed'], session['step_plan']
    key = graph.moonep_key
    if index >= len(step_plan['backward_keys']) or step_plan['backward_keys'][index] != key:
        raise ValueError('Dense backward differs from frozen work')
    del session['dense_graphs'][key]
    session['backward_completed'] += 1


def _validate_dense_backward(graph, grad):
    from . import session as fb_session
    from .modules.utils import validate_layer_cotangent

    session = fb_session.get_session()
    step_plan, index = session['step_plan'], session['backward_completed']
    if index >= len(step_plan['backward_keys']):
        raise ValueError('Dense backward differs from frozen work')
    validate_dense_graph(graph, graph.layer, step_plan['backward_keys'][index], step_plan)
    validate_layer_cotangent(graph.unperm2_graph[0], grad)


def replay_checkpointed_layer(original):
    """Rebuild the next checkpointed layer immediately before its backward."""
    from . import session as fb_session
    from .modules.utils import moonep_graph_key
    from .overlap_funcs.fwd import forward_moe

    session = fb_session.get_session()
    step_plan, index = session['step_plan'], session['forward_completed']
    primal = moonep_graph_key(original)
    bwd_index = session['backward_completed']
    if (
        index >= len(step_plan['keys'])
        or bwd_index >= len(step_plan['backward_keys'])
        or step_plan['keys'][index] != step_plan['backward_keys'][bwd_index]
        or (not original.is_moe_layer and step_plan.get('replay_of', {}).get(step_plan['keys'][index]) != primal)
    ):
        raise ValueError('checkpoint replay differs from the next frozen backward call')
    if not original.is_moe_layer:
        validate_dense_graph(original, original.layer, primal, step_plan, checkpointed=True)

    layer = original.layer
    parameters = tuple(layer.parameters())
    if original.is_moe_layer:
        parameters += tuple(layer.mlp.token_dispatcher._comm_manager.virtual_experts.source_parameters)
    if len(parameters) != len(original.recompute_versions) or any(
        p is not saved or p._version != version or p.data_ptr() != address
        for p, (saved, version, address) in zip(parameters, original.recompute_versions)
    ):
        raise ValueError('checkpoint parameters changed before replay')
    layer_input = original.layer_input
    if layer_input is None or layer_input._version != original.recompute_input_version:
        raise ValueError('checkpoint input changed before replay')
    if any(tensor._version != version for tensor, version in original.recompute_kw_versions):
        raise ValueError('checkpoint metadata changed before replay')

    current_rng = torch.get_rng_state()
    try:
        torch.set_rng_state(original.recompute_rng)
        with (
            torch.enable_grad(),
            _get_fp8_recompute_context(original),
            _get_activation_recompute_context(original, recompute_phase=True),
        ):
            layer_input.requires_grad_(True)
            if original.is_moe_layer:
                _, _, replay = forward_moe(layer, layer_input, replay_of=original, **original.recompute_kwargs)
                if replay.expert_plan.provider_plan is original.expert_plan.provider_plan:
                    raise RuntimeError('replay reused a mutable primal provider plan')
            else:
                _, _, replay = replay_dense_forward(
                    original, layer_input, step_plan, index, **original.recompute_kwargs
                )
    except BaseException as error:
        fb_session.poison_session(error)
        raise
    finally:
        torch.set_rng_state(current_rng)

    replay.set_output_boundary(original.get_output_boundary())
    original.layer_input = original.recompute_kwargs = original.recompute_rng = None
    original.recompute_kw_versions = original.recompute_versions = ()
    return replay


def moonep_transformer_layer_backward(layer_output_grad, layer_graph):
    if layer_graph.checkpointed:
        layer_graph = replay_checkpointed_layer(layer_graph)
    if graph_backend(layer_graph) == 'moonep':
        from .overlap_funcs.bwd import backward_moe

        return backward_moe(layer_output_grad, layer_graph)
    from . import session as fb_session

    try:
        _validate_dense_backward(layer_graph, layer_output_grad)
        result = transformer_layer_backward(layer_output_grad, layer_graph)
        retire_dense_backward(layer_graph)
        return result
    except BaseException as exc:
        fb_session.poison_session(exc)
        raise


def layer_backend(layer):
    mlp = getattr(layer, 'mlp', None)
    dispatcher = getattr(mlp, 'token_dispatcher', None)
    if dispatcher is not None and getattr(dispatcher, 'fb_overlap_backend', None) == 'moonep':
        return 'moonep'
    if mlp is not None and dispatcher is None and not any(hasattr(mlp, name) for name in ('experts', 'hot_experts')):
        return 'dense'
    raise RuntimeError('MoonEP overlap requires an explicit MoonEP MoE or Dense layer')


def graph_backend(graph):
    if graph is None:
        return None  # A forward-only call has no backward graph.
    backend = getattr(graph, 'backend', None)
    if backend == 'moonep':
        return backend
    if backend == 'a2a' and getattr(graph, 'is_moe_layer', None) is False:
        return 'dense'
    raise RuntimeError('MoonEP overlap rejects missing graph identity and A2A MoE graphs')


def _require_layer_context(layer, *, _backend=None):
    """Resolve the actual layer against the current session's next forward work."""
    from . import session as fb_session

    session = fb_session.get_session()
    step_plan = session['step_plan']
    if step_plan is None or (session.get('training') is not None and not session.get('execution_active', False)):
        raise RuntimeError('MoonEP layer requires an active prepared step')
    index = session['forward_completed']
    if (
        type(index) is not int  # pylint: disable=unidiomatic-typecheck
        or not 0 <= index < len(step_plan['keys'])
        or session['layers'].get(step_plan['keys'][index].layer_key) is not layer
        or ((_backend if _backend is not None else layer_backend(layer)) == 'dense')
        != (step_plan['keys'][index].layer_key in step_plan.get('dense_layers', ()))
    ):
        raise RuntimeError('MoonEP layer identity differs from the frozen work')
    return session, index, step_plan['keys'][index]


def _pair(
    fwd_layer,
    hidden_states,
    attention_mask,
    bwd_layer_output_grad=None,
    bwd_layer_graph=None,
    *,
    _forward_call,
    **kwargs,
):
    """Dispatch admitted forward work to the existing explicit pair bodies."""
    if bwd_layer_graph is None:
        if _forward_call is None:
            return transformer_layer_forward(fwd_layer, hidden_states, attention_mask, **kwargs)
        from .overlap_funcs.fwd import forward_moe

        return _run_overlap_with_recompute_state(
            forward_moe, fwd_layer, hidden_states, attention_mask, _forward_call=_forward_call, **kwargs
        )

    from .overlap_funcs import fwdbwd

    backward_backend = graph_backend(bwd_layer_graph)
    if backward_backend == 'dense':
        _validate_dense_backward(bwd_layer_graph, bwd_layer_output_grad)
    if _forward_call is not None:
        if backward_backend == 'moonep':
            pair = fwdbwd.forward_moe_backward_moe
        else:
            pair = fwdbwd.forward_moe_backward_dense
    elif backward_backend == 'moonep':
        pair = fwdbwd.forward_dense_backward_moe
    else:
        if any(kwargs.get(name) is not None for name in ('rotary_pos_cos', 'rotary_pos_sin', 'attention_bias')):
            raise ValueError('dense/dense legacy body supports rotary_pos_emb only, without attention_bias')
        pair = fwdbwd.forward_dense_backward_dense
    return _run_overlap_with_recompute_state(
        pair,
        fwd_layer,
        hidden_states,
        attention_mask,
        bwd_layer_output_grad,
        bwd_layer_graph,
        _forward_call=_forward_call,
        **kwargs,
    )


def moonep_transformer_layer_forward_backward(
    fwd_layer,
    hidden_states,
    attention_mask,
    bwd_layer_output_grad=None,
    bwd_layer_graph=None,
    bwd_unperm_a2a_handle=None,
    next_bwd_layer_graph=None,
    context=None,
    context_mask=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    rotary_pos_cos_sin=None,
    attention_bias=None,
    inference_params=None,
    packed_seq_params=None,
    pp_comm_params=None,
    bwd_pp_comm_params=None,
    input_ids=None,
    checkpoint=False,
):
    """
    Run a paired forward/backward transformer-layer call in the MoonEP schedule.

    Dispatches to the dense or MoE backend according to the layer plan, validates
    that the call matches the compiled MoonEP step plan, optionally registers a
    replay graph for checkpointed layers, and attaches a P2P receipt for the
    shared pipeline forward step.

    Args:
        fwd_layer: Layer whose forward pass is executed.
        hidden_states: Input hidden states.
        attention_mask: Attention mask for self-attention.
        bwd_layer_output_grad: Gradient w.r.t. the output of the paired layer.
        bwd_layer_graph: Recorded graph of the layer to backpropagate.
        bwd_unperm_a2a_handle: Unused for MoonEP; must be None.
        next_bwd_layer_graph: Graph of the next layer in the plan.
        context: Encoder hidden states for cross-attention.
        context_mask: Mask for cross-attention.
        rotary_pos_emb: Rotary position embeddings.
        rotary_pos_cos: Cosine part of rotary embeddings.
        rotary_pos_sin: Sine part of rotary embeddings.
        rotary_pos_cos_sin: Precomputed cos/sin rotary embeddings.
        attention_bias: Optional attention bias tensor.
        inference_params: Inference parameters used during generation.
        packed_seq_params: Packed sequence metadata for THD inputs.
        pp_comm_params: Pipeline-parallel communication parameters for forward.
        bwd_pp_comm_params: Pipeline-parallel communication parameters for backward.
        input_ids: Token ids forwarded to hash-routing routers.
        checkpoint: Whether the forward runs under activation checkpointing.

    Returns:
        Result tuple from the layer call, with the last element replaced by
        the paired P2P receipt when applicable.
    """
    if bwd_layer_graph is not None and bwd_layer_graph.checkpointed:
        bwd_layer_graph = replay_checkpointed_layer(bwd_layer_graph)
    layer, hidden = fwd_layer, hidden_states
    backend = layer_backend(layer)
    dense = backend == 'dense'
    if bwd_unperm_a2a_handle is not None:
        raise RuntimeError('MoonEP pairing excludes next-layer handles and PP')
    if (not dense or bwd_layer_graph is not None) and (context is not None or context_mask is not None):
        raise ValueError('MoonEP layer calls exclude cross-attention')
    forward_call = None
    if dense:
        session, index, key = _require_layer_context(layer, _backend=backend)
        if bool(checkpoint) != (key in session['step_plan'].get('replay_of', {}).values()):
            raise ValueError('FB checkpoint flag differs from the MoonEP plan')
    else:
        from .overlap_funcs.fwd import prepare_forward_call

        forward_call = prepare_forward_call(layer, hidden, checkpoint, _backend=backend)
        session, key = forward_call.session, forward_call.key
    step_plan = session['step_plan']
    if step_plan['backward_keys'] and not hidden.requires_grad:
        hidden = hidden.detach().requires_grad_(True)
    rng = torch.get_rng_state() if checkpoint else None
    fpp, bpp = pp_comm_params, bwd_pp_comm_params
    result = _pair(
        layer,
        hidden,
        attention_mask,
        bwd_layer_output_grad=bwd_layer_output_grad if bwd_layer_graph is not None else None,
        bwd_layer_graph=bwd_layer_graph,
        context=context,
        context_mask=context_mask,
        rotary_pos_emb=rotary_pos_emb,
        rotary_pos_cos=rotary_pos_cos,
        rotary_pos_sin=rotary_pos_sin,
        attention_bias=attention_bias,
        inference_params=inference_params,
        packed_seq_params=packed_seq_params,
        input_ids=input_ids,
        checkpoint=checkpoint,
        _forward_call=forward_call,
    )
    graph = result[2]
    backward = bwd_layer_graph
    if backward is not None and getattr(backward, 'moonep_key', None) is not None:
        retire_dense_backward(backward)
    if dense:
        register_dense_graph(graph, layer, key, step_plan)
        session['forward_completed'] += 1
    # Original FB hands the head/final-LN cotangent to an explicit layer B.
    # Keep this assembly boundary outside the standalone MoonEP phase math.
    if step_plan['backward_keys']:
        boundary = result[0].detach().requires_grad_(True)
        graph.set_output_boundary(boundary)
        result = (boundary, *result[1:])
    if checkpoint:
        graph.layer_input, graph.recompute_rng = hidden, rng
        graph.recompute_kwargs = dict(
            attention_mask=attention_mask,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            attention_bias=attention_bias,
            input_ids=input_ids,
        )
        graph.recompute_kw_versions = tuple(
            (t, t._version) for t in graph.recompute_kwargs.values() if isinstance(t, torch.Tensor)
        )
        tensors = tuple(layer.parameters())
        if graph.is_moe_layer:
            tensors += tuple(layer.mlp.token_dispatcher._comm_manager.virtual_experts.source_parameters)
        graph.recompute_versions = tuple((t, t._version, t.data_ptr()) for t in tensors)
        graph.recompute_input_version = hidden._version
    # The shared forward_step consumes a receipt for every paired call,
    # including PP1 and pipeline phases with no actual P2P operation.
    if len(result) == 5:
        result = (*result[:4], _submit_p2p_pair(fpp, bpp, result[0], result[3][0]))
    return result


def _submit_p2p_pair(fwd_params, bwd_params, output, input_grad):
    from ..fb_overlap.modules.utils import P2PCommOutput, is_p2p_comm_needed, p2p_comm_helper
    from . import session as fb_session

    result = P2PCommOutput(input_tensor_grad=input_grad)
    try:
        if is_p2p_comm_needed(fwd_params):
            result.input_tensor, result.fwd_wait_handles = p2p_comm_helper(fwd_params, output)
        if is_p2p_comm_needed(bwd_params):
            result.output_tensor_grad, result.bwd_wait_handles = p2p_comm_helper(bwd_params, input_grad)
        return result
    except BaseException as exc:
        fb_session.poison_session(exc)
        raise
