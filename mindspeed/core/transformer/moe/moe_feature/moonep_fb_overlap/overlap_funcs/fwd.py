# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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

"""Original FB graph tuples with MoonEP dispatch/combine gradient boundaries."""

from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace

import torch
from mindspeed.args_utils import get_full_args
from mindspeed.core.transformer.moe.moe_feature.moonep_fb_overlap import session as fb_session
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.attention import attention_forward
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import detach_tensor
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.overlap_funcs.fwd import router_forward
from ..modules.utils import clear_dispatch_padding, is_non_identity_norm
from .. import moonep_native as native
from ..modules.experts import routed_forward
from ..modules.shared_experts import shared_fc1, shared_fc2
from ..modules.utils import (
    MoonEPLayerGraph,
    validate_forward_stream,
    compact_router_outputs,
    build_forward_group_counts,
    validate_forward_inputs,
)
from ..schedule_plan import get_operation_ordinal
from ..release import observe_max


def prepare_forward_call(layer, hidden_states, checkpoint, *, replay_of=None, _backend=None):
    from ..transformer_layer import _require_layer_context

    session, index, key = _require_layer_context(layer, _backend=_backend)
    reap_forward_releases(session)
    step_plan = session['step_plan']
    if session.get('active_forward', False):
        raise RuntimeError('MoonEP forward call already active')
    if key.replay_id:
        if (
            replay_of is None  # pylint: disable=too-many-boolean-expressions
            or replay_of.key != step_plan.get('replay_of', {}).get(key)
            or replay_of.layer is not layer
            or not replay_of.expert_plan.retired
            or replay_of.expert_plan.exact_graph_ref is None
            or replay_of.expert_plan.exact_graph_ref() is not replay_of
            or replay_of.expert_plan.manager_cookie is not layer.mlp.token_dispatcher._comm_manager._cookie
        ):
            raise ValueError('replay requires its retired exact primal ticket')
    elif replay_of is not None:
        raise ValueError('ordinary forward cannot consume a replay ticket')
    manager, shared_weights = session['layer_resources'].get(key.layer_key, (None, ()))
    if manager is None or manager is not layer.mlp.token_dispatcher._comm_manager:
        raise ValueError('MoonEP layer forward received a foreign exact call')
    if manager._plan is not None:
        raise RuntimeError('retire the previous exact forward call before admission')
    backward = key in step_plan['backward_ordinals']
    if shared_weights and (
        shared_weights[0].device != hidden_states.device or shared_weights[0].dtype != hidden_states.dtype
    ):
        raise ValueError('MoonEP shared input differs from the frozen Parameter layout')
    primal_checkpoint = key in step_plan.get('replay_of', {}).values()
    if bool(checkpoint) != primal_checkpoint:
        raise ValueError('FB checkpoint flag differs from the MoonEP plan')
    if torch.is_grad_enabled() != backward and not primal_checkpoint:
        raise RuntimeError('MoonEP layer grad mode must match frozen forward/backward work')
    validate_forward_stream(session['q1'])
    shape = tuple(hidden_states.shape)
    if (
        len(shape) != 3
        or shape[0] * shape[1] != step_plan['input_shape'][0]
        or shape[2] != step_plan.get('model_hidden', step_plan['input_shape'][1])
    ):
        raise ValueError('layer input must match frozen [sequence, batch, hidden] shape')
    banks = step_plan['banks'][index]
    call = SimpleNamespace(
        session=session,
        step_plan=step_plan,
        layer=layer,
        manager=manager,
        q1=session['q1'],
        key=key,
        generation=key.as_tuple(),
        banks=banks,
        training=backward,
        checkpointed=primal_checkpoint,
        shared_weights=shared_weights,
        records=native.make_release_records(step_plan, key, banks),
    )
    session['active_forward'] = True
    return call


def _pre_mlp_norm(layer, attention_leaf, recompute_norm):
    if not recompute_norm or not is_non_identity_norm(layer.pre_mlp_layernorm):
        return layer.pre_mlp_layernorm(attention_leaf), None
    from mindspeed.core.tensor_parallel.random import CheckpointWithoutOutput

    checkpoint = CheckpointWithoutOutput()
    return checkpoint.checkpoint(layer.pre_mlp_layernorm, False, attention_leaf), checkpoint


def _prepare_moonep_attention_router(layer, hidden, mask, context, step_plan, input_ids=None, **kwargs):
    """Build independent attention/norm/router graphs, as in ordinary FB."""
    checkpoint = not torch.is_grad_enabled()
    recompute_norm = not checkpoint and getattr(get_full_args(), 'recompute_norm', False)
    attention_out = attention_forward(
        layer,
        hidden,
        hidden,
        attention_mask=mask,
        inference_params=kwargs.get('inference_params', kwargs.get('inference_context')),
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
    probs, routing_map = router_forward(layer, mlp_leaf, input_ids)
    manager = layer.mlp.token_dispatcher._comm_manager
    compact, indices, counts = compact_router_outputs(
        probs,
        routing_map,
        tokens=step_plan['input_shape'][0],
        topk=step_plan['topk'],
        global_experts=manager.num_experts,
    )
    probs_leaf = detach_tensor(compact, checkpoint_forward=checkpoint)
    return (
        (attention_out, attention_leaf),
        (norm_out, mlp_leaf),
        (compact, probs_leaf),
        indices,
        counts,
        hidden,
        norm_checkpoint,
    )


def submit_dispatch(call, prefix):
    from ..modules.experts import FBVirtualExpertPlan
    from mindspeed.core.transformer.moe.moonep.virtual_expert_load_balancer import _VirtualExperts, tensor_identity

    _, norm_graph, router_graph, indices, counts, _, _ = prefix
    hidden = norm_graph[1].detach().reshape(call.step_plan['input_shape']).contiguous()
    probs = router_graph[1].detach()
    validate_forward_inputs(hidden, probs, indices, counts, call.step_plan, call.manager.num_experts)
    event, dispatched_input, routed_probs, cu, comm_plan = native.submit_dispatch(
        hidden,
        generation=call.generation,
        ordinal=get_operation_ordinal(call.step_plan, call.key, 0),
        activation_role='Z1',
        bank_index=call.banks[0],
        route_weights_sk=probs,
        topk_experts_sk=indices,
        tokens_per_expert=counts,
    )
    call.records[0].event = event
    expert_plan = FBVirtualExpertPlan(
        comm_plan,
        None,
        call.manager._cookie,
        call.training,
        call.training,
        execution_key=call.key,
        replay_input_refs=(hidden,) if call.training else (),
        replay_input_signatures=(tensor_identity(hidden),) if call.training else (),
    )
    _VirtualExperts.admit(expert_plan)
    call.manager.accept_forward_plan(expert_plan)
    return SimpleNamespace(event=event, hidden=dispatched_input, probs=routed_probs, counts=cu, expert_plan=expert_plan)


def submit_forward_weight_prefetch(call, expert_plan):
    experts = call.manager.virtual_experts
    sources = tuple(tuple(experts.weight_refs(proj)) for proj in ('fc1', 'fc2'))
    fc1_event, fc1_slots = native.submit_prefetch(
        expert_plan.provider_plan,
        sources[0],
        projection='fc1',
        bank_index=call.banks[1],
        generation=call.generation,
        ordinal=get_operation_ordinal(call.step_plan, call.key, 1),
    )
    call.records[1].event = fc1_event
    fc2_event, fc2_slots = native.submit_prefetch(
        expert_plan.provider_plan,
        sources[1],
        projection='fc2',
        bank_index=call.banks[2],
        generation=call.generation,
        ordinal=get_operation_ordinal(call.step_plan, call.key, 2),
    )
    call.records[2].event = fc2_event
    return SimpleNamespace(fc1_event=fc1_event, fc2_event=fc2_event, slots=(fc1_slots, fc2_slots))


def build_expert_counts(call, dispatch):
    dispatch.expert_plan.padding_mask = clear_dispatch_padding(
        dispatch.hidden, dispatch.probs, cu_seqlens=dispatch.counts
    )
    session = call.session
    counts = build_forward_group_counts(
        dispatch.counts,
        dispatch.hidden,
        rank=session['rank'],
        local_experts=call.step_plan['local_experts'],
        global_experts=call.manager.num_experts,
    )
    dispatch.expert_plan.group_counts_2l = counts
    dispatch.expert_plan.prefix = counts.cumsum(0)


def run_routed_experts(call, dispatch, weights):
    expert_plan = dispatch.expert_plan
    fb_session.activation_edge(
        'Z1', dispatch.hidden, owner=dispatch.event, generation=call.generation, record=call.records[0]
    )
    checkpoint_forward = not torch.is_grad_enabled()
    expert_input = detach_tensor(dispatch.hidden, checkpoint_forward=checkpoint_forward)
    expert_probs = detach_tensor(dispatch.probs, checkpoint_forward=checkpoint_forward)
    bank_key, expert_output, _ = native.acquire_activation(
        role='Z2', bank_index=call.banks[3], generation=call.generation, comm_plan=expert_plan.provider_plan
    )
    fb_session.activation_edge('Z2', expert_output, owner=bank_key, generation=call.generation, record=call.records[3])
    before_output = after_input = None
    if call.step_plan.get('strict_zero_copy', False):
        before_output = native.z2_write_dependency(bank_key, call.generation)
    elif call.training:
        from ..modules import compute

        def release_copy_input(hidden):
            # The task queue must submit the raw ACL read before the allocator
            # can put Q1's completion fence on the old backing. FC1 dW uses R1.
            compute.drain_submissions(call.session)
            hidden.record_stream(call.q1)
            hidden.untyped_storage().resize_(0)

        after_input = release_copy_input
    output = routed_forward(
        expert_input,
        expert_probs,
        expert_plan,
        call.manager.virtual_experts,
        weights.slots,
        expert_output,
        before_output=before_output,
        after_input=after_input,
    )
    detached_output = detach_tensor(output, checkpoint_forward=checkpoint_forward)
    # Admission checked the destination bank before GMM. Check the actual
    # Autograd result here, without rescanning the same bank/manifest.
    if detached_output.data_ptr() != expert_output.data_ptr():
        raise RuntimeError('routed output must alias the current Z2 bank')
    for record in call.records[:3]:
        native.record_final_use(record, consumer_stream=call.q1)
    return SimpleNamespace(
        bank_key=bank_key, input=expert_input, probs=expert_probs, output=output, detached_output=detached_output
    )


def submit_combine(call, expert_plan, routed):
    event, combined, _ = native.submit_combine(
        expert_plan.provider_plan,
        routed.bank_key,
        hidden_nvsh=routed.detached_output,
        generation=call.generation,
        ordinal=get_operation_ordinal(call.step_plan, call.key, 3),
    )
    call.records[3].event = event
    if call.training and not call.step_plan.get('strict_zero_copy', False):
        # The provider recorded the Q0 read before returning. Autograd keeps
        # the edge and uses the routed tape during backward.
        routed.output.untyped_storage().resize_(0)
    return SimpleNamespace(event=event, hidden=combined)


def build_output(call, prefix, expert_plan, routed, combined, shared_output):
    from megatron.core.utils import make_viewless_tensor

    layer = call.layer
    attn_graph, norm_graph, router_graph, _, _, layer_input, norm_checkpoint = prefix
    checkpoint_forward = not torch.is_grad_enabled()
    combined_leaf = detach_tensor(combined.hidden.view_as(layer_input), checkpoint_forward=checkpoint_forward)
    shared_graph = None
    mlp = combined_leaf
    if shared_output is not None:
        shared_output = shared_output.view_as(layer_input)
        shared_leaf = detach_tensor(shared_output, checkpoint_forward=checkpoint_forward)
        mlp = mlp + shared_leaf
        shared_graph = (shared_output, shared_leaf)
    with layer.bias_dropout_add_exec_handler():
        output = layer.mlp_bda(layer.training, layer.config.bias_dropout_fusion)(
            (mlp, None), attn_graph[1], layer.hidden_dropout
        )
    output = make_viewless_tensor(inp=output, requires_grad=output.requires_grad, keep_graph=True)
    output_leaf = detach_tensor(output, checkpoint_forward=checkpoint_forward)
    checkpointed = call.checkpointed
    saved = (
        attn_graph,
        norm_graph,
        router_graph,
        (None, (routed.input, routed.probs)),
        (routed.output, routed.detached_output),
        (None, combined_leaf),
        (output, output_leaf),
        shared_graph,
    )
    graph = MoonEPLayerGraph(saved, layer, layer_input, expert_plan, checkpointed=checkpointed)
    if norm_checkpoint is not None:
        graph.pre_mlp_norm_checkpoint = norm_checkpoint
    graph.validate_exact(call.manager, forward=True)
    native.record_final_use(call.records[3], consumer_stream=call.q1)
    return output, graph


def reap_forward_releases(session, *, drain=False):
    pending = session.get('pending_forward_releases')
    while pending and native.confirm_releases(pending[0], block=drain):
        pending.popleft()


def release_and_commit(call, graph):
    if call.training:
        records = native.defer_records(call.records)
        pending = call.session.setdefault('pending_forward_releases', deque())
        pending.append(records)
        observe_max(call.session, 'pending_forward_releases', len(pending))
    else:
        native.release_records(call.records)
    norm_checkpoint = getattr(graph, 'pre_mlp_norm_checkpoint', None)
    if norm_checkpoint is not None:
        if call.training:
            from ..modules import compute

            # Dispatch recorded Q0 use. Finish issuing the Q1 reads before
            # discarding the storage that backward will restore.
            compute.drain_submissions(call.session)
        norm_checkpoint.discard_output()
    graph.validate_exact(call.manager, forward=True)
    if call.training:
        reap_forward_releases(call.session)
    else:
        from mindspeed.core.transformer.moe.moonep.virtual_expert_load_balancer import _VirtualExperts

        _VirtualExperts.retire(graph.expert_plan)
        graph.expert_plan.replay_input_refs = graph.expert_plan.replay_input_signatures = ()
    call.manager._plan = None
    call.session['forward_completed'] += 1
    call.session['active_forward'] = False


def forward_moe(
    self,
    hidden_states,
    attention_mask=None,
    context=None,
    context_mask=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    attention_bias=None,
    inference_params=None,
    packed_seq_params=None,
    input_ids=None,
    checkpoint=False,
    replay_of=None,
    _forward_call=None,
):
    if context is not None or context_mask is not None:
        raise ValueError('MoonEP layer forward excludes cross-attention')
    call = (
        _forward_call
        if _forward_call is not None
        else prepare_forward_call(self, hidden_states, checkpoint, replay_of=replay_of)
    )
    checkpoint_context = torch.no_grad() if checkpoint else nullcontext()
    use_shared_experts = hasattr(self.mlp, 'shared_experts') and self.mlp.shared_experts is not None
    try:
        with checkpoint_context:
            prefix = _prepare_moonep_attention_router(
                self,
                hidden_states,
                attention_mask,
                context,
                call.step_plan,
                input_ids=input_ids,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                attention_bias=attention_bias,
                inference_params=inference_params,
                packed_seq_params=packed_seq_params,
            )
            dispatch = submit_dispatch(call, prefix)
            if use_shared_experts:
                shared_activation = shared_fc1(prefix[1][1], self, dispatch.expert_plan, call.shared_weights)
            weights = submit_forward_weight_prefetch(call, dispatch.expert_plan)
            native.wait(dispatch.event, consumer_stream=call.q1)
            build_expert_counts(call, dispatch)
            native.wait(weights.fc1_event, consumer_stream=call.q1)
            native.wait(weights.fc2_event, consumer_stream=call.q1)
            routed = run_routed_experts(call, dispatch, weights)
            combined = submit_combine(call, dispatch.expert_plan, routed)
            shared_output = None
            if use_shared_experts:
                shared_output = shared_fc2(shared_activation, self, dispatch.expert_plan, call.shared_weights)
            native.wait(combined.event, consumer_stream=call.q1)
            output, graph = build_output(call, prefix, dispatch.expert_plan, routed, combined, shared_output)
            release_and_commit(call, graph)
            return output, context, graph
    except BaseException as error:
        fb_session.poison_session(error)
        raise
