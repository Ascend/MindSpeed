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

"""Explicit MoonEP backward stages shared by single and paired schedules."""

from types import SimpleNamespace

from .. import moonep_native as native
from .. import session as fb_session
from ..modules.experts import expert_backward, run_wgrad_task
from ..modules import compute
from ..modules.utils import clear_dispatch_padding, validate_forward_stream
from ..schedule_plan import get_operation_ordinal


def run_prefix_backward(graph, token_grad):
    """Accumulate router, routed-input, shared and residual gradients exactly once."""
    from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import run_graph_backward

    _, mlp_leaf = graph.pre_mlp_layernorm_graph
    # Keep the shared contribution separate until routed and router have been added.
    shared_dx, mlp_leaf.grad = mlp_leaf.grad, None
    run_graph_backward(graph.router_graph, token_grad.dp.view_as(graph.router_graph[0]), keep_graph=True)
    routed_dx = token_grad.dx.view_as(mlp_leaf)
    router_dx = mlp_leaf.grad
    # Combine returns a fresh token-major output; Q1 has waited for it.
    # Consume it in sync order. Norm backward frees this storage, so the
    # caller must not read token_grad.dx after this prefix.
    if router_dx is not None:
        routed_dx.add_(router_dx)
    if shared_dx is not None:
        routed_dx.add_(shared_dx)
    mlp_leaf.grad = routed_dx
    run_graph_backward(graph.pre_mlp_layernorm_graph, keep_graph=True)
    run_graph_backward(graph.attn_graph, keep_grad=True)


def prepare_backward_call(graph, output_grad, *, session=None):
    from ..modules.utils import validate_layer_cotangent

    if session is None:
        session = fb_session.get_session()
        validate_forward_stream(session['q1'])
    if graph.checkpointed:
        raise ValueError('backward requires a replayed training graph')
    step_plan = session['step_plan']
    key, expert_plan = graph.key, graph.expert_plan
    manager, shared_weights = session['layer_resources'].get(key.layer_key, (None, ()))
    if (
        manager is None
        or session['layers'].get(key.layer_key) is not graph.layer
        or manager is not graph.layer.mlp.token_dispatcher._comm_manager
    ):
        raise ValueError('MoonEP backward received a foreign layer')
    graph.validate_exact(manager)
    validate_layer_cotangent(graph.mlp_bda_graph[0], output_grad)
    if expert_plan.backward_started:
        raise RuntimeError('duplicate exact expert backward')
    index = session['backward_completed']
    if index >= len(step_plan['backward_keys']) or key != step_plan['backward_keys'][index]:
        raise ValueError('backward graph differs from frozen work')
    expert_plan.backward_started = True
    banks = step_plan['backward_banks'][key]
    return SimpleNamespace(
        session=session,
        graph=graph,
        manager=manager,
        expert_plan=expert_plan,
        q1=session['q1'],
        generation=key.as_tuple(),
        banks=banks,
        shared_weights=shared_weights,
        ordinal=lambda position: get_operation_ordinal(step_plan, key, position, backward=True),
        records=native.make_release_records(step_plan, key, banks, backward=True),
    )


def run_mlp_bda_backward(call, output_grad):
    from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import run_graph_backward

    graph = call.graph
    run_graph_backward(graph.mlp_bda_graph, output_grad, keep_graph=True, keep_grad=True)
    return graph.combine_graph[1].grad.reshape(call.session['step_plan']['input_shape'])


def submit_backward_combine(call, grad):
    event, expert_output_grad, _, _, _ = native.submit_dispatch(
        grad.contiguous(),
        comm_plan=call.expert_plan.provider_plan,
        generation=call.generation,
        ordinal=call.ordinal(0),
        activation_role='Z3',
        bank_index=call.banks[0],
    )
    call.records[0].event = event
    return SimpleNamespace(event=event, hidden=expert_output_grad)


def submit_backward_weight_prefetch(call):
    experts = call.manager.virtual_experts
    fc1_event, fc1_slots = native.submit_prefetch(
        call.expert_plan.provider_plan,
        experts.weight_refs('fc1'),
        projection='fc1',
        bank_index=call.banks[2],
        generation=call.generation,
        ordinal=call.ordinal(2),
    )
    fc2_event, fc2_slots = native.submit_prefetch(
        call.expert_plan.provider_plan,
        experts.weight_refs('fc2'),
        projection='fc2',
        bank_index=call.banks[1],
        generation=call.generation,
        ordinal=call.ordinal(1),
    )
    call.records[1].event, call.records[2].event = fc2_event, fc1_event
    return SimpleNamespace(fc1_event=fc1_event, fc2_event=fc2_event, slots=(fc1_slots, fc2_slots))


def submit_input_redispatch(call):
    # The routed source can alias the discarded norm output. Restore its
    # storage on Q1 before native redispatch or any shared/router backward.
    norm_checkpoint = getattr(call.graph, 'pre_mlp_norm_checkpoint', None)
    if norm_checkpoint is not None:
        norm_checkpoint.recompute(None)
        del call.graph.pre_mlp_norm_checkpoint
    expert_plan = call.expert_plan
    # Norm recompute may deliberately restore storage; retain the original
    # version check while reusing the PR's source pin/identity fields.
    if (
        len(expert_plan.replay_input_refs) != 1
        or len(expert_plan.replay_input_signatures) != 1
        or expert_plan.replay_input_refs[0]._version != expert_plan.replay_input_signatures[0][-1]
    ):
        raise RuntimeError('original routed input changed before redispatch')
    event, redispatched_input, _, _, _ = native.submit_dispatch(
        expert_plan.replay_input_refs[0],
        comm_plan=expert_plan.provider_plan,
        generation=call.generation,
        ordinal=call.ordinal(3),
        activation_role='R1',
        bank_index=call.banks[3],
    )
    call.records[3].event = event
    return SimpleNamespace(event=event, hidden=redispatched_input)


def run_shared_backward(call):
    from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import run_graph_backward

    with expert_backward(call.expert_plan) as tasks:
        run_graph_backward(call.graph.shared_experts_graph, keep_graph=True, keep_grad=True)
    for task in tasks:
        run_wgrad_task(task)
    tasks.clear()


def run_routed_backward(call, expert_output_grad, weights):
    import torch

    clear_dispatch_padding(expert_output_grad.hidden, padding_mask=call.expert_plan.padding_mask)
    fb_session.activation_edge(
        'Z3',
        expert_output_grad.hidden,
        owner=expert_output_grad.event,
        generation=call.generation,
        record=call.records[0],
    )
    bank_key, expert_input_grad, route = native.acquire_activation(
        role='Z4', bank_index=call.banks[4], generation=call.generation, comm_plan=call.expert_plan.provider_plan
    )
    fb_session.activation_edge(
        'Z4', expert_input_grad, owner=bank_key, generation=call.generation, record=call.records[4]
    )
    expert_input, expert_probs = call.graph.dispatch_graph[1]
    # Return the cotangents directly so AccumulateGrad cannot copy the Z4 bank.
    with expert_backward(call.expert_plan, weights=weights.slots, output=expert_input_grad) as tasks:
        dx, dp = torch.autograd.grad(
            call.graph.grouped_mlp_graph[0],
            (expert_input, expert_probs),
            grad_outputs=expert_output_grad.hidden,
            retain_graph=False,
        )
    if dx.data_ptr() != expert_input_grad.data_ptr():
        raise RuntimeError('routed dX must alias the current Z4 bank')
    route.copy_(dp.float())
    # The destination bank was admitted before backward, and dx aliasing was
    # checked above. route.copy_ cannot change its storage or ownership.
    for position in (2, 1):
        native.record_final_use(call.records[position], consumer_stream=call.q1)
    return SimpleNamespace(bank_key=bank_key, hidden=expert_input_grad, route=route), tasks


def submit_backward_dispatch(call, routed_grad):
    event, dx, dp = native.submit_combine(
        call.expert_plan.provider_plan,
        routed_grad.bank_key,
        hidden_nvsh=routed_grad.hidden,
        generation=call.generation,
        ordinal=call.ordinal(4),
        route_weights_nvs=routed_grad.route,
        backward=True,
    )
    call.records[4].event = event
    return SimpleNamespace(event=event, dx=dx, dp=dp)


def run_delayed_wgrad(call, expert_output_grad, redispatched_input, tasks):
    clear_dispatch_padding(redispatched_input.hidden, padding_mask=call.expert_plan.padding_mask)
    fb_session.activation_edge(
        'R1',
        redispatched_input.hidden,
        owner=redispatched_input.event,
        generation=call.generation,
        record=call.records[3],
    )
    if len(tasks) != 2:
        raise RuntimeError('expert backward must queue exactly two local wgrad tasks')
    grad_bank_keys = []
    owners = (call, redispatched_input.hidden, expert_output_grad.hidden, tuple(tasks), grad_bank_keys)
    with compute.segment(call.manager.virtual_experts, *owners):
        for i, projection in enumerate(('fc2', 'fc1')):
            bank, remote = native.acquire_grad(
                projection=projection, bank_index=call.banks[5 + i], generation=call.generation
            )
            if hasattr(remote, 'zero_'):
                remote.zero_()
            else:
                for value in remote:
                    value.zero_()
            run_wgrad_task(
                tasks[i],
                restored_input=redispatched_input.hidden,
                remote_targets=remote,
                scratch=call.session['wgrad_scratch'],
            )
            grad_bank_keys.append(bank)
    tasks.clear()
    for position in (0, 3):
        native.record_final_use(call.records[position], consumer_stream=call.q1)
    # Z3 still supplies FC2 dW above. Only after its Q1 final use and the
    # cross-rank Q0 release fence may the paired F reuse this storage as Z2.
    native.defer_releases((call.records[0],))
    if not call.session['step_plan'].get('strict_zero_copy', False):
        # Both dWs were submitted on Q1. Drop the private buffers without
        # changing R1's release ordinal or a shared bank.
        expert_output_grad.hidden = None
        redispatched_input.hidden = None
    return grad_bank_keys


def submit_grad_reduce(call, grad_bank_keys):
    experts = call.manager.virtual_experts
    for projection, position, bank in (('fc1', 6, grad_bank_keys[1]), ('fc2', 5, grad_bank_keys[0])):
        call.records[position].event = native.submit_reduce(
            call.expert_plan.provider_plan,
            experts.grad_targets(projection),
            projection=projection,
            grad_lease=bank,
            generation=call.generation,
            ordinal=call.ordinal(position),
        )
    return call.records[6], call.records[5]


def release_and_retire(call):
    import torch
    from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import run_graph_backward

    native.record_final_use(call.records[4], consumer_stream=call.q1)
    releases = native.defer_records(call.records, backward=True)
    groups = tuple(
        tuple(p for p in params if p.requires_grad)
        for params in (call.shared_weights, call.manager.virtual_experts.source_parameters)
    )
    native.confirm_releases(releases)
    # DDP remains owned by the trainer; publish its real Parameter edges only
    # after local dW and native owner reductions have completed.
    for trainable in groups:
        for parameter in trainable:
            parameter.grad_added_to_main_grad = True
        if trainable:
            run_graph_backward(
                (trainable, None),
                tuple(torch.zeros_like(p) for p in trainable),
                keep_graph=True,
                keep_grad=True,
            )
    from mindspeed.core.transformer.moe.moonep.virtual_expert_load_balancer import _VirtualExperts

    call.graph.validate_exact(call.manager)
    _VirtualExperts.retire(call.expert_plan)
    call.expert_plan.replay_input_refs = call.expert_plan.replay_input_signatures = ()
    call.session['backward_completed'] += 1
    return call.graph.layer_input.grad


def backward_moe(layer_output_grad, layer_graph):
    try:
        call = prepare_backward_call(layer_graph, layer_output_grad)
        grad = run_mlp_bda_backward(call, layer_output_grad)
        expert_output_grad = submit_backward_combine(call, grad)
        weights = submit_backward_weight_prefetch(call)
        redispatched_input = submit_input_redispatch(call)
        if layer_graph.shared_experts_graph is not None:
            run_shared_backward(call)
        native.wait(expert_output_grad.event, consumer_stream=call.q1)
        native.wait(weights.fc2_event, consumer_stream=call.q1)
        native.wait(weights.fc1_event, consumer_stream=call.q1)
        routed_grad, tasks = run_routed_backward(call, expert_output_grad, weights)
        token_grad = submit_backward_dispatch(call, routed_grad)
        native.wait(redispatched_input.event, consumer_stream=call.q1)
        grad_bank_keys = run_delayed_wgrad(call, expert_output_grad, redispatched_input, tasks)
        native.wait(token_grad.event, consumer_stream=call.q1)
        reductions = submit_grad_reduce(call, grad_bank_keys)
        run_prefix_backward(layer_graph, token_grad)
        for reduction in reductions:
            native.wait(reduction.event, consumer_stream=call.q1)
            native.record_final_use(reduction, consumer_stream=call.q1)
        return release_and_retire(call)
    except BaseException as error:
        fb_session.poison_session(error)
        raise
