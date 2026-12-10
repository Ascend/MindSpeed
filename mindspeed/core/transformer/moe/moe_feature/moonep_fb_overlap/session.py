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

"""Own MoonEP FB session setup, bank registration and per-step state."""

import threading
from types import MappingProxyType

from . import runtime
from .modules import compute
from .schedule_plan import advance_step_plan, compile_step_plan
from .release import require_native_allocator

_SESSION = None
_INIT_ATTEMPTED = False


def collect_layer_resources(layers, *, pipeline=None, backward=True):
    """Validate real model storage/layout once, independently of schedule work."""
    from .modules.utils import validate_forward_layer, validate_shared_experts

    layers = tuple(layers)
    if not layers:
        raise ValueError('provide nonempty layers')
    bindings, layer_resources, managers, dense_layers = ({}, {}, [], [])
    for layer in layers:
        number = layer.layer_number
        if type(number) is not int or number < 1 or f'layer{number}' in bindings:  # pylint: disable=unidiomatic-typecheck
            raise ValueError('layer numbers must be unique positive integers')
        bindings[f'layer{number}'] = layer
        manager = validate_forward_layer(layer)
        if manager is None:
            dense_layers.append(f'layer{number}')
        else:
            managers.append(manager)
        weights = () if manager is None else validate_shared_experts(layer, backward=backward)
        layer_resources[f'layer{number}'] = (manager, weights)
    if not managers:
        return None, bindings, layer_resources
    first = managers[0]
    shape = first.virtual_experts.projection_shapes
    model_hidden = shape[0][1]
    if any(weights and weights[0].shape[1] != model_hidden for _, weights in layer_resources.values()):
        raise ValueError('MoonEP shared hidden size differs from routed experts')
    if any(
        (
            manager.group is not first.group
            or manager.num_experts != first.num_experts
            or manager.num_local_experts != first.num_local_experts
            or (manager.router_topk != first.router_topk)
            or (manager.virtual_experts.projection_shapes != shape)
            for manager in managers
        )
    ):
        raise ValueError('MoonEP layers must share one EP group and homogeneous expert layout')
    chunks = pipeline['chunks'] if pipeline else (tuple(bindings),)
    segments = []
    for chunk in chunks if backward else ():
        config = getattr(bindings[chunk[0]], 'config', None)
        if getattr(config, 'recompute_granularity', None) is None:
            continue
        # validate_forward_layer already admitted each layer's recompute policy.
        # Here setup only translates that policy into frozen chunk segments.
        n = config.recompute_num_layers
        selected = chunk if config.recompute_method == 'uniform' else chunk[:n]
        segments.extend((name,) for name in selected)
    layout = MappingProxyType(
        dict(
            names=tuple(bindings),
            hidden=shape[0][1],
            projection_shapes=shape,
            topk=first.router_topk,
            local_experts=first.num_local_experts,
            global_experts=first.num_experts,
            has_moe=True,
            dense_layers=tuple(dense_layers),
            recompute=tuple(segments),
            chunks=chunks if pipeline is not None else None,
            pipeline=MappingProxyType(dict(pipeline)) if pipeline is not None else None,
        )
    )
    return layout, bindings, layer_resources


def _collect_training_resources(block):
    """Collect static setup inputs without building a per-step microbatch plan.

    Collect ordered Block layer resources (managers, shared weights and layout),
    chunk membership and activation zero-copy mode.
    """
    from megatron.core import parallel_state
    from mindspeed.args_utils import get_full_args
    from .transformer_block import validate_moonep_block, validate_moonep_pipeline_setup

    blocks = _training_blocks(block)
    args = get_full_args()
    pp_size = parallel_state.get_pipeline_model_parallel_world_size()
    pipeline = None
    if pp_size > 1:
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        validate_moonep_pipeline_setup(blocks, pp_rank)
        # Topology and recompute policy remain fixed for this resource setup.
        pipeline = dict(
            pp_rank=pp_rank,
            pipeline_size=pp_size,
            chunks=tuple(tuple(f'layer{layer.layer_number}' for layer in block.layers) for block in blocks),
        )
        config = blocks[0].config
        pipeline.update(
            use_layout=getattr(config, 'pipeline_model_parallel_layout', None) is not None,
            group_size=getattr(config, 'microbatch_group_size_per_vp_stage', None),
        )
    else:
        validate_moonep_block(blocks[0])
    layers = tuple(layer for block in blocks for layer in block.layers)
    collected = collect_layer_resources(layers, pipeline=pipeline)
    return collected, bool(getattr(args, 'moonep_activation_zero_copy', False))


def setup_training_resources(block, *, _entry_error=None):
    """Initialize actual Blocks once and bind their execution context."""
    import torch

    error = None
    try:
        if _entry_error is not None:
            raise _entry_error
        collected, zero_copy = _collect_training_resources(block)
    except Exception as exc:
        error = exc
    peers = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(peers, None if error is None else str(error))
    if any(peer is not None for peer in peers):
        raise RuntimeError(f'MoonEP setup layout rejected before resource creation: {peers}') from error
    current = _setup_session_resources(resources=collected, _strict_zero_copy=zero_copy)
    error = None
    try:
        if current is not None:
            current['training'] = dict(block=block)
            current['block_chunks'] = {id(chunk): index for index, chunk in enumerate(_training_blocks(block))}
        else:
            from .transformer_block import use_original_fb

            use_original_fb(_training_blocks(block))
    except Exception as exc:
        error = exc
    torch.distributed.all_gather_object(peers, None if error is None else str(error))
    if any(peer is not None for peer in peers):
        failure = RuntimeError(f'MoonEP training context rejected during setup: {peers}')
        poison_session(failure)
        raise failure from error
    return current


def _setup_session_resources(*, resources, _strict_zero_copy=False):
    """Initialize FB-owned transport once; no schedule or generation is required."""
    if _SESSION is not None or _INIT_ATTEMPTED:
        raise RuntimeError('MoonEP FB initialization is one-shot; resources are active or already attempted')
    if runtime.process._FATAL_ERROR is not None:
        runtime.process.ensure_admission()
    try:
        buffer = _initialize_session_resources(resources=resources, _strict_zero_copy=_strict_zero_copy)
    except BaseException as exc:
        if _INIT_ATTEMPTED:
            poison_session(exc)
        raise
    return None if buffer is None else _SESSION


def get_session(step_plan=None, *, allow_failed=False, require_active=False):
    session = _SESSION
    if session is None or (step_plan is not None and session["step_plan"] is not step_plan):
        raise RuntimeError("MoonEP forward has no matching process setup")
    if runtime.process._FATAL_ERROR is not None and not allow_failed:
        raise RuntimeError("MoonEP forward session is failed; terminate training")
    if require_active and (session['step_plan'] is None or not session.get('execution_active', False)):
        raise RuntimeError('MoonEP execution requires an active step and prepared plan')
    return session


def poison_session(error):
    session = _SESSION
    if session is None or runtime.process._FATAL_ERROR is not None:
        return
    # MindSpeed closes admission; the original exception terminates training.
    # Keep explicit roots even when the Buffer constructor did not return.
    runtime.fail_stop(error, session, session.get('buffer'), session.get('native_sources'))


def _create_session(*, buffer, group, device, rank, resources, capacity, strict_zero_copy):
    """Build initial session state without creating or binding resources."""
    layout, bindings, layer_resources = resources
    return {
        "buffer": buffer,
        "group": group,
        "device": device,
        "rank": rank,
        "layers": bindings,
        "layer_resources": layer_resources,
        "resource_layout": layout,
        "resource_capacity": capacity,
        "strict_zero_copy": strict_zero_copy,
        "step_plan": None,
        "digest": None,
        "q1": None,
        "forward_completed": 0,
        "backward_completed": 0,
        "fc1_out": None,
        "wgrad_scratch": None,
        "native_sources": {},
        "comm_buffers": {},
        "projection_bindings": {},
        "compute_backend": None,
        "compute_segment": None,
        "compute_bindings": {},
        "bank_owners": {},
        "next_ordinal": 0,
        "next_step_id": 0,
        "outstanding_operations": 0,
        "execution_active": False,
        "active_forward": False,
        "resource_ready": None,
        "submit_thread": threading.get_ident(),
    }


def _allocate_banks(session):
    """Populate the existing session's VMM sources before SHMEM initialization."""
    from ...moonep.virtual_expert_load_balancer import _VirtualExperts

    if get_session() is not session:
        raise RuntimeError('allocate banks for the current session only')
    capacity, device, buffer = (session[name] for name in ('resource_capacity', 'device', 'buffer'))
    sources = session['native_sources']
    activation_zero_copy = session['strict_zero_copy']
    import torch
    from npu_patch import ShmemRuntime
    from .plan_types import BankKey
    from npu_patch.buffer_c import create_vmm_physical

    if (
        _VirtualExperts._shared_layout is not None
        or sources
        or session.get('wgrad_scratch') is not None
        or ShmemRuntime.is_initialized()
        or buffer.destroyed
    ):
        raise RuntimeError("allocate forward banks once, before SHMEM init")
    projections = {role: spec for role, spec in capacity.pools.items() if role.endswith(("_weight", "_grad"))}
    roles = set(projections)
    if (
        not {"fc1_weight", "fc2_weight"}.issubset(roles)
        or not roles.issubset({"fc1_weight", "fc2_weight", "fc1_grad", "fc2_grad"})
        or any(spec.dtype != ("fp32" if role.endswith("_grad") else "bf16") for role, spec in projections.items())
    ):
        raise ValueError("MoonEP requires BF16 weights and optional FP32 grad banks")
    try:
        for role, spec in sorted(projections.items()):
            for index in range(spec.count):
                dtype = torch.float32 if role.endswith("_grad") else torch.bfloat16
                source, _, _ = create_vmm_physical(spec.shape, dtype, device)
                sources[BankKey(role, index)] = source
                source.zero_()
        if activation_zero_copy:
            for role, spec in sorted(capacity.physical_pools.items()):
                if role in ("Z1", "Z2", "Z3", "Z4", "R1"):
                    for index in range(spec.count):
                        source, _, _ = create_vmm_physical(spec.shape, torch.bfloat16, device)
                        sources[BankKey(role, index)] = source
                        route, _, _ = create_vmm_physical((spec.shape[0],), torch.int32, device)
                        sources[BankKey(role + "_route", index)] = route
        grad_shapes = [spec.shape for role, spec in projections.items() if role.endswith('_grad')]
        if grad_shapes:
            from math import prod

            # One full-G AddV2 output, reused by FC2/FC1 on the session's fixed Q1.
            # Native reduce reads grad banks, never this local scratch.
            elements = 2 * max(prod(shape) for shape in grad_shapes)
            session['wgrad_scratch'] = torch.empty(
                elements, dtype=torch.float32, device=next(iter(sources.values())).device
            )
    except BaseException as error:
        try:
            # zero_ may already be queued when a later allocation fails.
            # If completion cannot be confirmed, retain every source below.
            if sources:
                torch.npu.synchronize()
            for source in reversed(tuple(sources.values())):
                source._vmm_allocation.destroy()
        except BaseException as cleanup_error:
            # A cleanup failure must not replace the allocation/zero error.
            # Keep the session and every source rooted; do not retry.
            from .runtime import fail_stop

            fail_stop(error, buffer, sources, cleanup_error, session)
        else:
            sources.clear()
        raise


def _initialize_session_resources(*, resources, _strict_zero_copy=False):
    """Follow synchronous Buffer/SHMEM setup with static FB physical pools."""
    global _SESSION, _INIT_ATTEMPTED
    import torch
    from mindspeed.args_utils import get_full_args
    from .config_validation import validate_moonep_args
    from .capacity import static_resource_capacity

    args = get_full_args()
    validate_moonep_args(args)

    layout, _, layer_resources = resources
    managers = [manager for manager, _ in layer_resources.values() if manager is not None]
    if not managers:
        return None
    group = managers[0].group
    device = int(torch.npu.current_device())
    rank_count = int(torch.distributed.get_world_size(group=group))
    rank = int(torch.distributed.get_rank(group=group))
    hidden = layout['hidden']
    npu_device = torch.device('npu', device)
    error = None
    try:
        if runtime.process._BUFFER is not None or runtime.process._INIT_ATTEMPTED or runtime.process._FINALIZED:
            raise RuntimeError('synchronous MoonEP already owns or attempted the process transport')
        if type(_strict_zero_copy) is not bool:  # pylint: disable=unidiomatic-typecheck
            raise ValueError('activation zero-copy must be a bool')
        require_native_allocator()
        transport = runtime.process.moonep_transport_options(args)
        # The shared manager already returns the Attention TP/SP-local capacity.
        token_capacity = managers[0].token_capacity(args)
        capacity = static_resource_capacity(layout, token_capacity, activation_zero_copy=_strict_zero_copy)
        compute_backend = compute.prepare_backend()
        npu_patch, Buffer = runtime._load_npu_provider()
        resource_manifest = runtime._build_resource_manifest(
            managers,
            rank_count=rank_count,
            projection_shapes=layout['projection_shapes'],
            token_capacity=token_capacity,
            transport_options=transport,
        )
        # Reject peers running the older release protocol before SHMEM setup.
        resource_manifest['fb_async_release'] = True
        from npu_patch import buffer_c

        if buffer_c.symmetric_descriptors():
            raise RuntimeError('foreign VMM registrations precede MoonEP FB setup')
        runtime.process._uninitialized_runtime(npu_patch)
        resource_manifest['fb_banks'] = capacity.manifest(granularity=int(buffer_c.acl_vmm_granularity(device)))
    except Exception as exc:
        error = exc
    ready = torch.tensor([0 if error else 1], dtype=torch.int32, device=npu_device)
    torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN, group=group)
    if int(ready.item()) != 1:
        raise RuntimeError(
            'MoonEP FB setup rejected before Buffer allocation: '
            f'{error or "another EP rank rejected its resources or provider"}'
        ) from error
    # Agree on the layout, options and FB release protocol before Buffer creation.
    digest = runtime._validate_manifest_across_group(
        resource_manifest, group=group, device=device, rank_count=rank_count
    )
    _SESSION = _create_session(
        buffer=None,
        group=group,
        device=device,
        rank=rank,
        resources=resources,
        capacity=capacity,
        strict_zero_copy=_strict_zero_copy,
    )
    current = _SESSION
    current.update(resource_digest=digest, compute_backend=compute_backend)
    _INIT_ATTEMPTED = True
    backend_error = None
    try:
        # Root the ordinary Python Buffer before __init__: an exception may
        # otherwise leave no returned instance holding its partial resources.
        buffer = Buffer.__new__(Buffer)
        current['buffer'] = buffer
        Buffer.__init__(  # pylint: disable=unnecessary-dunder-call
            buffer,
            S=token_capacity,
            H=hidden,
            K=layout['topk'],
            E=layout['global_experts'],
            num_ep_ranks=rank_count,
            B=layout['local_experts'],
            group=group,
            explicitly_destroy=True,
            use_udma=False,
            planning_use_udma=False,
            **transport,
            num_sms=None,
            barrier_mode='aiv',
        )
        # Fail before SHMEM if the provider silently drops an FB requirement.
        ctx = buffer._ctx
        runtime.process.validate_transport_settings(buffer, transport)
        if ctx.get('barrier_mode') != 'aiv':
            raise RuntimeError('MoonEP FB Buffer did not apply barrier_mode=aiv')
    except BaseException as exc:
        poison_session(exc)
        if not isinstance(exc, Exception):
            raise
        backend_error = exc
    ready = torch.tensor([0 if backend_error else 1], dtype=torch.int32, device=npu_device)
    torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN, group=group)
    if int(ready.item()) != 1:
        raise RuntimeError(
            'MoonEP FB Buffer settings rejected before SHMEM initialization: '
            f'{backend_error or "another EP rank rejected its effective Buffer settings"}'
        ) from backend_error
    error = None
    try:
        _allocate_banks(current)
    except Exception as exc:
        poison_session(exc)
        error = exc
    ready = torch.tensor([0 if error else 1], dtype=torch.int32, device=npu_device)
    torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN, group=group)
    if int(ready.item()) != 1:
        raise RuntimeError(
            f'MoonEP FB banks rejected before SHMEM initialization: {error or "another EP rank rejected its banks"}'
        ) from error
    try:
        npu_patch.ShmemRuntime.init_with_buffer(group=group, enable_udma=any(transport.values()))
        binding_error = None
        try:
            buffer._ensure_shmem_views()
            _bind_banks(current)
        except Exception as exc:
            poison_session(exc)
            binding_error = exc
        ready = torch.tensor([0 if binding_error else 1], dtype=torch.int32, device=npu_device)
        torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN, group=group)
        if int(ready.item()) != 1:
            raise RuntimeError(
                'MoonEP FB storage binding failed after SHMEM initialization: '
                f'{binding_error or "another EP rank rejected its storage bindings"}'
            ) from binding_error
        init_stream = torch.npu.current_stream()
        init_stream.wait_event(buffer.comm_stream.record_event())
        current['resource_ready'] = init_stream.record_event()
    except BaseException as exc:
        poison_session(exc)
        raise
    return buffer


def _bind_banks(session):
    """Register physical storage once, including Z2's permanent Z3 alias."""
    from .plan_types import BankKey

    buffer, sources = session['buffer'], session['native_sources']
    capacity = session['resource_capacity']
    for bank_key, source in sources.items():
        if bank_key.role in ('Z1', 'Z3', 'Z4', 'R1'):
            session['comm_buffers'][bank_key] = buffer.prepare_comm_buffers(
                source, sources[BankKey(bank_key.role + '_route', bank_key.index)]
            )
    for role, physical_role in capacity.aliases.items():
        for index in range(capacity.pools[role].count):
            session['comm_buffers'][BankKey(role, index)] = session['comm_buffers'][BankKey(physical_role, index)]
    for name, (manager, _) in session['layer_resources'].items():
        if manager is None:
            continue
        experts = manager.virtual_experts
        compute.bind_experts(session, experts)
        for key, source in sources.items():
            if key.role.endswith(('_weight', '_grad')):
                projection = key.role.split('_')[0]
                refs = (
                    experts.weight_refs(projection)
                    if key.role.endswith('_weight')
                    else experts.grad_targets(projection)
                )
                session['projection_bindings'][name, key.role, key.index] = buffer.prepare_expert_binding(refs, source)


def prepare_step_plan(
    *,
    num_microbatches,
    tokens,
    forward_only,
    consumer_stream,
    seq_length,
    micro_batch_size,
    eval_group_size=None,
    _entry_error=None,
):
    """Cache the admitted step signature and coordinate plan reuse across ranks."""
    import torch

    signature = (num_microbatches, seq_length, micro_batch_size, forward_only, eval_group_size)
    peers = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(peers, (signature, None if _entry_error is None else str(_entry_error)))
    if any(peer[1] is not None for peer in peers) or len({peer[0] for peer in peers}) != 1:
        raise RuntimeError(f'MoonEP normal-entry preflight rejected before native submit: {peers}') from _entry_error
    if _SESSION is None:
        return None
    current = get_session()
    error, step_plan = None, None
    try:
        if current.get('plan_signature') == signature:
            step_plan = advance_step_plan(current['step_plan'])
        else:
            step_plan = compile_step_plan(
                current['resource_layout'],
                num_microbatches=num_microbatches,
                tokens=tokens,
                step_id=current['next_step_id'],
                forward_only=forward_only,
                pipeline=current['resource_layout']['pipeline'],
                eval_group_size=eval_group_size,
            )
    except Exception as exc:
        error = exc
    _bind_step_plan(step_plan, consumer_stream, error=error)
    current['plan_signature'] = signature
    return current


def _bind_step_plan(step_plan, consumer_stream, *, error=None):
    """Coordinate admission before changing the active plan or stream binding."""
    import torch
    from .capacity import admit_plan_capacity, manifest_digest

    current = get_session()
    digest = None
    try:
        if error is not None:
            raise error
        if current.get('execution_active', False) or current.get('active_forward', False):
            raise RuntimeError('finish the current execution before changing plans')
        if current['step_plan'] is not None and step_plan['keys'][0].step_id != current['next_step_id']:
            raise ValueError('plan generation differs from the next session generation')
        if step_plan['input_shape'][0] != int(current['buffer']._require_ctx()['S']):
            raise ValueError('MoonEP plan must match initialized token capacity')
        if torch.npu.current_device() != current['device']:
            raise ValueError('MoonEP device changed after resource setup')
        # The normal entry supplies current_stream(); compare native handles once.
        if current['q1'] is not None and (consumer_stream.device, consumer_stream.npu_stream) != (
            current['q1'].device,
            current['q1'].npu_stream,
        ):
            raise ValueError('MoonEP requires one fixed Q1 stream')
        needed = admit_plan_capacity(
            step_plan['capacity'], current['resource_capacity'], activation_zero_copy=current['strict_zero_copy']
        )
        step_plan = MappingProxyType(
            dict(
                step_plan,
                capacity=needed,
                strict_zero_copy=current['strict_zero_copy'],
                ordinal_base=current['next_ordinal'],
            )
        )
        digest = manifest_digest(
            {
                'resources': current['resource_digest'],
                'epoch': current['next_step_id'],
                'ordinal_base': current['next_ordinal'],
                'input_shape': step_plan['input_shape'],
                'microbatch_ids': tuple(key.as_tuple() for key in step_plan['keys']),
                'backward': tuple(key.as_tuple() for key in step_plan['backward_keys']),
                'q0_steps': tuple(
                    (action, kind.value, generation) for action, kind, generation in step_plan['q0_steps']
                ),
                'cycles': tuple(
                    tuple(None if key is None else key.as_tuple() for key in cycle)
                    for cycle in step_plan.get('cycles', ())
                ),
                'banks': step_plan['banks'],
                'backward_banks': tuple((key.as_tuple(), value) for key, value in step_plan['backward_banks'].items()),
            }
        )
    except Exception as exc:
        error = exc
    peers = [None] * torch.distributed.get_world_size(current['group'])
    try:
        torch.distributed.all_gather_object(
            peers, (digest, None if error is None else str(error)), group=current['group']
        )
    except BaseException as exc:
        poison_session(exc)
        raise
    if any(peer[1] is not None for peer in peers) or len({peer[0] for peer in peers}) != 1:
        raise RuntimeError(f'plan admission rejected before native submit: {peers}') from error
    try:
        consumer_stream.wait_event(current['resource_ready'])
        current.update(
            step_plan=step_plan,
            digest=digest,
            q1=consumer_stream,
            forward_completed=0,
            backward_completed=0,
            plan_signature=None,
            next_step_id=step_plan['keys'][0].step_id + 1,
        )
    except BaseException as exc:
        poison_session(exc)
        raise
    return step_plan, digest


def _training_blocks(block):
    return tuple(block) if isinstance(block, (tuple, list)) else (block,)


def _validate_training_closure(session, block=None):
    from ...moonep.virtual_expert_load_balancer import _VirtualExperts

    compute.check_idle(session)
    if session.get('pending_forward_releases'):
        from .overlap_funcs.fwd import reap_forward_releases

        reap_forward_releases(session, drain=True)
    if block is None:
        block = session.get('training', {}).get('block', ())
    step_plan = session['step_plan']
    unfinished = step_plan is not None and (
        session['forward_completed'] != len(step_plan['keys'])
        or session.get('backward_completed', 0) != len(step_plan['backward_keys'])
        or session['next_ordinal'] != step_plan.get('ordinal_base', 0) + len(step_plan['q0_steps'])
    )
    if (
        runtime.process._FATAL_ERROR is not None  # pylint: disable=too-many-boolean-expressions
        or unfinished
        or session.get('active_forward', False)
        or session.get('dense_graphs')
        or any(
            getattr(chunk, 'fwd_layer_graphs', None) is not None or getattr(chunk, 'pp_comm_output', None) is not None
            for chunk in _training_blocks(block)
        )
        or session['bank_owners']
        or session['outstanding_operations']
        or _VirtualExperts.active_exact_plan_count
        or session.get('pending_bank_releases')
        or session.get('z2_write_waits')
    ):
        raise RuntimeError('training step still has incomplete graphs, events, bank uses or gradient work')


def begin_moonep_step(*, forward_only):
    """Start an admitted plan; preparing or advancing it belongs to prepare_step_plan."""
    session = get_session()
    if session['execution_active']:
        raise RuntimeError('MoonEP execution already active')
    step_plan = session['step_plan']
    if step_plan is None or session['forward_completed'] != 0:
        raise RuntimeError('prepare a new MoonEP plan before beginning the step')
    if bool(step_plan['backward_keys']) == forward_only:
        raise ValueError('MoonEP step mode differs from the admitted plan')
    session['execution_active'] = True


def complete_moonep_step():
    """Check closure and end execution; begin already admitted the step mode."""
    session = get_session(require_active=True)
    _validate_training_closure(session)
    session['execution_active'] = False


def _clear_session(buffer):
    """Forget resources whose closure was checked before transport teardown."""
    global _SESSION
    session = get_session()
    if session['buffer'] is not buffer or not getattr(buffer, 'destroyed', False) or session.get('native_sources'):
        raise RuntimeError('MoonEP forward session still has live native work or bank storage')
    _SESSION = None


def strict_zero_copy_enabled() -> bool:
    session = get_session()
    return bool(session.get('strict_zero_copy', (session.get('step_plan') or {}).get('strict_zero_copy', False)))


def activation_edge(edge, tensor, *, owner=None, generation=None, record=None):
    if edge not in ('Z1', 'Z2', 'Z3', 'Z4', 'R1'):
        raise ValueError(f"unknown MoonEP activation edge: {edge}")
    if strict_zero_copy_enabled():
        from .moonep_native import validate_activation_alias

        return validate_activation_alias(edge, tensor, owner=owner, generation=generation, record=record)
    return None


def checkpoint_drain():
    """Drain initialized-only resources or the completed last train/eval plan."""
    if _SESSION is None:
        return
    session = get_session()
    training = session.get('training')
    if session['execution_active']:
        raise RuntimeError('checkpoint save refused during an unfinished training step')
    _validate_training_closure(session, training['block'] if training is not None else ())
    try:
        if session.get('resource_ready') is not None:
            session['resource_ready'].synchronize()
        if session.get('q1') is not None:
            session['q1'].record_event().synchronize()
    except BaseException as exc:
        poison_session(exc)
        raise


def _release_bank_storage(buffer):
    from npu_patch import ShmemRuntime

    session = get_session()
    if session['buffer'] is not buffer or ShmemRuntime.is_initialized() or not buffer.destroyed:
        raise RuntimeError('finalize SHMEM and destroy the session Buffer before freeing banks')
    sources = session['native_sources']
    try:
        for source in reversed(tuple(sources.values())):
            source._vmm_allocation.destroy()
        sources.clear()
        _clear_session(buffer)
        session['wgrad_scratch'] = None
    except BaseException as error:
        # Direct callers must obey the same fail-stop rule as process teardown.
        runtime.fail_stop(error, session, buffer, sources)
        raise


def close_session():
    """Close only FB-owned transport, keeping all roots on uncertain completion."""
    if runtime.process._FATAL_ERROR is not None:
        raise RuntimeError('MoonEP training failed; backing remains quarantined, terminate the worker')
    if _SESSION is None:
        return
    from npu_patch import ShmemRuntime
    import torch

    session = get_session()
    checkpoint_drain()
    buffer = session['buffer']
    try:
        torch.npu.synchronize()
        ShmemRuntime.finalize()
        buffer.destroy()
        _release_bank_storage(buffer)
    except BaseException as exc:
        runtime.fail_stop(exc, session, buffer, session['native_sources'])
        raise
