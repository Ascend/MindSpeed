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

"""Core CPU contracts: configuration, routing, lifecycle and safe teardown.

Native/provider communication is outside these unit tests.
"""
from types import SimpleNamespace, ModuleType
import sys
import weakref
import pytest
import torch
from mindspeed.core.transformer.moe.moonep import moonep_runtime as runtime
from mindspeed.core.transformer.moe.moonep.moonep_contract import moonep_enabled, validate_moonep_args
from mindspeed.core.transformer.moe.moonep.virtual_expert_load_balancer import (
    _VirtualExperts, VirtualExpertPlan, build_physical_counts, _fixed_shape_dense_routes)


@pytest.fixture(autouse=True)
def cpu_tensors():
    with torch.device('cpu'):
        yield


def _args(**overrides):
    values = {
        "moe_token_dispatcher_type": "flex",
        "moe_flex_dispatcher_backend": "moonep",
        "expert_model_parallel_size": 2,
        "expert_tensor_parallel_size": 1,
        "num_moe_experts": 4,
        "bf16": True,
        "fp16": False,
        "use_distributed_optimizer": True,
        "moe_grouped_gemm": True,
        "moe_single_grouped_weight": False,
        "add_bias_linear": False,
        "gemm_gradient_accumulation_fusion": True,
        "moe_shared_expert_overlap": False,
        "overlap_moe_expert_parallel_comm": False,
        "moe_fb_overlap": False,
        "moe_enable_fb_overlap": False,
        "moe_zero_memory": "disable",
        "use_cuda_graphs": False,
        "fp8": False,
        "fp4": False,
        "moe_permute_fusion": False,
        "moe_token_dispatcher_fused_permute": False,
        "use_fused_moe_token_permute_and_unpermute": False,
        "recompute_granularity": None,
        "recompute_method": "uniform",
        "recompute_num_layers": 1,
        "recompute_modules": None,
        "moe_enable_moonep": False,
        "use_te_activation": False,
        "gated_linear_unit": True,
        "moe_mlp_glu_interleave_size": None,
        "activation_func_clamp_value": None,
        "glu_linear_offset": 0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _plan(cookie=None):
    return VirtualExpertPlan(
        provider_plan=object(),
        group_counts_2l=object(),
        manager_cookie=object() if cookie is None else cookie,
        dispatch_backward_expected=True,
        expert_backward_expected=True,
    )


def test_default_profile_is_valid_and_selective_moe_recompute_is_rejected():
    args = _args()
    assert moonep_enabled(args)
    validate_moonep_args(args)
    validate_moonep_args(_args(recompute_granularity="full"))
    with pytest.raises(ValueError, match="selective moe_act"):
        validate_moonep_args(_args(recompute_modules=("moe_act",)))


@pytest.mark.parametrize("method", ["uniform", "block"])
@pytest.mark.parametrize("layers", [1, 2, 3])
@pytest.mark.parametrize("tp,sp", [(1, False), (1, True), (2, True), (4, True)])
def test_full_recompute_admits_supported_attention_tp(method, layers, tp, sp):
    validate_moonep_args(_args(recompute_granularity="full", recompute_method=method,
                              recompute_num_layers=layers, tensor_model_parallel_size=tp,
                              sequence_parallel=sp, pipeline_model_parallel_size=1,
                              context_parallel_size=1))


@pytest.mark.parametrize("override,message", [
    ({"recompute_granularity": "selective"}, "only full"),
    ({"recompute_granularity": "unknown"}, "only full"),
    ({"recompute_method": None}, "uniform or block"),
    ({"recompute_method": "unknown"}, "uniform or block"),
    ({"recompute_num_layers": None}, "positive integer"),
    ({"recompute_num_layers": 0}, "positive integer"),
    ({"recompute_num_layers": -1}, "positive integer"),
    ({"recompute_num_layers": True}, "positive integer"),
    ({"recompute_num_layers": 1.5}, "positive integer"),
])
def test_full_recompute_rejects_unadapted_combinations(override, message):
    args = _args(recompute_granularity="full")
    vars(args).update(override)
    with pytest.raises(ValueError, match=message):
        validate_moonep_args(args)
    args.moe_token_dispatcher_type = "alltoall"
    validate_moonep_args(args)


@pytest.mark.parametrize("method", ["uniform", "block"])
@pytest.mark.parametrize("override", [
    {"pipeline_model_parallel_size": 2},
    {"pipeline_model_parallel_size": 4},
    {"context_parallel_size": 2},
    {"context_parallel_size": 4},
    {"pipeline_model_parallel_size": 2, "virtual_pipeline_model_parallel_size": 2},
    {"pipeline_model_parallel_size": 2, "context_parallel_size": 2},
    {"distribute_saved_activations": True},
    {"num_microbatches_with_partial_activation_checkpoints": 0},
    {"num_microbatches_with_partial_activation_checkpoints": 1},
])
def test_full_recompute_preserves_core_topology_and_checkpoint_options(method, override):
    # Admission only: Core validates the actual topology and option combinations.
    args = _args(recompute_granularity="full", recompute_method=method)
    vars(args).update(override)
    validate_moonep_args(args)


def test_input_probability_scaling_is_rejected_only_for_moonep():
    with pytest.raises(ValueError, match="moe_apply_probs_on_input"):
        validate_moonep_args(_args(moe_apply_probs_on_input=True, moe_router_topk=1))
    validate_moonep_args(_args(moe_apply_probs_on_input=False, moe_router_topk=1))
    validate_moonep_args(_args(
        moe_token_dispatcher_type="alltoall", moe_apply_probs_on_input=True,
        moe_router_topk=1,
    ))


def test_two_live_exact_plans_retire_in_reverse_order():
    first, second = _plan(), _plan()
    _VirtualExperts.admit(first)
    _VirtualExperts.admit(second)
    _VirtualExperts.retire(second)
    _VirtualExperts.retire(first)
    assert _VirtualExperts.active_exact_plan_count == 0


def test_duplicate_admit_and_retire_fail_closed():
    plan = _plan()
    _VirtualExperts.admit(plan)
    with pytest.raises(RuntimeError, match="admitted more than once"):
        _VirtualExperts.admit(plan)
    _VirtualExperts.retire(plan)
    with pytest.raises(RuntimeError, match="retired more than once"):
        _VirtualExperts.retire(plan)


def test_physical_counts_assign_zero_carrier_suffix_with_scalar_validation():
    global_counts = torch.zeros(35, dtype=torch.int32)
    global_counts[14:21] = torch.tensor(
        [11, 33, 42, 69, 33, 33, 50]
    )
    cu_seqlens = torch.cumsum(global_counts, dim=0, dtype=torch.int32)
    counts = build_physical_counts(
        cu_seqlens,
        rank=2,
        local_experts=7,
        global_experts=28,
        slots=7,
        carrier_rows=310,
    )
    assert counts.tolist() == [11, 33, 42, 69, 33, 33, 50, 0, 0, 0, 0, 0, 0, 39]
    assert int(counts.sum()) == 310


@pytest.mark.parametrize('cu', [[2, 1, 1, 1, 1, 1], [1, 1, 2, 2, 2, 3], [2, 2, 2, 2, 2, 8]])
def test_nonmonotone_foreign_or_overflow_counts_are_rejected(cu):
    with pytest.raises(ValueError, match='nonmonotone/foreign/overflow'):
        build_physical_counts(torch.tensor(cu, dtype=torch.int32), rank=0,
            local_experts=2, global_experts=4, slots=2, carrier_rows=6)


@pytest.fixture
def runtime_context(monkeypatch):
    """Real runtime completion with CPU stream oracles; forbid error collectives."""
    import torch.distributed as dist

    events = []
    stream = SimpleNamespace(npu_stream=7, synchronize=lambda: events.append('sync'))
    buffer = SimpleNamespace(
        _ctx={'group': object(), 'device': 0, '_mindspeed_stream': 7},
        barrier_on_stream=lambda stream: events.append('fence'))
    control = SimpleNamespace(buffer=buffer, stream=stream, events=events)
    monkeypatch.setattr(runtime, '_BUFFER', buffer)
    monkeypatch.setattr(runtime, '_FATAL_ERROR', None)
    monkeypatch.setattr(runtime, '_QUARANTINE', [])
    monkeypatch.setattr(runtime, '_GMM_BACKEND', SimpleNamespace(
        moonep_standard_stream_handle=lambda drain: 7, moonep_standard_abort_submissions=lambda: None,
        moonep_standard_take_workspace_tensors=lambda: ()))
    monkeypatch.setattr(runtime, '_PENDING_COMPLETIONS', type(runtime._PENDING_COMPLETIONS)())
    monkeypatch.setattr(torch, 'npu', SimpleNamespace(
        current_stream=lambda: stream, current_device=lambda: 0), raising=False)
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_rank', lambda group=None: 0)
    def forbidden(*args, **kwargs):
        pytest.fail('runtime attempted an error collective or dedicated process group')
    for name in ('all_reduce', 'new_group', 'destroy_process_group'):
        monkeypatch.setattr(dist, name, forbidden)
    return control


def test_runtime_native_failure_retains_original_buffer(runtime_context):
    control = runtime_context
    error = RuntimeError('native completion failed')
    def barrier(stream): raise error
    control.buffer.barrier_on_stream = barrier
    with pytest.raises(RuntimeError) as caught:
        runtime._drain_peer_work()
    assert caught.value is error and runtime._FATAL_ERROR is error
    assert control.events == ['sync']
    assert any(control.buffer is item for _, roots in runtime._QUARANTINE for item in roots)


def test_runtime_failure_metadata_error_keeps_original_failure(runtime_context):
    original = RuntimeError('native completion failed')
    metadata_error = RuntimeError('failure metadata unavailable')
    anchor = object()

    def annotate(*args):
        raise metadata_error

    runtime_context.buffer._ctx = SimpleNamespace(setdefault=annotate)
    runtime.fail_stop(original, anchor)

    assert runtime._FATAL_ERROR is original
    assert runtime._QUARANTINE == [(original, (anchor,)), (metadata_error, (runtime_context.buffer,))]


@pytest.mark.parametrize('raw_stream', [7, 8])
def test_publication_flushes_host_work_without_device_wait(runtime_context, raw_stream):
    events = runtime_context.events

    def stream_handle(drain):
        assert drain is True
        events.append('flush')
        return raw_stream

    runtime._GMM_BACKEND.moonep_standard_stream_handle = stream_handle
    if raw_stream == 7:
        runtime.publish_on_stream()
        assert events == ['flush', 'fence']
    else:
        with pytest.raises(RuntimeError, match='prepared caller stream'):
            runtime.publish_on_stream()
        assert events == ['flush']


@pytest.mark.parametrize("missing", ["stream_handle", "abort_submissions", "take_workspace_tensors", None])
def test_submission_requires_matching_native_binding(monkeypatch, missing):
    binding = SimpleNamespace(**{'moonep_standard_' + name: lambda: None
        for name in ('stream_handle', 'abort_submissions', 'take_workspace_tensors') if name != missing})
    module = ModuleType('mindspeed.ops.moonep_gmm')
    module._standard_binding = lambda: binding
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(runtime, '_GMM_BACKEND', None)
    if missing:
        with pytest.raises(RuntimeError, match="rebuilt standard GMM binding with workspace tensors"):
            runtime._prepare_gmm_backend()
        assert runtime._GMM_BACKEND is None
    else:
        runtime._prepare_gmm_backend()
        assert runtime._GMM_BACKEND is binding


def test_workspace_follows_existing_completion_event(runtime_context):
    workspace = torch.empty(16, dtype=torch.uint8)
    workspace_ref = weakref.ref(workspace)
    native_workspaces = [workspace]
    event = SimpleNamespace(ready=False, recorded=False)

    def record(stream):
        assert stream is runtime_context.stream
        event.recorded = True

    def query():
        assert event.recorded
        return event.ready

    event.record = record
    event.query = query
    torch.npu.Event = lambda: event
    runtime._GMM_BACKEND.moonep_standard_take_workspace_tensors = lambda: (native_workspaces.pop(),)

    pin = object()
    runtime.record_completion(pin)
    assert runtime._PENDING_COMPLETIONS[0] == (event, (pin, workspace))
    del workspace

    runtime._reap_completions()
    assert workspace_ref() is not None
    event.ready = True
    runtime._reap_completions()
    assert workspace_ref() is None
    assert not runtime._PENDING_COMPLETIONS and not runtime_context.events


def test_workspace_is_retained_when_event_record_fails(runtime_context):
    error = RuntimeError("event record failed")
    workspace = object()

    def record(stream):
        raise error

    torch.npu.Event = lambda: SimpleNamespace(record=record)
    runtime._GMM_BACKEND.moonep_standard_take_workspace_tensors = lambda: (workspace,)

    with pytest.raises(RuntimeError) as caught:
        runtime.record_completion()
    assert caught.value is error and runtime._FATAL_ERROR is error
    assert runtime._PENDING_COMPLETIONS[0][1] == (workspace,)
    assert runtime._QUARANTINE == [(error, ((), (workspace,)))]


@pytest.mark.parametrize('active_plan', [False, True])
def test_checkpoint_drains_completed_work_and_rejects_active_plans(runtime_context, monkeypatch, active_plan):
    control = runtime_context
    monkeypatch.setattr(_VirtualExperts, 'active_exact_plan_count', int(active_plan))
    if active_plan:
        with pytest.raises(RuntimeError, match='exact Autograd plans'):
            runtime.checkpoint_drain()
        assert control.events == []
    else:
        runtime.checkpoint_drain()
        assert control.events == ['sync', 'fence', 'sync']


@pytest.mark.parametrize("ready_after_drain", [False, True])
def test_checkpoint_reaps_event_owners_only_after_device_drain(runtime_context, monkeypatch, ready_after_drain):
    events = runtime_context.events
    monkeypatch.setattr(_VirtualExperts, 'active_exact_plan_count', 0)

    def query():
        assert events == ['sync', 'fence', 'sync']
        return ready_after_drain

    record = (SimpleNamespace(query=query), (object(),))
    pending = type(runtime._PENDING_COMPLETIONS)([record])
    monkeypatch.setattr(runtime, '_PENDING_COMPLETIONS', pending)
    if ready_after_drain:
        runtime.checkpoint_drain()
        assert not pending
    else:
        with pytest.raises(RuntimeError, match="pending after the device drain") as caught:
            runtime.checkpoint_drain()
        assert pending[0] is record and runtime._FATAL_ERROR is caught.value


def test_close_completes_before_destroying_owned_resources(runtime_context, monkeypatch):
    import torch.distributed as dist
    control = runtime_context
    provider = ModuleType('npu_patch')
    provider.ShmemRuntime = SimpleNamespace(finalize=lambda: control.events.append('finalize'))
    monkeypatch.setitem(sys.modules, 'npu_patch', provider)
    monkeypatch.setattr(_VirtualExperts, 'active_exact_plan_count', 0)
    monkeypatch.setattr(_VirtualExperts, 'destroy_shared', lambda: control.events.append('destroy-shared'))
    monkeypatch.setattr(runtime, '_FINALIZED', False)
    monkeypatch.setattr(runtime, '_STRICT_ZERO_COPY', False)
    monkeypatch.setattr(runtime, '_MANAGERS', [])
    monkeypatch.setattr(torch.npu, 'synchronize', lambda: control.events.append('device-sync'), raising=False)

    def destroy_buffer():
        control.events.append('destroy-buffer')
        control.buffer._ctx.clear()

    control.buffer.destroy = destroy_buffer
    runtime.close_moonep()
    assert control.events[-3:] == ['finalize', 'destroy-buffer', 'destroy-shared']
    assert control.events.index('finalize') > max(i for i, event in enumerate(control.events) if event == 'sync')
    assert runtime._FINALIZED and runtime._BUFFER is None and runtime._GMM_BACKEND is None


@pytest.mark.parametrize('override', [dict(bf16=False), dict(expert_tensor_parallel_size=2),
    dict(moe_fb_overlap=True), dict(moe_shared_expert_overlap=True), dict(add_bias_linear=True)])
def test_unsupported_configuration(override):
    with pytest.raises(ValueError):validate_moonep_args(_args(**override))


@pytest.mark.parametrize('zero_copy', [False, True])
def test_storage_modes_are_supported(zero_copy):
    validate_moonep_args(_args(moonep_activation_zero_copy=zero_copy))


@pytest.mark.parametrize('field,value', [
    (None, None),
    ('barrier_mode', 'aiv'),
    ('rank_count', 4),
    ('local_experts', 2),
    ('global_experts', 4),
    ('router_topk', 2),
    ('token_capacity', 8),
    ('projection_shapes', [[8, 2], [2, 4]]),
    ('manager_count', 2),
    *[('transport', {name + '_use_udma': name == operation
                     for name in ('dispatch', 'combine', 'prefetch', 'grad_reduce')})
      for operation in ('dispatch', 'combine', 'prefetch', 'grad_reduce')],
])
def test_manifest_peer_configuration_agreement(monkeypatch, field, value):
    """Exercise production digest comparison with CPU tensors and a peer fixture."""
    import hashlib
    import json

    manifest = runtime._manifest(
        [SimpleNamespace(num_local_experts=1, num_experts=2, router_topk=1)],
        rank_count=2, projection_shapes=((4, 2), (2, 2)), token_capacity=4,
        barrier_mode='mixed',
    )
    peer = dict(manifest)
    if field is not None:
        peer[field] = value
    payload = json.dumps(peer, sort_keys=True, separators=(',', ':')).encode()
    peer_digest = hashlib.sha256(payload).digest()
    group = object()
    calls = []

    def gather(outputs, local, *, group):
        calls.append(group)
        outputs[0].copy_(local)
        outputs[1].copy_(torch.tensor(list(peer_digest), dtype=torch.uint8))

    host_torch = SimpleNamespace(
        uint8=torch.uint8,
        tensor=lambda data, *, dtype, device: torch.tensor(data, dtype=dtype),
        device=lambda *args: 'cpu',
        empty_like=torch.empty_like,
        distributed=SimpleNamespace(all_gather=gather),
    )
    with monkeypatch.context() as host:
        host.setitem(sys.modules, 'torch', host_torch)
        if field is None:
            runtime._validate_manifest_across_group(
                manifest, group=group, device=0, rank_count=2,
            )
        else:
            with pytest.raises(RuntimeError, match='layout manifest differs'):
                runtime._validate_manifest_across_group(
                    manifest, group=group, device=0, rank_count=2,
                )
    assert calls == [group]


def test_fixed_shape_topk_values_and_probability_gradients():
    mask=torch.tensor([[False,True,True],[True,False,True]])
    p=torch.randn(2,3,dtype=torch.float32,requires_grad=True)
    ids,probs,invalid=_fixed_shape_dense_routes(mask,p,2)
    assert ids.tolist()==[[1,2],[0,2]] and not invalid.item()
    probs.sum().backward()
    torch.testing.assert_close(p.grad,mask.float(),rtol=0,atol=0)


@pytest.mark.parametrize('selected', [0, 1, 2, 3])
def test_dense_route_cardinality_bit_and_bounded_ids(selected):
    mask = torch.tensor([[True, False, True, False], [False, False, False, False]])
    mask[1, :selected] = True
    probs = torch.arange(8, dtype=torch.float32).view(2, 4) / 8
    ids, gathered, invalid = _fixed_shape_dense_routes(mask, probs, 2)
    assert ids.shape == gathered.shape == (2, 2)
    assert ids.dtype == torch.int32 and ids.is_contiguous() and gathered.is_contiguous()
    assert bool(((ids >= 0) & (ids < 4)).all())
    assert bool((ids[:, 0] != ids[:, 1]).all())
    assert invalid.dtype == torch.bool and invalid.ndim == 0
    assert invalid.item() is (selected != 2)
    torch.testing.assert_close(gathered, probs.gather(1, ids.long()), rtol=0, atol=0)
    # Counts are otherwise valid: failure must come from the route bit.
    cu = torch.tensor([2, 2, 4], dtype=torch.int32)
    kwargs = dict(rank=0, local_experts=1, global_experts=2, slots=1,
                  carrier_rows=4, route_invalid=invalid)
    if selected == 2:
        assert build_physical_counts(cu, **kwargs).tolist() == [2, 2]
    else:
        with pytest.raises(ValueError, match='invalid dense Top-K routing'):
            build_physical_counts(cu, **kwargs)


@pytest.mark.parametrize('fault', ['zero_k', 'large_k', 'bool_k', 'mask_dtype', 'prob_dtype', 'shape', 'device'])
def test_dense_route_metadata_is_rejected(fault):
    mask = torch.tensor([[True, False, True]])
    probs = torch.ones(1, 3, dtype=torch.float32)
    topk = 2
    if fault == 'zero_k': topk = 0
    elif fault == 'large_k': topk = 4
    elif fault == 'bool_k': topk = True
    elif fault == 'mask_dtype': mask = mask.int()
    elif fault == 'prob_dtype': probs = probs.double()
    elif fault == 'shape': probs = probs[:, :2]
    elif fault == 'device': probs = torch.ones(1, 3, dtype=torch.float32, device='meta')
    with pytest.raises((TypeError, ValueError), match='route|probability'):
        _fixed_shape_dense_routes(mask, probs, topk)
