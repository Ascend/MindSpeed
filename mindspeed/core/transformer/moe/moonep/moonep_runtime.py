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

"""Process coordination for synchronous Ascend MoonEP.

Projection ownership lives in ``_VirtualExperts`` and token transport
ownership lives in the one module-global provider ``Buffer``. This module is
deliberately not a second runtime owner and never registers exact Autograd plans.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
import os
import weakref

from .moonep_contract import moonep_transport_options, validate_moonep_args


_MANAGERS: list[weakref.ReferenceType] = []
_BUFFER = None
_PENDING_COMPLETIONS = deque()
_FATAL_ERROR = None
_INIT_ATTEMPTED = False
_FINALIZED = False
_QUARANTINE = []
_COPY_LEDGER = {edge: {"calls": 0, "bytes": 0} for edge in ("Z1", "Z2", "Z3", "Z4", "R1")}
_METADATA_COPY_LEDGER = {
    name: {"calls": 0, "bytes": 0} for name in ("autograd_saved_route_probs", "dispatch_backward_route_grad")
}
_SAVED_ACTIVATION_COPY_LEDGER = {
    "expert_input_z1": {"calls": 0, "bytes": 0},
}


def register_manager(manager) -> None:
    """Track a MoonEP manager weakly so setup can validate all local layers."""
    _MANAGERS.append(weakref.ref(manager))


def _live_managers():
    live = []
    for reference in _MANAGERS:
        manager = reference()
        if manager is not None:
            live.append(manager)
    return live


def _expert_hidden_size(manager, fc1_shape, fc2_shape) -> int:
    configured = getattr(manager.config, "moe_latent_size", None)
    if configured is None:
        configured = getattr(manager.config, "hidden_size", None)
    hidden = int(configured or 0)
    if hidden <= 0 or int(fc1_shape[1]) != hidden or int(fc2_shape[0]) != hidden:
        raise ValueError(
            "MoonEP canonical expert Parameters disagree with the routed hidden width: "
            f"configured={hidden}, FC1={tuple(fc1_shape)}, FC2={tuple(fc2_shape)}"
        )
    return hidden


def _barrier_mode():
    mode = os.environ.get("ASCEND_MOONEP_BARRIER_MODE", "mixed")
    if mode not in ("mixed", "aiv"):
        raise ValueError("ASCEND_MOONEP_BARRIER_MODE must be mixed or aiv")
    return mode


def _manifest(managers, *, rank_count, projection_shapes, token_capacity, barrier_mode=None, transport_options=None):
    first = managers[0]
    mode = _barrier_mode() if barrier_mode is None else barrier_mode
    if mode not in ("mixed", "aiv"):
        raise ValueError("MoonEP manifest barrier_mode must be mixed or aiv")
    return {
        "barrier_mode": mode,
        "transport": dict(moonep_transport_options(None) if transport_options is None else transport_options),
        "rank_count": int(rank_count),
        "local_experts": int(first.num_local_experts),
        "global_experts": int(first.num_experts),
        "router_topk": int(first.router_topk),
        "token_capacity": int(token_capacity),
        "projection_shapes": [list(shape) for shape in projection_shapes],
        "manager_count": len(managers),
    }


def validate_transport_settings(buffer, options):
    """Reject missing flags or a provider downgrade before SHMEM initialization."""
    expected = {"planning_use_udma": False, **options}
    actual = {name: buffer._ctx.get("_" + name) for name in expected}
    for name, value in expected.items():
        if actual[name] is not value:
            raise RuntimeError(f"MoonEP Buffer did not apply {name}={value}: effective={actual[name]}")
    import logging

    logging.getLogger(__name__).info("MoonEP transport requested=%s effective=%s", expected, actual)


def _initialization_device(index):
    import torch

    return torch.device("npu", index)


def _validate_manifest_across_group(manifest, *, group, device, rank_count):
    import torch

    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    raw = torch.tensor(list(bytes.fromhex(digest)), dtype=torch.uint8, device=_initialization_device(device))
    peers = [torch.empty_like(raw) for _ in range(rank_count)]
    torch.distributed.all_gather(peers, raw, group=group)
    if any(bytes(peer.cpu().tolist()).hex() != digest for peer in peers):
        raise RuntimeError("MoonEP address-free layout manifest differs across EP ranks")
    return digest


def ensure_admission() -> None:
    """Reject use after a native failure or before process resources are initialized."""
    if _FATAL_ERROR is not None:
        raise RuntimeError(f"MoonEP admission is closed after a native failure: {_FATAL_ERROR}")
    if _BUFFER is None:
        raise RuntimeError("MoonEP process resources are not initialized")


def fail_stop(error, *resources) -> None:
    """Latch the first native failure and keep resources alive for safe deferred teardown."""
    global _FATAL_ERROR
    if _FATAL_ERROR is None:
        _FATAL_ERROR = error
    # Strong roots survive Autograd unwinding and interpreter-level cycles.
    _QUARANTINE.append((error, resources))
    if _BUFFER is not None:
        try:
            _BUFFER._ctx.setdefault("_mindspeed_failure", (_FATAL_ERROR, _QUARANTINE))
        except Exception as annotation_error:
            # Keep the annotation failure available without masking the original error.
            _QUARANTINE.append((annotation_error, (_BUFFER,)))


def caller_stream(*, flush=False):
    """Check the prepared stream. Flush TorchNPU submissions only at native boundaries."""
    import torch

    ensure_admission()
    buffer = get_moonep_buffer()
    stream = torch.npu.current_stream()
    if stream is None or int(torch.npu.current_device()) != int(buffer._ctx['device']):
        raise RuntimeError("MoonEP requires the prepared device and caller stream")
    expected = buffer._ctx.get('_mindspeed_stream')
    if expected is None or stream.npu_stream != expected:
        raise RuntimeError("MoonEP requires the prepared caller stream")
    if flush:
        # Drain queued TorchNPU work before the provider consumes raw pointers.
        stream.synchronize()
    return stream


def publish_on_stream():
    """Publish peer-visible storage after queued Torch writes have been submitted."""
    stream = caller_stream(flush=True)
    get_moonep_buffer().barrier_on_stream(stream)


def _drain_peer_work():
    """Blocking drain for initialization, checkpoint and teardown."""
    buffer = get_moonep_buffer()
    try:
        stream = caller_stream()
        stream.synchronize()
        buffer.barrier_on_stream(stream)
        stream.synchronize()
    except Exception as exc:
        fail_stop(exc, buffer)
        raise


def record_completion(*pins):
    """Retain native operands through the last consumer on the prepared stream."""
    import torch

    try:
        stream = caller_stream()
        _reap_completions()
        event = torch.npu.Event()
        _PENDING_COMPLETIONS.append((event, pins))
        event.record(stream)
    except Exception as exc:
        fail_stop(exc, pins)
        raise


def _reap_completions(*, drained=False):
    # Every event is recorded in order on the same caller stream.
    try:
        while _PENDING_COMPLETIONS:
            if not _PENDING_COMPLETIONS[0][0].query():
                if drained:
                    raise RuntimeError("MoonEP completion is pending after the device drain")
                break
            _PENDING_COMPLETIONS.popleft()
    except Exception as exc:
        fail_stop(exc)
        raise


def end_experts_backward(plan, *pins):
    """Release saved expert inputs and either defer or record completion of a backward plan."""
    caller_stream(flush=True)
    # FC1 wgrad has submitted its last read of the saved Z1 input.
    plan.saved_input = None
    pins = (plan.backward_resources or ()) + pins
    if plan.dispatch_backward_expected:
        plan.backward_resources = pins
    else:
        record_completion(plan, *pins)
        plan.backward_resources = None


def validate_local(check):
    """Validate runtime metadata on this rank without distributed agreement."""
    ensure_admission()
    check()


def coordinated_validate(check, *, group=None):
    """Initialization-only error agreement using the existing process group."""
    import torch

    error = None
    try:
        check()
    except Exception as exc:
        error = exc
    if torch.distributed.is_initialized():
        bit = torch.tensor(
            [error is not None],
            dtype=torch.int32,
            device=_initialization_device(
                _BUFFER._ctx["device"] if _BUFFER is not None else torch.npu.current_device()
            ),
        )
        torch.distributed.all_reduce(
            bit, op=torch.distributed.ReduceOp.MAX, group=_BUFFER._ctx['group'] if _BUFFER is not None else group
        )
        if bit.item():
            if error is not None:
                raise error
            raise RuntimeError("MoonEP initialization failed on another rank")
    elif error is not None:
        raise error


def _uninitialized_runtime(provider):
    import ctypes

    if (
        provider.ShmemRuntime._runtime_library_record is not None
        or provider.ShmemRuntime._poisoned
        or provider.buffer_c._SHMEM_BACKING_LOCKED
    ):
        raise RuntimeError("foreign or finalized SHMEM initialization is not reusable")
    record = provider.runtime_audit.audit_loaded_shmem_library()
    no_load = getattr(os, "RTLD_NOLOAD", None)
    if no_load is None:
        raise RuntimeError("MoonEP needs RTLD_NOLOAD to inspect the loaded SHMEM library")
    library = ctypes.CDLL(record['realpath'], mode=ctypes.RTLD_LOCAL | no_load)
    status = library.aclshmemx_init_status
    status.argtypes, status.restype = [], ctypes.c_int
    if status() != 0 or provider.ShmemRuntime.is_initialized():
        raise RuntimeError("unknown or previously initialized SHMEM session")
    return record


def _registered_layout(buffer, virtual_experts, buffer_c):
    allocations = list(buffer._ctx['vmm_chunks'].items())
    allocations += [
        (f"workspace:{name}", op._ws_tensor._vmm_allocation)
        for name, op in buffer._ctx['kernels'].items()
        if op._ws_bytes
    ]
    allocations += [
        (f"{kind}:{name}", sources[name]._vmm_allocation)
        for name in ("fc1", "fc2")
        for kind, sources in (("weight", virtual_experts._weight_sources), ("grad", virtual_experts._grad_sources))
    ]
    expected = tuple((a.source_va, a.size, int(a.mem_handle or 0), a.fabric_handle_bytes) for _, a in allocations)
    actual = buffer_c.symmetric_descriptors()
    if actual != expected or len({a[0] for a in actual}) != len(actual):
        raise RuntimeError("SHMEM registry does not match complete ordered owned allocations")
    return [(role, int(a.size)) for role, a in allocations]


def get_moonep_buffer():
    """Return the initialized MoonEP buffer after admission checks."""
    ensure_admission()
    return _BUFFER


def activation_edge(edge, tensor) -> None:
    """Validate strict zero-copy aliasing or account for a logical activation copy."""
    if edge not in _COPY_LEDGER:
        raise ValueError(f"unknown MoonEP activation edge: {edge}")
    entry = _COPY_LEDGER[edge]
    entry["calls"] += 1
    entry["bytes"] += int(tensor.numel()) * int(tensor.element_size())


def record_route_grad_copy(tensor):
    """Count the logical route payload accepted by Buffer.combine."""
    if tensor is None:
        return
    entry = _METADATA_COPY_LEDGER["dispatch_backward_route_grad"]
    entry["calls"] += 1
    entry["bytes"] += int(tensor.numel()) * int(tensor.element_size())


def save_expert_input(tensor):
    """Hold the independent COPY dispatch result through FC1 backward."""
    return tensor.detach()


def copy_ledger():
    """Snapshot activation transport copy counters per edge."""
    return {edge: dict(entry) for edge, entry in _COPY_LEDGER.items()}


def metadata_copy_ledger():
    """Snapshot route metadata copy counters."""
    return {name: dict(entry) for name, entry in _METADATA_COPY_LEDGER.items()}


def saved_activation_copy_ledger():
    """Snapshot saved-activation copy counters."""
    return {name: dict(entry) for name, entry in _SAVED_ACTIVATION_COPY_LEDGER.items()}


def initialize_moonep():
    """Allocate the complete process manifest and perform one SHMEM init."""
    global _INIT_ATTEMPTED

    if _BUFFER is not None:
        ensure_admission()
        return _BUFFER
    if _FATAL_ERROR is not None:
        raise RuntimeError("MoonEP initialization previously failed") from _FATAL_ERROR
    if _INIT_ATTEMPTED or _FINALIZED:
        raise RuntimeError("MoonEP SHMEM session is one-shot")

    import torch
    from mindspeed.args_utils import get_full_args

    # The registered managers have already loaded this module before setup starts.
    from .virtual_expert_load_balancer import _VirtualExperts  # pylint: disable=cyclic-import

    args = get_full_args()
    validate_moonep_args(args)
    managers = _live_managers()
    barrier_mode = hidden = None
    transport = moonep_transport_options(args)

    def validate_local_layout():
        nonlocal barrier_mode, hidden
        barrier_mode = _barrier_mode()
        if not managers:
            return
        first = managers[0]
        if any(manager.group is not first.group for manager in managers):
            raise RuntimeError("all local MoonEP layers must use one EP process group")
        projection_shapes = first.virtual_experts.projection_shapes
        if any(manager.virtual_experts.projection_shapes != projection_shapes for manager in managers):
            raise RuntimeError("synchronous v2 requires identical projection shapes across local layers")
        if any(
            manager.num_local_experts != first.num_local_experts
            or manager.num_experts != first.num_experts
            or manager.router_topk != first.router_topk
            for manager in managers
        ):
            raise RuntimeError("local MoonEP managers disagree on expert layout")

        hidden = _expert_hidden_size(first, *projection_shapes)

    coordinated_validate(validate_local_layout, group=None)
    # Dense pipeline stages join world-wide validation, but own no MoonEP
    # transport. Subsequent collectives involve only the MoE stage's EP group.
    if not managers:
        return None
    first = managers[0]
    group = first.group
    rank_count = int(torch.distributed.get_world_size(group=group))
    projection_shapes = first.virtual_experts.projection_shapes

    token_capacity = max(manager.token_capacity(args) for manager in managers)
    device = int(torch.npu.current_device())
    manifest = _manifest(
        managers,
        rank_count=rank_count,
        projection_shapes=projection_shapes,
        token_capacity=token_capacity,
        barrier_mode=barrier_mode,
        transport_options=transport,
    )
    _validate_manifest_across_group(manifest, group=group, device=device, rank_count=rank_count)

    import npu_patch as provider
    from npu_patch import buffer_c

    def validate_before_init():
        if buffer_c.symmetric_descriptors():
            raise RuntimeError("foreign VMM registrations precede MoonEP setup")
        _uninitialized_runtime(provider)
        for manager in managers:
            for projection in ("fc1", "fc2"):
                manager.virtual_experts.grad_targets(projection)
            import torch.nn.functional as F

            experts = manager.virtual_experts._experts_ref()
            config = manager.config
            plain_swiglu = (
                not bool(getattr(config, "use_te_activation_func", False))
                and bool(getattr(config, "gated_linear_unit", True))
                and getattr(config, "activation_func_clamp_value", None) is None
            )
            if (
                not plain_swiglu
                or float(getattr(config, "glu_linear_offset", 0) or 0) != 0
                or getattr(config, "moe_mlp_glu_interleave_size", None) is not None
                or experts.activation_func is not F.silu
            ):
                raise RuntimeError("PR20 profile requires original Core plain SwiGLU")

    coordinated_validate(validate_before_init, group=group)
    _INIT_ATTEMPTED = True
    prepared = []

    def prepare_resources():
        global _BUFFER
        buffer = provider.Buffer(
            S=token_capacity,
            H=hidden,
            K=int(first.router_topk),
            E=int(first.num_experts),
            num_ep_ranks=rank_count,
            B=int(first.num_local_experts),
            group=group,
            explicitly_destroy=True,
            use_udma=False,
            planning_use_udma=False,
            **transport,
            barrier_mode=manifest["barrier_mode"],
        )
        _BUFFER = buffer  # Retain before allocating any additional native resources.
        validate_transport_settings(buffer, transport)
        _VirtualExperts.allocate_shared(
            local_experts=first.num_local_experts, projection_shapes=projection_shapes, device=device
        )
        prepared.append(
            (buffer, _registered_layout(buffer, _VirtualExperts, buffer_c), buffer_c.symmetric_descriptors())
        )

    try:
        coordinated_validate(prepare_resources, group=group)
        buffer, roles, descriptors = prepared[0]
        _validate_manifest_across_group({"registered_roles": roles}, group=group, device=device, rank_count=rank_count)
        coordinated_validate(lambda: _uninitialized_runtime(provider), group=group)
        provider.ShmemRuntime.init_with_buffer(group=group, enable_udma=any(transport.values()))
        buffer._ensure_shmem_views()
        _VirtualExperts.bind_symmetric_views()

        def prepare_layer_bindings():
            for manager in managers:
                manager.virtual_experts.prepare_bindings(buffer)

        coordinated_validate(prepare_layer_bindings, group=group)
        buffer._ctx['_mindspeed_stream'] = torch.npu.current_stream().npu_stream
        _drain_peer_work()
        if buffer_c.symmetric_descriptors() != descriptors:
            raise RuntimeError("SHMEM registration mutated after initialization")
    except Exception as exc:
        # A collective/native initialization may have begun. Retaining backing
        # is safer than manufacturing teardown completion.
        fail_stop(exc)
        raise

    return _BUFFER


def checkpoint_drain() -> None:
    """Reject active plans, then drain peer work and completions before checkpointing."""
    if _FATAL_ERROR is not None:
        raise RuntimeError("MoonEP checkpoint refused after failure") from _FATAL_ERROR
    if _BUFFER is None:
        return
    from .virtual_expert_load_balancer import _VirtualExperts  # pylint: disable=cyclic-import

    if _VirtualExperts.active_exact_plan_count:
        raise RuntimeError("checkpoint save refused while MoonEP exact Autograd plans are active")
    _drain_peer_work()
    _reap_completions(drained=True)


def close_moonep() -> None:
    """Finalize the one-shot SHMEM session once no exact plans are active.

    On a latched native failure, teardown is refused and peer-reachable backing
    is intentionally retained.
    """
    global _BUFFER, _FINALIZED

    if _FATAL_ERROR is not None:
        raise RuntimeError("MoonEP native state is uncertain; peer-reachable backing is intentionally retained")
    if _BUFFER is None:
        _MANAGERS.clear()
        return
    from .virtual_expert_load_balancer import _VirtualExperts  # pylint: disable=cyclic-import
    import npu_patch as provider
    import torch

    buffer, context = _BUFFER, getattr(_BUFFER, '_ctx', None)
    try:
        if _VirtualExperts.active_exact_plan_count:
            raise RuntimeError(f"cannot close MoonEP with {_VirtualExperts.active_exact_plan_count} active plans")
        torch.npu.synchronize()
        _drain_peer_work()
        _reap_completions(drained=True)
        provider.ShmemRuntime.finalize()
        buffer.destroy()
        _VirtualExperts.destroy_shared()
    except Exception as exc:
        fail_stop(exc, buffer, context)
        raise
    _FINALIZED = True
    _BUFFER = None
    _MANAGERS.clear()
