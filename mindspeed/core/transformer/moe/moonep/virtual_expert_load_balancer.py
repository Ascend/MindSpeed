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

"""Control objects for synchronous Ascend MoonEP virtual experts."""

from __future__ import annotations

from dataclasses import dataclass
import weakref

from .moonep_contract import is_builtin_int


@dataclass(slots=True)
class VirtualExpertPlan:
    """One exact forward pass, owned by its Autograd graph."""

    provider_plan: object
    group_counts_2l: object
    manager_cookie: object
    dispatch_backward_expected: bool
    expert_backward_expected: bool
    admitted: bool = False
    retired: bool = False
    backward_started: bool = False
    prefix: object = None
    published: tuple = ()
    reduced: tuple = ()
    # Framework-owned initial Dispatch counts and its reusable suffix mask.
    # Provider exact-plan replays return no counts and do not initialize padding.
    cu_seqlens: object = None
    padding_mask: object = None
    # Owned FC1 input, distinct from the process-wide activation carrier in ZC.
    # Autograd saves this Tensor and checks its version when backward consumes it.
    saved_input: object = None
    # Keep the carriers and expert backing through Combine's last read.
    forward_resources: object = None
    # Keep backward operands until the last provider consumer is submitted.
    backward_resources: object = None


def build_physical_counts(
    global_cu_seqlens,
    *,
    rank: int,
    local_experts: int,
    global_experts: int,
    slots: int,
    carrier_rows: int | None = None,
    route_invalid=None,
):
    """Return device counts ordered as this rank's L natives followed by B slots.

    MoonEP uses a fixed-capacity carrier.  A rank may receive fewer routed rows
    than that capacity, but grouped GMM must still partition every carrier row.
    Assign the framework-zeroed suffix to the final slot without a device-to-host
    synchronization.  Zero activation rows make this padding mathematically
    inert in forward, dgrad, and pointer-target wgrad.
    """
    import torch

    if global_cu_seqlens.dtype != torch.int32 or global_cu_seqlens.ndim != 1:
        raise TypeError("global_cu_seqlens must be a one-dimensional INT32 tensor")
    if not global_cu_seqlens.is_contiguous():
        raise ValueError("global_cu_seqlens must be contiguous")
    if slots != local_experts:
        raise ValueError("synchronous MoonEP requires B == L")
    if global_cu_seqlens.numel() != global_experts + slots:
        raise ValueError("global_cu_seqlens must describe E native groups followed by B slots")
    prefix = torch.zeros(1, dtype=global_cu_seqlens.dtype, device=global_cu_seqlens.device)
    global_counts = torch.diff(torch.cat((prefix, global_cu_seqlens))).to(torch.int64)
    begin = int(rank) * int(local_experts)
    end = begin + int(local_experts)
    if begin < 0 or end > int(global_experts):
        raise ValueError("rank/local expert range is outside the global expert axis")
    physical_counts = torch.cat((global_counts[begin:end], global_counts[global_experts:])).contiguous()
    foreign = global_counts.clone()
    foreign[begin:end].zero_()
    foreign[global_experts:].zero_()
    invalid = (global_counts < 0).any() | foreign.any()
    if carrier_rows is not None:
        carrier_rows = int(carrier_rows)
        if carrier_rows <= 0:
            raise ValueError("carrier_rows must be positive")
        invalid = invalid | (global_cu_seqlens[-1] > carrier_rows)
    if route_invalid is not None:
        if (
            route_invalid.dtype != torch.bool
            or route_invalid.ndim != 0
            or route_invalid.device != global_cu_seqlens.device
        ):
            raise TypeError("MoonEP deferred route validation requires a local bool scalar")
        invalid = invalid | route_invalid
    # Only a scalar validation bit crosses the host boundary, never counts.
    _validate_device_bit(invalid, "nonmonotone/foreign/overflow MoonEP groups or invalid dense Top-K routing")
    if carrier_rows is not None:
        physical_counts[-1].add_(carrier_rows - physical_counts.sum())
    return physical_counts


def _fixed_shape_dense_routes(routing_map, probabilities, topk):
    """Preserve row-major expert order without a Host cardinality read.

    Every row always produces K unique in-range IDs, including malformed masks.
    The returned device bit must join the existing all-rank counts validation
    after bounded transport and before any expert PUSH/GMM or plan publication.
    Metadata/allocation failures propagate locally before Planning.
    """
    import torch

    if not is_builtin_int(topk) or routing_map.ndim != 2 or not 0 < topk <= routing_map.shape[1] <= 2147483647:
        raise ValueError("MoonEP fixed dense route shape/Top-K mismatch")
    if routing_map.dtype != torch.bool or probabilities.dtype != torch.float32:
        raise TypeError("MoonEP dense routes require bool masks and FP32 probabilities")
    if probabilities.shape != routing_map.shape or probabilities.device != routing_map.device:
        raise ValueError("MoonEP dense probability shape/device mismatch")
    experts = int(routing_map.shape[1])
    columns = torch.arange(experts, dtype=torch.int32, device=routing_map.device)
    scores = torch.where(routing_map, experts - columns, 0)
    indices = torch.topk(scores, topk, dim=1, largest=True, sorted=True).indices
    route_probs = torch.gather(probabilities, 1, indices)
    invalid = routing_map.sum(dim=1, dtype=torch.int32).ne(topk).any()
    return indices.to(torch.int32).contiguous(), route_probs.contiguous(), invalid


def _validate_device_bit(invalid, message):
    import torch

    if invalid.device.type == "npu" and torch.distributed.is_initialized():
        from .moonep_runtime import get_moonep_buffer

        group = get_moonep_buffer()._ctx['group']
        invalid = invalid.to(torch.int32)
        torch.distributed.all_reduce(invalid, op=torch.distributed.ReduceOp.MAX, group=group)
    if bool(invalid.item()):
        raise ValueError(message)


def tensor_identity(tensor, *, version=True):
    storage = tensor.untyped_storage()
    return (
        id(tensor),
        storage._cdata,
        storage.nbytes(),
        tensor.data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
        int(tensor._version) if version else None,
    )


def _weights(linear, count):
    result = tuple(getattr(linear, f"weight{index}", None) for index in range(count))
    if any(value is None for value in result):
        raise RuntimeError("MoonEP requires Megatron per-expert weight0..weightN Parameters")
    return result


class _VirtualExperts:
    """Per-layer Parameter binding with one process-shared projection arena set."""

    _weight_sources = {}
    _weight_slots = {}
    _grad_sources = {}
    _grad_slots = {}
    _shared_layout = None
    _scratch = None
    active_exact_plan_count = 0
    _view_epoch = 0
    _view_owners = weakref.WeakSet()

    def __init__(self, experts, manager):
        import torch

        self._experts_ref = weakref.ref(experts)
        self._manager_ref = weakref.ref(manager)
        self._bindings = {}
        self._projection_views = {}
        self._prepared_view_epoch = None
        self.num_local_experts = int(manager.num_local_experts)
        self.linears = (experts.linear_fc1, experts.linear_fc2)
        self.parameters = tuple(_weights(linear, self.num_local_experts) for linear in self.linears)
        self._source_parameters = tuple(p for group in self.parameters for p in group)
        self._parameter_names = tuple(f"weight{i}" for i in range(self.num_local_experts))
        for group in self.parameters:
            shape = tuple(group[0].shape)
            if any(tuple(parameter.shape) != shape for parameter in group):
                raise ValueError("all experts of one projection must have one shape")
            if any(parameter.ndim != 2 or parameter.dtype != torch.bfloat16 for parameter in group):
                raise TypeError("MoonEP canonical expert Parameters must be two-dimensional BF16")

        resolver_names = (
            "moonep_gathered_weight_resolver",
            "moonep_wgrad_target_resolver",
        )
        flags = [callable(getattr(linear, name, None)) for linear in self.linears for name in resolver_names]
        self.gtp_enabled = any(flags)
        if self.gtp_enabled:
            raise RuntimeError("GTP is not adapted for the PR20 profile")
        experts._mindspeed_moonep_manager_ref = weakref.ref(manager)

    @property
    def source_parameters(self):
        return self._source_parameters

    @property
    def projection_shapes(self):
        return tuple(tuple(group[0].shape) for group in self.parameters)

    @classmethod
    def allocate_shared(cls, *, local_experts, projection_shapes, device):
        """Create every projection descriptor before the one-shot SHMEM init."""
        import torch
        from npu_patch.buffer_c import create_vmm_physical

        if cls._shared_layout is not None:
            raise RuntimeError("MoonEP projection arenas were already allocated")
        shapes = tuple(tuple(int(value) for value in shape) for shape in projection_shapes)
        cls._shared_layout = (int(local_experts), shapes, int(device))
        try:
            for projection, shape in zip(("fc1", "fc2"), shapes):
                weight, _, _ = create_vmm_physical((int(local_experts), *shape), torch.bfloat16, int(device))
                grad, _, _ = create_vmm_physical((int(local_experts), *shape), torch.float32, int(device))
                weight.zero_()
                grad.zero_()
                cls._weight_sources[projection] = weight
                cls._grad_sources[projection] = grad
            elements = 2 * int(local_experts) * max(a * b for a, b in shapes)
            cls._scratch = torch.empty(elements, dtype=torch.float32, device=weight.device)
        except Exception:
            cls._destroy_allocations()
            raise

    @classmethod
    def bind_symmetric_views(cls):
        from npu_patch.buffer_c import sym_tensor

        if cls._shared_layout is None or cls._weight_slots or cls._grad_slots:
            raise RuntimeError("MoonEP projection arenas are not ready for symmetric binding")
        cls._weight_slots = {projection: sym_tensor(source) for projection, source in cls._weight_sources.items()}
        cls._grad_slots = {projection: sym_tensor(source) for projection, source in cls._grad_sources.items()}

    @classmethod
    def _destroy_allocations(cls):
        # Release cached aliases before the externally owned VMM storage. Public
        # teardown still refuses active plans; failure quarantine is unchanged.
        cls._view_epoch += 1
        for owner in tuple(cls._view_owners):
            owner._projection_views.clear()
        cls._weight_slots.clear()
        cls._grad_slots.clear()
        for source in reversed(tuple(cls._grad_sources.values())):
            allocation = getattr(source, "_vmm_allocation", None)
            if allocation is not None:
                allocation.destroy()
        for source in reversed(tuple(cls._weight_sources.values())):
            allocation = getattr(source, "_vmm_allocation", None)
            if allocation is not None:
                allocation.destroy()
        cls._weight_sources.clear()
        cls._grad_sources.clear()
        cls._shared_layout = None
        cls._scratch = None

    @classmethod
    def destroy_shared(cls):
        if cls.active_exact_plan_count:
            raise RuntimeError(f"cannot destroy MoonEP arenas with {cls.active_exact_plan_count} active plans")
        cls._destroy_allocations()

    @classmethod
    def admit(cls, plan):
        if plan.admitted or plan.retired:
            raise RuntimeError("MoonEP exact plan was admitted more than once")
        plan.admitted = True
        cls.active_exact_plan_count += 1

    @classmethod
    def retire(cls, plan):
        if not plan.admitted or plan.retired:
            raise RuntimeError("MoonEP exact plan was retired more than once")
        if cls.active_exact_plan_count <= 0:
            raise RuntimeError("MoonEP active-plan count underflow")
        if plan.forward_resources is not None or plan.backward_resources is not None:
            raise RuntimeError("MoonEP cannot retire a plan before recording its completion")
        plan.retired = True
        cls.active_exact_plan_count -= 1
        # Backward completion independently owns any saved input still in use.
        plan.saved_input = None

    @classmethod
    def weight_slots(cls, projection):
        try:
            return cls._weight_slots[projection]
        except KeyError as exc:
            raise RuntimeError("MoonEP weight slots are not initialized") from exc

    @classmethod
    def grad_slots(cls, projection):
        try:
            return cls._grad_slots[projection]
        except KeyError as exc:
            raise RuntimeError("MoonEP grad slots are not initialized") from exc

    def weight_refs(self, projection):
        index = 0 if projection == "fc1" else 1
        refs = tuple(self.parameters[index])
        if len(refs) != self.num_local_experts:
            raise RuntimeError("MoonEP weight binding must contain exactly L tensors")
        return refs

    def grad_targets(self, projection):
        import torch

        index = 0 if projection == "fc1" else 1
        targets = tuple(getattr(parameter, "main_grad", None) for parameter in self.parameters[index])
        if len(targets) != self.num_local_experts or any(target is None for target in targets):
            raise RuntimeError("BLOCKED_BY_ENVIRONMENT: MoonEP requires L persistent FP32 wgrad targets")
        for target, parameter in zip(targets, self.parameters[index]):
            if (
                target.dtype != torch.float32
                or not target.is_contiguous()
                or tuple(target.shape) != tuple(parameter.shape)
            ):
                raise RuntimeError("BLOCKED_BY_ENVIRONMENT: native wgrad target must be stable contiguous FP32")
        return targets

    def prepare_bindings(self, buffer):
        self._bindings = {}
        self._projection_views = {}
        self._prepared_view_epoch = type(self)._view_epoch
        type(self)._view_owners.add(self)
        for projection in ("fc1", "fc2"):
            weights, grads = self.weight_refs(projection), self.grad_targets(projection)
            if not all(parameter.requires_grad for parameter in weights):
                raise RuntimeError("mixed or frozen expert Parameters are not adapted")
            first_shape, second_shape = self.projection_shapes
            if first_shape[0] != 2 * second_shape[1] or first_shape[1] != second_shape[0]:
                raise RuntimeError("expert projections do not implement default SwiGLU")
            self._bindings[projection] = (
                buffer.prepare_expert_binding(weights, self._weight_sources[projection]),
                buffer.prepare_expert_binding(grads, self._grad_sources[projection]),
            )
            weight_arena, grad_arena = self.weight_slots(projection), self.grad_slots(projection)
            scratch_root = self._scratch
            if scratch_root is None:
                raise RuntimeError("MoonEP shared gradient scratch was not allocated")
            roots = (weight_arena, grad_arena, scratch_root)
            if not all(t.is_contiguous() for t in roots):
                raise RuntimeError("MoonEP prepared projection arenas must be contiguous")
            refs = tuple(w.detach() for w in weights + tuple(weight_arena))
            shape = tuple(grads[0].shape)
            scratch_rows = 2 * len(grads)
            scratch = scratch_root.narrow(0, 0, scratch_rows * shape[0] * shape[1]).view(scratch_rows, *shape)
            self._projection_views[projection] = dict(
                roots=roots,
                weights=weights,
                allocations=tuple(b.comm_buffer_source._vmm_allocation for b in self._bindings[projection]),
                gmm=refs,
                gmm_t=tuple(w.t() for w in refs),
                native_targets=grads,
                scratch=scratch,
                native_contributions=tuple(scratch[: len(grads)].unbind(0)),
                slot_contributions=scratch[len(grads) :],
            )
            self._check_binding(projection)

    def _prepared_projection(self, projection):
        if self._prepared_view_epoch != type(self)._view_epoch or projection not in self._projection_views:
            raise RuntimeError("MoonEP prepared projection views were retired")
        views = self._projection_views[projection]
        roots = views['roots']
        if (
            roots[0] is not self.weight_slots(projection)
            or roots[1] is not self.grad_slots(projection)
            or roots[2] is not self._scratch
        ):
            raise RuntimeError("MoonEP prepared projection arena was rebound")
        if any(getattr(a, '_destroyed', False) for a in views['allocations']):
            raise RuntimeError("MoonEP prepared projection allocation was destroyed")
        return views

    def _check_binding(self, projection, plan=None):
        """Submission-time lifetime and DDP target identity checks only."""
        views = self._prepared_projection(projection)
        if plan is not None:
            manager = self._manager_ref()
            if manager is None or plan.manager_cookie is not manager._cookie or not plan.admitted or plan.retired:
                raise RuntimeError("MoonEP projection requires a live exact plan")
        experts = self._experts_ref()
        if experts is None or (experts.linear_fc1 is not self.linears[0] or experts.linear_fc2 is not self.linears[1]):
            raise RuntimeError("canonical expert module registration changed")
        index = 0 if projection == "fc1" else 1
        linear = self.linears[index]
        if any(
            linear._parameters.get(name) is not p or not p.requires_grad or getattr(p, 'main_grad', None) is not g
            for name, p, g in zip(self._parameter_names, views['weights'], views['native_targets'])
        ):
            raise RuntimeError("MoonEP Parameter/main_grad binding identity changed")
        return views

    def prefetch(self, buffer, projection, plan, *, prepare=None):
        from .moonep_runtime import caller_stream

        caller_stream()
        self._check_binding(projection, plan)
        if prepare is not None:
            prepare()
        self.weight_slots(projection).zero_()
        # The native entry drains the Torch host queue and brackets PUSH
        # with its device publication barriers.
        buffer.prefetch_weight_from_ptrs(plan.provider_plan, self._bindings[projection][0], async_finish=False)

    def gmm_weight_refs(self, projection, *, transpose):
        # Every producer/consumer is preceded by _check_binding. These are
        # aliases of live weights, never cached weight contents or PUSH hits.
        views = self._prepared_projection(projection)
        return views['gmm_t' if transpose else 'gmm']

    def produce_and_publish(self, buffer, projection, plan, dy, x):
        import torch_npu
        from .moonep_runtime import fail_stop

        targets = scratch = None
        try:
            views = self._check_binding(projection, plan)
            if projection in plan.published or (projection == "fc1" and "fc2" not in plan.reduced):
                raise RuntimeError("duplicate or out-of-order wgrad publication")
            targets = views['native_targets']
            scratch = views['scratch']
            scratch.zero_()
            torch_npu.npu_grouped_matmul_add_(
                scratch,
                dy,
                x,
                plan.prefix,
                transpose_x=True,
                transpose_weight=False,
                group_type=2,
                group_list_type=0,
            )
            for target, contribution in zip(targets, views['native_contributions']):
                target.add_(contribution)
            # Publish this wgrad's complete slot contents, including empty slots.
            self.grad_slots(projection).copy_(views['slot_contributions'])
            # GR publishes the queued writes before the native reader.
            plan.published += (projection,)
        except Exception as exc:
            fail_stop(exc, plan, x, dy, targets, scratch, self._bindings)
            raise

    def reduce(self, buffer, projection, plan):
        import torch
        from .moonep_runtime import publish_on_stream

        if projection not in plan.published or projection in plan.reduced:
            raise RuntimeError("GR requires exactly one preceding wgrad publication")
        views = self._check_binding(projection, plan)
        publish_on_stream()
        buffer.reduce_grad_to_ptrs(plan.provider_plan, self._bindings[projection][1], async_finish=False)
        # Native GR has enqueued its post-barrier and slot clear on this stream.
        torch.autograd.graph.increment_version(views['native_targets'])
        plan.reduced += (projection,)

    def finalize_grads(self):
        experts = self._experts_ref()
        if experts is None:
            raise RuntimeError("MoonEP experts disappeared before gradient finalization")

    def activation(self, tensor):
        experts = self._experts_ref()
        if experts is None:
            raise RuntimeError("MoonEP experts disappeared before activation")
        import torch.nn.functional as F

        if experts.activation_func is F.silu:
            gate, linear = tensor.chunk(2, dim=-1)
            return F.silu(gate) * linear
        raise RuntimeError("PR20 default SwiGLU profile requires the Core silu activation")


class _VirtualExpertHook:
    """Lazily resolves to an identity Autograd Function."""

    _type = None

    @classmethod
    def apply(cls, tensor, method, args):
        if cls._type is None:
            import torch

            class Hook(torch.autograd.Function):
                @staticmethod
                def forward(ctx, value, callback, callback_args):
                    ctx.callback = weakref.WeakMethod(callback)
                    ctx.callback_args = callback_args
                    return value

                @staticmethod
                def backward(ctx, grad):
                    callback = ctx.callback()
                    if callback is None:
                        raise RuntimeError("MoonEP manager disappeared before backward")
                    callback(*ctx.callback_args)
                    return grad, None, None

            cls._type = Hook
        return cls._type.apply(tensor, method, args)


class VirtualExpertLoadBalancer:
    """Per-layer synchronous plan control; transport and arenas are process shared."""

    dense_routing_metadata = False

    def __init__(self, *, group, num_local_experts, num_experts, config):
        import torch

        self.group = group
        self.config = config
        self.num_local_experts = int(num_local_experts)
        self.num_experts = int(num_experts)
        self.router_topk = int(config.moe_router_topk)
        self.ep_size = int(torch.distributed.get_world_size(group=group))
        if self.num_experts != self.ep_size * self.num_local_experts:
            raise ValueError("MoonEP experts must be evenly divided across the EP group")
        self._cookie = object()
        self._pending_route = None
        self._pending_route_invalid = None
        self._pending_route_invalid_identity = ()
        self._plan = None
        self.token_probs = None
        self.dispatched_probs = None
        self.tokens_per_expert = None
        self.virtual_experts = None

    def bind_experts(self, experts):
        if self.virtual_experts is not None:
            raise RuntimeError("MoonEP experts were bound more than once")
        self.virtual_experts = _VirtualExperts(experts, self)
        from .moonep_runtime import register_manager

        register_manager(self)

    def setup_metadata(self, routing_map, probs):
        from . import moonep_runtime

        # Validate local metadata/allocation before Planning, like alltoall.
        # Dense value validation joins the existing counts MAX before PUSH/GMM.
        try:
            moonep_runtime.validate_local(lambda: self._setup_metadata(routing_map, probs))
        except Exception as exc:
            self.fail_stop(None, exc, routing_map, probs, self._pending_route_invalid)
            raise

    def _setup_metadata(self, routing_map, probs):
        import torch
        from .moonep_runtime import ensure_admission

        ensure_admission()
        if (
            self._pending_route is not None
            or self._plan is not None
            or self._pending_route_invalid is not None
            or self._pending_route_invalid_identity
        ):
            raise RuntimeError("MoonEP manager still owns state from another pass")
        rows = int(routing_map.shape[0])
        if routing_map.ndim == 3:
            expected = (rows, self.ep_size, self.num_local_experts)
            if tuple(routing_map.shape) != expected or tuple(probs.shape) != expected:
                raise RuntimeError(f"MoonEP Flex routes must have shape [tokens, ep_size, local_experts]={expected}")
            routing_map = routing_map.reshape(rows, self.num_experts)
            probs = probs.reshape(rows, self.num_experts)
        if probs.dtype != torch.float32 or probs.device != routing_map.device:
            raise TypeError("MoonEP routing probabilities must be FP32 on the IDs device")
        dense = (
            routing_map.dtype == torch.bool and routing_map.ndim == 2 and int(routing_map.shape[1]) == self.num_experts
        )
        route_invalid = None
        if dense:
            indices, route_probs, route_invalid = _fixed_shape_dense_routes(
                routing_map, probs.reshape(rows, self.num_experts), self.router_topk
            )
            counts = torch.zeros(self.num_experts, dtype=torch.int32, device=routing_map.device)
        else:
            if routing_map.ndim != 2 or int(routing_map.shape[1]) != self.router_topk:
                raise RuntimeError("MoonEP compact routes must have shape [tokens, topk]")
            if routing_map.dtype not in (torch.int32, torch.int64):
                raise TypeError("MoonEP compact expert IDs must be INT32/INT64")
            if bool(((routing_map < 0) | (routing_map >= self.num_experts)).any().item()):
                raise ValueError("MoonEP compact expert ID is outside the expert axis")
            indices = routing_map
            # PR20 counts directly from IDs; this is compatibility metadata only.
            counts = torch.zeros(self.num_experts, dtype=torch.int32, device=indices.device)
            route_probs = probs.reshape(rows, self.router_topk)
        self._pending_route = (
            indices.to(torch.int32).contiguous(),
            counts.contiguous(),
        )
        self.token_probs = route_probs.contiguous()
        self._pending_route_invalid = route_invalid
        self._pending_route_invalid_identity = tensor_identity(route_invalid) if route_invalid is not None else ()

    def dispatch(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
        del async_finish, allocate_on_comm_stream
        if self.virtual_experts is None or self._pending_route is None:
            raise RuntimeError("MoonEP dispatch requires bound experts and routing metadata")
        # Import after the manager and expert classes used by the executor are loaded.
        from .moonep_executor import dispatch_apply  # pylint: disable=cyclic-import

        indices, counts = self._pending_route
        try:
            z1, self.dispatched_probs, plan = dispatch_apply(hidden_states, self.token_probs, indices, counts, self)
        except Exception:
            self._pending_route = None
            self._pending_route_invalid = None
            self._pending_route_invalid_identity = ()
            raise
        if self._plan is not plan:
            raise RuntimeError("MoonEP dispatch did not publish its exact plan")
        self.tokens_per_expert = plan.group_counts_2l
        return z1

    def combine(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
        del async_finish, allocate_on_comm_stream
        plan = self.forward_plan()
        from .moonep_executor import combine_apply  # pylint: disable=cyclic-import

        return combine_apply(hidden_states, self, plan)

    def get_permuted_hidden_states_by_experts(self, hidden_states):
        return hidden_states, self.dispatched_probs

    def get_restored_hidden_states_by_experts(self, hidden_states):
        return hidden_states

    def get_number_of_tokens_per_expert(self):
        return self.tokens_per_expert

    def wrap_layer_input(self, hidden_states):
        return hidden_states

    def finalize_output(self, output):
        plan = self.forward_plan()
        self._plan = None
        self._pending_route = None
        self._pending_route_invalid = None
        self._pending_route_invalid_identity = ()
        self.token_probs = None
        self.dispatched_probs = None
        self.tokens_per_expert = None
        if not plan.expert_backward_expected:
            _VirtualExperts.retire(plan)
            return output
        return _VirtualExpertHook.apply(output, self._start_backward, (plan,))

    def forward_plan(self):
        plan = self._plan
        if plan is None or plan.manager_cookie is not self._cookie or plan.retired:
            raise RuntimeError("MoonEP manager has no valid exact forward plan")
        return plan

    def accept_forward_plan(self, plan):
        if self._plan is not None or plan.manager_cookie is not self._cookie:
            raise RuntimeError("MoonEP dispatch attempted to replace another exact plan")
        self._plan = plan

    def _start_backward(self, plan):
        from .moonep_runtime import get_moonep_buffer, validate_local

        try:

            def check():
                if (
                    plan.manager_cookie is not self._cookie
                    or plan.retired
                    or plan.backward_started
                    or self._plan is not None
                ):
                    raise RuntimeError("MoonEP output hook received a stale, foreign or overlapping exact plan")
                if plan.saved_input is None:
                    raise RuntimeError("MoonEP backward requires its saved Z1 input")

            validate_local(check)
            plan.backward_started = True
            self._plan = plan
            # Distinct persistent projection slots retain the native PUSH and barrier order.
            self.virtual_experts.prefetch(get_moonep_buffer(), "fc2", plan)
            self.virtual_experts.prefetch(get_moonep_buffer(), "fc1", plan)
        except Exception as exc:
            self.fail_stop(plan, exc)
            raise

    def require_backward_plan(self, plan):
        if self._plan is not plan or not plan.backward_started or plan.retired:
            raise RuntimeError("MoonEP backward did not restore its exact forward plan")

    def retire(self, plan):
        if self._plan is not None and self._plan is not plan:
            raise RuntimeError("MoonEP attempted to retire another pass")
        _VirtualExperts.retire(plan)
        if self._plan is plan:
            self._plan = None

    def fail_stop(self, plan, error, *resources):
        from .moonep_runtime import fail_stop

        fail_stop(error, self, plan, self._pending_route, getattr(self, '_pending_route_invalid', None), *resources)

    def token_capacity(self, args):
        from .moonep_contract import sequence_parallel_size

        sequence = int(getattr(args, "seq_length", 0) or getattr(args, "encoder_seq_length", 0))
        micro_batch = int(getattr(args, "micro_batch_size", 0))
        cp = int(getattr(args, "context_parallel_size", 1))
        sp = sequence_parallel_size(args)
        # The MoE input retains Attention's sequence shard even when ETP=1.
        # Split the sequence axis before multiplying by the microbatch size;
        # MBS must not hide a sequence length that cannot be evenly sharded.
        if sequence <= 0 or micro_batch <= 0 or cp <= 0 or sequence % (cp * sp):
            raise ValueError("MoonEP could not derive an exact local token capacity")
        return (sequence // (cp * sp)) * micro_batch
