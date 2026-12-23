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

"""Flow-free exact-plan Autograd boundaries for synchronous Ascend MoonEP."""

from __future__ import annotations

from functools import wraps
import weakref

from .virtual_expert_load_balancer import (
    _VirtualExperts,
    VirtualExpertPlan,
    build_physical_counts,
    tensor_identity,
)


def _backward_expectations(hidden, probs, virtual_experts):
    """Classify checkpoint original/recompute before Function.apply."""
    import torch

    grad_enabled = torch.is_grad_enabled()
    dispatch_backward_expected = grad_enabled and (
        bool(getattr(hidden, "requires_grad", False)) or bool(getattr(probs, "requires_grad", False))
    )
    expert_backward_expected = grad_enabled and (
        dispatch_backward_expected
        or any(bool(getattr(parameter, "requires_grad", False)) for parameter in virtual_experts.source_parameters)
    )
    return dispatch_backward_expected, expert_backward_expected


def _prepare_dummy_gradients(weights, owners, specs):
    """Prepare private return values without publishing Parameter/DDP readiness.

    Keep each allocation reachable through Host submission or a partial failure.
    Nothing here changes Parameter.grad or grad_added_to_main_grad.
    """
    import torch

    for parameter in weights:
        added = hasattr(parameter, "grad_added_to_main_grad")
        zero_out = bool(getattr(parameter, "zero_out_wgrad", False))
        specs.append((tuple(parameter.shape), parameter.dtype, parameter.device, added, zero_out))
        owners.append(torch.empty_like(parameter) if added and not zero_out else torch.zeros_like(parameter))


def _validate_dummy_gradients(weights, owners, specs):
    """Recheck the consumer contract after submission, before any ready flag."""
    if len(owners) != len(weights) or len(specs) != len(weights):
        raise RuntimeError("incomplete canonical gradient dummies")
    for parameter, value, spec in zip(weights, owners, specs):
        shape, dtype, device, added, zero_out = spec
        parameter_matches = (
            tuple(parameter.shape) == shape
            and parameter.dtype == dtype
            and parameter.device == device
            and hasattr(parameter, "grad_added_to_main_grad") == added
            and bool(getattr(parameter, "zero_out_wgrad", False)) == zero_out
        )
        if not parameter_matches or tuple(value.shape) != shape or value.dtype != dtype or value.device != device:
            raise RuntimeError("canonical gradient dummy contract changed")


def _types():
    import torch
    from mindspeed.ops.moonep_gmm import npu_gmm_v5_out
    from . import moonep_runtime

    class Dispatch(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            hidden,
            probs,
            indices,
            counts,
            manager,
            dispatch_backward_expected,
            expert_backward_expected,
        ):
            route_invalid = getattr(manager, "_pending_route_invalid", None)
            route_identity = getattr(manager, "_pending_route_invalid_identity", ())
            # Keep partial metadata reachable if preparation fails after enqueue.
            metadata_owners = []
            plan = None
            try:
                buffer = moonep_runtime.get_moonep_buffer()
                expected_rows = int(buffer._ctx["S"])
                if (
                    hidden.ndim != 2
                    or hidden.shape[0] != expected_rows
                    or indices.shape[0] != expected_rows
                    or probs.shape[0] != expected_rows
                ):
                    raise ValueError(
                        "MoonEP local token rows must match the prepared CP/SP Buffer S: "
                        f"expected {expected_rows}, hidden={tuple(hidden.shape)}, "
                        f"indices={tuple(indices.shape)}, probs={tuple(probs.shape)}"
                    )
                moonep_runtime.caller_stream()
                z1, dispatched_probs, cu_seqlens, provider_plan = buffer.dispatch(
                    hidden,
                    route_weights_sk=probs,
                    topk_experts_sk=indices,
                    tokens_per_expert=counts,
                    zero_copy=moonep_runtime.strict_zero_copy_enabled(),
                    router_weights_zero_copy=False,
                )

                def check_route_validation():
                    # Validate this rank's captured route bit before counts.
                    if (
                        getattr(manager, "_pending_route_invalid", None) is not route_invalid
                        or getattr(manager, "_pending_route_invalid_identity", ()) != route_identity
                    ):
                        raise RuntimeError("MoonEP deferred route validation was rebound")
                    if route_invalid is None:
                        if route_identity:
                            raise RuntimeError("MoonEP deferred route validation is missing")
                    elif (
                        route_invalid.dtype != torch.bool
                        or route_invalid.ndim != 0
                        or route_invalid.device != cu_seqlens.device
                        or tensor_identity(route_invalid) != route_identity
                    ):
                        raise RuntimeError("MoonEP deferred route validation storage/layout changed")

                def prepare_metadata():
                    nonlocal z1, plan
                    z1 = moonep_runtime.independent_activation_alias(z1)
                    metadata_owners.append(z1)
                    validation = {"route_invalid": route_invalid} if route_invalid is not None else {}
                    physical_counts = build_physical_counts(
                        cu_seqlens,
                        rank=int(torch.distributed.get_rank(group=manager.group)),
                        local_experts=manager.num_local_experts,
                        global_experts=manager.num_experts,
                        slots=manager.num_local_experts,
                        carrier_rows=int(z1.shape[0]),
                        **validation,
                    )
                    metadata_owners.append(physical_counts)
                    plan = VirtualExpertPlan(
                        provider_plan=provider_plan,
                        group_counts_2l=physical_counts,
                        manager_cookie=manager._cookie,
                        dispatch_backward_expected=bool(dispatch_backward_expected),
                        expert_backward_expected=bool(expert_backward_expected),
                        cu_seqlens=cu_seqlens,
                    )
                    metadata_owners.append(plan)
                    plan.prefix = physical_counts.cumsum(0)
                    # Same-Q0 consumers follow the original publication
                    # barrier; they need no earlier physical Host completion.
                    padding = torch.arange(z1.shape[0], device=z1.device) >= cu_seqlens[-1]
                    plan.padding_mask = padding
                    z1.masked_fill_(padding.unsqueeze(-1), 0)
                    dispatched_probs.masked_fill_(padding, 0)

                check_route_validation()
                moonep_runtime.publish_on_stream()
                prepare_metadata()
                # Same-stream consumers follow the provider fence and queued metadata.
                _VirtualExperts.admit(plan)
                manager.accept_forward_plan(plan)
                ctx.plan = plan
                ctx.manager_ref = weakref.ref(manager)
                return z1, dispatched_probs
            except Exception as exc:
                manager.fail_stop(plan, exc, tuple(locals().values()))
                raise

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_hidden, grad_probs):
            manager = ctx.manager_ref()
            if manager is None:
                raise RuntimeError("MoonEP manager disappeared before dispatch backward")
            plan = ctx.plan
            manager.require_backward_plan(plan)
            try:
                if plan.backward_resources is None:
                    raise RuntimeError("MoonEP Dispatch backward is missing its expert operands")
                moonep_runtime.caller_stream()
                grad_input, grad_route, _ = moonep_runtime.get_moonep_buffer().combine(
                    plan=plan.provider_plan,
                    hidden_nvsh=grad_hidden,
                    route_weights_nvs=grad_probs,
                    zero_copy=moonep_runtime.strict_zero_copy_enabled(),
                    router_weights_zero_copy=False,
                )
                moonep_runtime.record_route_grad_copy(grad_probs)
                # Native Combine already fences peer reads before the carrier can be reused.
                moonep_runtime.caller_stream(flush=True)
                moonep_runtime.record_completion(
                    plan,
                    *plan.backward_resources,
                    grad_hidden,
                    grad_probs,
                    grad_input,
                    grad_route,
                )
                plan.backward_resources = None
                manager.retire(plan)
            except Exception as exc:
                manager.fail_stop(plan, exc, tuple(locals().values()))
                raise
            return grad_input, grad_route, None, None, None, None, None

    class Combine(torch.autograd.Function):
        @staticmethod
        def forward(ctx, expert_output, plan, manager):
            try:
                if plan.forward_resources is None:
                    raise RuntimeError("MoonEP Combine is missing its expert operands")
                # Surface a queued GMM failure before submitting the peer consumer.
                moonep_runtime.caller_stream(flush=True)
                output, _, _ = moonep_runtime.get_moonep_buffer().combine(
                    plan=plan.provider_plan,
                    hidden_nvsh=expert_output,
                    zero_copy=moonep_runtime.strict_zero_copy_enabled(),
                )
                moonep_runtime.caller_stream(flush=True)
                moonep_runtime.record_completion(plan, *plan.forward_resources, expert_output, output)
                plan.forward_resources = None
            except Exception as exc:
                manager.fail_stop(plan, exc, tuple(locals().values()))
                raise
            ctx.plan = plan
            ctx.manager_ref = weakref.ref(manager)
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            manager = ctx.manager_ref()
            if manager is None:
                raise RuntimeError("MoonEP manager disappeared before combine backward")
            plan = ctx.plan
            manager.require_backward_plan(plan)
            try:
                # Autograd may supply expanded or strided dY (for example,
                # from sum()). Normalize only the source layout; Z3 still
                # targets the provider's carrier in strict zero-copy mode.
                moonep_runtime.caller_stream()
                dispatch_source = grad_output.contiguous()
                z3, _, _, _ = moonep_runtime.get_moonep_buffer().dispatch(
                    dispatch_source,
                    plan=plan.provider_plan,
                    zero_copy=moonep_runtime.strict_zero_copy_enabled(),
                )
                moonep_runtime.publish_on_stream()
                z3 = moonep_runtime.independent_activation_alias(z3)
                z3.masked_fill_(plan.padding_mask.unsqueeze(-1), 0)
                moonep_runtime.activation_edge("Z3", z3)
                # The provider accessed this ingress buffer through a raw
                # pointer. Transfer its backing to the final backward event.
                plan.backward_resources = (grad_output, dispatch_source)
                return z3, None, None
            except Exception as exc:
                manager.fail_stop(plan, exc, tuple(locals().values()))
                raise

    class Experts(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, probs, plan, manager, *weights):
            virtual_experts = manager.virtual_experts
            count = virtual_experts.num_local_experts
            if probs.ndim != 1:
                raise RuntimeError("MoonEP expert-order probabilities must be one-dimensional")
            if len(weights) != 2 * count:
                raise RuntimeError("MoonEP expert boundary received an invalid weight set")
            try:
                buffer = moonep_runtime.get_moonep_buffer()
                moonep_runtime.caller_stream()
                # moe_zero_memory is disabled for this integration: retain the
                # FC1 input, as ordinary alltoall training does. Strict ZC's
                # carrier will be overwritten by Z2 and subsequent plans.
                saved_input = None

                def prepare_input():
                    nonlocal saved_input
                    if plan.saved_input is not None:
                        raise RuntimeError("MoonEP saved Z1 was already bound to this exact plan")
                    if plan.expert_backward_expected:
                        saved_input = moonep_runtime.save_expert_input(hidden)
                        plan.saved_input = saved_input

                # Keep local snapshot preparation before the original PUSH.
                virtual_experts.prefetch(buffer, "fc1", plan, prepare=prepare_input)
                virtual_experts.prefetch(buffer, "fc2", plan)

                fc1_refs = virtual_experts.gmm_weight_refs("fc1", transpose=True)
                fc1_out = hidden.new_empty((hidden.shape[0], weights[0].shape[0]))
                npu_gmm_v5_out(hidden.detach(), fc1_refs, fc1_out, plan.group_counts_2l)

                with torch.enable_grad():
                    fc1_leaf = fc1_out.detach().requires_grad_(True)
                    activated = virtual_experts.activation(fc1_leaf)
                probability = probs.unsqueeze(-1)
                weighted = (activated.detach() * probability).to(activated.dtype)

                fc2_refs = virtual_experts.gmm_weight_refs("fc2", transpose=True)
                strict = moonep_runtime.strict_zero_copy_enabled()
                z2 = hidden if strict else hidden.new_empty(hidden.shape)
                npu_gmm_v5_out(weighted, fc2_refs, z2.detach(), plan.group_counts_2l)
                moonep_runtime.activation_edge("Z2", z2)
                if strict:
                    ctx.mark_dirty(hidden)
                ctx.plan = plan
                ctx.manager_ref = weakref.ref(manager)
                # Dispatch returns an owned route tensor in both hidden storage modes.
                ctx.save_for_backward(saved_input, fc1_leaf, activated, weighted, probs, *weights)
                # These owners include the input carrier and the virtual expert
                # backing. Combine retires them after the final raw read.
                plan.forward_resources = (hidden, probs, virtual_experts, saved_input)
                return z2
            except Exception as exc:
                manager.fail_stop(plan, exc, tuple(locals().values()))
                raise

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            manager = ctx.manager_ref()
            if manager is None:
                raise RuntimeError("MoonEP manager disappeared before expert backward")
            plan = ctx.plan
            dummy, dummy_specs = [], []
            try:
                manager.require_backward_plan(plan)
                virtual_experts = manager.virtual_experts
                saved = ctx.saved_tensors
                saved_input, fc1_leaf, activated, weighted, probs = saved[:5]
                weights = saved[5:]
                if saved_input is None:
                    raise RuntimeError("MoonEP expert backward requires its saved Z1 input")
                # PyTorch saved_tensors enforces version checks for the
                # actual backward operands, as on the ordinary alltoall path.
                if saved_input is not plan.saved_input:
                    raise RuntimeError("MoonEP expert backward received a foreign saved Z1")
                buffer = moonep_runtime.get_moonep_buffer()
                moonep_runtime.caller_stream()
                counts = plan.group_counts_2l

                fc2_dgrad_refs = virtual_experts.gmm_weight_refs("fc2", transpose=False)
                grad_weighted = weighted.new_empty(weighted.shape)
                npu_gmm_v5_out(grad_output, fc2_dgrad_refs, grad_weighted, counts)
                virtual_experts.produce_and_publish(
                    buffer,
                    "fc2",
                    plan,
                    grad_output,
                    weighted,
                )
                virtual_experts.reduce(buffer, "fc2", plan)

                probability = probs.unsqueeze(-1)
                with torch.enable_grad():
                    grad_fc1 = torch.autograd.grad(
                        activated,
                        fc1_leaf,
                        (grad_weighted * probability).to(activated.dtype),
                        retain_graph=False,
                        create_graph=False,
                    )[0]
                grad_probs = (grad_weighted.float() * activated.detach().float()).sum(dim=-1).to(probs.dtype)

                virtual_experts.produce_and_publish(
                    buffer,
                    "fc1",
                    plan,
                    grad_fc1,
                    saved_input,
                )
                virtual_experts.reduce(buffer, "fc1", plan)

                z4 = None
                if plan.dispatch_backward_expected:
                    fc1_dgrad_refs = virtual_experts.gmm_weight_refs("fc1", transpose=False)
                    # Saved input is owned storage; Z4 must still target the
                    # symmetric carrier, after all same-Q0 Z3 consumers finish.
                    z4 = (
                        moonep_runtime.independent_activation_alias(buffer._ctx["hidden_buf_local"])
                        if moonep_runtime.strict_zero_copy_enabled()
                        else saved_input.new_empty(saved_input.shape)
                    )
                    npu_gmm_v5_out(grad_fc1, fc1_dgrad_refs, z4, counts)
                    moonep_runtime.activation_edge("Z4", z4)

                # Submit GR's fused WORLD, same-Q0 clears and Z4 before
                # publishing the DDP flag. Device consumers follow stream order.
                # Prepare locally while GMM/GR is in flight. Partial allocation
                # failures retain this rank's owner; fallbacks join its drain.
                _prepare_dummy_gradients(weights, dummy, dummy_specs)
                # Saved activations only serve the expert backward. Autograd
                # holds them through the submission flush at this boundary.
                moonep_runtime.end_experts_backward(plan, grad_output, weights, virtual_experts, z4, grad_probs)
                virtual_experts.finalize_grads()
                _validate_dummy_gradients(weights, dummy, dummy_specs)
                if not plan.dispatch_backward_expected:
                    manager.retire(plan)
                for parameter in weights:
                    if hasattr(parameter, "grad_added_to_main_grad"):
                        parameter.grad_added_to_main_grad = True
                return (z4, grad_probs, None, None, *dummy)
            except Exception as exc:
                manager.fail_stop(plan, exc, tuple(locals().values()))
                raise

    return Dispatch, Combine, Experts


_AUTOGRAD_TYPES = None


def _autograd_types():
    global _AUTOGRAD_TYPES
    if _AUTOGRAD_TYPES is None:
        _AUTOGRAD_TYPES = _types()
    return _AUTOGRAD_TYPES


def dispatch_apply(hidden, probs, indices, counts, manager):
    """Run MoonEP dispatch autograd and register the resulting activation edge."""
    from . import moonep_runtime

    dispatch_backward_expected, expert_backward_expected = _backward_expectations(
        hidden, probs, manager.virtual_experts
    )
    try:
        z1, dispatched_probs = _autograd_types()[0].apply(
            hidden,
            probs,
            indices,
            counts,
            manager,
            dispatch_backward_expected,
            expert_backward_expected,
        )
        plan = manager.forward_plan()
        moonep_runtime.activation_edge("Z1", z1)
        return z1, dispatched_probs, plan
    except Exception as exc:
        manager.fail_stop(None, exc, tuple(locals().values()))
        raise


def combine_apply(expert_output, manager, plan):
    """Combine expert outputs through MoonEP's combine autograd."""
    return _autograd_types()[1].apply(expert_output, plan, manager)


def moonep_grouped_mlp_forward_wrapper(forward):
    """Replace grouped expert forward with MoonEP's exact-plan expert computation."""

    @wraps(forward)
    def wrapper(experts, hidden, tokens_per_expert, probs, *args, **kwargs):
        manager_ref = getattr(experts, "_mindspeed_moonep_manager_ref", None)
        if manager_ref is None:
            return forward(experts, hidden, tokens_per_expert, probs, *args, **kwargs)
        if args or kwargs:
            raise RuntimeError("MoonEP routed experts do not accept extra forward arguments")
        manager = manager_ref()
        if manager is None:
            raise RuntimeError("MoonEP manager disappeared before expert forward")
        plan = manager.forward_plan()
        if tokens_per_expert is not plan.group_counts_2l:
            raise RuntimeError("MoonEP counts are not the original plan Tensor")
        weights = manager.virtual_experts.source_parameters
        output = _autograd_types()[2].apply(hidden, probs, plan, manager, *weights)
        return output, None

    return wrapper
