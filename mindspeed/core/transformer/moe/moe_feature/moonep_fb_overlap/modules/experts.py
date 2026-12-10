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

"""Expert Autograd tape and call-local delayed wgrad, without communication state."""

from contextlib import contextmanager
from functools import lru_cache
from dataclasses import dataclass, field

from ....moonep.virtual_expert_load_balancer import VirtualExpertPlan as BaseVirtualExpertPlan
from ..plan_types import GenerationKey
from . import compute


@dataclass(slots=True)
class FBVirtualExpertPlan(BaseVirtualExpertPlan):
    """Only FB identity and the call-local Autograd collector extend the PR plan."""

    execution_key: GenerationKey | None = None
    exact_graph_ref: object = None
    # FB replays Dispatch from the original input; synchronous MoonEP now owns
    # a saved Z1 instead. Keep replay state local to this FB plan extension.
    replay_input_refs: tuple = ()
    replay_input_signatures: tuple = ()
    _expert_backward_call: tuple | None = field(default=None, init=False, repr=False, compare=False)


def forward_fc1(session, hidden, sources, slot, counts):
    from mindspeed.ops.moonep_gmm import npu_gmm_v5_out

    shape = (hidden.shape[0], sources[0].shape[0])
    if session.get("step_plan", {}).get("backward_keys"):
        # F0 and F1 may both remain live when B0 starts.
        out = hidden.new_empty(shape)
    else:
        if session["fc1_out"] is None or tuple(session["fc1_out"].shape) != shape:
            session["fc1_out"] = hidden.new_empty(shape)
        out = session["fc1_out"]
    # Keep the original Parameters on the tape; native math receives only aliases.
    refs = tuple(weight.detach().t() for weight in (*sources, *tuple(slot)))
    npu_gmm_v5_out(hidden.detach(), refs, out.detach(), counts)
    return out


def expert_activation(fc1_out, experts):
    """SiTU is owned by the model module; ordinary TE SiLU is a scalar SwiGLU gate."""
    if getattr(experts, 'activation_kind', 'swiglu') == 'situ':
        return experts.activation(fc1_out)
    if getattr(experts, 'activation_kind', 'swiglu') != 'swiglu':
        raise ValueError('unsupported MoonEP expert activation protocol')
    import torch.nn.functional as F

    gate, linear = fc1_out.chunk(2, dim=-1)
    return F.silu(gate) * linear


def forward_activate(fc1_out, probs, experts):
    activated = expert_activation(fc1_out, experts)
    weighted = (activated * probs.unsqueeze(-1)).to(activated.dtype)
    return activated, weighted


def forward_fc2(weighted, sources, slot, counts, out):
    from mindspeed.ops.moonep_gmm import npu_gmm_v5_out

    refs = tuple(weight.detach().t() for weight in (*sources, *tuple(slot)))
    npu_gmm_v5_out(weighted.detach(), refs, out.detach(), counts)


@contextmanager
def expert_backward(expert_plan, *, weights=(), output=None):
    """Supply already ordered weights/dX bank; collect only this call's dW tasks."""
    # The Autograd worker and the schedule can run on different threads.
    if expert_plan._expert_backward_call is not None:
        raise RuntimeError('expert backward collector is already active for this plan')
    tasks = []
    expert_plan._expert_backward_call = (expert_plan, weights, output, tasks)
    try:
        yield tasks
    finally:
        expert_plan._expert_backward_call = None


def _backward_call(expert_plan):
    call = expert_plan._expert_backward_call
    if call is None or call[0] is not expert_plan:
        raise RuntimeError('expert backward requires this exact call and a local dW collector')
    return call


def run_wgrad_task(task, *, restored_input=None, remote_targets=(), scratch=None):
    """Consume one delayed task. Communication is owned by the calling schedule."""
    import torch

    kind, x, dy, targets, groups, fusion = task
    x = restored_input if x is None else x
    if x is None:
        raise RuntimeError('FC1 wgrad requires the restored original expert input')
    with torch.no_grad():
        if kind == 'routed':
            from mindspeed.ops.moonep_gmm import npu_grouped_matmul_add_fp32_out

            compute.require_segment(targets)
            if scratch is None:
                raise RuntimeError('routed wgrad requires session-owned FP32 scratch')
            targets = targets + tuple(remote_targets)
            shape = tuple(targets[0].shape)
            contribution = scratch[: len(targets) * shape[0] * shape[1]].view(len(targets), *shape)
            contribution.zero_()
            npu_grouped_matmul_add_fp32_out(dy.detach(), x.detach(), contribution.detach(), groups)
            for target, value in zip(targets, contribution.unbind(0)):
                target.add_(value)
        elif fusion:
            import fused_weight_gradient_mlp_cuda

            if targets.dtype == torch.float32:
                fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(x, dy, targets)
            else:
                fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16(x, dy, targets)
        else:
            targets.add_(dy.t().matmul(x))


@lru_cache(maxsize=1)
def _get_autograd_functions():
    import torch
    from .. import session as fb_session

    class RoutedExperts(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, probs, expert_plan, experts, buffers):
            slots, out, before_output, after_input = buffers
            session = fb_session.get_session()
            weights = tuple(experts.weight_refs('fc1')) + tuple(experts.weight_refs('fc2'))
            counts = expert_plan.group_counts_2l
            owners = []
            with compute.segment(experts, ctx, hidden, probs, expert_plan, buffers, owners):
                fc1 = forward_fc1(session, hidden, experts.weight_refs('fc1'), slots[0], counts)
                owners.append(fc1)
                if after_input is not None:
                    after_input(hidden)
                activated, weighted = forward_activate(fc1, probs, experts)
                owners.extend((activated, weighted))
                if before_output is not None:
                    before_output()
                forward_fc2(weighted, experts.weight_refs('fc2'), slots[1], counts, out)
                ctx.expert_plan, ctx.experts = expert_plan, experts
                ctx.versions = tuple((w._version, w.data_ptr()) for w in weights)
                # Forward activation banks are released before B. Keep an owned
                # probability snapshot, never a view of their reusable storage.
                ctx.save_for_backward(fc1, weighted, probs.clone(), *weights)
            return out

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, dy):
            from mindspeed.ops.moonep_gmm import npu_gmm_v5_out
            from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import run_graph_backward

            expert_plan, slots, out, tasks = _backward_call(ctx.expert_plan)
            if len(slots) != 2 or out is None:
                raise RuntimeError('routed backward requires prefetched weights and the current dX bank')
            fc1, weighted, probs, *weights = ctx.saved_tensors
            if tuple((w._version, w.data_ptr()) for w in weights) != ctx.versions:
                raise RuntimeError('expert Parameter changed between forward and backward')
            experts, counts = ctx.experts, expert_plan.group_counts_2l
            owners = []
            with compute.segment(experts, ctx, ctx.saved_tensors, dy, expert_plan, slots, out, tasks, owners):
                dweighted = torch.empty_like(weighted)
                owners.append(dweighted)
                fc2_refs = tuple(weight.detach() for weight in (*experts.weight_refs('fc2'), *tuple(slots[1])))
                npu_gmm_v5_out(dy.detach(), fc2_refs, dweighted.detach(), counts)
                with torch.enable_grad():
                    leaf = fc1.detach().requires_grad_(True)
                    activation = expert_activation(leaf, experts)
                    owners.extend((leaf, activation))
                run_graph_backward(
                    (activation, None),
                    (dweighted * probs[:, None]).to(activation.dtype),
                    keep_graph=True,
                    keep_grad=True,
                )
                dfc1 = leaf.grad
                owners.append(dfc1)
                dprobs = (dweighted.float() * activation.detach().float()).sum(-1).to(probs.dtype)
                owners.append(dprobs)
                fc1_refs = tuple(weight.detach() for weight in (*experts.weight_refs('fc1'), *tuple(slots[0])))
                npu_gmm_v5_out(dfc1.detach(), fc1_refs, out.detach(), counts)
                tasks.extend(
                    (
                        ('routed', weighted, dy, experts.grad_targets('fc2'), expert_plan.prefix, False),
                        ('routed', None, dfc1, experts.grad_targets('fc1'), expert_plan.prefix, False),
                    )
                )
            return out, dprobs, None, None, None

    return (RoutedExperts,)


def routed_forward(hidden, probs, expert_plan, experts, slots, out, *, before_output=None, after_input=None):
    # The bank is a backend output, not an Autograd input/edge. Do not mutate
    # the runtime's persistent Tensor wrapper when attaching its grad_fn.
    return _get_autograd_functions()[0].apply(
        hidden, probs, expert_plan, experts, (slots, out.detach(), before_output, after_input)
    )
