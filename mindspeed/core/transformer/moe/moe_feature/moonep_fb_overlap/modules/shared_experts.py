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

"""Shared expert computation and Autograd; dW uses the exact plan's collector."""

from contextlib import nullcontext
from functools import lru_cache

from .experts import _backward_call


@lru_cache(maxsize=1)
def _get_autograd_functions():
    import torch

    class SharedFC1(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, weights, config, expert_plan, build_graph):
            fc1 = torch.nn.functional.linear(hidden, weights[0].detach())
            # Autograd disables grad inside Function.forward, so the caller
            # supplies its mode for the saved SwiGLU backward graph.
            with torch.enable_grad() if build_graph else nullcontext():
                leaf = fc1.detach().requires_grad_(True) if build_graph else fc1
                if getattr(config, 'bias_activation_fusion', False):
                    from megatron.core.fusions.fused_bias_swiglu import bias_swiglu_impl

                    activation = bias_swiglu_impl(leaf, None, getattr(config, 'activation_func_fp8_input_store', False))
                else:
                    gate, value = leaf.chunk(2, -1)
                    activation = torch.nn.functional.silu(gate) * value
            if build_graph:
                ctx.save_for_backward(hidden, leaf, activation, *weights)
                ctx.versions = tuple((w._version, w.data_ptr()) for w in weights)
                ctx.config, ctx.expert_plan = config, expert_plan
                ctx.target = getattr(weights[0], 'main_grad', None)
                ctx.target_address = ctx.target.data_ptr() if ctx.target is not None else None
            return activation.detach()

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, dy):
            from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import run_graph_backward

            hidden, leaf, activation, *weights = ctx.saved_tensors
            if tuple((w._version, w.data_ptr()) for w in weights) != ctx.versions:
                raise RuntimeError('shared Parameters changed before backward')
            if weights[0].main_grad is not ctx.target or ctx.target.data_ptr() != ctx.target_address:
                raise RuntimeError('shared FC1 main_grad changed before backward')
            run_graph_backward((activation, None), dy, keep_graph=True, keep_grad=True)
            dx = leaf.grad @ weights[0].detach()
            _backward_call(ctx.expert_plan)[3].append(
                (
                    'shared',
                    hidden,
                    leaf.grad,
                    weights[0].main_grad,
                    None,
                    getattr(ctx.config, 'gradient_accumulation_fusion', False),
                )
            )
            return dx, None, None, None, None

    class SharedFC2(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, weights, config, expert_plan):
            ctx.save_for_backward(hidden, *weights)
            ctx.config, ctx.expert_plan = config, expert_plan
            ctx.versions = tuple((w._version, w.data_ptr()) for w in weights)
            ctx.target = getattr(weights[1], 'main_grad', None)
            ctx.target_address = ctx.target.data_ptr() if ctx.target is not None else None
            return torch.nn.functional.linear(hidden, weights[1].detach())

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, dy):
            hidden, *weights = ctx.saved_tensors
            if tuple((w._version, w.data_ptr()) for w in weights) != ctx.versions:
                raise RuntimeError('shared Parameters changed before backward')
            if weights[1].main_grad is not ctx.target or ctx.target.data_ptr() != ctx.target_address:
                raise RuntimeError('shared FC2 main_grad changed before backward')
            dx = dy @ weights[1].detach()
            _backward_call(ctx.expert_plan)[3].append(
                (
                    'shared',
                    hidden,
                    dy,
                    weights[1].main_grad,
                    None,
                    getattr(ctx.config, 'gradient_accumulation_fusion', False),
                )
            )
            return dx, None, None, None

    return SharedFC1, SharedFC2


def shared_fc1(hidden, layer, expert_plan, weights):
    import torch

    hidden = hidden.reshape(-1, hidden.shape[-1])
    if getattr(layer.config, 'sequence_parallel', False):
        from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

        hidden = gather_from_sequence_parallel_region(hidden, group=layer.mlp.shared_experts.tp_group)
    return _get_autograd_functions()[0].apply(
        hidden, weights, layer.mlp.shared_experts.config, expert_plan, torch.is_grad_enabled()
    )


def shared_fc2(hidden, layer, expert_plan, weights):
    output = _get_autograd_functions()[1].apply(hidden, weights, layer.mlp.shared_experts.config, expert_plan)
    if getattr(layer.config, 'sequence_parallel', False):
        from megatron.core.tensor_parallel.mappings import reduce_scatter_to_sequence_parallel_region

        output = reduce_scatter_to_sequence_parallel_region(output, group=layer.mlp.shared_experts.tp_group)
    return output
