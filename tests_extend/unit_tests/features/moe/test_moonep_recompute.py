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

"""Full reentrant checkpoint regression with actual MoonEP Python execution.

Three independent expert models share the fixture's communication arena; an
ordinary dense layer and per-layer routers also participate in backward.
Transport/GMM/completion and DDP rules are explicit CPU fixtures, not native,
collective, or real Transformer/TE/DDP evidence.
"""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from test_moonep_contract import _args
from test_moonep_autograd import chain, _strict_chain, _inputs, _DDPRuleFixture
from mindspeed.core.transformer.moe.moonep import moonep_executor as executor
from mindspeed.core.transformer.moe.moonep import moonep_runtime as runtime
from mindspeed.core.transformer.moe.moonep import virtual_expert_load_balancer as ve
from mindspeed.core.transformer.moe.moonep.moonep_contract import validate_moonep_args


class _MoELayer(torch.nn.Module):
    def __init__(self, context, index):
        super().__init__()
        self.experts = torch.nn.Module()
        self.experts.activation_func = torch.nn.functional.silu
        for name in ("linear_fc1", "linear_fc2"):
            linear = torch.nn.Module()
            original = getattr(context.model, name).weight0.detach()
            parameter = torch.nn.Parameter(original * (1 + index * .125))
            parameter.main_grad = torch.zeros_like(parameter, dtype=torch.float32)
            linear.register_parameter("weight0", parameter)
            self.experts.add_module(name, linear)
        self.router = torch.nn.Parameter(torch.tensor([[.125], [-.25]]) * (index + 1))
        self.manager = ve.VirtualExpertLoadBalancer(
            group=context.buffer._ctx["group"], num_local_experts=1,
            num_experts=2, config=SimpleNamespace(moe_router_topk=1))
        self.manager.bind_experts(self.experts)
        self.manager.virtual_experts.prepare_bindings(context.buffer)
        self.grouped = executor.moonep_grouped_mlp_forward_wrapper(
            lambda *a: pytest.fail("unexpected expert fallback"))

    def forward(self, hidden):
        probabilities = torch.sigmoid(hidden.float() @ self.router)
        self.manager.setup_metadata(torch.zeros(4, 1, dtype=torch.int32), probabilities)
        dispatched = self.manager.dispatch(hidden)
        output, _ = self.grouped(self.experts, dispatched, self.manager.tokens_per_expert,
                                 self.manager.dispatched_probs)
        output = self.manager.combine(output)
        return hidden + self.manager.finalize_output(output) * .125


def _run_layers(layers, hidden, start, end):
    for layer in layers[start:end]:
        hidden = layer(hidden)
    return hidden


def _full_checkpoint(layers, hidden, method, count):
    if method == "uniform":
        for start in range(0, len(layers), count):
            end = min(start + count, len(layers))
            def chunk(value, start=start, end=end):
                return _run_layers(layers, value, start, end)
            hidden = checkpoint(chunk, hidden, use_reentrant=True)
    else:
        for index, layer in enumerate(layers):
            hidden = checkpoint(layer, hidden, use_reentrant=True) if index < count else layer(hidden)
    return hidden


@pytest.mark.parametrize("mode", ["copy", "root", "view"])
@pytest.mark.parametrize("method,count", [
    ("uniform", 1), ("uniform", 2), ("uniform", 3), ("uniform", 4),
    ("block", 1), ("block", 2), ("block", 3), ("block", 4),
])
@pytest.mark.parametrize("zero_out", [False, True])
def test_full_checkpoint_independent_experts_and_dense_layer(chain, monkeypatch, mode, method, count, zero_out):
    # CPU-only inputs fall back to the default device for checkpoint autocast.
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    validate_moonep_args(_args(recompute_granularity="full", recompute_method=method,
                              recompute_num_layers=count))
    c = chain if mode == "copy" else _strict_chain(chain, monkeypatch, mode == "view")
    with torch.device("cpu"):
        experts = [_MoELayer(c, index) for index in range(3)]
        dense = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            dense.weight.copy_(torch.tensor([[.875, .125], [-.125, .75]], dtype=torch.bfloat16))
        layers = torch.nn.ModuleList([experts[0], dense, experts[1], experts[2]])
    parameters = list(layers.parameters())
    canonical = [p for layer in experts for p in layer.manager.virtual_experts.source_parameters]
    assert len({p.data_ptr() for p in canonical}) == 6
    ddp = _DDPRuleFixture(canonical, zero_out=zero_out, overlap=True)
    monkeypatch.setattr(runtime, '_DEFER_EXPERTS_BACKWARD', False)
    plans = []
    for layer in experts:
        accept = layer.manager.accept_forward_plan
        def tracked(plan, accept=accept):
            plans.append(plan)
            return accept(plan)
        monkeypatch.setattr(layer.manager, "accept_forward_plan", tracked)
    results = []
    for replay in (False, True):
        plans.clear()
        c.buffer.events.clear()
        ddp.seen.clear()
        ddp.ready.clear()
        for parameter in parameters:
            parameter.grad = None
            if hasattr(parameter, "main_grad"):
                parameter.main_grad.fill_(.375)
                parameter.grad_added_to_main_grad = False
        outputs = []
        for microbatch in range(2):
            x, _, dy = _inputs(scale=microbatch + 1)
            original_start = len(plans)
            before = [p.main_grad.clone() for p in canonical]
            with ddp.no_sync() if microbatch == 0 else nullcontext():
                output = (_full_checkpoint(layers, x, method, count) if replay
                          else _run_layers(layers, x, 0, len(layers)))
                originals = plans[original_start:]
                assert len(originals) == 3
                replays = 3 if method == "uniform" else sum(i < count for i in (0, 2, 3))
                if replay:
                    assert sum(not plan.expert_backward_expected for plan in originals) == replays
                    assert sum(plan.retired for plan in originals) == replays
                    assert ve._VirtualExperts.active_exact_plan_count == 3 - replays
                assert all(torch.equal(p.main_grad, old) for p, old in zip(canonical, before))
                output.backward(dy)
            outputs.append((output.detach().clone(), x.grad.clone()))
            assert len(plans) - original_start == 3 + (replays if replay else 0)
            assert len({id(plan) for plan in plans}) == len(plans)
            assert all(plan.retired and plan.saved_input is None for plan in plans)
            assert all(plan.forward_resources is None and plan.backward_resources is None for plan in plans)
            assert all(layer.manager._plan is None for layer in experts)
            assert runtime._FATAL_ERROR is None
            assert ve._VirtualExperts.active_exact_plan_count == 0
        assert sum(event[0] == "gr" for event in c.buffer.events) == 12
        assert len(ddp.seen) == 12 and len(ddp.ready) == 6
        assert all(p.grad is None for p in canonical)
        runtime.checkpoint_drain()
        assert not runtime._PENDING_COMPLETIONS
        grads = [p.main_grad.clone() if hasattr(p, "main_grad") else p.grad.clone() for p in parameters]
        results.append((outputs, grads))
    for ordinary, recomputed in zip(results[0][0], results[1][0]):
        for a, b in zip(ordinary, recomputed):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
