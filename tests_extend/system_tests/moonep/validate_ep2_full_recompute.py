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
# SPDX-License-Identifier: Apache-2.0

r"""Compare baseline and full activation recompute for two real MoonEP layers.

From the MindSpeed root with the PR's Megatron Core and MoonEP/SHMEM environment:
    PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}" TASK_QUEUE_ENABLE=2 ASCEND_LAUNCH_BLOCKING=0 \
        torchrun --standalone --nproc-per-node=2 \
        tests_extend/system_tests/moonep/validate_ep2_full_recompute.py
"""

import argparse
import os
from unittest.mock import patch
from types import SimpleNamespace

import torch
import torch.distributed as dist


SEQ_LENGTH = 64
HIDDEN_SIZE = 128
FFN_SIZE = 128


def unexpected_fallback(*args, **kwargs):
    raise AssertionError("MoonEP grouped MLP fell back to a different expert path")


class MoELayer(torch.nn.Module):
    def __init__(self, group, config, device, generator):
        super().__init__()
        from mindspeed.core.transformer.moe.moonep.moonep_executor import moonep_grouped_mlp_forward_wrapper
        from mindspeed.core.transformer.moe.moonep.virtual_expert_load_balancer import VirtualExpertLoadBalancer

        self.experts = torch.nn.Module()
        self.experts.activation_func = torch.nn.functional.silu
        for name, shape in (("linear_fc1", (2 * FFN_SIZE, HIDDEN_SIZE)), ("linear_fc2", (HIDDEN_SIZE, FFN_SIZE))):
            linear = torch.nn.Module()
            values = torch.randn(shape, generator=generator) * 0.05
            weight = torch.nn.Parameter(values.to(device=device, dtype=torch.bfloat16))
            weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
            linear.register_parameter("weight0", weight)
            self.experts.add_module(name, linear)
        self.router = torch.nn.Parameter((torch.randn(HIDDEN_SIZE, 2, generator=generator) * 0.05).to(device))
        # Every rank sends tokens to both experts, including the remote expert.
        self.register_buffer("routing_map", torch.ones(SEQ_LENGTH, 2, dtype=torch.bool, device=device))
        self.manager = VirtualExpertLoadBalancer(group=group, num_local_experts=1, num_experts=2, config=config)
        self.manager.bind_experts(self.experts)
        self.grouped = moonep_grouped_mlp_forward_wrapper(unexpected_fallback)
        self.calls = [0, 0]

    def forward(self, hidden_states, **kwargs):
        self.calls[int(torch.is_grad_enabled())] += 1
        probs = torch.softmax(hidden_states.float() @ self.router, dim=-1)
        self.manager.setup_metadata(self.routing_map, probs)
        dispatched = self.manager.dispatch(hidden_states)
        output, _ = self.grouped(
            self.experts,
            dispatched,
            self.manager.tokens_per_expert,
            self.manager.dispatched_probs,
        )
        return hidden_states + self.manager.finalize_output(self.manager.combine(output))


def run_case(method, block, microbatches, checkpointed_forward, runtime, virtual_experts):
    block.config.recompute_method = method
    for layer in block.layers:
        layer.calls = [0, 0]
        layer.zero_grad(set_to_none=True)
        for weight in layer.experts.parameters():
            weight.main_grad.zero_()

    results = {}
    in_flight = []
    for source, grad_output in microbatches:
        hidden = source.detach().clone().requires_grad_(True)
        output = hidden
        if method is None:
            for layer in block.layers:
                output = layer(output)
        else:
            output = checkpointed_forward(
                block,
                hidden_states=hidden,
                attention_mask=None,
                context=None,
                context_mask=None,
                rotary_pos_emb=None,
                attention_bias=None,
                packed_seq_params=None,
                use_inner_quantization_context=False,
            )
        in_flight.append((hidden, output, grad_output))

    expected_no_grad = {None: (0, 0), "uniform": (2, 2), "block": (2, 0)}[method]
    expected_plans = len(block.layers) * len(microbatches) - sum(expected_no_grad)
    assert virtual_experts.active_exact_plan_count == expected_plans, f"{method}: unexpected forward plan count"
    for hidden, output, grad_output in reversed(in_flight):
        output.backward(grad_output)
    assert virtual_experts.active_exact_plan_count == 0, f"{method}: backward left active MoonEP plans"
    runtime.checkpoint_drain()
    assert not runtime._PENDING_COMPLETIONS, f"{method}: checkpoint drain left pending completions"

    for i, (layer, no_grad) in enumerate(zip(block.layers, expected_no_grad)):
        assert layer.calls == [no_grad, len(microbatches)], f"{method}: layer {i} calls were {layer.calls}"
        results[f"layer {i} router grad"] = layer.router.grad
        for name, weight in layer.experts.named_parameters():
            results[f"layer {i} {name} main_grad"] = weight.main_grad
    for i, (hidden, output, _) in enumerate(in_flight):
        results[f"microbatch {i} output"] = output
        results[f"microbatch {i} input grad"] = hidden.grad

    snapshots = {}
    for name, tensor in results.items():
        assert tensor is not None, f"{method}: {name} is missing"
        snapshots[name] = tensor.detach().to(device="cpu", dtype=torch.float32, copy=True)
        assert torch.isfinite(snapshots[name]).all(), f"{method}: {name} is non-finite"
        assert torch.count_nonzero(snapshots[name]), f"{method}: {name} is zero"
    return snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    if os.environ.get("WORLD_SIZE") != "2":
        parser.error("launch with torchrun --standalone --nproc-per-node=2")

    from torch_npu.contrib import transfer_to_npu  # noqa: F401

    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.tensor_parallel import checkpoint
    from megatron.core.tensor_parallel import random as core_rng

    from mindspeed.core.transformer.moe.moonep import moonep_runtime as runtime
    from mindspeed.core.transformer.moe.moonep.virtual_expert_load_balancer import _VirtualExperts

    device = torch.device(f"npu:{os.environ['LOCAL_RANK']}")
    torch.npu.set_device(device)
    dist.init_process_group(backend="hccl")
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        create_gloo_process_groups=False,
    )
    # transfer_to_npu maps the public APIs but Core imports this private CUDA helper directly.
    core_rng._lazy_call = torch.npu._lazy_call
    tensor_parallel.model_parallel_cuda_manual_seed(2026)
    group = parallel_state.get_expert_model_parallel_group()
    rank = dist.get_rank()
    generator = torch.Generator().manual_seed(2026 + rank)
    config = SimpleNamespace(
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="moonep",
        moe_router_topk=2,
        num_moe_experts=2,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        seq_length=SEQ_LENGTH,
        micro_batch_size=1,
        hidden_size=HIDDEN_SIZE,
        bf16=True,
        moe_grouped_gemm=True,
        gemm_gradient_accumulation_fusion=True,
        gated_linear_unit=True,
        overlap_grad_reduce=False,
        fp8=False,
        fp4=False,
        distribute_saved_activations=False,
        recompute_num_layers=1,
    )
    layers = [MoELayer(group, config, device, generator) for _ in range(2)]
    block = SimpleNamespace(layers=layers, config=config, num_layers_per_pipeline_rank=len(layers))
    values = torch.randn(2, 2, SEQ_LENGTH, HIDDEN_SIZE, generator=generator).to(device, torch.bfloat16)
    microbatches = list(values)

    def checkpointed_forward(block, hidden_states, **_):
        if block.config.recompute_method == "uniform":
            for layer in block.layers:
                hidden_states = checkpoint(layer, False, hidden_states)
            return hidden_states
        hidden_states = checkpoint(block.layers[0], False, hidden_states)
        return block.layers[1](hidden_states)

    with patch("mindspeed.args_utils.get_full_args", return_value=config):
        runtime.initialize_moonep()
        baseline = run_case(None, block, microbatches, checkpointed_forward, runtime, _VirtualExperts)
        for method in ("uniform", "block"):
            actual = run_case(method, block, microbatches, checkpointed_forward, runtime, _VirtualExperts)
            for name, expected in baseline.items():
                torch.testing.assert_close(
                    actual[name],
                    expected,
                    rtol=0.01,
                    atol=0.002,
                    msg=lambda reason, method=method, name=name: f"rank {rank}, {method}, {name}: {reason}",
                )
            print(f"rank {rank}: full {method} matched the no-recompute baseline", flush=True)
        runtime.close_moonep()
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
