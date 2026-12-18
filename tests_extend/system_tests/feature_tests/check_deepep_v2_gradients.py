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

"""Compare Ascend DeepEP V2 forward and gradients with an exact small CPU oracle."""

import os
from argparse import ArgumentParser

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from mindspeed.core.transformer.moe.deepep_v2 import (
    DeepEPV2Combine,
    DeepEPV2Dispatch,
    get_elastic_buffer,
)


def run_batch(buffer, device, rank, shift, num_tokens):
    hidden, num_experts = 6144, 32
    rows = torch.arange(num_tokens)
    picks = torch.tensor([0, 1, 4, 6, 8, 9, 12, 14])
    indices = ((rank * 4 + rows[:, None] * 3 + picks + shift) % num_experts).long()
    indices[shift] = -1
    indices[1 - shift, 5:] = -1
    probs = ((rows[:, None] + torch.arange(8) + shift) % 2 + 1).float() / 8
    elements = torch.arange(num_tokens * hidden).reshape(num_tokens, hidden)
    inputs = ((elements + rank + shift) % 3 / 8).to(torch.bfloat16)
    expert_scales = torch.tensor([1.0, 2.0, 4.0, 2.0] * 8)

    device_x = inputs.to(device).requires_grad_()
    device_p = probs.to(device).requires_grad_()
    recv_x, recv_p, counts, handle = DeepEPV2Dispatch.apply(
        buffer, device_x, indices.to(device), device_p, num_experts, 32, True, True
    )
    assert handle.do_expand and len(counts) == 4
    local_scales = torch.repeat_interleave(expert_scales[rank * 4 : rank * 4 + 4], counts)
    values = (recv_x.float() * (recv_p * local_scales.to(device)).unsqueeze(1)).to(torch.bfloat16)
    actual = DeepEPV2Combine.apply(buffer, values, handle, True, True)

    reference_x = inputs.requires_grad_()
    reference_p = probs.requires_grad_()
    route_scales = torch.where(indices >= 0, expert_scales[indices.clamp_min(0)], 0.0)
    expected = reference_x.float() * (reference_p * route_scales).sum(1, keepdim=True)
    return actual, expected.to(torch.bfloat16), (device_x, device_p), (reference_x, reference_p)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--machine-type", choices=("auto", "global_clos"), default="auto")
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        group = dist.group.WORLD
        rank = group.rank()
        if group.size() != 8:
            raise ValueError("Run this smoke test with one group of eight ranks.")
        first_batch_tokens = 8 + rank % 2
        buffer = get_elastic_buffer(group, first_batch_tokens, 6144, 8, machine_type=args.machine_type)
        if buffer.machine_type != "global_clos" or buffer.transport != "udma":
            raise RuntimeError(f"Expected Global Clos UDMA, got {buffer.machine_type!r} / {buffer.transport!r}")
        assert buffer.num_max_tokens_per_rank == 9
        if rank == 0:
            print(f"V2_BUFFER selection={buffer.machine_selection} transport={buffer.transport}", flush=True)

        # Share the workspace across different local lengths and keep both
        # forward handles alive until their backward graphs run.
        batches = []
        for shift in range(2):
            num_tokens = first_batch_tokens - shift
            assert get_elastic_buffer(group, num_tokens, 6144, 8, machine_type=args.machine_type) is buffer
            batches.append(run_batch(buffer, device, rank, shift, num_tokens))
        actual_inputs = [tensor for batch in batches for tensor in batch[2]]
        reference_inputs = [tensor for batch in batches for tensor in batch[3]]
        actual_grads = torch.autograd.grad(
            sum(batch[0].float().sum() for batch in batches), actual_inputs
        )
        reference_grads = torch.autograd.grad(
            sum(batch[1].float().sum() for batch in batches), reference_inputs
        )
        for actual, expected, _, _ in batches:
            torch.testing.assert_close(actual.detach().cpu(), expected, rtol=0, atol=0)
        for actual, expected in zip(actual_grads, reference_grads):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        print(f"V2_SMOKE_OK rank={rank} transport={buffer.transport}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
