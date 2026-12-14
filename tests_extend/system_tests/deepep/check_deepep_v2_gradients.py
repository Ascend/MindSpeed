# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

"""Compare Ascend DeepEP V2 forward and gradients with an exact small CPU oracle."""

import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from mindspeed.core.transformer.moe.deepep.deepep_v2 import (
    DeepEPV2Combine,
    DeepEPV2Dispatch,
    close_elastic_buffer,
    get_elastic_buffer,
)


def run_batch(buffer, device, rank, size, shift):
    num_tokens, hidden, num_experts = 8, 6144, 32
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
        buffer, device_x, indices.to(device), device_p, num_experts, 32, False, False
    )
    local_experts = num_experts // size
    assert handle.do_expand and len(counts) == local_experts
    local_scales = torch.repeat_interleave(expert_scales[rank * local_experts : (rank + 1) * local_experts], counts)
    values = (recv_x.float() * (recv_p * local_scales.to(device)).unsqueeze(1)).to(torch.bfloat16)
    actual = DeepEPV2Combine.apply(buffer, values, handle, False, False)

    reference_x = inputs.requires_grad_()
    reference_p = probs.requires_grad_()
    route_scales = torch.where(indices >= 0, expert_scales[indices.clamp_min(0)], 0.0)
    expected = reference_x.float() * (reference_p * route_scales).sum(1, keepdim=True)
    return actual, expected.to(torch.bfloat16), (device_x, device_p), (reference_x, reference_p)


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        group = dist.group.WORLD
        rank = group.rank()
        if group.size() not in (2, 8):
            raise ValueError("Run this smoke test with two or eight ranks.")
        buffer = get_elastic_buffer(group, 64, 6144, 8)
        if buffer.transport != "udma":
            raise RuntimeError(f"Expected the UDMA transport, got {buffer.transport!r}")
        if rank == 0:
            print(f"V2_BUFFER type={type(buffer).__module__}.{type(buffer).__name__}", flush=True)

        # Keep two forward handles alive until both backward graphs run.
        batches = [run_batch(buffer, device, rank, group.size(), shift) for shift in range(2)]
        actual_inputs = [tensor for batch in batches for tensor in batch[2]]
        reference_inputs = [tensor for batch in batches for tensor in batch[3]]
        actual_grads = torch.autograd.grad(sum(batch[0].float().sum() for batch in batches), actual_inputs)
        reference_grads = torch.autograd.grad(sum(batch[1].float().sum() for batch in batches), reference_inputs)
        for actual, expected, _, _ in batches:
            torch.testing.assert_close(actual.detach().cpu(), expected, rtol=0, atol=0)
        for actual, expected in zip(actual_grads, reference_grads):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        print(f"V2_SMOKE_OK rank={rank} transport={buffer.transport}", flush=True)
        close_elastic_buffer()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
