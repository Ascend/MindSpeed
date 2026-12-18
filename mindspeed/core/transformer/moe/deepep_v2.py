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

"""Ascend DeepEP V2 ElasticBuffer integration for expanded MoE dispatch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from deep_ep import ElasticBuffer, EPHandle

_elastic_buffer: ElasticBuffer | None = None
_elastic_buffer_layout: tuple[torch.distributed.ProcessGroup, int, int, str] | None = None


def get_elastic_buffer(
    group: torch.distributed.ProcessGroup,
    num_tokens: int,
    hidden: int,
    topk: int,
    *,
    max_tokens: int | None = None,
    capacity_hint: int = 0,
    machine_type: str = "auto",
) -> ElasticBuffer:
    """Allocate once for the communication layout and reuse sufficient capacity."""
    global _elastic_buffer, _elastic_buffer_layout
    layout = (group, hidden, topk, machine_type)
    if _elastic_buffer is not None:
        if _elastic_buffer_layout != layout:
            raise RuntimeError(
                "DeepEP V2 requires a fixed communication group, hidden size, top-k and machine selection per process."
            )
        _check_token_capacity(max(num_tokens, max_tokens or 0), _elastic_buffer.num_max_tokens_per_rank)
        return _elastic_buffer

    try:
        from deep_ep import ElasticBuffer
    except ImportError as error:
        raise ImportError("The deepepv2 backend requires Ascend DeepEP with ElasticBuffer.") from error

    # Symmetric SHMEM allocation needs one capacity for the whole group. Gather
    # once so ranks with different input lengths allocate or fail together.
    requirements = [None] * group.size()
    torch.distributed.all_gather_object(requirements, (num_tokens, max_tokens, capacity_hint), group=group)
    if len({limit for _, limit, _ in requirements}) != 1:
        raise ValueError("DeepEP V2 ranks must use the same token capacity limit.")
    required_tokens = max(tokens for tokens, _, _ in requirements)
    largest_hint = max(hint for _, _, hint in requirements)
    capacity = max(1, required_tokens, largest_hint) if max_tokens is None else max_tokens
    _check_token_capacity(required_tokens, capacity)
    _elastic_buffer = ElasticBuffer(
        group=group,
        num_max_tokens_per_rank=capacity,
        hidden=hidden,
        num_topk=topk,
        machine_type=machine_type,
        allow_multiple_reduction=True,
    )
    _elastic_buffer_layout = layout
    return _elastic_buffer


def _check_token_capacity(num_tokens: int, capacity: int) -> None:
    if num_tokens > capacity:
        raise ValueError(
            f"DeepEP V2 needs capacity for {num_tokens} source tokens per rank, but the buffer holds {capacity}. "
            "Set --moe-deepep-v2-max-tokens-per-rank to a sufficient limit before starting training."
        )


def _stream_options(buffer: ElasticBuffer, async_finish: bool, allocate_on_comm_stream: bool):
    # Direct ElasticBuffer accepts an explicit dependency only for comm-stream allocation.
    # Without it the backend records the input dependency itself.
    return {
        "previous_event": buffer.capture() if allocate_on_comm_stream else None,
        "async_with_compute_stream": async_finish,
        "allocate_on_comm_stream": allocate_on_comm_stream,
    }


class DeepEPV2Dispatch(torch.autograd.Function):
    """Dispatch into expert-major rows and return activations and routing gradients."""

    @staticmethod
    def forward(
        ctx,
        buffer: ElasticBuffer,
        x: torch.Tensor,
        indices: torch.Tensor,
        probs: torch.Tensor,
        num_experts: int,
        num_sms: int,
        async_finish: bool,
        allocate_on_comm_stream: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, EPHandle]:
        """Return expanded local activations, weights, counts and the dispatch handle."""
        recv_x, _, recv_probs, handle, event = buffer.dispatch(
            x.contiguous(),
            topk_idx=indices.contiguous(),
            topk_weights=probs.float().contiguous(),
            num_experts=num_experts,
            expert_alignment=1,
            num_sms=num_sms,
            do_cpu_sync=True,
            do_expand=True,
            **_stream_options(buffer, async_finish, allocate_on_comm_stream),
        )
        if async_finish:
            event.current_stream_wait()
        ctx.buffer = buffer
        ctx.handle = handle
        ctx.async_finish = async_finish
        ctx.allocate_on_comm_stream = allocate_on_comm_stream
        counts = torch.tensor(handle.num_recv_tokens_per_expert_list, dtype=torch.long, device="cpu")
        return recv_x, recv_probs, counts, handle

    @staticmethod
    def backward(
        ctx,
        grad_recv: torch.Tensor,
        grad_recv_probs: torch.Tensor,
        _grad_counts: None,
        _grad_handle: None,
    ) -> tuple[None, torch.Tensor, None, torch.Tensor, None, None, None, None]:
        """Combine activation gradients and return router gradients in source slots."""
        grad_x, grad_probs, event = ctx.buffer.combine(
            grad_recv.contiguous(),
            ctx.handle,
            topk_weights=grad_recv_probs.contiguous(),
            **_stream_options(ctx.buffer, ctx.async_finish, ctx.allocate_on_comm_stream),
        )
        if ctx.async_finish:
            event.current_stream_wait()
        return None, grad_x, None, grad_probs, None, None, None, None


class DeepEPV2Combine(torch.autograd.Function):
    """Combine expert-major outputs using the matching dispatch handle."""

    @staticmethod
    def forward(
        ctx,
        buffer: ElasticBuffer,
        x: torch.Tensor,
        handle: EPHandle,
        async_finish: bool,
        allocate_on_comm_stream: bool,
    ) -> torch.Tensor:
        """Return combined tokens after experts have applied the router weights."""
        combined, _, event = buffer.combine(
            x.contiguous(),
            handle,
            **_stream_options(buffer, async_finish, allocate_on_comm_stream),
        )
        if async_finish:
            event.current_stream_wait()
        ctx.buffer = buffer
        ctx.handle = handle
        ctx.async_finish = async_finish
        ctx.allocate_on_comm_stream = allocate_on_comm_stream
        return combined

    @staticmethod
    def backward(ctx, grad_combined: torch.Tensor) -> tuple[None, torch.Tensor, None, None, None]:
        """Redispatch output gradients in the same expert-major layout without fresh counts."""
        grad_recv, _, _, _, event = ctx.buffer.dispatch(
            grad_combined.contiguous(),
            handle=ctx.handle,
            do_cpu_sync=False,
            do_expand=True,
            **_stream_options(ctx.buffer, ctx.async_finish, ctx.allocate_on_comm_stream),
        )
        if ctx.async_finish:
            event.current_stream_wait()
        return None, grad_recv, None, None, None
