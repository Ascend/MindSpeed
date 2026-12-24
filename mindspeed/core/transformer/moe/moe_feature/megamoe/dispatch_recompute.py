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

"""Framework-side dispatch recompute, supplying the inputs of the MegaMoe BF16 backward.

The fused operator backward takes the forward dispatch output -- a bf16 [max_recv_tokens, K]
tensor -- as input of the GMM1 recompute and of dW1, so this side rebuilds it by replaying
hidden -> permute -> EP alltoall (dispatch) -> local expert regroup under no_grad.

Row order must equal the ptrA the forward passed to the operator: contiguous segments in
ascending local expert id, inside a segment ascending source rank, then ascending (token,
slot).

The masked shared-expert backward is replayed inside the redispatch wait window, so the work
that would otherwise be spent waiting for the peers is used.
"""

import logging
import math

import torch
import torch.distributed as dist

from mindspeed.core.transformer.moe.comm_utils import async_all_gather, async_all_to_all

# The permute used here takes a [M, E_global] bool routing_map; the one from
# mindspeed/core/transformer/moe/moe_utils takes [M, topk] ids and is not interchangeable.
from mindspeed.core.transformer.moe.moe_feature import parallel_state, permute, sort_chunks_by_idxs
from mindspeed.log_config import log_rank_0


logger = logging.getLogger(__name__)

# The operator's dispatch-output layout puts the token segment and the weight segment each
# aligned up to 512 bytes, and the weight segment starts at the aligned token offset
# (megamoe csrc: kAlignment512). The rebuild has to follow the same rule.
_DISPATCH_OUTPUT_ALIGNMENT = 512

_PINNED_FALLBACK_LOGGED = False


def _noop_hook():
    """Default hook: nothing is started in the redispatch wait window."""


def recompute_dispatch(
    hidden_flat: torch.Tensor,
    routing_map: torch.Tensor,
    num_local_experts: int,
    topk_ids: torch.Tensor,
    ep_group=None,
    *,
    topk_weights_flat: torch.Tensor,
    on_a2a_issued=_noop_hook,
):
    """Replay the forward dispatch to rebuild the inputs of the operator backward.

    Args:
        hidden_flat (torch.Tensor): The layer input, [M, K].
        routing_map (torch.Tensor): The dense routing mask, [M, E_global].
        num_local_experts (int): The experts owned by this rank.
        topk_ids (torch.Tensor): The dense expert ids the forward used, [M, topk]. It gives the
            dropless cardinality without a device-to-host sync.
        ep_group (ProcessGroup): The expert-parallel process group.
        topk_weights_flat (torch.Tensor): The per-row weights, in the token-major pairing order
            of routing_map.nonzero; they travel with the token rows, so the packed-token /
            packed-weight row correspondence holds.
        on_a2a_issued (callable): Hook that starts the masked shared-expert backward while the
            redispatch is still in flight, so the replay GEMMs fill the window the framework
            would otherwise wait through. It runs once, after the a2a has been issued and before
            the handles are closed.

    Returns:
        tuple: The received token rows and the matching top-k weights.
    """
    num_out_tokens = topk_ids.numel()

    # The weights arrive in token-major order, the rows below are expert-major: a stable
    # argsort of the flattened expert ids is the dispatcher's permutation 1.
    dispatched_topk_weights = topk_weights_flat[torch.argsort(topk_ids.reshape(-1).long(), stable=True)]
    permutated_local_input_tokens = permute(hidden_flat, routing_map, num_out_tokens=num_out_tokens)[0]
    num_local_tokens_per_expert = routing_map.sum(dim=0).long()

    ep_world = dist.get_world_size(ep_group) if dist.is_initialized() else 1
    if ep_world > 1:
        ep_rank = dist.get_rank(ep_group)
        host_counts, event = _fetch_global_counts(num_local_tokens_per_expert, ep_group, ep_world)
        event.synchronize()
        counts_host = host_counts.reshape(ep_world, -1)
        local_expert_columns = slice(ep_rank * num_local_experts, (ep_rank + 1) * num_local_experts)
        # The counts are gathered on the EP group: the operator dispatch domain is the EP group
        # alone (the upstream dispatcher gathers on the tp_ep group).
        input_splits = counts_host[ep_rank].reshape(ep_world, num_local_experts).sum(dim=1).tolist()
        # The unit here is pairs, not tokens, and the same slice is the regroup chunk sizes.
        output_splits = counts_host[:, local_expert_columns].sum(dim=1).tolist()
        _, dispatched_input_tokens, tokens_handle = async_all_to_all(
            permutated_local_input_tokens, output_splits, input_splits, ep_group
        )
        _, dispatched_topk_weights, weights_handle = async_all_to_all(
            dispatched_topk_weights, output_splits, input_splits, ep_group
        )
    else:
        dispatched_input_tokens = permutated_local_input_tokens
        tokens_handle = weights_handle = None

    # The masked shared-expert backward starts here: while the redispatch is still in flight,
    # so its GEMMs fill the window the regroup below would otherwise wait through.
    on_a2a_issued()

    # The handles must be closed before the first consumer reads the received rows.
    if tokens_handle is not None:
        tokens_handle.wait()
    if weights_handle is not None:
        weights_handle.wait()

    # Regroup by local expert, source rank order preserved (dispatcher Permutation 2).
    if ep_world > 1 and num_local_experts > 1:
        split_sizes = counts_host[:, local_expert_columns].reshape(-1)
        sort_idxs = torch.arange(ep_world * num_local_experts).view(ep_world, num_local_experts).t().reshape(-1)
        dispatched_input_tokens, dispatched_topk_weights = sort_chunks_by_idxs(
            dispatched_input_tokens, split_sizes, sort_idxs, probs=dispatched_topk_weights
        )

    return dispatched_input_tokens, dispatched_topk_weights


def _rebuild_dispatch_buffer(
    hidden_flat, routing_map, topk_ids, topk_weights, max_recv_tokens, on_a2a_issued=_noop_hook
):
    """Rebuild the packed dispatch buffer the operator backward reads.

    The two segments follow the operator's dispatch-output layout: each aligned up to 512
    bytes, the weight segment starting at the aligned token offset.

    Args:
        hidden_flat (torch.Tensor): The layer input, [M, K].
        routing_map (torch.Tensor): The dense routing mask, [M, E_global].
        topk_ids (torch.Tensor): The dense expert ids the forward used, [M, topk].
        topk_weights (torch.Tensor): The per-row top-k weights, [M, topk].
        max_recv_tokens (int): The receive-row bound the forward gave the operator.
        on_a2a_issued (callable): Starts the masked shared-expert backward inside the redispatch
            wait window; forwarded verbatim to :func:`recompute_dispatch`.

    Returns:
        torch.Tensor: The device uint8 buffer with the [max_recv_tokens, K] bf16 tokens
        followed by the [max_recv_tokens] weights.
    """
    ep_group = parallel_state.get_expert_model_parallel_group()
    K = hidden_flat.shape[1]
    ep_world = parallel_state.get_expert_model_parallel_world_size()
    num_local_experts = routing_map.shape[1] // ep_world
    packed_tokens, packed_weights = recompute_dispatch(
        hidden_flat,
        routing_map,
        num_local_experts,
        topk_ids,
        ep_group,
        topk_weights_flat=topk_weights.reshape(-1),
        on_a2a_issued=on_a2a_issued,
    )
    rows = packed_tokens.size(0)
    if rows > max_recv_tokens:
        # A wrong bound would let the operator truncate the rows silently.
        raise RuntimeError(
            f"megamoe dispatch rebuild received {rows} rows > bound {max_recv_tokens}: "
            "the receive bound is too small (rows would be truncated silently)"
        )
    align = _DISPATCH_OUTPUT_ALIGNMENT
    token_bytes = max_recv_tokens * K * 2  # bf16 tokens
    tokens_payload = math.ceil(token_bytes / align) * align
    weights_payload = math.ceil(max_recv_tokens * topk_weights.element_size() / align) * align
    dispatch_output = _rebuild_buffer(tokens_payload + weights_payload, hidden_flat.device)
    # The tokens stop at the aligned token offset; the padding after them is the operator's.
    token_segment = dispatch_output[:token_bytes].view(torch.bfloat16).view(max_recv_tokens, K)
    weight_segment = dispatch_output[tokens_payload : tokens_payload + weights_payload].view(topk_weights.dtype)
    token_segment[:rows].copy_(packed_tokens)
    weight_segment[:rows].copy_(packed_weights)
    return dispatch_output


def _fetch_global_counts(local_counts, ep_group, ep_world):
    """Gather the per-expert counts of every EP rank into a pinned host buffer.

    The list form of the repo ``async_all_gather``: the equal-split branch uses the private
    ``torch.distributed._all_gather_base``, which is missing on some torch_npu versions. The
    gathered tensor is rank-ordered along dim 0, so row ep_rank holds the counts of this rank.

    Args:
        local_counts (torch.Tensor): The per-expert counts of this rank, [E_global].
        ep_group (ProcessGroup): The expert-parallel process group.
        ep_world (int): The number of ranks in the group.

    Returns:
        tuple: The counts shaped [ep_world, E_global] and the event that orders the host copy.
    """
    splits = [local_counts.numel()] * ep_world
    _, ag_out, handle = async_all_gather(local_counts, group=ep_group, output_split_sizes=splits)
    handle.wait()
    try:
        host = torch.empty(ag_out.numel(), dtype=ag_out.dtype, device="cpu", pin_memory=True)
        host.copy_(ag_out, non_blocking=True)
    except RuntimeError:
        # No pinned host memory here: a plain host buffer still works, only the overlap with
        # the device copy is lost. A local-only failure, so the collective count stays equal.
        global _PINNED_FALLBACK_LOGGED
        if not _PINNED_FALLBACK_LOGGED:
            _PINNED_FALLBACK_LOGGED = True
            log_rank_0(
                logger.warning,
                'megamoe: pinned host buffer unavailable (no NPU runtime for this process); '
                'using pageable host memory, so the device copy no longer overlaps.',
            )
        host = torch.empty(ag_out.numel(), dtype=ag_out.dtype, device="cpu")
        host.copy_(ag_out)
    event = torch.npu.Event()
    event.record()
    return host.view(ep_world, -1), event


# Rebuild buffers are cached per (numel, device) so that no large buffer is allocated per call.
_REBUILD_BUFFER_POOL = {}


def _rebuild_buffer(numel, device):
    """Return the uint8 buffer that holds the rebuilt dispatch output.

    One buffer per (size, device) is enough: the rebuild copy and the operator read of it both
    run on the backward stream. If the operator ever reads on a dedicated stream without a
    matching back-synchronize, this has to go back to two slots: that failure is silent.

    Args:
        numel (int): The number of bytes to allocate.
        device (torch.device): The device the buffer lives on.

    Returns:
        torch.Tensor: The cached uint8 buffer of that (size, device) pair.
    """
    key = (numel, str(device))
    buf = _REBUILD_BUFFER_POOL.get(key)
    if buf is None:
        buf = torch.empty(numel, dtype=torch.uint8, device=device)
        _REBUILD_BUFFER_POOL[key] = buf
    return buf
