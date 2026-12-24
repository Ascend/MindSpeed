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

"""MegaMoe BF16 fused-operator MoE layer (trainable, dropless, EP over SHMEM).

The operator package owns the autograd bridge and the window capacity.
"""

import torch

import logging
from functools import partial

from mindspeed.core.transformer.moe.moe_feature import (
    TopKRouter,
    TransformerConfig,
    MegatronBaseMoeLayer,
    parallel_state,
)
from mindspeed.log_config import log_rank_0
from mindspeed.core.transformer.moe.moe_feature.megamoe.session import _create_buffer_singleton
from mindspeed.core.transformer.moe.moe_feature.megamoe.dispatch_recompute import (
    _rebuild_dispatch_buffer,
)
from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules, TEGroupedMLP
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TERowParallelGroupedLinear,
)

logger = logging.getLogger(__name__)

# The masking side stream: one per process, like the swap streams elsewhere in this repo.
_MASKING_STREAM = None


class MegaMoeLayer(MegatronBaseMoeLayer):
    """Attaches to megatron BaseMoELayer and replaces forward with the fused operator call."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules=None,
        layer_number=None,
        pg_collection=None,
        is_mtp_layer=False,
        name=None,
    ):
        self.submodules = submodules
        if pg_collection is None:
            pg_collection = get_default_pg_collection()

        # super() would resolve to MoELayer.__init__ (needs a submodules spec).
        MegatronBaseMoeLayer.__init__(
            self,
            config=config,
            layer_number=layer_number,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
        )
        # BaseMoELayer does not expose expert_parallel_size; the fused forward needs it.
        self.expert_parallel_size = parallel_state.get_expert_model_parallel_world_size()

        self.router = TopKRouter(config=self.config, pg_collection=pg_collection, is_mtp_layer=is_mtp_layer)
        # TE grouped experts keep the weights per-expert.
        if TEColumnParallelGroupedLinear is None or TERowParallelGroupedLinear is None:
            raise RuntimeError(
                "MegaMoeBF16 needs megatron's TE grouped experts, which require transformer-engine>=1.9.0."
            )
        self.experts = TEGroupedMLP(
            self.num_local_experts,
            self.config,
            GroupedMLPSubmodules(
                linear_fc1=TEColumnParallelGroupedLinear,
                linear_fc2=TERowParallelGroupedLinear,
            ),
            pg_collection=pg_collection,
        )

        self.shared_experts = self._build_shared_experts(self.config, self.submodules, pg_collection=pg_collection)

        # moe_npu_fast_ops reads fwd_execution_map, which megatron sets in MoELayer.__init__ only.
        # An empty list is truthful: route, expert compute and combine all run in one fused call.
        self.fwd_execution_map = []

        self._buffer = None
        self._recv_logged = False
        self._shared_path_logged = False

    @staticmethod
    def topk_pairs_from_routing_map(probs: torch.Tensor, routing_map: torch.Tensor, topk: int):
        """Turn the router output into the dense pairs the operator takes.

        The derivation is shape-fixed: ``routing_map.nonzero()`` would force a device-to-host
        sync per layer per microbatch. Slots are ordered by ascending expert id, the order
        ``nonzero()`` yields.

        Args:
            probs (torch.Tensor): The router probabilities, [M, E_global].
            routing_map (torch.Tensor): The dense routing mask, [M, E_global].
            topk (int): The experts per token.

        Returns:
            tuple: The expert ids and the weights, both contiguous [M, topk].
        """
        num_tokens, num_experts = routing_map.shape
        device = routing_map.device

        # Every True in a row gets a scatter column of 0..topk-1; the False entries all point at
        # one spare column, which is sliced off.
        row_rank = routing_map.cumsum(dim=1, dtype=torch.int64)
        # The spare column is a scalar; a full [M, E_global] int64 constant would allocate per
        # layer per microbatch.
        scatter_col = torch.where(routing_map, row_rank - 1, topk)
        expert_ids = torch.arange(num_experts, device=device, dtype=torch.int32).expand(num_tokens, num_experts)

        topk_ids = (
            torch.zeros((num_tokens, topk + 1), dtype=torch.int32, device=device)
            .scatter(1, scatter_col, expert_ids)[:, :topk]
            .contiguous()
        )
        topk_weights = (
            torch.zeros((num_tokens, topk + 1), dtype=probs.dtype, device=device)
            .scatter(1, scatter_col, probs)[:, :topk]
            .to(torch.bfloat16)
            .contiguous()
        )
        return topk_ids, topk_weights

    # ---------- process-level SHMEM buffer (created once, cached here) ----------
    def _ensure_buffer(self, m, topk, k, ffn):
        if self._buffer is None:
            self._buffer = _create_buffer_singleton(
                m,
                topk,
                k,
                ffn,
                self.num_local_experts,
                self.config.num_moe_experts,
                self.expert_parallel_size,
            )

    @staticmethod
    def _build_shared_experts(config, submodules, pg_collection=None):
        """Build the shared-expert side path, or None when the model has none.

        The trigger is the megatron one; the linear implementation follows the model spec.

        Args:
            config (TransformerConfig): The model configuration.
            submodules: The MoE submodule spec the layer was built with.
            pg_collection: The process group collection.

        Returns:
            torch.nn.Module: The shared-expert module, or None when the model has none.
        """
        if config.moe_shared_expert_intermediate_size is None:
            return None

        # megatron 0.18 always supplies a callable builder; a ModuleSpec cannot take
        # pg_collection or gate, so it is refused.
        builder = submodules.shared_experts
        if builder is None or not callable(builder) or hasattr(builder, "module"):
            raise ValueError(
                "MegaMoe shared experts need megatron's callable shared-expert builder "
                "(one that takes config/pg_collection/gate); got " + repr(builder)
            )
        if pg_collection is None:
            # SharedExpertMLP reads pg_collection.tp unconditionally, so resolve one here.
            pg_collection = get_default_pg_collection()
        return builder(
            config=config,
            pg_collection=pg_collection,
            gate=config.moe_shared_expert_gate,
        )

    @staticmethod
    def _build_shared_subgraph(shared_module, hidden_states, side):
        """Run the shared expert under checkpoint on the current stream.

        The forward keeps no activation resident; the input is a detached leaf, so the replayed
        dx lands on ``leaf.grad``.

        Args:
            shared_module (torch.nn.Module): The shared-expert module.
            hidden_states (torch.Tensor): The layer input, [S, B, H].
            side (torch.npu.Stream): The stream the replay runs on.

        Returns:
            tuple: The detached output and the holder the replay consumes.
        """
        from megatron.core.tensor_parallel.random import checkpoint

        leaf = hidden_states.detach().requires_grad_(True)
        out = checkpoint(shared_module, False, leaf)
        holder = {
            "out": out,
            "leaf": leaf,
            "side": side,
            "grad": None,
            "ready": None,
            "done": None,
        }
        return out.detach(), holder

    @staticmethod
    def _arm_shared_replay(holder, grad_y):
        """Keep the gradient the replay consumes; fired by the hook on the summed output.

        The event is recorded here, not at launch time: waiting on the main stream would also
        wait out the a2a issued moments earlier.

        Args:
            holder (dict): The replay holder.
            grad_y (torch.Tensor): The gradient of the summed output.
        """
        ready = torch.npu.Event()
        ready.record()
        holder["ready"] = ready
        holder["grad"] = grad_y.detach()

    @staticmethod
    def _launch_shared_replay(holder):
        """Queue the replay without waiting for it; fired right after the EP a2a has been issued.

        The engine call is the one fb_overlap run_graph_backward makes.

        Args:
            holder (dict): The replay holder.
        """
        from torch.autograd.variable import Variable

        side = holder["side"]
        side.wait_event(holder["ready"])
        with torch.npu.stream(side):
            Variable._execution_engine.run_backward(
                tensors=(holder["out"],),
                grad_tensors=(holder["grad"],),
                keep_graph=False,
                create_graph=False,
                inputs=tuple(),
                allow_unreachable=True,
                accumulate_grad=True,
            )
            done = torch.npu.Event()
            done.record(side)
        holder["done"] = done
        holder["grad"] = None
        holder["out"] = None

    @staticmethod
    def _take_shared_dx(holder):
        """Hand back the replay input gradient, ordered on the consuming stream.

        The join is stream-level: the consuming add needs the side stream writes to arrive
        first; record_stream keeps the allocator from recycling those rows early.

        Args:
            holder (dict): The replay holder.

        Returns:
            torch.Tensor: The input gradient, or None when the replay never ran.
        """
        if holder["done"] is None:
            return None
        consumer = torch.npu.current_stream()
        consumer.wait_event(holder["done"])
        dx = holder["leaf"].grad
        if dx is None:
            raise RuntimeError(
                "megamoe shared-expert replay produced no input gradient: this holder is not the "
                "graph that ran in forward, or the replay was skipped -- not 'zero gradient'"
            )
        dx.record_stream(consumer)
        holder["leaf"].grad = None
        holder["done"] = None
        return dx

    @staticmethod
    def _masking_stream():
        """Return the masking side stream, one per process.

        A Stream per call leaks device resources, so the stream is a process-level singleton.

        Returns:
            torch.npu.Stream: The side stream the masked forward and its replay run on.
        """
        global _MASKING_STREAM
        if _MASKING_STREAM is None:
            _MASKING_STREAM = torch.npu.Stream()
        return _MASKING_STREAM

    def _noop_shared_replay(self):
        """Default launch point when there is no shared-expert replay to start."""

    def forward(self, hidden_states: torch.Tensor, intermediate_tensors=None, padding_mask=None):
        """Run the fused MoE operator over one micro-batch.

        Args:
            hidden_states (torch.Tensor): The layer input, [S, B, H].
            intermediate_tensors: Unused; kept for the megatron MoELayer signature.
            padding_mask: Unused; kept for the megatron MoELayer signature.

        Returns:
            tuple: The MoE output and None, as the megatron MoELayer returns.
        """
        hidden_flat = hidden_states.view(-1, hidden_states.size(-1))  # [M, K]
        topk = self.config.moe_router_topk
        M = hidden_flat.size(0)
        # The first forward creates the singleton op/heap, so capacity is sized for this shape
        self._ensure_buffer(M, topk, hidden_flat.size(-1), self.config.moe_ffn_hidden_size)

        # Dispatch-output retention: kept by default; with --moe-megamoe-recompute-dispatch the
        # forward drops it and the backward rebuilds it, saving max_recv*K*2B per layer. The
        # field is the one the operator itself reads when it calls the rebuilder.
        retain_dispatch_output = self._buffer.save_dispatched_x
        # Masking needs the recompute mode and a shared expert: the checkpointed shared forward
        # runs on the side stream, and its backward is replayed from inside the rebuilder.
        masked_shared = not retain_dispatch_output and self.shared_experts is not None
        shared_y = None
        shared_holder = None
        if masked_shared:
            shared_y, shared_holder = self._build_shared_subgraph(
                self.shared_experts, hidden_states, self._masking_stream()
            )
            if not self._shared_path_logged:
                self._shared_path_logged = True
                log_rank_0(
                    logger.info,
                    "megamoe shared masking path=checkpoint backward_launch=after_redispatch_a2a",
                )
        with torch.profiler.record_function("MegaMoe.router"):
            probs, routing_map = self.router(hidden_flat)
        topk_ids, topk_weights = self.topk_pairs_from_routing_map(probs, routing_map, topk)

        # The per-expert weights are stacked into the operator layout (w1 [E_local,2FFN,H],
        # w2 [E_local,H,FFN]); dW is emitted in that layout.
        num_local_experts = self.num_local_experts
        w1 = torch.stack([getattr(self.experts.linear_fc1, f"weight{i}") for i in range(num_local_experts)])
        w2 = torch.stack([getattr(self.experts.linear_fc2, f"weight{i}") for i in range(num_local_experts)])

        # R = this rank receive-row bound per fused call (dropless): too large an R wastes
        # operator memory, too small one truncates silently. It is the value the operator sized
        # its window with.
        max_recv_tokens = self._buffer.max_recv_tokens
        if not self._recv_logged:
            self._recv_logged = True
            log_rank_0(
                logger.info,
                f"megamoe max_recv_tokens={max_recv_tokens} "
                f"(layer={self.layer_number} M={M} topk={topk} "
                f"EP={self.expert_parallel_size} E_local={num_local_experts} "
                f"E_global={self.config.num_moe_experts})",
            )

        # The inputs are delivered as buffer fields, so the package autograd writes the
        # gradients straight back into them. y must not require grad before the call.
        from deep_ep_experimental.megamoe import bf16_mega_moe

        buffer = self._buffer
        buffer.x = hidden_flat
        if masked_shared:
            # Join point for the replayed shared dx: the hook fires once the layer input gradient
            # carries both the router and the operator contribution.
            def add_shared_dx(grad):
                shared_dx = self._take_shared_dx(shared_holder)
                if shared_dx is None:
                    # Nothing was launched for this microbatch: there is no dx to join.
                    return grad
                return grad + shared_dx.view(grad.shape)

            hidden_flat.register_hook(add_shared_dx)
        buffer.topk_idx = topk_ids
        buffer.topk_weights = topk_weights
        if not retain_dispatch_output:
            # Per-microbatch callback: the package records it on this forward and calls it during
            # backward, so several forwards unwind in reverse order.

            # on_a2a_issued is the shared-expert launch point; it consumes the gradient this
            # microbatch stored.
            buffer.dispatch_rebuilder = partial(
                _rebuild_dispatch_buffer,
                hidden_flat,
                routing_map,
                topk_ids,
                topk_weights,
                max_recv_tokens,
                on_a2a_issued=(
                    partial(self._launch_shared_replay, shared_holder)
                    if shared_holder is not None
                    else self._noop_shared_replay
                ),
            )
        y = torch.empty_like(hidden_flat, requires_grad=False)
        with torch.profiler.record_function("MegaMoe.fused.forward"):
            bf16_mega_moe(y, w1, w2, buffer)

        y = y.view(hidden_states.shape)

        # The shared expert output is added directly. In masked mode it comes from the side
        # stream, and the output hook hands its gradient to the replay.
        if self.shared_experts is not None:
            if masked_shared:
                # Same stream as the shared forward, so no cross-stream wait is needed.
                y = y + shared_y

                def hand_grad_to_holder(grad_y):
                    # Returning nothing hands the gradient over without changing the graph value.
                    self._arm_shared_replay(shared_holder, grad_y)

                y.register_hook(hand_grad_to_holder)
            else:
                y = y + self.shared_experts(hidden_states)
        return y, None
