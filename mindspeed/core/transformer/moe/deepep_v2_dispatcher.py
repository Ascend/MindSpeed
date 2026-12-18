# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

from functools import wraps

import torch
from megatron.core.transformer.moe.token_dispatcher import MoETokenDispatcher

from mindspeed.args_utils import get_full_args
from mindspeed.core.transformer.moe.deepep_v2 import (
    DeepEPV2Combine,
    DeepEPV2Dispatch,
    get_elastic_buffer,
)


_FLEX_DISPATCHER = 'flex'


class _DeepEPV2Manager:
    """Provide expert-major rows to the Flex dispatcher."""

    def __init__(self, group, router_topk, num_experts, max_tokens, capacity_hint, machine_type, config):
        self.group = group
        self.router_topk = router_topk
        self.num_experts = num_experts
        self.max_tokens = max_tokens
        self.capacity_hint = capacity_hint
        self.machine_type = machine_type
        self.config = config
        self.buffer = None
        self.handle = None
        self.dispatched_probs = None

    def setup_metadata(self, routing_map, probs):
        probs = probs.reshape(routing_map.shape[0], self.num_experts)
        self.token_probs, self.token_indices = torch.topk(probs, self.router_topk, dim=-1)
        if self.config.moe_expert_capacity_factor is not None:
            self.token_indices = self.token_indices.masked_fill(self.token_probs == 0, -1)

    def dispatch(self, hidden_states, async_finish, allocate_on_comm_stream):
        if hidden_states.device.type != 'npu' or hidden_states.dtype != torch.bfloat16:
            raise ValueError('DeepEP V2 requires BF16 NPU activations.')
        self.buffer = get_elastic_buffer(
            self.group,
            hidden_states.size(0),
            hidden_states.size(-1),
            self.router_topk,
            max_tokens=self.max_tokens,
            capacity_hint=self.capacity_hint,
            machine_type=self.machine_type,
        )
        hidden_states, self.dispatched_probs, self.tokens_per_expert, self.handle = DeepEPV2Dispatch.apply(
            self.buffer,
            hidden_states,
            self.token_indices,
            self.token_probs,
            self.num_experts,
            self.config.moe_deepep_num_sms,
            async_finish,
            allocate_on_comm_stream,
        )
        return hidden_states

    def get_number_of_tokens_per_expert(self):
        return self.tokens_per_expert

    def get_permuted_hidden_states_by_experts(self, hidden_states):
        probs = self.dispatched_probs
        if self.config.moe_router_dtype == 'fp64':
            probs = probs.to(torch.float64)
        return hidden_states, probs

    def get_restored_hidden_states_by_experts(self, hidden_states):
        return hidden_states

    def combine(self, hidden_states, async_finish, allocate_on_comm_stream):
        hidden_states = DeepEPV2Combine.apply(
            self.buffer, hidden_states, self.handle, async_finish, allocate_on_comm_stream
        )
        self.handle = None
        self.dispatched_probs = None
        return hidden_states


def _get_token_capacity_hint(args, config):
    micro_batch_size = getattr(args, 'micro_batch_size', None)
    sequence_length = max(
        getattr(args, name, None) or 0 for name in ('seq_length', 'encoder_seq_length', 'decoder_seq_length')
    )
    if not micro_batch_size or not sequence_length:
        return 0

    # Fixed-length activations are sequence-sharded before entering the MoE.
    # Use the unsharded bound for variable inputs that may be unevenly split.
    shards = 1
    if not config.variable_seq_lengths and not getattr(args, 'hybrid_context_parallel', False):
        shards = config.context_parallel_size
        if config.sequence_parallel:
            shards *= config.tensor_model_parallel_size
    return micro_batch_size * ((sequence_length + shards - 1) // shards)


def deepep_v2_flex_init_wrapper(original):
    """Install the V2 communication manager for the Ascend Flex backend."""

    @wraps(original)
    def __init__(self, num_local_experts, local_expert_indices, config, pg_collection=None):
        if config.moe_flex_dispatcher_backend != 'deepepv2':
            original(self, num_local_experts, local_expert_indices, config, pg_collection)
            return

        if config.cuda_graph_impl != 'none' or config.enable_cuda_graph or config.external_cuda_graph:
            raise ValueError('DeepEP V2 expanded dispatch reads expert counts in eager mode.')
        if (
            config.moe_pad_expert_input_to_capacity
            or config.moe_router_padding_for_quantization
            or config.moe_router_padding_for_fp8
        ):
            raise ValueError('DeepEP V2 currently requires unpadded expert rows.')

        args = get_full_args()
        max_tokens = getattr(args, 'moe_deepep_v2_max_tokens_per_rank', None)
        MoETokenDispatcher.__init__(self, config=config, pg_collection=pg_collection)
        if self.tp_size * self.ep_size <= 1:
            raise ValueError('DeepEP V2 requires TPxEP > 1.')
        self.num_local_experts = num_local_experts
        self.local_expert_indices = local_expert_indices
        self._comm_manager = _DeepEPV2Manager(
            self.tp_ep_group,
            self.tp_size * config.moe_router_topk,
            self.tp_size * config.num_moe_experts,
            max_tokens,
            _get_token_capacity_hint(args, config) if max_tokens is None else 0,
            getattr(args, 'moe_deepep_v2_machine_type', 'auto'),
            config,
        )

    return __init__


def deepep_v2_token_dispatch_wrapper(original):
    """Use the router probabilities supplied by the overlap schedule for V2 dispatch."""

    @wraps(original)
    def token_dispatch(self, hidden_states, probs=None, async_finish=True, allocate_on_comm_stream=True):
        if self.config.moe_flex_dispatcher_backend == 'deepepv2' and probs is not None:
            self._comm_manager.token_probs = probs
        return original(self, hidden_states, probs, async_finish, allocate_on_comm_stream)

    return token_dispatch


def deepep_v2_dispatch_postprocess_wrapper(original):
    """Use the dispatched probabilities supplied by the overlap schedule for V2 expert compute."""

    @wraps(original)
    def dispatch_postprocess(self, hidden_states, probs):
        if self.config.moe_flex_dispatcher_backend == 'deepepv2' and probs is not None:
            self._comm_manager.dispatched_probs = probs
        return original(self, hidden_states, probs)

    return dispatch_postprocess


def should_free_input_deepep_v2_wrapper(original):
    """Keep expert-major inputs available until V2 backward consumes them."""

    @wraps(original)
    def should_free_input(name, is_moe, config, num_local_experts):
        if (
            is_moe
            and config.moe_token_dispatcher_type == _FLEX_DISPATCHER
            and config.moe_flex_dispatcher_backend == 'deepepv2'
            and name in ('moe_dispatch', 'mlp')
        ):
            return False
        return original(name, is_moe, config, num_local_experts)

    return should_free_input
