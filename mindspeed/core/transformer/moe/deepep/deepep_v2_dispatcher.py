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

import torch
from .deepep_v2 import (
    DeepEPV2Combine,
    DeepEPV2Dispatch,
    get_elastic_buffer,
)


class _DeepEPV2Manager:
    """Provide expert-major rows to the Flex dispatcher."""

    def __init__(self, group, router_topk, num_experts, max_tokens, config):
        self.group = group
        self.router_topk = router_topk
        self.num_experts = num_experts
        self.max_tokens = max_tokens
        self.config = config
        self.buffer = None
        self.handle = None
        self.token_indices = None
        self.token_probs = None
        self.tokens_per_expert = None
        self.dispatched_probs = None

    def setup_metadata(self, routing_map, probs):
        probs = probs.reshape(routing_map.shape[0], self.num_experts)
        routing_map = routing_map.reshape_as(probs)
        _, self.token_indices = torch.topk(probs.masked_fill(~routing_map, -torch.inf), self.router_topk, dim=-1)
        active = routing_map.gather(-1, self.token_indices)
        self.token_probs = probs.gather(-1, self.token_indices).masked_fill(~active, 0)
        self.token_indices = self.token_indices.masked_fill(~active, -1).to(torch.int64)

    def dispatch(self, hidden_states):
        if hidden_states.device.type != 'npu' or hidden_states.dtype != torch.bfloat16:
            raise ValueError('DeepEP V2 requires BF16 NPU activations.')
        self.buffer = get_elastic_buffer(self.group, self.max_tokens, hidden_states.size(-1), self.router_topk)
        hidden_states, self.dispatched_probs, self.tokens_per_expert, self.handle = DeepEPV2Dispatch.apply(
            self.buffer,
            hidden_states,
            self.token_indices,
            self.token_probs,
            self.num_experts,
            getattr(self.config, "moe_deepep_num_sms", 0),
            False,
            False,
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

    def combine(self, hidden_states):
        hidden_states = DeepEPV2Combine.apply(self.buffer, hidden_states, self.handle, False, False)
        self.handle = None
        self.dispatched_probs = None
        return hidden_states
