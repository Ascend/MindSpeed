# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Copyright 2024 Huawei Technologies Co., Ltd.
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
import types
from copy import deepcopy
from megatron.training import get_args
from megatron.core import parallel_state
from mindspeed.core.transformer.moe.moe_feature import TopKRouter, BaseMoELayer, build_module


class MindSpeedFbOverlapMoELayer(BaseMoELayer):
    """MoE layer replacement used by FB-overlap; requires grouped GEMM and the alltoall dispatcher."""

    def __init__(self, config, submodules=None, layer_number=None):
        self.submodules = submodules
        # shared_expert two param mutual conversion
        if config.n_shared_experts:
            config.moe_shared_expert_intermediate_size = config.n_shared_experts * (
                config.moe_ffn_hidden_size if config.moe_ffn_hidden_size is not None else config.ffn_hidden_size)
        super(MindSpeedFbOverlapMoELayer, self).__init__(config, layer_number)

        self.moe_layer_recompute = False

        # Initialize router
        self.router = TopKRouter(config=self.config)

        if not hasattr(self.config, 'shared_expert_gate'):
            self.config.shared_expert_gate = None

        # Initialize experts
        if not self.config.moe_grouped_gemm:
            raise ValueError(
                f"use fb overlap should open moe_grouped_gemm"
            )
        # Initialize experts
        self.experts = build_module(self.submodules.experts, self.num_local_experts, self.config)

        # Initialize token dispatcher
        if self.config.moe_token_dispatcher_type == 'alltoall':
            from .token_dispatcher import MindSpeedMOEAlltoAllFbOverlapTokenDispatcher
            self.token_dispatcher = MindSpeedMOEAlltoAllFbOverlapTokenDispatcher(
                self.num_local_experts, self.local_expert_indices, config=self.config
            )
        else:
            raise AssertionError('currently fb overlap only support alltoall token dispatcher')

        # Initialize shared experts
        if self.use_shared_expert:
            self.shared_experts = build_module(self.submodules.shared_experts, config=self.config)
            # fb overlap set shared expert overlap by default
            self.shared_expert_overlap = True

        if getattr(get_args(), "print_expert_load", False) or getattr(get_args(), "enable_expert_placement", False):
            if get_args().moe_tp_extend_ep:
                self.ep_world_size = parallel_state.get_tensor_and_expert_parallel_world_size()
            else:
                self.ep_world_size = parallel_state.get_expert_model_parallel_world_size()

            self.expert_placement_init(self.ep_world_size)

    def forward(self, hidden_states):
        # FB overlap will not call forward for entire MoE Layer
        pass
