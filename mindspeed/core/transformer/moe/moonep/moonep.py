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

"""Flex dispatcher wiring for synchronous Ascend MoonEP."""

from __future__ import annotations

from functools import wraps

from .moonep_runtime import close_moonep, initialize_moonep
from .virtual_expert_load_balancer import VirtualExpertLoadBalancer


def build_moonep_flex_token_dispatcher():
    """Return a Flex subclass that changes only manager construction."""
    from megatron.core.transformer.moe.token_dispatcher import (
        MoEFlexTokenDispatcher,
        MoETokenDispatcher,
        _DispatchManager,
    )

    class _VirtualExpertMoonEPManager(VirtualExpertLoadBalancer, _DispatchManager):
        def __init__(self, group, num_local_experts, num_experts, config):
            VirtualExpertLoadBalancer.__init__(
                self,
                group=group,
                num_local_experts=num_local_experts,
                num_experts=num_experts,
                config=config,
            )

    class MoonEPFlexTokenDispatcher(MoEFlexTokenDispatcher):
        """Flex token dispatcher replacement that constructs MoonEP's NPU communication manager."""

        def __init__(self, num_local_experts, local_expert_indices, config, pg_collection=None):
            # Upstream Flex rejects the private "moonep" backend. Reuse all six
            # public stages but construct only the NPU manager here.
            MoETokenDispatcher.__init__(self, config=config, pg_collection=pg_collection)
            if self.tp_size != 1:
                raise ValueError("synchronous MoonEP requires expert tensor parallel size 1")
            import torch
            from .moonep_contract import sequence_parallel_size

            sequence_parallel_size(config)
            if torch.distributed.get_world_size(group=pg_collection.tp) != int(
                getattr(config, "tensor_model_parallel_size", 1)
            ):
                raise ValueError("MoonEP Attention TP group disagrees with configuration")
            # Core's tp_ep group is ETP x EP, not Attention TP x EP. With
            # ETP=1 it must preserve the EP expert-owner order exactly.
            if torch.distributed.get_process_group_ranks(self.tp_ep_group) != (
                torch.distributed.get_process_group_ranks(self.ep_group)
            ):
                raise ValueError("MoonEP ETP=1 requires matching EP and ETP x EP rank order")
            self.num_local_experts = int(num_local_experts)
            self.local_expert_indices = tuple(local_expert_indices)
            expected_indices = tuple(
                range(
                    self.ep_rank * self.num_local_experts,
                    (self.ep_rank + 1) * self.num_local_experts,
                )
            )
            if self.local_expert_indices != expected_indices:
                raise ValueError("MoonEP local expert indices disagree with the EP rank")
            self._comm_manager = _VirtualExpertMoonEPManager(
                group=self.tp_ep_group,
                num_local_experts=self.num_local_experts,
                num_experts=int(config.num_moe_experts),
                config=config,
            )
            self.cudagraph_attrs = []

        def get_expert_zero_copy_buffers(self):
            # The private Experts Autograd boundary supplies Z2/Z4 directly;
            # the generic TE op-fuser must not allocate or bind another buffer.
            return None, None

        def wrap_layer_input(self, hidden_states):
            """Expose the dispatcher boundary on older Megatron Core."""
            return self._comm_manager.wrap_layer_input(hidden_states)

        def finalize_layer_output(self, output):
            """Attach the exact plan after model-specific layer postprocessing."""
            return self._comm_manager.finalize_output(output)

    _VirtualExpertMoonEPManager.__name__ = "_VirtualExpertMoonEPManager"
    MoonEPFlexTokenDispatcher.__name__ = "MoonEPFlexTokenDispatcher"
    return MoonEPFlexTokenDispatcher


def moonep_moe_layer_init_wrapper(fn):
    """Bind the layer's experts to MoonEP's virtual-expert load balancer after init."""

    @wraps(fn)
    def wrapper(layer, *args, **kwargs):
        result = fn(layer, *args, **kwargs)
        dispatcher = getattr(layer, "token_dispatcher", None)
        manager = getattr(dispatcher, "_comm_manager", None)
        if isinstance(manager, VirtualExpertLoadBalancer):
            manager.bind_experts(layer.experts)
        return result

    return wrapper


def moonep_moe_layer_route_wrapper(fn):
    """Expose a layer-input hook without changing upstream Megatron."""

    @wraps(fn)
    def wrapper(layer, hidden_states, *args, **kwargs):
        dispatcher = getattr(layer, "token_dispatcher", None)
        manager = getattr(dispatcher, "_comm_manager", None)
        if isinstance(manager, VirtualExpertLoadBalancer):
            hidden_states = dispatcher.wrap_layer_input(hidden_states)
        return fn(layer, hidden_states, *args, **kwargs)

    return wrapper


def moonep_moe_layer_postprocess_wrapper(fn):
    """Expose the final layer-output boundary on older Megatron Core."""

    @wraps(fn)
    def wrapper(layer, *args, **kwargs):
        output = fn(layer, *args, **kwargs)
        dispatcher = getattr(layer, "token_dispatcher", None)
        manager = getattr(dispatcher, "_comm_manager", None)
        if isinstance(manager, VirtualExpertLoadBalancer):
            output = dispatcher.finalize_layer_output(output)
        return output

    return wrapper


def setup_wrapper(fn):
    """Initialize MoonEP process resources after Megatron model/optimizer setup finishes."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        initialize_moonep()
        return result

    return wrapper


def save_checkpoint_wrapper(fn):
    """Drain in-flight MoonEP peer work before Megatron saves a checkpoint."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        from .moonep_runtime import checkpoint_drain

        checkpoint_drain()
        return fn(*args, **kwargs)

    return wrapper


def destroy_model_parallel_wrapper(fn):
    """Finalize MoonEP resources before Megatron destroys the model-parallel groups."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        close_moonep()
        return fn(*args, **kwargs)

    return wrapper
