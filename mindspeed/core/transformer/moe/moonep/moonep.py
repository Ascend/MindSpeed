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


def moonep_moe_layer_forward_wrapper(fn):
    @wraps(fn)
    def wrapper(layer, *args, **kwargs):
        output, bias = fn(layer, *args, **kwargs)
        manager = getattr(layer.token_dispatcher, "_comm_manager", None)
        if isinstance(manager, VirtualExpertLoadBalancer):
            output = manager.finalize_output(output)
        return output, bias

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
