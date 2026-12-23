# Copyright 2025 Huawei Technologies Co., Ltd.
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
from functools import wraps

import torch
from megatron.core.parallel_state import (
    get_pipeline_model_parallel_rank,
    get_pipeline_model_parallel_world_size,
)
from mindspeed.args_utils import get_full_args as get_args
from mindspeed.core.optimizer.virtual_optimizer.virtual_adam import (
    virtual_optimizer_step_impl,
    virtual_optimizer_replace,
    VirtualAllocator,
)


# Process-local (args, PP configuration, allocator) shared by raw optimizers.
# Sharing keeps one swap budget for chained optimizers; keeping it outside args
# leaves checkpointed training arguments free of runtime allocator objects.
_ALLOCATOR_CONTEXT = None


def virtual_optimizer_step(self, closure=None):
    """``AdamW.step`` replacement that updates params with optimizer states in virtual memory."""
    if not hasattr(self, "virtual_allocator"):
        self.virtual_allocator = get_global_virtual_allocator()
    self.print_swap_flag = not hasattr(self, "print_swap_flag")
    with torch.no_grad():
        loss = virtual_optimizer_step_impl(self, closure)
    return loss


def _bind_raw_optimizer(optimizer):
    """Bind the virtual step to the optimizer instance created by MCore 0.18."""
    if optimizer is None:
        return

    if getattr(optimizer, "_mindspeed_virtual_optimizer_bound", False):
        if getattr(optimizer, "state", None):
            virtual_optimizer_replace(optimizer, get_global_virtual_allocator())
        return

    for group in getattr(optimizer, "param_groups", []):
        group.setdefault("amsgrad", False)
        group.setdefault("maximize", False)

    optimizer.step = types.MethodType(virtual_optimizer_step, optimizer)
    if hasattr(optimizer, "state_dict"):
        optimizer.state_dict = get_optimizer_state_saver_wrapper(optimizer.state_dict)
    if hasattr(optimizer, "load_state_dict"):
        optimizer.load_state_dict = get_optimizer_state_loader_wrapper(optimizer)
    optimizer._mindspeed_virtual_optimizer_bound = True

    # Float16Optimizer and DistributedOptimizer initialize Adam states while
    # they are being constructed. Move those existing states immediately;
    # empty states will be allocated from swap memory by the first step.
    if getattr(optimizer, "state", None):
        virtual_optimizer_replace(optimizer, get_global_virtual_allocator())


def bind_virtual_optimizer(optimizer):
    """Find and bind all raw optimizers contained in an MCore optimizer result."""
    if optimizer is None:
        return optimizer
    if isinstance(optimizer, tuple):
        for item in optimizer:
            bind_virtual_optimizer(item)
        return optimizer

    chained = getattr(optimizer, "chained_optimizers", None)
    if chained is not None:
        for item in chained:
            bind_virtual_optimizer(item)
        return optimizer

    inner = getattr(optimizer, "optimizer", None)
    if inner is not None and inner is not optimizer:
        bind_virtual_optimizer(inner)
    elif hasattr(optimizer, "param_groups") and hasattr(optimizer, "state"):
        _bind_raw_optimizer(optimizer)
    return optimizer


def get_optimizer_builder_wrapper(fn):
    """Adapt the MCore 0.18 optimizer factory without assuming an Adam class."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        optimizer = fn(*args, **kwargs)
        return bind_virtual_optimizer(optimizer)

    return wrapper


def get_global_virtual_allocator():
    """Reuse the allocator until the args identity, PP layout or budget changes."""
    global _ALLOCATOR_CONTEXT
    args = get_args()
    pp_rank = get_pipeline_model_parallel_rank()
    pp_stages = get_pipeline_model_parallel_world_size()
    sizes = tuple(args.virtual_optimizer or ())
    config = (pp_rank, pp_stages, sizes)
    if _ALLOCATOR_CONTEXT is None or _ALLOCATOR_CONTEXT[0] is not args or _ALLOCATOR_CONTEXT[1] != config:
        _ALLOCATOR_CONTEXT = (
            args,
            config,
            VirtualAllocator(pp_rank, pp_stages, list(sizes) or None),
        )
    return _ALLOCATOR_CONTEXT[2]


def get_optimizer_state_loader_wrapper(optimizer):
    """Restore virtual moments after the raw optimizer finishes loading state."""
    load_state_dict = optimizer.load_state_dict

    @wraps(load_state_dict)
    def wrapper(*args, **kwargs):
        previous_state = {
            param: {
                name: tensor
                for name, tensor in state.items()
                if name in ("exp_avg", "exp_avg_sq") and getattr(tensor, "swap_tensor", False)
            }
            for param, state in optimizer.state.items()
        }
        result = load_state_dict(*args, **kwargs)
        virtual_optimizer_replace(optimizer, get_global_virtual_allocator(), previous_state)
        return result

    return wrapper


def get_optimizer_state_saver_wrapper(state_dict):
    """Export ordinary tensors before serialization accesses their storages."""

    @wraps(state_dict)
    def wrapper(*args, **kwargs):
        result = state_dict(*args, **kwargs)
        result["state"] = {
            param_id: {
                name: value.cpu() if getattr(value, "swap_tensor", False) else value for name, value in state.items()
            }
            for param_id, state in result["state"].items()
        }
        return result

    return wrapper


def replace_swap_tensor_wrapper(fn):
    """Wrap optimizer state-load methods to rebind virtual optimizer after loading."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        res = fn(self, *args, **kwargs)
        bind_virtual_optimizer(self)
        return res

    return wrapper
