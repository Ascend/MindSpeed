# Copyright (c) 2024; NVIDIA CORPORATION. All rights reserved.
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

from typing import List, Optional
from functools import wraps

import torch
from megatron.core import parallel_state
from megatron.training.global_vars import get_args
from mindspeed.core.distributed.layerzero.zero3 import LayerZeRO3


def scale_gradients(model, scaling_factor: float):
    """Scale gradients of a root LayerZeRO3 model in place."""
    if not (isinstance(model, LayerZeRO3) and model._is_root):
        raise ValueError(f"This func expects to be called on a LayerZeRO3 root instance, got {type(model)}")

    for param in model.parameters():
        if param.requires_grad and param.grad is not None:
            param.grad.data *= scaling_factor


def mga_finalize_model_grads(*args, **kwargs):
    """All-reduce token counts and normalize gradients for LayerZeRO models."""
    num_tokens = kwargs.get('num_tokens', None)
    if num_tokens is not None:
        # the number of tokens is only present on the last stage, so broadcast it
        # to the other ranks in the pipeline parallel group.
        torch.distributed.broadcast(
            num_tokens,
            src=parallel_state.get_pipeline_model_parallel_last_rank(),
            group=parallel_state.get_pipeline_model_parallel_group(),
        )
        # all-reduce across DP ranks.
        torch.distributed.all_reduce(num_tokens, group=parallel_state.get_data_parallel_group())
        model = kwargs.get('model', None)
        if model is None and args:
            model = args[0]
        for model_chunk in model:
            if num_tokens > 0:
                scaling = 1.0 / num_tokens
                scale_gradients(model_chunk, scaling)
    return None
