# Copyright 2024 Huawei Technologies Co., Ltd.
# Copyright (c) 2022-2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from megatron.core.parallel_state import get_tensor_model_parallel_group, get_expert_tensor_and_model_parallel_group
from megatron.core.tensor_parallel.layers import (
    ColumnParallelLinear,
    RowParallelLinear,
    _initialize_affine_weight_cpu,
    _initialize_affine_weight_gpu,
    set_tensor_model_parallel_attributes,
    linear_with_grad_accumulation_and_async_allreduce,
    linear_with_frozen_weight,
)
from megatron.core.tensor_parallel.mappings import (
    scatter_to_tensor_model_parallel_region,
    reduce_from_tensor_model_parallel_region,
    gather_from_tensor_model_parallel_region,
    copy_to_tensor_model_parallel_region,
)
from megatron.core.tensor_parallel.mappings import (
    scatter_to_sequence_parallel_region as megatron_scatter_to_sequence_parallel_region,
)
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region as megatron_gather_from_sequence_parallel_region,
)

from mindspeed.args_utils import get_full_args as get_args
from .unaligned_column_parallel_linear import UnalignedColumnParallelLinear
from .unaligned_row_parallel_linear import UnalignedRowParallelLinear
from .unaligned_utils import (
    unaligned_divide,
    unaligned_scatter_to_sequence_parallel_region,
    unaligned_reduce_scatter_to_sequence_parallel_region,
    unaligned_gather_from_sequence_parallel_region,
)


class UnalignedColumnParallelLinearAdaptor(UnalignedColumnParallelLinear, ColumnParallelLinear):
    """ColumnParallelLinear replacement that splits unaligned weights unevenly across TP ranks."""

    def __init__(self, *args, **kwargs):
        config = kwargs['config']
        explicit_expert_comm = config.tensor_model_parallel_size > 1 or config.expert_model_parallel_size > 1
        if 'is_expert' not in kwargs:
            kwargs['is_expert'] = False
        if 'tp_comm_buffer_name' not in kwargs:
            kwargs['tp_comm_buffer_name'] = None

        if kwargs['is_expert'] and explicit_expert_comm and config.moe_extended_tp:
            kwargs['parallel_group'] = get_expert_tensor_and_model_parallel_group()
        else:
            kwargs['parallel_group'] = get_tensor_model_parallel_group()

        if kwargs['tp_comm_buffer_name'] == 'qkv':
            kwargs['fusion_number'] = (
                config.hidden_size + 2 * config.kv_channels * config.num_query_groups
            ) // config.num_query_groups
        else:
            kwargs['fusion_number'] = 1

        if not config.variable_seq_lengths:
            kwargs['seq_length'] = get_args().seq_length

        kwargs['_initialize_affine_weight_cpu'] = _initialize_affine_weight_cpu
        kwargs['_initialize_affine_weight_gpu'] = _initialize_affine_weight_gpu
        kwargs['set_tensor_model_parallel_attributes'] = set_tensor_model_parallel_attributes
        kwargs['linear_with_grad_accumulation_and_async_allreduce'] = linear_with_grad_accumulation_and_async_allreduce
        kwargs['gather_from_tensor_model_parallel_region'] = gather_from_tensor_model_parallel_region
        kwargs['copy_to_tensor_model_parallel_region'] = copy_to_tensor_model_parallel_region
        kwargs['linear_with_frozen_weight'] = linear_with_frozen_weight
        super().__init__(*args, **kwargs)


class UnalignedRowParallelLinearAdaptor(UnalignedRowParallelLinear, RowParallelLinear):
    """RowParallelLinear replacement that splits unaligned weights unevenly across TP ranks."""

    def __init__(self, *args, **kwargs):
        config = kwargs['config']
        explicit_expert_comm = config.tensor_model_parallel_size > 1 or config.expert_model_parallel_size > 1
        if 'is_expert' not in kwargs:
            kwargs['is_expert'] = False
        if 'tp_comm_buffer_name' not in kwargs:
            kwargs['tp_comm_buffer_name'] = None

        if kwargs['is_expert'] and explicit_expert_comm and config.moe_extended_tp:
            kwargs['parallel_group'] = get_expert_tensor_and_model_parallel_group()
        else:
            kwargs['parallel_group'] = get_tensor_model_parallel_group()

        if kwargs['tp_comm_buffer_name'] is not None and not kwargs['tp_comm_buffer_name'].startswith(
            'fc'
        ):  # attention.linear_proj
            kwargs['fusion_number'] = config.hidden_size // config.num_query_groups
        else:
            kwargs['fusion_number'] = 1

        if not config.variable_seq_lengths:
            kwargs['seq_length'] = get_args().seq_length

        kwargs['_initialize_affine_weight_cpu'] = _initialize_affine_weight_cpu
        kwargs['_initialize_affine_weight_gpu'] = _initialize_affine_weight_gpu
        kwargs['linear_with_grad_accumulation_and_async_allreduce'] = linear_with_grad_accumulation_and_async_allreduce
        kwargs['scatter_to_tensor_model_parallel_region'] = scatter_to_tensor_model_parallel_region
        kwargs['linear_with_frozen_weight'] = linear_with_frozen_weight
        kwargs['reduce_from_tensor_model_parallel_region'] = reduce_from_tensor_model_parallel_region
        super().__init__(*args, **kwargs)


def divide_adaptor(numerator, denominator):
    """Split numerator across TP ranks, giving the extra unit to the first (numerator % world_size) ranks."""
    if numerator % denominator != 0:
        rank = torch.distributed.get_rank(group=get_tensor_model_parallel_group())
        return unaligned_divide(numerator, denominator, rank)
    return numerator // denominator


def scatter_to_sequence_parallel_region_adaptor(embeddings):
    """Use the unaligned scatter path when the sequence is not divisible by TP size."""
    world_size = torch.distributed.get_world_size(group=get_tensor_model_parallel_group())
    if embeddings.size()[0] % world_size != 0:
        return unaligned_scatter_to_sequence_parallel_region(embeddings, get_tensor_model_parallel_group())
    else:
        return megatron_scatter_to_sequence_parallel_region(embeddings)


def reduce_scatter_to_sequence_parallel_region_adaptor(inputs):
    """Reduce-scatter through the unaligned path that tolerates unequal per-rank sizes."""
    group = get_tensor_model_parallel_group()
    return unaligned_reduce_scatter_to_sequence_parallel_region(inputs, group)


def gather_from_sequence_parallel_region_adaptor(inputs, tensor_parallel_output_grad=True):
    """All-gather with the unaligned path when the global sequence is not divisible by TP size."""
    group = get_tensor_model_parallel_group()
    world_size = torch.distributed.get_world_size(group)

    dim_size = torch.tensor(inputs.shape[0], dtype=torch.long, device=inputs.device)
    torch.distributed.all_reduce(dim_size, group=group)
    total_dim_size = dim_size.item()

    if total_dim_size % world_size != 0:
        return unaligned_gather_from_sequence_parallel_region(
            inputs, total_dim_size, group, tensor_parallel_output_grad
        )
    else:
        return megatron_gather_from_sequence_parallel_region(inputs, tensor_parallel_output_grad)


def get_rotary_seq_len(
    self, inference_params, transformer, transformer_input, transformer_config, packed_seq_params=None
) -> float:
    """Return the rotary sequence length for unaligned sequence-parallel layouts."""
    if inference_params is not None:
        rotary_seq_len = inference_params.max_sequence_length
    else:
        if transformer.input_tensor is not None:
            rotary_seq_len = transformer.input_tensor.size(0)
        else:
            rotary_seq_len = transformer_input.size(0)

        if transformer_config.sequence_parallel:
            if not transformer_config.variable_seq_lengths:
                rotary_seq_len = get_args().seq_length
            else:
                rotary_seq_len = torch.Tensor([rotary_seq_len]).cuda().int()
                torch.distributed.all_reduce(
                    rotary_seq_len, op=torch.distributed.ReduceOp.SUM, group=get_tensor_model_parallel_group()
                )
                rotary_seq_len = rotary_seq_len.item()

    rotary_seq_len *= transformer_config.context_parallel_size

    return rotary_seq_len


def unaligned_transformer_config_post_init_wrapper(fn):
    """Decorate TransformerConfig.__post_init__ to bypass the head-divisibility assertion.

    Only when the number of attention heads (or query groups) is not divisible by the
    tensor model parallel size and ``unaligned_linear`` is active, temporarily set
    ``tensor_model_parallel_size = 1`` so the megatron-native divisibility checks pass;
    all other validation is left to megatron.
    """

    @wraps(fn)
    def wrapper(self):
        tp = self.tensor_model_parallel_size
        heads_need = tp > 1 and (self.num_attention_heads % tp != 0)
        qg_need = (
            tp > 1
            and self.num_query_groups is not None
            and (self.num_query_groups % tp != 0)
            and (tp % self.num_query_groups != 0)
        )
        if not (heads_need or qg_need):
            return fn(self)
        self.tensor_model_parallel_size = 1
        try:
            return fn(self)
        finally:
            self.tensor_model_parallel_size = tp

    return wrapper
