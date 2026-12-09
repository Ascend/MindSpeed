# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

from functools import wraps

import torch
from mindspeed.core.optimizer.utils import _distributed_group_rank


def distributed_optimizer_checkpoint_init_wrapper(init_func):
    @wraps(init_func)
    def wrapper(self, *args, **kwargs):
        init_func(self, *args, **kwargs)
        # Stub optimizers and custom FSDP do not build a local shard map.
        if not hasattr(self, "model_param_group_index_map"):
            return

        # Megatron 0.12 builds the checkpoint lookup in gradient-buffer order, then
        # puts native FP32 shards before FP16/BF16-derived shards in each optimizer
        # group. Rebuild the lookup with the optimizer's actual shard order.
        for group_index, (fp32_params, float16_params) in enumerate(
            zip(self.model_fp32_groups, self.model_float16_groups)
        ):
            for group_order, param in enumerate([*fp32_params, *float16_params]):
                self.model_param_group_index_map[param] = (group_index, group_order)

    return wrapper


def restore_optimizer_parameter_state_wrapper(restore_func):
    @wraps(restore_func)
    def wrapper(self, model_param, tensors):
        # A native FP32 shard is a view of the trainable model parameter.
        with torch.no_grad():
            return restore_func(self, model_param, tensors)

    return wrapper


def load_parameter_state(self, filename: str, *, update_legacy_format=False):
    """Load distributed optimizer parameter state through CPU for cross-device resume."""
    if self.is_stub_optimizer:
        return
    state_dict = None
    if _distributed_group_rank(self.data_parallel_group) == 0:
        state_dict = torch.load(filename, map_location='cpu')

    self.load_parameter_state_from_dp_zero(state_dict, update_legacy_format=update_legacy_format)
