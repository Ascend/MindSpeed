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

from functools import wraps

import torch
from mindspeed.core.optimizer.utils import _distributed_group_rank


def distributed_optimizer_checkpoint_init_wrapper(init_func):
    """Wrap ``DistributedOptimizer.__init__`` to rebuild checkpoint lookup in optimizer shard order."""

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
    """Wrap parameter-state restore to run under ``torch.no_grad``."""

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
