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

from functools import wraps

import torch_npu

from megatron.training.utils import print_rank_0

from mindspeed.args_utils import get_full_args as get_args
from mindspeed.core.hccl_buffer.hccl_adaptive_func import (
    get_hccl_group_config,
    hccl_buffer_auto_adaptive,
    parse_hccl_buffer_string,
    _HCCL_GROUP_BUFFER,
)


def merge_hccl_config(options, hccl_config):
    """Merge HCCL fields without dropping options supplied by another feature."""
    if not hccl_config:
        return options

    if options is None or not hasattr(options, "hccl_config"):
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()

    original_hccl_config = dict(getattr(options, "hccl_config", None) or {})
    original_hccl_config.update(hccl_config)
    options.hccl_config = original_hccl_config
    return options


def get_nccl_options_wrapper(get_nccl_options):
    """Inject the configured HCCL buffer size into process-group options."""

    @wraps(get_nccl_options)
    def wrapper(pg_name, nccl_comm_cfgs):
        args = get_args()
        options = get_nccl_options(pg_name, nccl_comm_cfgs)
        if args.hccl_group_buffer is None and not args.hccl_group_buffer_adaptive:
            return options

        buffer_size = get_hccl_group_config(_HCCL_GROUP_BUFFER, pg_name)
        if buffer_size is None:
            return options
        return merge_hccl_config(options, {"hccl_buffer_size": buffer_size})

    return wrapper


def hccl_buffer_adaptive_wrapper(initialize_model_parallel):
    """Compute adaptive HCCL buffer sizes before Megatron creates process groups."""

    @wraps(initialize_model_parallel)
    def wrapper(*args, **kwargs):
        config = get_args()
        global _HCCL_GROUP_BUFFER

        if config.hccl_group_buffer_adaptive:
            hccl_buffer_auto_adaptive(config)
            print_rank_0(f"hccl_group_buffer_adaptive: {_HCCL_GROUP_BUFFER}")

        return initialize_model_parallel(*args, **kwargs)

    return wrapper


def hccl_buffer_set_wrapper(initialize_model_parallel):
    """Parse explicit per-group HCCL buffer sizes before process groups are created."""

    @wraps(initialize_model_parallel)
    def wrapper(*args, **kwargs):
        config = get_args()

        if config.hccl_group_buffer is not None:
            parse_hccl_buffer_string(config.hccl_group_buffer)
            print_rank_0(f"hccl_group_buffer_set: {_HCCL_GROUP_BUFFER}")

        return initialize_model_parallel(*args, **kwargs)

    return wrapper
