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
from megatron.core.parallel_state import get_data_parallel_world_size
from mindspeed.core.multi_modal.dist_train.dist_train_config import get_all_config
from mindspeed.core.multi_modal.dist_train.dist_parallel_state import is_in_subworld


def need_inner_data_parallel():
    """Whether the ViT sub-world needs an inner data-parallel group."""
    # only support for vit model
    if not is_in_subworld("vit"):
        return False
    if not any(cfg.main_dp for cfg in get_all_config().values()):
        return False
    return get_data_parallel_world_size() // get_global_data_parallel_size() > 1


def get_global_data_parallel_size():
    """Return main data parallel size"""
    all_config = get_all_config()
    global_dp_size = 0
    for config in all_config.values():
        if config.main_dp:
            global_dp_size = config.world_size // (
                config.tensor_model_parallel_size * config.pipeline_model_parallel_size * config.context_parallel_size
            )
    if global_dp_size == 0:
        raise AssertionError("No Main DP")
    return global_dp_size
