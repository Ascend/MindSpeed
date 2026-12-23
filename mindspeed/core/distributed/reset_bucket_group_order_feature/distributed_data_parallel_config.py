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

from functools import wraps
from mindspeed.args_utils import get_full_args as get_args


def distributed_data_parallel_config_init_wrapper(fn):
    """Propagate --reset-bucket-group-order from runtime args to the DDP config instance."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        fn(*args, **kwargs)
        self = args[0]
        global_args = get_args()
        reset_bucket_group_order = getattr(global_args, "reset_bucket_group_order", False)
        setattr(self, "reset_bucket_group_order", reset_bucket_group_order)

    return wrapper
