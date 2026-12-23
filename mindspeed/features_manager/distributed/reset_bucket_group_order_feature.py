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

from argparse import ArgumentParser

from mindspeed.features_manager.feature import MindSpeedFeature


class ResetBucketGroupOrderFeature(MindSpeedFeature):
    """Reorder parameter all-gather completion to match forward consumption order.

    Requires optimization_level >= 2 and ``--overlap-param-gather`` so bucket groups can be linked as
    parameters are first used in forward.
    """

    def __init__(self):
        super().__init__('reset-bucket-group-order', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--reset-bucket-group-order',
            action='store_true',
            default=False,
            help='order overlapping parameter all-gathers to match forward consumption',
        )

    def validate_args(self, args):
        reset_bucket_group_order = getattr(args, "reset_bucket_group_order", False)
        overlap_param_gather = getattr(args, "overlap_param_gather", False)
        if reset_bucket_group_order and not overlap_param_gather:
            raise AssertionError('overlap param gather is compatible with reset bucket group order')

    def register_patches(self, patch_manager, args):
        if getattr(args, self.feature_name, None):
            reset_bucket_group_order = getattr(args, "reset_bucket_group_order", False)
            if reset_bucket_group_order:
                from mindspeed.core.distributed.reset_bucket_group_order_feature.distributed_data_parallel_config import (
                    distributed_data_parallel_config_init_wrapper,
                )

                patch_manager.register_patch(
                    'megatron.core.distributed.distributed_data_parallel_config.DistributedDataParallelConfig.__init__',
                    distributed_data_parallel_config_init_wrapper,
                )

                from mindspeed.core.distributed.reset_bucket_group_order_feature.distributed_data_parallel import (
                    distributed_data_parallel_init_wrapper,
                )

                patch_manager.register_patch(
                    'megatron.core.distributed.distributed_data_parallel.DistributedDataParallel.DistributedDataParallel.__init__',
                    distributed_data_parallel_init_wrapper,
                )

                from mindspeed.core.distributed.reset_bucket_group_order_feature.distributed_data_parallel import (
                    _make_forward_pre_hook,
                )

                patch_manager.register_patch(
                    'megatron.core.distributed.distributed_data_parallel.DistributedDataParallel._make_forward_pre_hook',
                    _make_forward_pre_hook,
                )
