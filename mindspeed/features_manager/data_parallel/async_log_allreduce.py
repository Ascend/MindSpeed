# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
# Copyright 2022 Huawei Technologies Co., Ltd.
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

# SPDX-License-Identifier: BSD-3-Clause OR Apache-2.0 OR MIT

from argparse import ArgumentParser, Namespace
from logging import getLogger

from mindspeed.features_manager.feature import MindSpeedFeature
from mindspeed.patch_utils import MindSpeedPatchesManager

LOG = getLogger(__name__)


class AsyncLogAllreduceFeature(MindSpeedFeature):
    """Reduce training log metrics asynchronously to hide communication latency.

    Requires optimization_level >= 2; starts the loss-reduction AllReduce asynchronously on the last
    pipeline stage so it overlaps with the optimizer step. Useful for cross-DataCenter (DC) training.
    """

    def __init__(
        self,
        feature_name: str = "async-log-allreduce",
        optimization_level: int = 2,
    ):
        super().__init__(feature_name, optimization_level)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title='overlap_p2p_comm_or_async_log_allreduce_')
        group.add_argument(
            '--async-log-allreduce',
            action='store_true',
            help='overlap log-metric AllReduce with the optimizer step to reduce communication overhead; '
            'useful for cross-DataCenter training')

    def register_patches(
        self,
        patch_manager: MindSpeedPatchesManager,
        args: Namespace,
    ):
        # pylint: disable=import-outside-toplevel
        from mindspeed.core.data_parallel.async_log_allreduce import train_step
        patch_manager.register_patch('megatron.training.training.train_step', train_step)
