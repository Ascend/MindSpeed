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

import time
from argparse import ArgumentParser

from mindspeed.features_manager.feature import MindSpeedFeature

SWAP_DELAY = 10


class SmartSwapFeature(MindSpeedFeature):
    """Enable profiling-driven activation swapping.

    Replaces the NPU allocator and wraps ``train_step`` with the smart-swap policy manager. Incompatible
    with adaptive selective recompute (``--adaptive-recompute-device-size > 0`` or
    ``--adaptive-recompute-device-swap``).
    """

    def __init__(self):
        super().__init__('smart-swap', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--smart-swap',
            action='store_true',
            default=False,
            help='enable the profiling-driven smart swap allocator.',
        )

    def validate_args(self, args):
        adaptive_recompute_enable = getattr(args, "adaptive_recompute_device_size", -1) > 0 or getattr(
            args, "adaptive-recompute-device-swap", False
        )
        if args.smart_swap and adaptive_recompute_enable:
            raise AssertionError('smart swap is not compatible with adaptive selective recompute')

    def register_patches(self, patch_manager, args):
        if getattr(args, self.feature_name, None):
            adaptive_recompute_enable = getattr(args, "adaptive_recompute_device_size", -1) > 0 or getattr(
                args, "adaptive-recompute-device-swap", False
            )
            if not adaptive_recompute_enable:
                from mindspeed.core.memory.smart_swap.swap_adaptor import change_allocator

                time.sleep(SWAP_DELAY)
                change_allocator()
                from mindspeed.core.memory.smart_swap.swap_megatron_adaptor import train_step_wrapper

                patch_manager.register_patch('megatron.training.training.train_step', train_step_wrapper)
