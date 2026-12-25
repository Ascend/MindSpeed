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

"""Define optimize send and recv communication feature
of pipeline parallel training.

Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
Copyright (c) 2025, Huawei Technologies Co., Ltd. All rights reserved.
"""

from argparse import ArgumentParser, Namespace

from mindspeed.features_manager.feature import MindSpeedFeature
from mindspeed.patch_utils import MindSpeedPatchesManager


class OptimizeSendRecvCommFeature(MindSpeedFeature):
    """Optimize send/recv communication for non-interleaved pipeline stages.

    Requires optimization_level >= 2; patches schedule selection and model-parallel group creation to
    add a dedicated P2P stream group. Applies only without virtual pipeline stages and is incompatible
    with RiPipe recompute schedules and layouts that imply virtual stages.
    """

    def __init__(  # pylint: disable=useless-parent-delegation
        self,
        feature_name: str = "optimize-send-recv-comm",
        optimization_level: int = 2,
    ):
        super().__init__(feature_name, optimization_level)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            "--optimize-send-recv-comm",
            action="store_true",
            help="optimize send/recv communication for pipeline parallelism without interleaving",
        )

    def register_patches(
        self,
        patch_manager: MindSpeedPatchesManager,
        args: Namespace,
    ):
        # pylint: disable=import-outside-toplevel
        from mindspeed.core.pipeline_parallel.optimize_send_recv_comm.adaptor import (
            mindspeed_get_forward_backward_func,
            mindspeed_initialize_model_parallel_wrapper,
            mindspeed_destroy_model_parallel_wrapper,
        )

        if getattr(args, self.feature_name, None):
            if (
                getattr(args, "num_layers_per_virtual_pipeline_stage", None)
                is None  # noqa
            ):
                patch_manager.register_patch(
                    "megatron.core.pipeline_parallel.schedules.get_forward_backward_func",  # noqa
                    mindspeed_get_forward_backward_func,
                )
                patch_manager.register_patch(
                    "megatron.core.parallel_state.initialize_model_parallel",
                    mindspeed_initialize_model_parallel_wrapper,
                )
                patch_manager.register_patch(
                    "megatron.core.parallel_state.destroy_model_parallel",
                    mindspeed_destroy_model_parallel_wrapper,
                )
