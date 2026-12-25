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

from argparse import Namespace

from mindspeed.features_manager.feature import MindSpeedFeature
from mindspeed.patch_utils import is_megatron_training_available, MindSpeedPatchesManager


class OptimizeP2PCommFeature(MindSpeedFeature):
    """Use individual isend/irecv instead of batched P2P on NPU for pipeline stages.

    Applies automatically when pipeline parallelism has at least two stages and
    ``--num-layers-per-virtual-pipeline-stage`` is unset (an explicit layout that
    sets virtual stages is exempt), forcing ``batch_p2p_comm=False`` so Megatron
    issues per-op P2P calls on NPU.
    """

    def __init__(  # pylint: disable=useless-parent-delegation
        self,
        feature_name: str = "pipeline-model-parallel-size",
        optimization_level: int = 2,
    ):
        super().__init__(feature_name, optimization_level)

    def register_patches(
        self,
        patch_manager: MindSpeedPatchesManager,
        args: Namespace,
    ):
        # pylint: disable=import-outside-toplevel
        from mindspeed.core.pipeline_parallel.optimize_p2p_comm.adaptor import (
            core_transformer_config_from_args_wrapper,
        )

        if getattr(args, self.feature_name, None) and int(args.pipeline_model_parallel_size) >= 2:
            if (
                getattr(args, "num_layers_per_virtual_pipeline_stage", None) is None  # noqa
                and not (
                    getattr(args, "pipeline_model_parallel_layout", None) is not None
                    and getattr(args, "virtual_pipeline_model_parallel_size", None) is not None
                )
            ):
                megatron_training_available = is_megatron_training_available()
                if megatron_training_available:
                    patch_manager.register_patch(
                        "megatron.training.arguments.core_transformer_config_from_args",  # noqa
                        core_transformer_config_from_args_wrapper,
                    )
