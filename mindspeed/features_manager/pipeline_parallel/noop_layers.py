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

"""Define noop layer feature of pipeline training.

Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
Copyright (c) 2025, Huawei Technologies Co., Ltd.  All rights reserved.
"""

from argparse import ArgumentParser, Namespace
from logging import getLogger

from mindspeed.features_manager.feature import MindSpeedFeature
from mindspeed.patch_utils import is_megatron_training_available, MindSpeedPatchesManager

LOG = getLogger(__name__)


class NoopLayersFeature(MindSpeedFeature):
    """Skip selected transformer layers by building no-op placeholders.

    Requires optimization_level >= 2; accepts comma-separated zero-based global layer indices. Skipped
    layers are excluded from layer construction, FLOP estimation and MoE metric aggregation, and are
    disabled automatically when ``--automated-pipeline`` is enabled.
    """

    def __init__(  # pylint: disable=useless-parent-delegation
        self,
        feature_name: str = "noop-layers",
        optimization_level: int = 2,
    ):
        super().__init__(feature_name, optimization_level)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            "--noop-layers",
            type=str,
            help="comma-separated zero-based global layer indices to replace with no-op layers (default: None)",
        )

    def post_validate_args(self, args: Namespace):
        if getattr(args, "automated_pipeline", None):
            LOG.warning("disable noop_layers when enabling automated pipeline")
            args.noop_layers = None

        if isinstance(args.noop_layers, str):
            noop_layers = set()
            for x in args.noop_layers.split(","):
                if not x.isdigit():
                    raise ValueError(f"noop layer must be digit, but it's {x}")
                layer = int(x)
                if layer >= args.num_layers or layer < 0:
                    raise AssertionError(
                        f"each element in args.noop_layers({args.noop_layers})"
                        f" should bigger or equal to 0 "
                        f"and smaller than args.num_layers({args.num_layers})"
                    )
                noop_layers.add(layer)
            args.noop_layers = noop_layers

    def register_patches(
        self,
        patch_manager: MindSpeedPatchesManager,
        args: Namespace,
    ):
        # pylint: disable=import-outside-toplevel
        from mindspeed.core.pipeline_parallel.noop_layers.adaptor import (
            mindspeed_build_layers,
            mindspeed_calc_flop,
            mindspeed_track_moe_metrics,
        )

        if getattr(args, self.feature_name, None):
            patch_manager.register_patch(
                "megatron.core.transformer.transformer_block.TransformerBlock._build_layers",  # noqa
                mindspeed_build_layers,
            )

            megatron_training_available = is_megatron_training_available()
            if megatron_training_available:
                patch_manager.register_patch(
                    "megatron.training.training.num_floating_point_operations",
                    mindspeed_calc_flop,
                )

            patch_manager.register_patch(
                "megatron.core.transformer.moe.moe_utils.track_moe_metrics",
                mindspeed_track_moe_metrics,
            )
