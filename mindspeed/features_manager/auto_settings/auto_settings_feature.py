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

import os
from argparse import ArgumentParser

from mindspeed.features_manager.feature import MindSpeedFeature


class AutoSettingsFeature(MindSpeedFeature):
    """Run automated performance/memory settings and automated pipeline search.

    Also triggered by the ``OOTB_OPTIMIZER_PARSE_ARGS``, ``OOTB_OPTIMIZER_PARSE_MODEL`` and
    ``OOTB_OPTIMIZER_PROFILING`` environment variables. Patches pretrain, model/optimizer setup and
    tokenizer construction; ``--save`` and ``--load`` are rejected with ``--auto-settings``.
    """

    def __init__(self):
        super().__init__('auto-settings', optimization_level=2)

    def is_need_apply(self, args):
        return args.auto_settings or os.getenv("OOTB_OPTIMIZER_PARSE_ARGS", "FALSE") == "TRUE" \
            or os.getenv("OOTB_OPTIMIZER_PARSE_MODEL", "FALSE") == "TRUE" \
            or os.getenv("OOTB_OPTIMIZER_PROFILING", "FALSE") == "TRUE"

    def register_args(self, parser: ArgumentParser):
        self._add_auto_settings_args(parser)

    def validate_args(self, args):
        if args.auto_settings:
            if args.load or args.save:
                raise AssertionError('--save or --load not support when --auto-settings')

    def register_patches(self, pm, args):
        from mindspeed.training import pretrain
        pm.register_patch('megatron.training.training.pretrain', pretrain)

        from mindspeed.tokenizer import build_tokenizer_wrapper
        from mindspeed.core.training import pretrain_decorator, setup_model_and_optimizer_decorator
        pm.register_patch('megatron.training.training.pretrain', pretrain_decorator)
        pm.register_patch('megatron.training.training.setup_model_and_optimizer', setup_model_and_optimizer_decorator)
        pm.register_patch('megatron.training.tokenizer.tokenizer.build_tokenizer', build_tokenizer_wrapper)

    def _add_auto_settings_args(self, parser):
        group = parser.add_argument_group(title="auto_settings")

        group.add_argument(
            "--auto-settings",
            action="store_true",
            help="Enable auto settings."
        )
        group.add_argument(
            "--auto-settings-work-dir",
            type=str,
            default=os.getcwd(),
            help="working directory for auto settings outputs (default: current directory)"
        )
        group.add_argument(
            "--auto-settings-ranks",
            type=int,
            default=8,
            help="world size (# of ranks) used for auto settings search (default: 8)"
        )
        group.add_argument(
            "--auto-settings-log-level",
            type=str,
            default="info",
            help="logging level for auto settings (default: info)"
        )
        group.add_argument(
            "--target-nnodes",
            type=int,
            default=1,
            help="target number of nodes for auto settings search (default: 1)"
        )
        group.add_argument(
            "--nnodes",
            type=int,
            default=1,
            help="number of nodes, or <minimum_nodes>:<maximum_nodes>; passed to torchrun (default: 1)"
        )
        group.add_argument(
            "--nproc-per-node",
            type=int,
            default=1,
            help="workers per node; supported values: [auto, cpu, gpu, int]; passed to torchrun (default: 1)"
        )
        group.add_argument(
            "--node-rank",
            type=int,
            default=0,
            help="rank of this node for multi-node training; passed to torchrun (default: 0)"
        )
        group.add_argument(
            "--auto-settings-type",
            type=str,
            default="white",
            help="auto settings search type: mixed, white or black (default: white)"
        )
        group.add_argument(
            "--prof-file",
            type=str,
            default=None,
            help="path to the profiling file used by auto settings (default: None)"
        )
        group.add_argument(
            "--master-addr",
            default="127.0.0.1",
            type=str,
            help="address of the master node (rank 0) for static rendezvous; IP or hostname, "
            "IPv6 uses the pattern `[0:0:0:0:0:0:0:1]`; passed to torchrun (default: 127.0.0.1)"
        )
        group.add_argument(
            "--master-port",
            default=29500,
            type=int,
            help="port on the master node (rank 0) for static rendezvous; passed to torchrun (default: 29500)"
        )

        # add default automated-pipeline-allocation params
        group.add_argument('--automated-pipeline',
                           default=False,
                           action='store_true',
                           help='To enable automated pipeline memory saving process'
                           )
        group.add_argument('--automated-pipeline-perf',
                           default=False,
                           action='store_true',
                           help='To enable automated pipeline performance acceleration process'
                           )
        group.add_argument('--recompute-module-list',
                           type=str, help='To store the recompute policy of automated pipeline'
                           )

        # add default jit params
        group.add_argument('--jit-compile', action='store_true', default=False,
                           help='Setting jit compile mode to True')
        return parser
