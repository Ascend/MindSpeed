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

from argparse import ArgumentParser

from mindspeed.features_manager.feature import MindSpeedFeature


class CoCFeature(MindSpeedFeature):
    """Ascend CoC (communication overlapping) linear layers.

    Requires optimization_level >= 2. Incompatible with
    --unaligned-linear and --use-ascend-mc2; --coc-fused-kernel is rejected on
    Ascend 950. Replaces ColumnParallelLinear/RowParallelLinear with CoC variants.
    """

    def __init__(self):
        super().__init__('use-ascend-coc', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument('--use-ascend-coc', action='store_true', help='Enable Ascend CoC linear layers.')
        group.add_argument(
            '--coc-mode',
            type=int,
            default=-1,
            help='CoC execution mode (default: -1, auto): 0=original, 1=rewrite, 2=CoC default.',
        )
        group.add_argument(
            '--coc-parallel-num',
            type=int,
            default=1,
            help='Parallelism degree for CoC tensor splitting; supported values are 1, 2, 4 and 8 (default: 1).',
        )
        group.add_argument(
            '--coc-fused-kernel',
            action='store_true',
            help='Use the fused CoC kernel (unsupported on Ascend 950).',
        )

    def validate_args(self, args):
        self.incompatible_check(args, 'unaligned_linear')
        if args.use_ascend_coc:
            if hasattr(args, 'use_ascend_mc2') and args.use_ascend_mc2:
                raise AssertionError('--mc2 and coc can not be used together')
            from mindspeed.ops.npu_matmul_add import check_npu_version, NPUVersion

            if check_npu_version(NPUVersion.A5) and args.coc_fused_kernel:
                raise AssertionError('coc fused kernel is not supported on Ascend 950.')

    def register_patches(self, patch_manager, args):
        from mindspeed.core.tensor_parallel.coc_feature.adaptor import MindSpeedCoCColumnParallelLinear
        from mindspeed.core.tensor_parallel.coc_feature.adaptor import MindSpeedCoCRowParallelLinear

        patch_manager.register_patch(
            'megatron.core.tensor_parallel.layers.ColumnParallelLinear', MindSpeedCoCColumnParallelLinear
        )
        patch_manager.register_patch(
            'megatron.core.tensor_parallel.layers.RowParallelLinear', MindSpeedCoCRowParallelLinear
        )
