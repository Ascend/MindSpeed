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


class ReuseFP32Param(MindSpeedFeature):
    """Reuse FP32 main-param storage to reduce memory in distributed training.

    Requires bf16; incompatible with ``--enable-zero3`` and ``--optimizer-selection fused_ema_adamw``.
    """

    def __init__(self):
        super().__init__('reuse-fp32-param', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument('--reuse-fp32-param', action='store_true',
                           help='reuse FP32 main-param storage in distributed training to save memory; requires bf16')

    def validate_args(self, args):
        self.incompatible_check(args, 'enable_zero3')
        self.dependency_check(args, 'bf16')

        if args.reuse_fp32_param and args.use_legacy_models and args.overlap_param_gather:
            raise AssertionError('In legacy, `overlap_param_gather` does not support `reuse_fp32_param`.')
        if args.reuse_fp32_param and args.optimizer_selection == 'fused_ema_adamw':
            raise AssertionError('fused_ema_adamw optimizer is not compatible with reuse_fp32_param')

    def register_patches(self, patch_manager, args):
        if getattr(args, self.feature_name, None):
            from mindspeed.core.memory.reuse_param.adaptor import reuse_fp32_param_distrib_optimizer_init_wrapper
            from mindspeed.core.memory.reuse_param.adaptor import (step_with_ready_grads, prepare_grads,
                                            reuse_fp32_param_init_wrapper, optimizer_config_init_wrapper)
            from mindspeed.core.memory.reuse_param.adaptor import reuse_fp32_param_param_and_grad_buffer_init_wrapper

            # optim relative.
            quant_or_precision_enabled = getattr(args, 'use_quant_optimizer', False)
            if not quant_or_precision_enabled:
                patch_manager.register_patch(
                    'megatron.core.optimizer.optimizer.MixedPrecisionOptimizer.prepare_grads',
                    prepare_grads,
                )
                patch_manager.register_patch(
                    'megatron.core.optimizer.optimizer.MixedPrecisionOptimizer.step_with_ready_grads',
                    step_with_ready_grads,
                )
                patch_manager.register_patch(
                    'megatron.core.optimizer.optimizer.Float16OptimizerWithFloat16Params.__init__',
                    reuse_fp32_param_init_wrapper,
                )
                patch_manager.register_patch(
                    'megatron.core.optimizer.optimizer_config.OptimizerConfig.__init__',
                    optimizer_config_init_wrapper,
                )

            if not getattr(args, 'enable_zero3', False) and args.optimizer_selection != 'fused_ema_adamw':
                patch_manager.register_patch('megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.__init__',
                                             reuse_fp32_param_distrib_optimizer_init_wrapper)
            if not getattr(args, 'param_and_grad_buffer_pad', None):
                patch_manager.register_patch('megatron.core.distributed.param_and_grad_buffer._ParamAndGradBuffer.__init__',
                                             reuse_fp32_param_param_and_grad_buffer_init_wrapper)
