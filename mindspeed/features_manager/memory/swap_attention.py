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


class SwapAttentionFeature(MindSpeedFeature):
    """Swap selected transformer submodules to host memory to reduce activation memory.

    Incompatible with adaptive selective recompute, ``--adaptive-memory-optimization``, and LoRA.
    """

    def __init__(self):
        super().__init__('swap-attention', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--swap-attention',
            action='store_true',
            default=False,
            help='enable swap-attention.',
        )
        group.add_argument(
            '--swap-modules',
            type=str,
            default="input_norm,self_attention,post_attention_norm",
            help='comma-separated transformer submodules to swap when --swap-attention is enabled '
            '(default: input_norm,self_attention,post_attention_norm)',
        )
        # These args belong to adaptive selective recompute, which is incompatible with
        # swap-attention; they are registered here because this feature owns the check.
        group.add_argument(
            '--adaptive-recompute-device-size',
            type=int,
            default=-1,
            help='memory size for adaptive selective recompute; values > 0 enable it (default: -1).',
        )
        group.add_argument(
            '--adaptive-recompute-profiling-step',
            type=int,
            default=10,
            help='profiling step after which adaptive selective recompute solves the graph (default: 10).',
        )
        group.add_argument(
            '--adaptive-recompute-device-swap',
            action='store_true',
            default=False,
            help='enable adaptive recompute with device swap.',
        )

    def validate_args(self, args):
        adaptive_recompute_device_size = getattr(args, 'adaptive-recompute-device-size', -1)
        adaptive_recompute_device_swap = getattr(args, 'adaptive-recompute-device-swap', False)
        if (adaptive_recompute_device_size > 0 or adaptive_recompute_device_swap) and args.swap_attention:
            raise AssertionError('adaptive selective recompute is not compatible with swap_attention feature')

        self.incompatible_check(args, 'adaptive_memory_optimization')
        is_enable_lora = hasattr(args, "lora_target_modules") and (len(args.lora_target_modules) != 0)
        if is_enable_lora and args.swap_attention:
            raise AssertionError('swap attention is not compatible with LoRA')

    def register_patches(self, patch_manager, args):
        if getattr(args, self.feature_name, None):
            from mindspeed.core.memory.swap_attention.adaptor import allowed_recomputing_swap_module_wrapper
            from megatron.core.transformer.transformer_layer import TransformerLayer
            from mindspeed.core.memory.common import transformer_block_checkpointed_forward

            allowed_recomputing_swap_module_wrapper(TransformerLayer)
            from mindspeed.core.memory.swap_attention.adaptor import setup_model_and_optimizer_wrapper

            patch_manager.register_patch(
                'megatron.training.training.setup_model_and_optimizer', setup_model_and_optimizer_wrapper
            )

            from mindspeed.core.memory.common import linear_forward_main_grad_wrapper, linear_backward_main_grad_wrapper

            patch_manager.register_patch(
                'megatron.core.tensor_parallel.layers.LinearWithGradAccumulationAndAsyncCommunication.forward',
                linear_forward_main_grad_wrapper,
            )
            patch_manager.register_patch(
                'megatron.core.tensor_parallel.layers.LinearWithGradAccumulationAndAsyncCommunication.backward',
                linear_backward_main_grad_wrapper,
            )
            patch_manager.register_patch(
                'megatron.core.recompute.checkpointed_forward',
                transformer_block_checkpointed_forward,
            )
