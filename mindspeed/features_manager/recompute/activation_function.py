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

from mindspeed.features_manager.feature import MindSpeedFeature


class RecomputeActivationFeature(MindSpeedFeature):
    """Recompute the activation function output in MLP layers instead of saving it.

    Also activated at the configured ``optimization_level`` when ``--recompute-dense-mlp`` or
    ``--swap-dense-mlp`` is enabled. ``--recompute-activation-function-num-layers`` limits
    recomputation to that many layers and must not exceed ``--num-layers``.
    """

    def __init__(self):
        super().__init__('recompute-activation-function')

    def is_need_apply(self, args):
        return super().is_need_apply(args) or (
            self.optimization_level <= args.optimization_level
            and (getattr(args, 'recompute_dense_mlp', False) or getattr(args, 'swap_dense_mlp', False))
        )

    def register_args(self, parser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--recompute-activation-function',
            action='store_true',
            help='recompute the activation function in MLP layers.',
        )
        group.add_argument(
            '--recompute-activation-function-num-layers',
            type=int,
            default=None,
            help='number of layers whose activation function is recomputed '
            '(default: None, all layers not covered by full recompute); works with '
            '--recompute-method and --recompute-num-layers, and must be within [0, --num-layers]',
        )

    def validate_args(self, args):
        if args.recompute_activation_function_num_layers is not None:
            if not isinstance(args.recompute_activation_function_num_layers, int):
                raise TypeError('--recompute-activation-function-num-layers must be an integer.')
            if args.recompute_activation_function_num_layers < 0:
                raise AssertionError('--recompute-activation-function-num-layers cannot be less than 0.')
            if args.recompute_activation_function_num_layers > args.num_layers:
                raise ValueError(
                    f'--recompute-activation-function-num-layers ({args.recompute_activation_function_num_layers}) '
                    f'cannot be greater than --num-layers ({args.num_layers}).'
                )

    def register_patches(self, patch_manager, args):
        from mindspeed.core.memory.recompute.activation.adaptor import mindspeed_activation_recompute_forward
        from mindspeed.core.transformer.transformer import parallel_transformer_layer_init_wrapper

        if (
            getattr(args, self.feature_name, None)
            or getattr(args, 'recompute_dense_mlp', False)
            or getattr(args, 'swap_dense_mlp', False)
        ):
            patch_manager.register_patch(
                'megatron.core.transformer.transformer_layer.TransformerLayer.__init__',
                parallel_transformer_layer_init_wrapper,
            )
            patch_manager.register_patch(
                'megatron.core.transformer.mlp.MLP.forward', mindspeed_activation_recompute_forward
            )
