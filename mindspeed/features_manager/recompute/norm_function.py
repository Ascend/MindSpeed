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

from mindspeed.features_manager.feature import MindSpeedFeature


class RecomputeNormFeature(MindSpeedFeature):
    """Recompute transformer layer norm outputs instead of saving them.

    ``--recompute-norm-num-layers`` limits recomputation and must not exceed ``--num-layers``. Can be
    combined with activation recomputation.
    """

    def __init__(self):
        super().__init__('recompute-norm')

    def register_args(self, parser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--recompute-norm',
            action='store_true',
            help='recompute norm outputs in Transformer layers.',
        )
        group.add_argument(
            '--recompute-norm-num-layers',
            type=int,
            default=None,
            help='number of layers whose norm is recomputed (default: None, all layers); '
            'works with activation function recompute and must be within [0, --num-layers]',
        )

    def validate_args(self, args):
        if args.recompute_norm_num_layers is not None:
            if not isinstance(args.recompute_norm_num_layers, int):
                raise TypeError('--recompute-norm-num-layers must be an integer.')
            if args.recompute_norm_num_layers < 0:
                raise AssertionError('--recompute-norm-num-layers cannot be less than 0.')
            if args.recompute_norm_num_layers > args.num_layers:
                raise ValueError(
                    f'--recompute-norm-num-layers ({args.recompute_norm_num_layers}) '
                    f'cannot be greater than --num-layers ({args.num_layers}).'
                )

    def register_patches(self, patch_manager, args):
        from mindspeed.core.memory.recompute.norm.adaptor import (
            norm_recompute_forward_attention_wrapper,
            norm_recompute_forward_mlp_wrapper,
            norm_recompute_layer_init_wrapper,
        )

        if getattr(args, self.feature_name, None):
            patch_manager.register_patch(
                'megatron.core.transformer.transformer_layer.TransformerLayer.__init__',
                norm_recompute_layer_init_wrapper,
            )
            patch_manager.register_patch(
                'megatron.core.transformer.transformer_layer.TransformerLayer._forward_attention',
                norm_recompute_forward_attention_wrapper,
            )
            patch_manager.register_patch(
                'megatron.core.transformer.transformer_layer.TransformerLayer._forward_mlp',
                norm_recompute_forward_mlp_wrapper,
            )
