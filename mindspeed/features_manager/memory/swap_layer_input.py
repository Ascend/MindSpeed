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


class SwapLayerInputFeature(MindSpeedFeature):
    """Swap transformer layer input hidden states to host memory to reduce activation memory.

    When ``--moe-fb-overlap`` is enabled, the FB-overlap forward/backward functions are patched as well
    so the swap chain stays consistent.
    """

    def __init__(self):
        super().__init__('swap-layer-input', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--swap-layer-input',
            action='store_true',
            default=False,
            help='swap transformer layer input activations to host memory.',
        )

    def register_patches(self, patch_manager, args):
        if getattr(args, self.feature_name, None):
            from mindspeed.core.memory.swap_layer_input.swap_layer_input import (
                swap_layer_input_init_wrapper,
                swap_layer_input_forward_wrapper,
                swap_layer_input_fboverlap_forward_wrapper,
                swap_layer_input_fboverlap_1f1b_wrapper,
                swap_layer_input_fboverlap_backward_wrapper,
            )

            patch_manager.register_patch(
                'megatron.core.transformer.transformer_layer.TransformerLayer.__init__', swap_layer_input_init_wrapper
            )
            patch_manager.register_patch(
                'megatron.core.transformer.transformer_layer.TransformerLayer.forward', swap_layer_input_forward_wrapper
            )
            if getattr(args, 'moe_fb_overlap', None):
                patch_manager.register_patch(
                    'mindspeed.core.transformer.moe.moe_feature.fb_overlap.overlap_funcs.fwd.transformer_layer_forward_moe',
                    swap_layer_input_fboverlap_forward_wrapper,
                )
                patch_manager.register_patch(
                    'mindspeed.core.transformer.moe.moe_feature.fb_overlap.overlap_funcs.fwd.transformer_layer_forward_dense',
                    swap_layer_input_fboverlap_forward_wrapper,
                )
                patch_manager.register_patch(
                    'mindspeed.core.transformer.moe.moe_feature.fb_overlap.overlap_funcs.fwdbwd.transformer_layer_forward_dense_backward_dense_overlaping',
                    swap_layer_input_fboverlap_1f1b_wrapper,
                )
                patch_manager.register_patch(
                    'mindspeed.core.transformer.moe.moe_feature.fb_overlap.overlap_funcs.fwdbwd.transformer_layer_forward_moe_backward_dense_overlaping',
                    swap_layer_input_fboverlap_1f1b_wrapper,
                )
                patch_manager.register_patch(
                    'mindspeed.core.transformer.moe.moe_feature.fb_overlap.overlap_funcs.fwdbwd.transformer_layer_forward_dense_backward_moe_overlaping',
                    swap_layer_input_fboverlap_1f1b_wrapper,
                )
                patch_manager.register_patch(
                    'mindspeed.core.transformer.moe.moe_feature.fb_overlap.overlap_funcs.fwdbwd.transformer_layer_forward_moe_backward_moe_overlaping',
                    swap_layer_input_fboverlap_1f1b_wrapper,
                )
                patch_manager.register_patch(
                    'mindspeed.core.transformer.moe.moe_feature.fb_overlap.transformer_layer.transformer_layer_backward',
                    swap_layer_input_fboverlap_backward_wrapper,
                )
