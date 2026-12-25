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
from argparse import ArgumentParser, Namespace

from mindspeed.features_manager.feature import MindSpeedFeature


class FusedRoPEFeature(MindSpeedFeature):
    """Replace Megatron's RoPE application with the MindSpeed NPU implementation.

    Patches are applied unconditionally at optimization level 0; ``--use-fused-rotary-pos-emb``
    switches the BH/SH/D path from the eager rotate_half computation to
    ``npu_rotary_position_embedding``. ``apply_rope_fusion`` is disabled for MLA with yarn scaling.
    """

    def __init__(self):
        super().__init__(
            'use-fused-rotary-pos-emb',
            optimization_level=0
        )

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title='fusion')

        group.add_argument(
            "--use-fused-rotary-pos-emb",
            action='store_true',
            help="Apply rotary position embedding with the fused NPU kernel instead of the eager compute."
        )

    def validate_args(self, args: Namespace):
        if (
            args.use_fused_rotary_pos_emb and
            args.position_embedding_type != 'rope'
        ):
            raise AssertionError(
                '--use-fused-rotary-pos-emb must enable with'
                '--position-embedding-type=rope'
            )

    def register_patches(self, patch_manager, args: Namespace):
        from mindspeed.core.fusions.fused_rope import (apply_rotary_pos_emb_bshd, transformer_config_post_init_wrapper,
                                                       apply_rotary_pos_emb)
        patch_manager.register_patch('megatron.core.models.common.embeddings.rope_utils._apply_rotary_pos_emb_bshd',
                                     apply_rotary_pos_emb_bshd)
        patch_manager.register_patch("megatron.core.transformer.transformer_config.TransformerConfig.__post_init__",
                                     transformer_config_post_init_wrapper)
        patch_manager.register_patch('megatron.core.models.common.embeddings.rope_utils.apply_rotary_pos_emb',
                                     apply_rotary_pos_emb)
