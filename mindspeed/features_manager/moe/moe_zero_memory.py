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


class MoEZeroMemoryFeature(MindSpeedFeature):
    """Reduce MoE activation memory by recomputing or swapping intermediates.

    Requires ``--moe-alltoall-overlap-comm`` or ``--moe-fb-overlap`` and does not support the
    removed alltoall_seq dispatcher. ``level0`` excludes probs-on-input and latent MoE.
    """

    def __init__(self):
        super().__init__('moe-zero-memory', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            "--moe-zero-memory",
            type=str,
            default='disable',
            choices=['disable', 'level0', 'level1'],
            help="Activation-memory saving level for MoE layers; default disable. "
            "level0 applies to every MoE layer, level1 applies per-stage with --moe-zero-memory-num-layers.",
        )
        group.add_argument(
            '--moe-zero-memory-num-layers',
            type=int,
            default=None,
            help='Number of MoE layers using level1 zero-memory in each PP stage; '
            'default None (all layers), only valid with --moe-zero-memory level1.',
        )

    def pre_validate_args(self, args):
        # Zero Memory check.
        if (
            args.moe_zero_memory != "disable" and args.moe_token_dispatcher_type == "alltoall_seq"  # nosec B105 - dispatcher enum, not a credential
        ):
            raise AssertionError(
                '`--moe-zero-memory` does not support the removed `alltoall_seq` dispatcher on Megatron Core 0.18.'
            )
        if args.moe_zero_memory == "level0":
            if args.moe_zero_memory_num_layers is not None:
                raise AssertionError(
                    '`--moe-zero-memory-num-layers` is only supported with `--moe-zero-memory level1`; level0 applies to all MoE layers.'
                )
            if getattr(args, 'moe_apply_probs_on_input', False):
                raise AssertionError(
                    '`--moe-zero-memory level0` does not support `--moe-apply-probs-on-input` for now.'
                )
            if getattr(args, 'moe_latent_size', None) is not None:
                raise AssertionError('`--moe-zero-memory level0` does not support `--moe-latent-size` for now.')
            if (
                getattr(args, 'moe_alltoall_overlap_comm', False)
                and getattr(args, 'moe_token_dispatcher_type', None) != "alltoall"
            ):
                raise AssertionError(
                    '`--moe-zero-memory level0` with `--moe-alltoall-overlap-comm` only supports `--moe-token-dispatcher-type alltoall` on Megatron 0.17.1.'
                )
        if args.moe_zero_memory_num_layers is not None:
            num_layers_per_pipeline_stage = args.num_layers // args.pipeline_model_parallel_size
            if args.moe_zero_memory_num_layers < 0 or args.moe_zero_memory_num_layers > num_layers_per_pipeline_stage:
                raise AssertionError(
                    '`--moe-zero-memory-num-layers` must be between 0 and num layers per pipeline stage'
                )
            if args.moe_zero_memory == "disable":
                raise AssertionError('`--moe-zero-memory` must be enabled when using `--moe-zero-memory-num-layers`')
        if args.moe_zero_memory != "disable" and not (args.moe_alltoall_overlap_comm or args.moe_fb_overlap):
            raise AssertionError(
                '`--moe-zero-memory` only support `--moe-alltoall-overlap-comm` or `--moe-fb-overlap` for now.'
            )

    def register_patches(self, patch_manager, args):
        if args.moe_zero_memory != 'disable' and args.moe_alltoall_overlap_comm:
            from mindspeed.core.transformer.moe.moe_feature.overlap.experts import zero_memory_shared_expert_mlp_forward

            patch_manager.register_patch(
                'megatron.core.transformer.moe.shared_experts.SharedExpertMLP.forward',
                zero_memory_shared_expert_mlp_forward,
            )
