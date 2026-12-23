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


class MoEAlltoAllMC2Feature(MindSpeedFeature):
    """Use MC2 fused kernels for AlltoAll MoE dispatch and combine.

    Requires the ``alltoall`` or ``alltoall_seq`` dispatcher. Requires TP=1 for alltoall_seq and ETP=1
    with a dropless router for alltoall; incompatible with ``--use-ascend-mc2``, alltoall/allgather
    overlap, FB overlap and ``--moe-tp-extend-ep``.
    """

    def __init__(self):
        super().__init__('moe-alltoall-mc2', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--moe-alltoall-mc2',
            action='store_true',
            default=False,
            help='Use MC2 fused kernels for MoE layers with alltoall/alltoall_seq dispatchers. Enables --moe-shared-expert-overlap automatically when shared experts are used.',
        )

    def validate_args(self, args):
        self.incompatible_check(args, 'use_ascend_mc2')
        self.incompatible_check(args, 'moe_alltoall_overlap_comm')
        self.incompatible_check(args, 'moe_allgather_overlap_comm')
        self.incompatible_check(args, 'moe_fb_overlap')
        self.incompatible_check(args, 'moe_tp_extend_ep')

        if args.moe_alltoall_mc2 and args.moe_token_dispatcher_type not in ('alltoall_seq', 'alltoall'):
            raise AssertionError(
                '`--moe-alltoall-mc2` only support with `--moe-token-dispatcher-type alltoall` or `--moe-token-dispatcher-type alltoall_seq`.'
            )

        if args.moe_alltoall_mc2:
            if args.moe_token_dispatcher_type == 'alltoall_seq':  # nosec B105 - dispatcher enum, not a credential
                if args.tensor_model_parallel_size != 1:
                    raise AssertionError('--moe-alltoall-mc2` with `alltoall_seq` needs TP=1.')
            elif args.moe_token_dispatcher_type == 'alltoall':  # nosec B105 - dispatcher enum, not a credential
                if args.expert_tensor_parallel_size != 1:
                    raise AssertionError('--moe-alltoall-mc2` with `alltoall_seq` needs ETP=1.')
                if args.moe_expert_capacity_factor is not None:
                    raise AssertionError('--moe-alltoall-mc2` only support dropless for now.')
            else:
                raise AssertionError('dispatcher type error! Please check!!!')

        if args.moe_alltoall_mc2 and args.moe_shared_expert_intermediate_size is not None:
            Warning(  # pylint: disable=pointless-exception-statement
                '`--moe-alltoall-mc2` with `--moe-shared-expert-intermediate-size` will use `--moe-shared-expert-overlap` for now.'
            )
            if args.moe_token_dispatcher_type == 'alltoall':  # nosec B105 - dispatcher enum, not a credential
                # In alltoall_seq dispatcher, set moe_shared_expert_overlap in MoeLayer to bypass megatron's check.
                args.moe_shared_expert_overlap = True

        # Convert Megatron Shared_experts to MindSpeed version. This convert operation only for some judge.
        if args.n_shared_experts is None and args.moe_shared_expert_intermediate_size is not None:
            args.n_shared_experts = args.moe_shared_expert_intermediate_size // (
                args.moe_ffn_hidden_size if args.moe_ffn_hidden_size is not None else args.ffn_hidden_size
            )

    def register_patches(self, patch_manager, args):
        from mindspeed.core.transformer.moe.moe_feature.adaptor import MindSpeedAlltoAllMC2MoeLayerAdaptor

        if hasattr(args, 'moe_token_dispatcher_type') and getattr(args, "moe_alltoall_mc2", False):
            patch_manager.register_patch(
                'megatron.core.transformer.moe.moe_layer.MoELayer', MindSpeedAlltoAllMC2MoeLayerAdaptor
            )
