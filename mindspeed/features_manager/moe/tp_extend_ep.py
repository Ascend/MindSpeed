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


class MoETpExtendEpFeature(MindSpeedFeature):
    """Extend expert parallelism with the TP group instead of sharding expert weights.

    Only takes effect with the ``alltoall_seq`` dispatcher. Requires ``--moe-permutation-async-comm``,
    ``--moe-grouped-gemm``, dropless routing and ``num_experts`` divisible by TP * EP.
    """

    def __init__(self):
        super().__init__('moe-tp-extend-ep', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            "--moe-tp-extend-ep",
            action='store_true',
            help='Use the TP group to extend expert parallelism instead of sharding expert weights; '
            'preserves the initialization used with TP-extended EP disabled.',
        )
        # this param can be removed
        group.add_argument(
            "--moe-permutation-async-comm",
            action='store_true',
            help="Overlap the three MoE permutation/all-gather communications.",
        )

    def validate_args(self, args):
        if args.moe_tp_extend_ep:
            if args.num_experts % (args.tensor_model_parallel_size * args.expert_model_parallel_size) != 0:
                raise AssertionError('`--moe-tp-extend-ep` only support when num_experts % ( tp * ep ) == 0')
            if not (args.moe_permutation_async_comm and args.moe_grouped_gemm):
                raise AssertionError(
                    '`--moe-tp-extend-ep` needs `--moe-permutation-async-comm` and `--moe-grouped-gemm`.'
                )
            if args.moe_expert_capacity_factor is not None:
                raise AssertionError('`--moe-tp-extend-ep` only support when moe_expert_capacity_factor is None.')

    def register_patches(self, patch_manager, args):
        if not args.moe_tp_extend_ep:
            return
        from mindspeed.core.transformer.moe.moe_feature.adaptor import MindSpeedAlltoAllSEQTptoEpMoELayer
        from mindspeed.core.transformer.moe.moe_feature.common import routing_tp_extend_ep

        # Dispatcher names are not credentials.
        if hasattr(args, 'moe_token_dispatcher_type') and args.moe_token_dispatcher_type == 'alltoall_seq':  # nosec B105
            patch_manager.register_patch(
                'megatron.core.transformer.moe.router.TopKRouter.routing', routing_tp_extend_ep
            )
            if not args.moe_alltoall_overlap_comm:
                patch_manager.register_patch(
                    'megatron.core.transformer.moe.moe_layer.MoELayer', MindSpeedAlltoAllSEQTptoEpMoELayer
                )
            self._register_initialization_patches(patch_manager)

    @staticmethod
    def _register_initialization_patches(patch_manager):
        from mindspeed.core.transformer.moe.moe_feature.tp_extend_ep.initialization import (
            tp_extend_ep_grouped_mlp_init_wrapper,
        )

        # GMM replaces symbols named GroupedMLP before this patch is applied.
        # This distinct alias still points to the base captured by both the
        # ordinary and overlapping TP-extended expert implementations.
        patch_manager.register_patch(
            "mindspeed.core.transformer.moe.moe_feature.adaptor.MegatronGroupedMLP.__init__",
            tp_extend_ep_grouped_mlp_init_wrapper,
        )
