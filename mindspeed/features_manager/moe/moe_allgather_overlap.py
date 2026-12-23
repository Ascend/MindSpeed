# Copyright 2025 Huawei Technologies Co., Ltd.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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


class MoEAllGatherOverLapFeature(MindSpeedFeature):
    """Overlap AllGather MoE communication with compute.

    Requires the ``allgather`` token dispatcher. Requires ``--moe-permutation-async-comm`` and
    ``--moe-grouped-gemm``; incompatible with ``--use-ascend-mc2`` and with selective activation
    recompute when a hybrid layer pattern is used.
    """

    def __init__(self):
        super().__init__('moe-allgather-overlap-comm', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--moe-allgather-overlap-comm',
            action='store_true',
            default=False,
            help='Overlap AllGather MoE communication with compute.',
        )

    def validate_args(self, args):
        if not args.moe_allgather_overlap_comm:
            return
        self._validate_overlap_args(args)

        # Keep the legacy count for callers that use it. A partial FFN block counts as zero.
        if args.n_shared_experts is None and args.moe_shared_expert_intermediate_size is not None:
            ffn_size = args.moe_ffn_hidden_size if args.moe_ffn_hidden_size is not None else args.ffn_hidden_size
            args.n_shared_experts = args.moe_shared_expert_intermediate_size // ffn_size

    def _validate_overlap_args(self, args):
        """Check only the requirements specific to the AllGather overlap path."""
        self.incompatible_check(args, 'use_ascend_mc2')
        if args.moe_token_dispatcher_type != 'allgather':  # nosec B105
            raise AssertionError('--moe-allgather-overlap-comm requires --moe-token-dispatcher-type allgather.')
        if not args.moe_permutation_async_comm:
            raise AssertionError('--moe-allgather-overlap-comm requires --moe-permutation-async-comm.')
        if not args.moe_grouped_gemm:
            raise AssertionError('--moe-allgather-overlap-comm requires --moe-grouped-gemm.')

        dense_tp = args.tensor_model_parallel_size
        expert_tp = getattr(args, 'expert_tensor_parallel_size', None) or dense_tp
        if dense_tp == expert_tp == args.expert_model_parallel_size == 1:
            raise AssertionError(
                '--moe-allgather-overlap-comm requires at least one of TP, expert TP or EP to exceed 1.'
            )
        # Our adaptor replaces MoELayer.forward, including its sequence-parallel check.
        if dense_tp > 1 and not args.sequence_parallel:
            raise AssertionError('--moe-allgather-overlap-comm requires --sequence-parallel when TP > 1.')
        if getattr(args, 'moe_tp_extend_ep', False) and expert_tp > 1:
            raise AssertionError('--moe-tp-extend-ep requires expert TP size 1 with --moe-allgather-overlap-comm.')

        # The gate sees a local sequence shard before the shared output is reduce-scattered.
        if dense_tp > 1 and args.moe_shared_expert_intermediate_size is not None and args.moe_shared_expert_gate:
            raise AssertionError('--moe-allgather-overlap-comm does not support --moe-shared-expert-gate when TP > 1.')
        if getattr(args, 'quick_geglu', False):
            raise AssertionError(
                '--quick-geglu is incompatible with the SwiGLU experts in --moe-allgather-overlap-comm.'
            )
        if getattr(args, 'moe_apply_probs_on_input', False):
            raise AssertionError('--moe-allgather-overlap-comm does not support --moe-apply-probs-on-input.')
        if getattr(args, 'hybrid_layer_pattern', None) is not None and getattr(
            args, 'recompute_activation_function', False
        ):
            raise AssertionError(
                '--moe-allgather-overlap-comm cannot determine the VPP chunk for activation recomputation '
                'with --hybrid-layer-pattern.'
            )

        # The overlap forward captures the entire MoE layer and cannot return partial results.
        cuda_graph_impl = getattr(args, 'cuda_graph_impl', 'none')
        if cuda_graph_impl in ('local', 'transformer_engine'):
            from megatron.core.transformer.cuda_graph_config import normalize_cuda_graph_modules
            from megatron.core.transformer.enums import CudaGraphModule

            scopes, _, _ = normalize_cuda_graph_modules(getattr(args, 'cuda_graph_modules', None))
            if CudaGraphModule.moe_router in scopes or CudaGraphModule.moe_preprocess in scopes:
                raise AssertionError(
                    '--moe-allgather-overlap-comm does not support staged MoE CUDA graph scopes '
                    f'moe_router or moe_preprocess with --cuda-graph-impl {cuda_graph_impl}.'
                )

    def register_patches(self, patch_manager, args):
        from mindspeed.core.transformer.moe.moe_feature.adaptor import MindSpeedAllGatherOverlapMoeLayerAdaptor
        from mindspeed.core.transformer.moe.moe_feature.overlap.moe_common import (
            mlp_init,
            parallel_transformer_layer_init_wrapper,
            core_mlp_forward_wrapper,
        )

        patch_manager.register_patch('megatron.core.transformer.mlp.MLP.forward', core_mlp_forward_wrapper)
        if getattr(args, 'moe_token_dispatcher_type', None) == "allgather":
            if args.moe_allgather_overlap_comm:
                patch_manager.register_patch(
                    'megatron.core.transformer.moe.moe_layer.MoELayer', MindSpeedAllGatherOverlapMoeLayerAdaptor
                )
                patch_manager.register_patch('megatron.core.transformer.mlp.MLP.__init__', mlp_init)
                patch_manager.register_patch(
                    'megatron.core.transformer.transformer_layer.TransformerLayer.__init__',
                    parallel_transformer_layer_init_wrapper,
                )
