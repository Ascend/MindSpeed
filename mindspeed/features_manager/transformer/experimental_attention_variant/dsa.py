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


class DeepSeekSparseAttention(MindSpeedFeature):
    """DeepSeek sparse attention (DSA) NPU acceleration.

    Selected by --experimental-attention-variant dsa and requires --qk-layernorm. The fused indexer
    path is all-or-nothing: enabling any of --use-fused-lightning-indexer,
    --use-fused-sparse-flash-attention or --use-fused-lightning-indexer-kl-loss requires
    --use-dsa-absorb (or --use-g2-attention) together with all three fused flags, and limits context
    parallelism to --context-parallel-algo kvallgather_cp_algo.
    """

    def __init__(self):
        super().__init__('experimental_attention_variant', optimization_level=2)

    def is_need_apply(self, args):
        """Check if the DSA feature needs to be applied."""
        return getattr(args, 'experimental_attention_variant', None) == 'dsa'

    def register_args(self, parser):
        group = parser.add_argument_group(title='experimental-attention-variant')
        group.add_argument("--experimental-attention-variant", type=str, default=None,
                           choices=['dsa'],
                           help="Experimental attention variant; only 'dsa' (DeepSeek Sparse Attention) is supported.")
        group.add_argument("--use-dsa-absorb", action='store_true', help="Enable training-time matrix absorption in DSA.")
        group.add_argument("--use-fused-lightning-indexer", action='store_true',
                           help="Enable the fused lightning indexer in DSA; requires --use-dsa-absorb and all other "
                           "--use-fused-* DSA flags.")
        group.add_argument("--use-fused-sparse-flash-attention", action='store_true',
                           help="Enable fused sparse flash attention in DSA; requires --use-dsa-absorb and all other "
                           "--use-fused-* DSA flags.")
        group.add_argument("--use-fused-lightning-indexer-kl-loss", action='store_true',
                           help="Enable the fused lightning indexer KL loss in DSA; requires --use-dsa-absorb and all "
                           "other --use-fused-* DSA flags.")

    def validate_args(self, args):
        if not getattr(args, 'qk_layernorm') and getattr(args, 'experimental_attention_variant') == 'dsa':
            raise AssertionError(
                'Megatron bug: qk_layernorm required for DSA MLA qk norm calculation.'
            )

        if args.use_fused_lightning_indexer or args.use_fused_sparse_flash_attention or args.use_fused_lightning_indexer_kl_loss:
            if not ((args.use_dsa_absorb or args.use_g2_attention) and args.use_fused_lightning_indexer
                    and args.use_fused_sparse_flash_attention
                    and args.use_fused_lightning_indexer_kl_loss):
                raise AssertionError(
                    "To use the DSA fusion operator, you must simultaneously enable "
                    "`--use-dsa-absorb`, `--use-fused-lightning-indexer`, "
                    "`--use-fused-sparse-flash-attention`, and "
                    "`--use-fused-lightning-indexer-kl-loss`."
                )

            if args.context_parallel_size > 1 and args.context_parallel_algo != 'kvallgather_cp_algo':
                raise AssertionError(
                    "Context parallel is only supported with kvallgather_cp_algo for DSA."
                )
