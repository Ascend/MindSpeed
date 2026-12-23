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

    Requires --experimental-attention-variant dsa; NPU fused paths are opt-in through
    --use-fused-sparse-flash-attention (P1), --use-fused-lightning-indexer (P2),
    --use-fused-lightning-indexer-kl-loss (P3), --apply-rope-in-complex (P4) and --use-dsa-absorb (P5).
    Requires --qk-layernorm. Fused P2 and P3 are only supported as part of the complete P1+P2+P3 bundle,
    P3 requires --num-attention-heads in {32, 64, 128}, P1-only cannot run with context parallelism, DSA
    CP requires --context-parallel-algo kvallgather_cp_algo, and DSA is incompatible with
    --eod-mask-loss.
    """

    def __init__(self):
        super().__init__('experimental_attention_variant', optimization_level=2)

    @staticmethod
    def _get_context_parallel_size(args):
        context_parallel_size = getattr(args, 'context_parallel_size', 1)
        if context_parallel_size is None:
            return 1
        return int(context_parallel_size)

    def is_need_apply(self, args):
        """Check if the DSA feature needs to be applied."""
        return getattr(args, 'experimental_attention_variant', None) == 'dsa'

    def register_args(self, parser):
        group = parser.add_argument_group(title='experimental-attention-variant')
        group.add_argument(
            "--use-dsa-absorb",
            action='store_true',
            help="Enable training-time matrix absorption in DSA.",
        )
        group.add_argument(
            "--use-fused-lightning-indexer",
            action='store_true',
            help="Enable the fused lightning indexer (P2); requires P1 and P3.",
        )
        group.add_argument(
            "--use-fused-sparse-flash-attention",
            action='store_true',
            help="Enable fused sparse flash attention (P1).",
        )
        group.add_argument(
            "--use-fused-lightning-indexer-kl-loss",
            action='store_true',
            help="Enable the fused lightning indexer KL loss (P3); requires P1 and P2.",
        )
        group.add_argument(
            "--apply-rope-in-complex",
            action='store_true',
            help="Apply DSA indexer RoPE in the complex domain instead of the fused RoPE path.",
        )

    def validate_args(self, args):
        is_dsa = getattr(args, 'experimental_attention_variant', None) == 'dsa'
        dsa_options_enabled = any(
            getattr(args, option_name, False)
            for option_name in (
                'use_dsa_absorb',
                'use_fused_lightning_indexer',
                'use_fused_sparse_flash_attention',
                'use_fused_lightning_indexer_kl_loss',
                'apply_rope_in_complex',
            )
        )
        if not is_dsa:
            if dsa_options_enabled:
                raise AssertionError("DSA-specific options require --experimental-attention-variant dsa.")
            return

        if not getattr(args, 'qk_layernorm', False):
            raise AssertionError('Megatron bug: qk_layernorm required for DSA MLA qk norm calculation.')

        # P1 can run with the native indexer and native KL loss, while P2's raw
        # NPU op has no autograd and therefore remains coupled to P3. P3 also
        # reuses P1's softmax statistics, so the supported fused combinations
        # are P1-only and the complete P1+P2+P3 bundle.
        use_p1 = getattr(args, 'use_fused_sparse_flash_attention', False)
        use_p2 = getattr(args, 'use_fused_lightning_indexer', False)
        use_p3 = getattr(args, 'use_fused_lightning_indexer_kl_loss', False)
        fused_kernels_enabled = use_p1 or use_p2 or use_p3
        p1_only = use_p1 and not use_p2 and not use_p3
        full_fusion = use_p1 and use_p2 and use_p3

        if fused_kernels_enabled and not (p1_only or full_fusion):
            raise AssertionError(
                "DSA fused operators support only P1 by itself or the complete P1+P2+P3 "
                "bundle. P2 uses a raw NPU op without autograd (backward handled by P3), "
                "and P3 reuses P1's softmax statistics and P2's precomputed results."
            )
        if use_p3 and getattr(args, 'num_attention_heads', None) not in (32, 64, 128):
            raise AssertionError(
                "DSA fused lightning indexer KL loss requires --num-attention-heads to be "
                "32, 64, or 128. The NPU npu_sparse_lightning_indexer_grad_kl_loss op "
                f"receives the TP-allgathered attention head count as Q_N, but got "
                f"{getattr(args, 'num_attention_heads', None)}. Disable the fused DSA "
                "P1/P2/P3 path or use a supported attention-head count."
            )

        if p1_only and self._get_context_parallel_size(args) > 1:
            raise AssertionError(
                "DSA P1-only does not support context parallelism because the native "
                "indexer produces rank-local top-k indices. Enable P2+P3 or set "
                "--context-parallel-size 1."
            )

        if self._get_context_parallel_size(args) > 1:
            if args.context_parallel_algo != 'kvallgather_cp_algo':
                raise AssertionError("DSA with context_parallel requires kvallgather_cp_algo")

        if getattr(args, 'eod_mask_loss', False):
            raise ValueError("DSA does not support EOD mask loss.")

    def register_patches(self, patch_manager, args):
        """Register all DSA NPU optimization patches.

        Patch coupling:
        - P1 can use the native indexer and native KL loss when enabled by itself
        - P2+P3 remain coupled and are registered only as part of P1+P2+P3
        - P4 complex RoPE and P5 matrix absorption are independent
        - Without any NPU flags: pure Megatron native DSA
        """
        import logging

        logger = logging.getLogger(__name__)

        # Megatron core_r0.18.0 rejects DSA + apply_rope_fusion because its
        # DSAIndexer has no dedicated fused-RoPE path. Backport the semantics
        # of Megatron e354f1f57 with the Ascend fused RoPE operator. P4 remains
        # an explicit alternative for the indexer while the main MLA path can
        # still keep RoPE fusion enabled.
        if getattr(args, 'apply_rope_fusion', False):
            from mindspeed.core.transformer.experimental_attention_variant.dsa_rope import (
                dsa_indexer_apply_rope_wrapper,
                dsa_transformer_config_post_init_wrapper,
            )

            patch_manager.register_patch(
                'megatron.core.transformer.transformer_config.TransformerConfig.__post_init__',
                dsa_transformer_config_post_init_wrapper,
            )
            if not getattr(args, 'apply_rope_in_complex', False):
                patch_manager.register_patch(
                    'megatron.core.transformer.experimental_attention_variant.dsa.DSAIndexer._apply_rope',
                    dsa_indexer_apply_rope_wrapper,
                )

        # P1 may be enabled independently; P2+P3 are installed only for the
        # complete fused path.
        use_p1 = getattr(args, 'use_fused_sparse_flash_attention', False)
        use_p2 = getattr(args, 'use_fused_lightning_indexer', False)
        use_p3 = getattr(args, 'use_fused_lightning_indexer_kl_loss', False)

        from mindspeed.core.transformer.experimental_attention_variant.dsa_module_spec import (
            get_experimental_attention_variant_module_spec,
        )

        patch_manager.register_patch(
            'megatron.core.models.gpt.experimental_attention_variant_module_specs.'
            'get_experimental_attention_variant_module_spec',
            get_experimental_attention_variant_module_spec,
        )
        from megatron.core.transformer.experimental_attention_variant import dsa as megatron_dsa

        if megatron_dsa.hadamard_transform is None:
            from mindspeed.core.transformer.experimental_attention_variant.dsa_hadamard import (
                hadamard_transform,
            )

            megatron_dsa.hadamard_transform = hadamard_transform
            logger.info("DSA: fast_hadamard_transform is unavailable; using MindSpeed torch fallback.")

        if use_p1:
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                DSAIndexer,
                DSAttention,
            )
            from mindspeed.core.transformer.experimental_attention_variant import dsa_npu_fused  # pylint: disable=no-name-in-module

            # P1: Replace DSAttention.forward with fused NPU path
            DSAttention.forward = dsa_npu_fused.fused_dsa_attn_forward

            if use_p2 and use_p3:
                # P2: Replace DSAIndexer.forward_with_scores with NPU fused path.
                # Save the original method for the wrapper's native fallback.
                dsa_npu_fused._original_DSAIndexer_forward_with_scores = DSAIndexer.forward_with_scores
                DSAIndexer.forward_with_scores = dsa_npu_fused.forward_with_scores
                logger.info(
                    "DSA P1+P2+P3: fused attention, indexer, and KL loss registered "
                    "(DSAttention.forward + DSAIndexer.forward_with_scores replaced)"
                )
            else:
                logger.info("DSA P1-only: fused sparse attention registered with native indexer and KL loss")

        # P4: Replace DSAIndexer._apply_rope with complex domain RoPE (independent)
        if getattr(args, 'apply_rope_in_complex', False):
            import torch
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                DSAIndexer,
            )
            from mindspeed.core.transformer.experimental_attention_variant.dsa_rope import (  # pylint: disable=no-name-in-module
                apply_rope_in_complex,
            )

            def _apply_rope_complex(self, x, rotary_pos_emb, mscale):
                """Replacement for DSAIndexer._apply_rope using complex RoPE."""
                no_pe_dim = self.index_head_dim - self.qk_pos_emb_head_dim
                x_nope, x_pe = torch.split(x, [no_pe_dim, self.qk_pos_emb_head_dim], dim=-1)
                x_pe = apply_rope_in_complex(x_pe, rotary_pos_emb, mscale=mscale)
                return torch.cat([x_nope, x_pe], dim=-1)

            DSAIndexer._apply_rope = _apply_rope_complex

            logger.info("DSA P4: DSAIndexer._apply_rope replaced with complex domain RoPE")

        # P5: MLASelfAttention -> MLASelfAttentionAbsorb (training-time matrix absorption, independent)
        if getattr(args, 'use_dsa_absorb', False):
            from mindspeed.core.transformer.experimental_attention_variant.dsa_matrix_absorption import (  # pylint: disable=no-name-in-module
                MLASelfAttentionAbsorb,
                bwd_fused_indexer_loss_naive_absorb,
                compute_dsa_indexer_loss,
                get_dsa_module_spec_for_backend,
                unfused_dsa_fn,
            )

            patch_manager.register_patch(
                'megatron.core.transformer.multi_latent_attention.MLASelfAttention',
                MLASelfAttentionAbsorb,
            )
            patch_manager.register_patch(
                'megatron.core.transformer.experimental_attention_variant.dsa.unfused_dsa_fn',
                unfused_dsa_fn,
            )
            patch_manager.register_patch(
                'megatron.core.transformer.experimental_attention_variant.dsa.compute_dsa_indexer_loss',
                compute_dsa_indexer_loss,
            )
            patch_manager.register_patch(
                'megatron.core.transformer.experimental_attention_variant.dsa.bwd_fused_indexer_loss_naive',
                bwd_fused_indexer_loss_naive_absorb,
            )
            patch_manager.register_patch(
                'megatron.core.models.gpt.experimental_attention_variant_module_specs.get_dsa_module_spec_for_backend',
                get_dsa_module_spec_for_backend,
            )
            logger.info(
                "DSA P5: Training-time matrix absorption patches registered "
                "(MLASelfAttentionAbsorb + DSA helpers + DSA module spec)"
            )

        # CP support: kvallgather context parallel with DSA
        if (
            self._get_context_parallel_size(args) > 1
            and getattr(args, 'context_parallel_algo', None) == 'kvallgather_cp_algo'
        ):
            from mindspeed.core.transformer.experimental_attention_variant.dsa_kvallgather_context_parallel import (  # pylint: disable=no-name-in-module
                transformer_config_post_init_wrapper,
            )

            # Wrap TransformerConfig.__post_init__ via the patch manager (instead
            # of direct class-attribute assignment) to bypass the DSA+CP assertion;
            # keeps the layer registered/removable through the unified pipeline.
            patch_manager.register_patch(
                'megatron.core.transformer.transformer_config.TransformerConfig.__post_init__',
                transformer_config_post_init_wrapper,
            )

            logger.info(
                "DSA CP: kvallgather context parallel support enabled. "
                "TransformerConfig.__post_init__ wrapped to bypass DSA+CP assertion. "
                "CP-aware fused operators will be invoked from fused_dsa_attn_forward."
            )
