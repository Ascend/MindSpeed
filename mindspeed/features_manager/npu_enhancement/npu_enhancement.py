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

"""NpuEnhancementFeature: MindSpeed NPU enhancement patches.

This replaces the deleted megatron_basic/ features. It registers:
  - FP8: Fp8Recipe enum extension + get_fp8_context + TEDelayedScaling patches
  - Norm: PTNorm replacement
  - Bug fixes: duplicate allgather, count_zero, async save, weight_decay
  - Args: all MindSpeed-specific CLI arguments (migrated from deleted features)
"""

import importlib
import logging
import warnings

from mindspeed.features_manager.feature import MindSpeedFeature

logger = logging.getLogger("mindspeed.fp8.feature")


class NpuEnhancementFeature(MindSpeedFeature):
    """Baseline MindSpeed NPU adaptation bundle applied unconditionally at optimization level 0.

    Configures TE GEMM comparison, replaces GatedDeltaNet with the MindSpeed backend,
    installs PTNorm, applies duplicate-allgather/count-zero/weight-decay bug fixes, and
    keeps post-validation argument printing for non-mcore runs. Individual patches are
    skipped when their optional dependency is unavailable.
    """

    def __init__(self):
        super().__init__('npu-enhancement', optimization_level=0)

    # ================================================================
    # Argument registration (migrated from RequirementsBasic + MegatronBasic + TransformerEngineBasic)
    # ================================================================
    def register_args(self, parser):
        # --- From RequirementsBasicFeature.register_args ---
        basic_group = parser.add_argument_group(title="mindspeed-basic")
        basic_group.add_argument(
            '--optimizer-selection',
            type=str,
            default='fused_adamw',
            choices=['fused_adamw', 'fused_torch_adamw', 'fused_ema_adamw'],
            help='Select the fused AdamW implementation: fused_adamw (default), fused_torch_adamw or fused_ema_adamw.',
        )
        basic_group.add_argument(
            '--optimization-level',
            type=int,
            choices=[0, 1, 2],
            default=2,
            help='Feature enablement threshold (default: 2): 0 minimum patch set, 1 affinity optimizations, '
            '2 advanced acceleration.',
        )

        # --- From MegatronBasicFeature.register_args ---
        basic_group.add_argument("--use-fused-rmsnorm", action='store_true', help="Use fused RMSNorm.")
        basic_group.add_argument("--use-fused-swiglu", action='store_true', help="Use fused SwiGLU.")

        te_group = parser.add_argument_group(title="transformer-engine-basic")
        te_group.add_argument(
            '--no-use-gmm-fp8',
            action='store_false',
            help='Disable FP8 GMM with scaling recipes; GMM FP8 is enabled by default when the recipe supports it.',
            dest='use_gmm_fp8',
        )
        te_group.add_argument(
            '--te-comparison-with-cpu',
            action='store_true',
            default=False,
            help='Compare TE-NPU quantized GEMMs with a CPU FP32 reference online.',
        )
        te_group.add_argument(
            '--te-comparison-with-bf16',
            action='store_true',
            default=False,
            help='Compare TE-NPU quantized GEMMs with an NPU BF16 reference online.',
        )
        te_group.add_argument(
            '--te-gmm-mode',
            choices=['performance', 'compatible'],
            default='compatible',
            help='TE-GMM execution mode: performance or compatible (default: compatible).',
            dest='te_gmm_mode',
        )
        te_group.add_argument(
            "--fp8-reuse-quantized-weight",
            action="store_true",
            default=False,
            help="Reuse quantized FP8 weight tensors within one optimizer step (requires --fp8).",
        )

    # ================================================================
    # Argument validation (migrated from MegatronBasic + TransformerEngineBasic)
    # ================================================================
    def validate_args(self, args):
        # --- From MegatronBasicFeature.validate_args ---
        # Fix VPP when VPP_size=1 from megatron core_r0.14.0
        if (
            getattr(args, 'num_layers_per_virtual_pipeline_stage', None) is not None
            or getattr(args, 'num_virtual_stages_per_pipeline_rank', None) is not None
        ):
            if args.virtual_pipeline_model_parallel_size == 1 and not getattr(args, 'moe_fb_overlap', False):
                args.virtual_pipeline_model_parallel_size = None
                args.overlap_p2p_comm = False

        if (
            getattr(args, 'num_layers_per_virtual_pipeline_stage', None) is not None
            and getattr(args, 'pipeline_model_parallel_size', None) is not None
            and args.num_layers_per_virtual_pipeline_stage * args.pipeline_model_parallel_size == args.num_layers
        ):
            raise ValueError(
                'num_layers_per_virtual_pipeline_stage * pipeline_model_parallel_size == num_layers, '
                'please close --num-layers-per-virtual-pipeline-stage'
            )

        if getattr(args, 'defer_embedding_wgrad_compute', False):
            raise AssertionError(
                '--defer_embedding_wgrad_compute, although exclusive to TE scenarios, is not yet supported.'
            )

        # --- From TransformerEngineBasicFeature.validate_args ---
        if args.fp8 and args.transformer_impl == 'local':
            raise AssertionError('FP8 just support TE implement.')
        if args.use_ascend_coc and args.transformer_impl == 'transformer_engine':
            raise AssertionError('transformer engine does not support ascend coc')
        if args.use_ascend_mc2 and args.fp8 and args.fp8_recipe != 'mxfp8':
            raise AssertionError('MC2 is supported only by the mxfp8 recipe in fp8.')
        if args.use_gmm_fp8:
            if args.fp8_recipe not in ('mxfp8', 'tensorwise', 'delayed'):
                warnings.warn(
                    f"gmm fp8 supports tensorwise, mxfp8 and delayed recipes, "
                    f"but {args.fp8_recipe} was provided; using bf16 gmm instead."
                )
                args.use_gmm_fp8 = False
        if getattr(args, "fp8_reuse_quantized_weight", False) and not args.fp8:
            raise ValueError("fp8_reuse_quantized_weight is only valid when FP8 training is enabled")

    # ================================================================
    # Patch registration (migrated from MegatronBasic + TransformerEngineBasic)
    # ================================================================
    def pre_register_patches(self, patch_manager, args):
        """No pre-Megatron compatibility patches are needed"""
        return

    def register_patches(self, patch_manager, args):
        # ================================================================
        self._configure_te_comparison(args)
        # Step 2: GDN — replace GatedDeltaNet with the MindSpeed backend subclass.
        # ================================================================
        self._register_gdn_patch(patch_manager, args)

        # ================================================================
        # Step 3: Norm patches (PTNorm)
        # ================================================================
        self._register_norm_patches(patch_manager)

        # ================================================================
        # Step 5: Bug fix patches (migrated from MegatronBasicFeature)
        # ================================================================
        self._register_bugfix_patches(patch_manager)

        # ================================================================
        # Step 7: Non-mcore patches (args parser + compile deps)
        # ================================================================
        self._register_non_mcore_patches(patch_manager)

    def _configure_te_comparison(self, args):
        """Map MindSpeed comparison flags to TransformerEngine-NPU."""
        if not (getattr(args, 'te_comparison_with_cpu', False) or getattr(args, 'te_comparison_with_bf16', False)):
            return

        from transformer_engine.pytorch import configure_gemm_comparison

        configure_gemm_comparison(
            compare_with_cpu=getattr(args, 'te_comparison_with_cpu', False),
            compare_with_bf16=getattr(args, 'te_comparison_with_bf16', False),
        )

    # ================================================================
    # Internal patch methods
    # ================================================================
    def _register_gdn_patch(self, patch_manager, args):
        """Replace GatedDeltaNet with the MindSpeed-accelerated subclass.

        MA has already created dummy FLA modules so that Megatron's
        ``HAVE_FLA`` check passes.  We force_patch the entire class so
        that MindSpeed's subclass takes effect regardless of whether CP
        is enabled.
        """
        is_gdn = getattr(args, 'experimental_attention_variant', None) == 'gated_delta_net'
        if is_gdn:
            from mindspeed.core.ssm.gdn_backend import load_gdn_operators

            load_gdn_operators()

        try:
            from mindspeed.core.ssm.gated_delta_net import (
                GatedDeltaNet,
                gdn_transformer_config_post_init_wrapper,
            )

            if is_gdn and getattr(args, 'variable_seq_lengths', False):
                patch_manager.register_patch(
                    'megatron.core.transformer.transformer_config.TransformerConfig.__post_init__',
                    gdn_transformer_config_post_init_wrapper,
                )

            patch_manager.register_patch('megatron.core.ssm.gated_delta_net.GatedDeltaNet', GatedDeltaNet)
            logger.debug("GDN GatedDeltaNet patch registered (MindSpeed backend)")
        except ImportError as e:
            logger.debug("GDN GatedDeltaNet patch skipped: %s", e)

    def _register_norm_patches(self, patch_manager):
        """PTNorm replacement for NPU fused RMSNorm."""
        try:
            from mindspeed.core.megatron_basic.megatron_basic import PTNorm

            for target in [
                'megatron.core.models.gpt.gpt_layer_specs.LNImpl',
                'megatron.core.transformer.torch_norm.WrappedTorchNorm',
                'megatron.core.transformer.transformer_block.LayerNormImpl',
                'megatron.core.extensions.transformer_engine.TENorm',
            ]:
                patch_manager.register_patch(target, PTNorm)
            logger.debug("PTNorm patches registered")
        except ImportError as e:
            logger.debug("PTNorm patches skipped: %s", e)

    def _register_bugfix_patches(self, patch_manager):
        """Bug fix patches (migrated from MegatronBasicFeature)."""
        # Fix duplicate all-gather
        try:
            from mindspeed.core.optimizer.fix_duplicate_allgather import (
                start_param_sync,
                start_param_sync_for_bucket_group_subset,
            )

            patch_manager.register_patch(
                'megatron.core.distributed.distributed_data_parallel.DistributedDataParallel.start_param_sync',
                start_param_sync,
            )
            patch_manager.register_patch(
                'megatron.core.optimizer.distrib_optimizer.'
                'DistributedOptimizer.start_param_sync_for_bucket_group_subset',
                start_param_sync_for_bucket_group_subset,
            )
            logger.debug("Bugfix: duplicate allgather registered")
        except ImportError:
            pass

        # Fix count_zeros in ChainedOptimizer
        try:
            from mindspeed.core.megatron_basic.count_zero_fix import step

            patch_manager.register_patch('megatron.core.optimizer.optimizer.ChainedOptimizer.step', step)
            logger.debug("Bugfix: count_zero registered")
        except ImportError:
            pass

        # Avoid incorrect weight_decay override in resume
        try:
            from mindspeed.core.megatron_basic.megatron_basic import dist_optim_load_state_dict

            patch_manager.register_patch(
                'megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.load_state_dict',
                dist_optim_load_state_dict,
            )
            logger.debug("Bugfix: weight_decay override registered")
        except ImportError:
            pass

    def _register_non_mcore_patches(self, patch_manager):
        """Non-mcore arg parsing and init patches."""
        if importlib.util.find_spec("megatron.training") is None:
            return  # Mcore-only mode

        try:
            from mindspeed.core.megatron_basic.arguments_basic import (
                print_args_wrapper,
                print_after_validate_wrapper,
            )

            # Argument registration/validation for megatron's parse_args/validate_args and
            # validate_yaml are handled by MA's MegatronBasicFeature;
            # MindSpeed only keeps post-validation arg printing here.
            patch_manager.register_patch('megatron.training.arguments.validate_args', print_after_validate_wrapper)
            patch_manager.register_patch('megatron.training.arguments._print_args', print_args_wrapper)
            patch_manager.register_patch('megatron.training.yaml_arguments.validate_yaml', print_after_validate_wrapper)
            patch_manager.register_patch('megatron.training.yaml_arguments._print_args', print_args_wrapper)
            logger.debug("Non-mcore args patches registered")
        except ImportError as e:
            logger.debug("Non-mcore args patches skipped: %s", e)
