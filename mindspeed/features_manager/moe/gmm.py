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
from copy import copy
from dataclasses import replace
from functools import partial, wraps
from inspect import signature

from mindspeed.features_manager.feature import MindSpeedFeature


def _uses_grouped_gemm(fn, args, kwargs):
    """Return whether this individual Megatron 0.18 spec request enables grouped GEMM."""
    bound_args = signature(fn).bind_partial(*args, **kwargs)
    return bool(bound_args.arguments.get('moe_grouped_gemm', False))


def _replace_moe_experts_builder(spec, experts_builder):
    """Replace routed experts in a Megatron 0.18 functools.partial MoE builder."""
    if not isinstance(spec, partial):
        raise TypeError(f'Megatron v0.18 MoE spec must be a functools.partial MlpBuilder, but got {type(spec)!r}.')
    submodules = (spec.keywords or {}).get('submodules')
    if submodules is None:
        raise TypeError("Megatron v0.18 MoE spec must provide partial.keywords['submodules'].")

    new_keywords = dict(spec.keywords or {})
    new_keywords['submodules'] = replace(submodules, experts=experts_builder)
    new_spec = partial(spec.func, *spec.args, **new_keywords)
    new_spec.__dict__.update(
        {key: value for key, value in spec.__dict__.items() if key not in {'module', 'submodules'}}
    )
    return new_spec


def _build_te_grouped_mlp(experts_builder, num_local_experts, config, *args, **kwargs):
    """Build Megatron TEGroupedMLP with expert-only gradient fusion settings."""
    expert_config = copy(config)
    expert_config.gradient_accumulation_fusion = bool(getattr(config, 'gemm_gradient_accumulation_fusion', False))
    return experts_builder(num_local_experts, expert_config, *args, **kwargs)


def get_moe_module_spec_gmm_wrapper(fn):
    """Keep Megatron TEGroupedMLP and adapt its expert-only configuration."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        spec = fn(*args, **kwargs)
        if not _uses_grouped_gemm(fn, args, kwargs):
            return spec

        from megatron.core.transformer.moe.experts import TEGroupedMLP

        submodules = (spec.keywords or {}).get('submodules')
        if submodules is None:
            raise TypeError("Megatron v0.18 MoE spec must provide partial.keywords['submodules'].")
        experts_builder = submodules.experts
        experts_impl = experts_builder.func if isinstance(experts_builder, partial) else experts_builder
        if experts_impl is not TEGroupedMLP:
            raise TypeError(
                'MindSpeed --moe-grouped-gemm requires the Transformer Engine '
                f'TEGroupedMLP builder, but got {experts_impl!r}.'
            )

        return _replace_moe_experts_builder(
            spec,
            partial(_build_te_grouped_mlp, experts_builder),
        )

    return wrapper


def te_grouped_linear_init_wrapper(fn):
    """Select grouped-weight layout by TE-GMM mode, independently of fused wgrad."""
    fn_signature = signature(fn)

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        from mindspeed.args_utils import get_full_args

        bound_args = fn_signature.bind(self, *args, **kwargs)
        parallel_mode = bound_args.arguments.get('parallel_mode')
        config = bound_args.arguments.get('config')
        mindspeed_args = get_full_args()
        moon_ep = (
            getattr(mindspeed_args, 'moe_token_dispatcher_type', None) == 'flex'
            and getattr(mindspeed_args, 'moe_flex_dispatcher_backend', None) == 'moonep'
        )
        config.moe_single_grouped_weight = (
            not moon_ep and getattr(mindspeed_args, 'te_gmm_mode', 'compatible') == 'performance'
        )

        fn(self, *args, **kwargs)

        grouped_weight = getattr(self, 'weight', None)
        if grouped_weight is not None and parallel_mode in ('column', 'row'):
            # Packed TE weights use [expert, output, input].
            grouped_weight.partition_dim = 1 if parallel_mode == 'column' else 2
            grouped_weight.partition_stride = 1

        # Different expert and dense TP sizes imply different data-parallel replicas,
        # including at EP=1. Megatron selects the expert DP buffers via allreduce=False.
        different_expert_tp = (
            bound_args.arguments.get('is_expert', False)
            and config.expert_tensor_parallel_size != config.tensor_model_parallel_size
        )
        if different_expert_tp:
            for param in self.parameters():
                param.allreduce = False
                # With ETP=1 no expert parameter is replicated within expert TP.
                # Count biases as well as weights on every dense TP rank.
                if config.expert_tensor_parallel_size == 1 or param is grouped_weight:
                    param.tensor_model_parallel = True

        # Compatible weights are separate parameters. TE can omit their TP metadata
        # when it clears parallel_mode for explicit expert communication. With different
        # TP topologies Megatron must also count expert optimizer shards on every dense TP rank.
        if grouped_weight is None and parallel_mode in ('column', 'row'):
            from megatron.core.utils import get_pg_size

            if different_expert_tp or (
                getattr(self, 'explicit_expert_comm', False) and get_pg_size(getattr(self, '_tp_group', None)) > 1
            ):
                for index in range(getattr(self, 'num_gemms', 0)):
                    weight = getattr(self, f'weight{index}', None)
                    if weight is not None:
                        weight.tensor_model_parallel = True

    return wrapper


def tenpu_grouped_linear_init_wrapper(fn):
    """Preserve explicit layout and require per-expert Parameters for MoonEP."""
    fn_signature = signature(fn)

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        from mindspeed.args_utils import get_full_args

        bound_args = fn_signature.bind(self, *args, **kwargs)
        mindspeed_args = get_full_args()
        moon_ep = (
            getattr(mindspeed_args, 'moe_token_dispatcher_type', None) == 'flex'
            and getattr(mindspeed_args, 'moe_flex_dispatcher_backend', None) == 'moonep'
        )
        if moon_ep:
            bound_args.arguments['single_grouped_weight'] = False
        # MCore only forwards this argument for TE >= 2.14, whereas TE-NPU
        # already supports it at 2.13. Keep performance mode working there.
        elif 'single_grouped_weight' not in bound_args.arguments:
            bound_args.arguments['single_grouped_weight'] = (
                getattr(mindspeed_args, 'te_gmm_mode', 'compatible') == 'performance'
            )
        return fn(*bound_args.args, **bound_args.kwargs)

    return wrapper


def te_grouped_linear_forward_wrapper(fn):
    """Honor the expert precision switch in regular and overlap TE experts."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        from mindspeed.args_utils import get_full_args
        from transformer_engine.pytorch import fp8_autocast
        from transformer_engine.pytorch.quantization import FP8GlobalStateManager

        options = get_full_args()
        quantized = FP8GlobalStateManager.is_fp8_enabled()
        if quantized and not getattr(options, 'use_gmm_fp8', True):
            with fp8_autocast(enabled=False):
                return fn(self, *args, **kwargs)
        return fn(self, *args, **kwargs)

    return wrapper


class MoEGmmFeature(MindSpeedFeature):
    """Use Transformer Engine grouped GEMM for MoE experts on NPU.

    Requires ``--transformer-impl transformer_engine``; optional ``--gmm-gradient-accumulation-fusion``
    requires FP16/BF16 activations.
    """

    def __init__(self):
        super().__init__('moe-grouped-gemm', 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            "--gmm-gradient-accumulation-fusion",
            "--gemm-gradient-accumulation-fusion",
            dest="gemm_gradient_accumulation_fusion",
            action='store_true',
            help="Fuse gradient accumulation in grouped GEMM; requires --moe-grouped-gemm and FP16/BF16.",
        )

    def validate_args(self, args):
        if args.gemm_gradient_accumulation_fusion:
            if not args.moe_grouped_gemm:
                raise AssertionError('`--gmm-gradient-accumulation-fusion` only support with `--moe-grouped-gemm`.')
            if not (getattr(args, 'fp16', False) or getattr(args, 'bf16', False)):
                raise NotImplementedError(
                    'MindSpeed grouped GEMM gradient accumulation fusion currently requires FP16 or BF16 activations.'
                )
        if args.moe_grouped_gemm and args.transformer_impl != 'transformer_engine':
            raise AssertionError('MindSpeed --moe-grouped-gemm requires --transformer-impl transformer_engine.')

    def register_patches(self, patch_manager, args):
        if args.moe_grouped_gemm:
            from mindspeed.core.optimizer.moe_checkpoint import (
                check_moe_torch_checkpoint_wrapper,
                moe_optimizer_checkpoint_wrapper,
            )
            from mindspeed.patch_utils import is_megatron_training_available

            patch_manager.register_patch(
                'megatron.core.optimizer.get_megatron_optimizer', moe_optimizer_checkpoint_wrapper
            )
            if is_megatron_training_available():
                patch_manager.register_patch(
                    'megatron.training.checkpointing._load_base_checkpoint', check_moe_torch_checkpoint_wrapper
                )
            patch_manager.register_patch(
                'megatron.core.extensions.transformer_engine.TEGroupedLinear.forward',
                te_grouped_linear_forward_wrapper,
            )
            patch_manager.register_patch(
                'megatron.core.models.gpt.moe_module_specs.get_moe_module_spec_for_backend',
                get_moe_module_spec_gmm_wrapper,
            )
            patch_manager.register_patch(
                'megatron.core.extensions.transformer_engine.TEGroupedLinear.__init__',
                te_grouped_linear_init_wrapper,
            )
            patch_manager.register_patch(
                'transformer_engine.pytorch.module.grouped_linear.GroupedLinear.__init__',
                tenpu_grouped_linear_init_wrapper,
            )

        if args.use_ascend_mc2 and not hasattr(args, 'moe_grouped_gemm'):
            # MoE MLP not use mc2 linear
            from mindspeed.core.models.gpt.gpt_layer_specs import build_layers_wrapper
            from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
            from megatron.core.transformer.transformer_block import TransformerBlock

            TransformerBlock._build_layers = build_layers_wrapper(
                TransformerBlock._build_layers, ColumnParallelLinear.forward, RowParallelLinear.forward
            )

        # TEGroupedMLP performance.
        from mindspeed.core.transformer.moe.grouped_matmul_util import mindspeed_groupedmlp_weighted_bias_swiglu_impl

        patch_manager.register_patch(
            'megatron.core.fusions.fused_bias_swiglu.weighted_bias_swiglu_impl',
            mindspeed_groupedmlp_weighted_bias_swiglu_impl,
        )
