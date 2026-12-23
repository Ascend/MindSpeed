#  Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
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

from importlib.util import find_spec

from mindspeed.core.transformer.moe.moonep.moonep_contract import (
    _enabled,
    moonep_enabled,
    validate_moonep_args as validate_common_moonep_args,
)
from mindspeed.features_manager.feature import MindSpeedFeature
from mindspeed.features_manager.moe.fb_overlap import MoEFwdBwdOverlapFeature, _register_fb_shared_patches
from mindspeed.features_manager.moe.moonep import _register_moonep_core_patches


class MoonEPFwdBwdOverlapFeature(MindSpeedFeature):
    """Combine MoonEP transport with MoE forward/backward overlap.

    Enabled when MoonEP is selected and ``--moe-fb-overlap`` is set; owns all
    patch registrations in that joint mode so the standalone FB-overlap and
    MoonEP patch sets do not stack. Requires PP=1 or a virtual pipeline with
    the regular 1f1b schedule, CP=1 and FP32 gradient accumulation; rejects
    unsupported dropout, CUDA graph, CPU offloading, MTP, noop layers, swap
    attention, recompute and FSDP configurations.
    """

    def __init__(self):
        super().__init__('moonep-fb-overlap')

    def is_need_apply(self, args):
        return (
            moonep_enabled(args)
            and bool(getattr(args, 'moe_fb_overlap', False))
            and (
                int(getattr(args, 'pipeline_model_parallel_size', 1)) == 1
                or MoEFwdBwdOverlapFeature._has_virtual_pipeline(args)
            )
        )

    def validate_args(self, args):
        if not (moonep_enabled(args) and getattr(args, 'moe_fb_overlap', False)):
            return
        validate_common_moonep_args(args, for_fb_overlap=True)
        errors = []
        for name in (
            'hidden_dropout',
            'attention_dropout',
            'enable_cuda_graph',
            'cpu_offloading',
            'mtp_num_layers',
            'noop_layers',
            'swap_attention',
            'moe_unperm2_mem_optim_swap',
            'enable_mhc',
            'n_hash_layers',
            'use_flash_attn_with_alibi',
            'use_torch_fsdp2',
            'use_custom_fsdp',
        ):
            if _enabled(args, name):
                errors.append(f'{name} is not implemented for MoonEP + FB overlap')
        # Reuse the original FB's layout admission, including nonempty decoder chunks.
        MoEFwdBwdOverlapFeature._validate_pipeline_model_parallel_layout_for_fb_overlap(args)
        if int(getattr(args, 'context_parallel_size', 1)) != 1:
            errors.append('MoonEP + FB overlap requires CP1')
        if getattr(args, 'schedules_method', None) not in (None, '1f1b'):
            errors.append('MoonEP + FB overlap requires the regular PP1 or PP/VPP schedule')
        if hasattr(args, 'accumulate_allreduce_grads_in_fp32') and not args.accumulate_allreduce_grads_in_fp32:
            errors.append('MoonEP + FB overlap requires accumulate_allreduce_grads_in_fp32')
        if _enabled(args, 'overlap_param_gather'):
            errors.append('overlap_param_gather is not supported for MoonEP FB')
        if _enabled(args, 'overlap_param_gather_with_optimizer_step'):
            errors.append('optimizer-step parameter gather overlap is not implemented for MoonEP FB')
        partial = getattr(args, 'num_microbatches_with_partial_activation_checkpoints', None)
        if partial is not None:
            errors.append('MoonEP FB does not support partial activation checkpoints')
        layers = getattr(args, 'recompute_num_layers', None)
        if (
            getattr(args, 'recompute_granularity', None) == 'full'
            and getattr(args, 'recompute_method', None) == 'uniform'
            and (type(layers) is not int or layers != 1)  # pylint: disable=unidiomatic-typecheck
        ):
            errors.append('MoonEP FB uniform recompute requires recompute_num_layers=1')
        freq = getattr(args, 'moe_layer_freq', 1)
        mixed = bool(getattr(args, 'first_k_dense_replace', 0)) or isinstance(freq, int) and freq != 1
        mixed = mixed or isinstance(freq, (list, tuple)) and any(value == 0 for value in freq)
        if mixed and (_enabled(args, 'recompute_activation_function') or _enabled(args, 'recompute_mla_up_proj')):
            errors.append('Dense/MoE mixed recompute is not implemented for MoonEP + FB overlap')
        if errors:
            raise ValueError('invalid MoonEP + FB overlap configuration: ' + '; '.join(errors))

    def register_patches(self, patch_manager, args):
        if not self.is_need_apply(args):
            return
        bridge_available = find_spec('megatron.bridge') is not None
        from mindspeed.core.transformer.moe.moe_feature.moonep_fb_overlap import (
            moonep_transformer_block_fb_overlap_init_wrapper,
        )
        from mindspeed.core.transformer.moe.moe_feature.moonep_fb_overlap.adaptor import (
            get_forward_backward_func_moonep_wrapper,
            pretrain_wrapper,
            save_checkpoint_wrapper,
            destroy_model_parallel_wrapper,
            setup_wrapper,
            wrap_moonep_forward_step,
        )

        from mindspeed.core.transformer.moe.moe_feature.moonep_fb_overlap.transformer_block import (
            moonep_transformer_block_backward,
        )
        from mindspeed.core.transformer.moe.moe_feature.moonep_fb_overlap.adaptor import (
            build_moonep_fb_token_dispatcher,
        )

        _register_moonep_core_patches(patch_manager, build_moonep_fb_token_dispatcher())
        _register_fb_shared_patches(patch_manager)

        patch_manager.register_patch(
            'mindspeed.core.transformer.moe.moe_feature.fb_overlap.vpp_schedules.gpt_model_backward',
            moonep_transformer_block_backward,
        )

        # The original PP1 engine imports the VPP factory as an alias.
        for target in (
            'mindspeed.core.transformer.moe.moe_feature.fb_overlap.vpp_schedules.forward_step_func_wrapper',
            'mindspeed.core.transformer.moe.moe_feature.fb_overlap.no_pipelining_schedules.forward_step_func_wrapper',
        ):
            patch_manager.register_patch(target, wrap_moonep_forward_step)

        # Joint mode owns all registrations and reuses the original hook functions.
        setup_targets = (
            'megatron.training.training.setup_model_and_optimizer',
            'mindspeed.training.setup_model_and_optimizer',
        )
        if bridge_available:
            setup_targets += ('megatron.bridge.training.setup.setup',)
        for target in setup_targets:
            patch_manager.register_patch(target, setup_wrapper)
        for target in (
            'megatron.training.training.pretrain',
            'megatron.training.pretrain',
            'mindspeed.training.pretrain',
        ):
            patch_manager.register_patch(target, pretrain_wrapper)
        patch_manager.register_patch(
            'megatron.core.transformer.transformer_block.TransformerBlock.__init__',
            moonep_transformer_block_fb_overlap_init_wrapper,
        )
        patch_manager.register_patch(
            'megatron.core.pipeline_parallel.schedules.get_forward_backward_func',
            get_forward_backward_func_moonep_wrapper,
        )
        checkpoint_targets = (
            "megatron.training.training.save_checkpoint",
            "megatron.training.checkpointing.save_checkpoint",
            "mindspeed.training.save_checkpoint",
        )
        if bridge_available:
            checkpoint_targets += ("megatron.bridge.training.checkpointing.save_checkpoint",)
        for target in checkpoint_targets:
            patch_manager.register_patch(target, save_checkpoint_wrapper)
        patch_manager.register_patch(
            "megatron.core.parallel_state.destroy_model_parallel",
            destroy_model_parallel_wrapper,
        )
