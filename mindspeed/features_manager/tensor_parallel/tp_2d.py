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


class TP2dFeature(MindSpeedFeature):
    """2D tensor parallelism that replaces Megatron's 1D TP.

    Requires tensor_model_parallel_size = tp_x * tp_y and CP algorithm megatron_cp_algo or
    ulysses_cp_algo; megatron_cp_algo requires --use-flash-attn, otherwise CP falls back to
    ulysses_cp_algo. Incompatible with --sequence-parallel, --use-fused-rmsnorm, --use-nanopipe,
    --use-ascend-coc and MoE (expert_model_parallel_size > 1).
    """

    def __init__(self):
        super().__init__('tp-2d')

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--tp-2d',
            action='store_true',
            default=False,
            help='Enable 2D tensor parallelism instead of Megatron 1D tensor parallel.',
        )
        group.add_argument(
            '--tp-x',
            type=int,
            default=1,
            help='First-dimension tensor parallel size for linear layers (default: 1).',
        )
        group.add_argument(
            '--tp-y',
            type=int,
            default=1,
            help='Second-dimension tensor parallel size for linear layers (default: 1).',
        )
        group.add_argument(
            '--enable-overlap-ag-with-matmul',
            action='store_true',
            default=False,
            help='Overlap all-gather with matmul in forward.',
        )
        group.add_argument(
            '--enable-overlap-matmul-with-rs',
            action='store_true',
            default=False,
            help='Overlap matmul with reduce-scatter in forward.',
        )
        group.add_argument(
            '--enable-backward-overlap-ag-with-matmul',
            action='store_true',
            default=False,
            help='Overlap all-gather with matmul in backward.',
        )

    def validate_args(self, args):
        self.incompatible_check(args, 'sequence_parallel')
        self.incompatible_check(args, 'use_fused_rmsnorm')
        self.incompatible_check(args, 'use_nanopipe')
        self.incompatible_check(args, 'use_ascend_coc')
        if getattr(args, self.feature_name, None):
            _cp_algo = getattr(args, 'context_parallel_algo', 'megatron_cp_algo')
            if _cp_algo not in ['megatron_cp_algo', 'ulysses_cp_algo']:
                raise AssertionError('tp-2d now only support megatron_cp_algo or ulysses_cp_algo')
            if not getattr(args, 'use_flash_attn', False) and _cp_algo == 'megatron_cp_algo':
                args.context_parallel_algo = 'ulysses_cp_algo'
            if args.tensor_model_parallel_size // args.tp_x != args.tp_y:
                raise AssertionError('need satisfy tp = tp_x * tp_y')
            if args.expert_model_parallel_size > 1:
                raise AssertionError('2d tp does not support moe')

    def register_patches(self, patch_manager, args):
        if getattr(args, self.feature_name, None):
            from mindspeed.core.tensor_parallel.tp_2d.norm_factory_2d import get_norm_tp_2d

            for target in [
                'megatron.core.models.gpt.gpt_layer_specs.LNImpl',
                'megatron.core.transformer.torch_norm.WrappedTorchNorm',
                'megatron.core.transformer.transformer_block.LayerNormImpl',
                'megatron.core.extensions.transformer_engine.TENorm',
            ]:
                patch_manager.register_patch(target, get_norm_tp_2d)

            from mindspeed.core.tensor_parallel.tp_2d.adaptor import mindspeed_allreduce_layernorm_grads_wrapper

            patch_manager.register_patch(
                'megatron.core.distributed.finalize_model_grads._allreduce_layernorm_grads',
                mindspeed_allreduce_layernorm_grads_wrapper,
            )

            from mindspeed.core.tensor_parallel.tp_2d.adaptor import mindspeed_mlp_init_wrapper

            patch_manager.register_patch('megatron.core.transformer.mlp.MLP.__init__', mindspeed_mlp_init_wrapper)

            from mindspeed.core.tensor_parallel.tp_2d.adaptor import mindspeed_language_model_embedding_forward_wrapper

            patch_manager.register_patch(
                'megatron.core.models.common.embeddings.language_model_embedding.LanguageModelEmbedding.forward',
                mindspeed_language_model_embedding_forward_wrapper,
            )

            from mindspeed.core.tensor_parallel.tp_2d.adaptor import mindspeed_get_tensor_shapes_wrapper

            patch_manager.register_patch(
                'megatron.core.pipeline_parallel.schedules.get_tensor_shapes', mindspeed_get_tensor_shapes_wrapper
            )

            from mindspeed.core.tensor_parallel.tp_2d.adaptor import (
                mindspeed_forward_backward_pipelining_with_interleaving_tp2d,
            )

            patch_manager.register_patch(
                'megatron.core.pipeline_parallel.schedules.forward_backward_pipelining_with_interleaving',
                mindspeed_forward_backward_pipelining_with_interleaving_tp2d,
            )

            from mindspeed.core.tensor_parallel.tp_2d.adaptor import mindspeed_transformer_block_forward_wrapper

            patch_manager.register_patch(
                'megatron.core.transformer.transformer_block.TransformerBlock.forward',
                mindspeed_transformer_block_forward_wrapper,
            )

            from mindspeed.core.tensor_parallel.tp_2d.adaptor import mindspeed_transformer_config_post_init

            patch_manager.register_patch(
                'megatron.core.transformer.transformer_config.TransformerConfig.__post_init__',
                mindspeed_transformer_config_post_init,
            )

            from mindspeed.core.tensor_parallel.tp_2d.adaptor import mindspeed_initialize_model_parallel_wrapper

            patch_manager.register_patch(
                'megatron.core.parallel_state.initialize_model_parallel', mindspeed_initialize_model_parallel_wrapper
            )

            from mindspeed.core.tensor_parallel.tp_2d.adaptor import MindSpeedRotaryEmbedding2D

            patch_manager.register_patch(
                'megatron.core.models.common.embeddings.rotary_pos_embedding.RotaryEmbedding',
                MindSpeedRotaryEmbedding2D,
            )

            # mcore_transformer_adaptation(l2)
            from mindspeed.core.tensor_parallel.tp_2d.adaptor import (
                mindspeed_attention_init,
                mindspeed_self_attention_init_wrapper,
            )

            patch_manager.register_patch(
                'megatron.core.transformer.attention.SelfAttention.__init__', mindspeed_self_attention_init_wrapper
            )
            patch_manager.register_patch(
                'megatron.core.transformer.attention.Attention.__init__', mindspeed_attention_init
            )
            patch_manager.register_patch(
                'megatron.core.transformer.attention.SelfAttention.__init__', mindspeed_self_attention_init_wrapper
            )

        self.more_patches_for_tp2d(patch_manager, args)

    def more_patches_for_tp2d(self, patch_manager, args):
        """common features"""
        # mcore_transformer_adaptation(l2)
        from mindspeed.core.transformer.module import megatron_module_init_wrapper

        patch_manager.register_patch(
            'megatron.core.transformer.module.MegatronModule.__init__', megatron_module_init_wrapper
        )
