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


class ResetAttentionMaskFeature(MindSpeedFeature):
    """Reset the attention mask per EOD-separated sub-sequence for packed sequences.

    Requires optimization_level >= 2. Context parallelism
    requires --micro-batch-size 1 and --variable-seq-lengths for causal masks; sequence
    parallelism also requires --micro-batch-size 1. Incompatible with --sft, and forces
    --apply-rope-fusion off so RoPE is applied per sub-sequence.
    """

    def __init__(self):
        super().__init__('reset-attention-mask', optimization_level=2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--fix-sub-seq-length',
            type=int,
            default=-1,
            help='Fixed sub-sequence length for reset-attention-mask (default: -1). '
            'If > 0, every sub-sequence has this length except the last one which takes the remaining tokens. '
            'If <= 0 or > seq_length, sub-sequences keep their original lengths.',
        )

    def validate_args(self, args):
        if hasattr(args, 'reset_attention_mask') and args.reset_attention_mask:
            if args.context_parallel_size > 1 and getattr(args, 'micro_batch_size', 1) > 1:
                raise AssertionError(
                    'CP with reset-attention-mask currently requires --micro-batch-size 1; '
                    'the EOD-aware CP layout and TENPU collectives use a single flattened token stream.'
                )
            if (
                args.context_parallel_size > 1
                and args.attention_mask_type == 'causal'
                and not getattr(args, 'variable_seq_lengths', None)
            ):
                raise AssertionError('accelerated eod reset mode needs variable_seq_lengths.')
            if getattr(args, 'sequence_parallel', False) and getattr(args, 'micro_batch_size', 1) > 1:
                raise AssertionError(
                    'reset-attention-mask with sequence parallel currently requires --micro-batch-size 1; '
                    'folding multiple batches before the TP sequence all-gather changes token order.'
                )
            if getattr(args, 'sft', False):
                raise AssertionError(
                    'reset-attention-mask THD EOD path cannot be combined with Megatron SFT packed sequence.'
                )
            if getattr(args, 'apply_rope_fusion', False):
                args.apply_rope_fusion = False

    def register_patches(self, patch_manager, args):
        if getattr(args, self.feature_name, None):
            from mindspeed.core.transformer.flash_attention.reset_attention_mask.utils import (
                _get_ltor_masks_and_position_ids,
                collate_wrapper,
                get_batch_on_this_cp_rank_wrapper,
                eod_gptdataset_getitem,
            )
            from mindspeed.core.transformer.flash_attention.reset_attention_mask.adaptor import (
                attention_forward_wrapper,
                gpt_forward_wrapper,
                p2p_communicate_eod_wrapper,
                apply_rotary_pos_emb_thd,
                rotary_seq_len_eod_wrapper,
            )
            from mindspeed.core.context_parallel.get_batch_utils import get_batch_on_this_tp_rank

            patch_manager.register_patch(
                'megatron.core.datasets.gpt_dataset.GPTDataset.__getitem__', eod_gptdataset_getitem
            )
            patch_manager.register_patch(
                'megatron.core.datasets.gpt_dataset._get_ltor_masks_and_position_ids', _get_ltor_masks_and_position_ids
            )
            patch_manager.register_patch('torch.utils.data._utils.collate.default_collate', collate_wrapper)

            patch_manager.register_patch('megatron.core.utils.get_batch_on_this_tp_rank', get_batch_on_this_tp_rank)
            patch_manager.register_patch(
                'megatron.core.utils.get_batch_on_this_cp_rank', get_batch_on_this_cp_rank_wrapper
            )

            patch_manager.register_patch(
                'megatron.core.pipeline_parallel.p2p_communication.P2PCommunicator._communicate',
                p2p_communicate_eod_wrapper,
            )
            patch_manager.register_patch('megatron.core.models.gpt.gpt_model.GPTModel.forward', gpt_forward_wrapper)

            patch_manager.register_patch(
                'megatron.core.transformer.attention.Attention.forward', attention_forward_wrapper
            )
            patch_manager.register_patch(
                'megatron.core.transformer.multi_latent_attention.MultiLatentAttention.forward',
                attention_forward_wrapper,
            )

            patch_manager.register_patch(
                'megatron.core.models.common.embeddings.rope_utils._apply_rotary_pos_emb_thd', apply_rotary_pos_emb_thd
            )
            patch_manager.register_patch(
                'megatron.core.models.common.embeddings.rotary_pos_embedding.RotaryEmbedding.get_rotary_seq_len',
                rotary_seq_len_eod_wrapper,
            )
