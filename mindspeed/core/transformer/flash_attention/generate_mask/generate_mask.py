# Copyright 2025 Huawei Technologies Co., Ltd.
# Copyright (c) 2022-2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import warnings

import torch

_GLOBAL_ATTN_MASK = None


def set_attention_mask(attn_mask):
    """Override the process-wide cached attention mask."""
    global _GLOBAL_ATTN_MASK
    _GLOBAL_ATTN_MASK = attn_mask


def generate_attention_mask(config, compress, device):
    """Generate the cached attention mask for the current sequence configuration."""
    global _GLOBAL_ATTN_MASK
    if not getattr(config, 'use_flash_attn', False):
        if config.transformer_impl == 'transformer_engine' and config.attention_mask_type == 'causal':
            raise ValueError("Flash Attention is required when using transformer_engine, please set --use-flash-attn")
        warnings.warn("Flash Attention is highly recommended!")
        if not hasattr(config, 'micro_batch_size'):
            raise RuntimeError('Please set micro_batch_size or set use_flash_attn=True in config.')
        _GLOBAL_ATTN_MASK = (
            torch.tril(
                torch.ones(
                    [config.micro_batch_size, 1, config.seq_length, config.seq_length],
                    dtype=bool,
                    device=device
                ),
                diagonal=-(config.pre_tockens + 1)
            ) +
            torch.triu(
                torch.ones(
                    [config.micro_batch_size, 1, config.seq_length, config.seq_length],
                    dtype=bool,
                    device=device
                ),
                diagonal=config.next_tockens + 1
            )
        )
        return

    if compress:
        seq_len = 2048
    else:
        seq_len = config.seq_length

    _GLOBAL_ATTN_MASK = torch.triu(
        torch.ones(
            (seq_len, seq_len),
            device=device,
            dtype=torch.bool
        ),
        diagonal=1
    )


def get_attention_mask(config):
    """Return the cached attention mask, generating it on first use."""
    global _GLOBAL_ATTN_MASK
    if _GLOBAL_ATTN_MASK is not None:
        return _GLOBAL_ATTN_MASK

    device = 'npu'
    compress = True

    if getattr(config, "multi_head_latent_attention", False):
        compress = False

    generate_attention_mask(config, compress, device)

    return _GLOBAL_ATTN_MASK
