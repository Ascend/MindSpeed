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

from typing import Optional
from functools import wraps

from torch import Tensor

from megatron.core.transformer.enums import AttnMaskType
from megatron.core.packed_seq_params import PackedSeqParams
from mindspeed.core.transformer.flash_attention.generate_mask.generate_mask import get_attention_mask


def dot_product_attention_forward_wrapper(fn):
    """Build the cached causal attention mask when attention_mask is None.

    LLaVA keeps its own mask, so the wrapper only generates a mask for non-LLaVA causal
    attention with attention_mask=None and forces sparse_mode=2.
    """

    @wraps(fn)
    def wrapper(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor,
        attn_mask_type: AttnMaskType = None,
        attention_bias: Tensor = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        if (
            attention_mask is None and
            self.attn_mask_type == AttnMaskType.causal
        ) and not getattr(self.config, 'is_llava', False):
            self.config.sparse_mode = 2
            attention_mask = get_attention_mask(self.config)
        return fn(
            self, query, key, value,
            attention_mask, attn_mask_type, attention_bias, packed_seq_params
            )
    return wrapper
