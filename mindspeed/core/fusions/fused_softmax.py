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

import torch
import torch_npu
from megatron.core.transformer.enums import AttnMaskType


class ScaledUpperTriangMaskedSoftmax:
    """Upper-triangular masked softmax backed by ``torch_npu.npu_scaled_masked_softmax``."""

    @staticmethod
    def apply(input_, scale):
        # npu_scaled_masked_softmax must be 4D
        size = input_.size()
        input_ = input_.view((1,) + tuple(size)).contiguous()
        dummy_mask = torch.zeros(input_.size()).bool().npu()
        output = torch_npu.npu_scaled_masked_softmax(input_, dummy_mask, scale, True)
        return output.view(size).contiguous()


class ScaledMaskedSoftmax:
    """Masked softmax backed by ``torch_npu.npu_scaled_masked_softmax``."""

    @staticmethod
    def apply(input_, mask, scale):
        return torch_npu.npu_scaled_masked_softmax(input_, mask, scale, False)


class ScaledSoftmax:
    """Unmasked scaled softmax backed by ``torch_npu.npu_scaled_masked_softmax``."""

    @staticmethod
    def apply(input_, scale):
        dummy_mask = torch.zeros(input_.size()).bool().npu()
        return torch_npu.npu_scaled_masked_softmax(input_, dummy_mask, scale, False)


def is_kernel_available(self, mask, b, np, sq, sk):
    """Return whether the fused NPU softmax kernel supports this invocation."""
    return (
            self.scaled_masked_softmax_fusion  # user want to fuse
            and self.input_in_float16  # input must be fp16
            and 32 < sk <= 4096  # sk must be 32 ~ 4096
            and sq % 16 == 0  # sq must be divisor of 16
            and sk % 16 == 0  # sk must be divisor of 16
    )


def forward_fused_softmax(self, input_, mask):
    """Run the fused NPU softmax and bypass Megatron's Triton kernel path."""
    b, np, sq, sk = input_.size()
    scale = self.scale if self.scale is not None else 1.0

    if self.attn_mask_type == AttnMaskType.causal:
        assert sq == sk, "causal mask is only for self attention"
        # if use upper triangular mask
        return torch_npu.npu_scaled_masked_softmax(input_, mask, scale, True)
    else:
        if mask is not None:
            return torch_npu.npu_scaled_masked_softmax(input_, mask, scale, False)
        else:
            return ScaledSoftmax.apply(input_, scale)
