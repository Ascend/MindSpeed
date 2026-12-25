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

import torch_npu


def fused_swiglu(x):
    return torch_npu.npu_swiglu(x, dim=-1)


class SwiGLUFunction:
    """Drop-in replacement for Megatron's SwiGLUFunction backed by the NPU kernel."""

    @staticmethod
    def apply(x, *args):
        """Apply fused SwiGLU to the last dimension of ``x``."""
        return fused_swiglu(x)


class BiasSwiGLUFunction:
    """Drop-in replacement for Megatron's BiasSwiGLUFunction backed by the NPU kernel."""

    @staticmethod
    def apply(x, bias, *args):
        """Add ``bias`` before applying fused SwiGLU."""
        return fused_swiglu(x + bias)
