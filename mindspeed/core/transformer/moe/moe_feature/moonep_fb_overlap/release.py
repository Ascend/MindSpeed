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

"""Allocator requirements and diagnostics for MoonEP FB release."""

import os


def observe_max(session, name, value):
    peak = session.setdefault('release_peaks', {})
    if value > peak.get(name, 0):
        peak[name] = value


def require_native_allocator():
    import torch

    if os.getenv('PYTORCH_NO_NPU_MEMORY_CACHING', '0') != '0':
        raise RuntimeError('MoonEP FB early storage release requires NPU memory caching')
    allocator = getattr(torch.npu, 'get_allocator_backend', None)
    if not callable(allocator) or allocator() != 'native':
        raise RuntimeError('MoonEP FB early storage release requires the native NPU caching allocator')
