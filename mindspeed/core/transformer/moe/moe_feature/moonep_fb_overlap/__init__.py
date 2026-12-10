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

"""MoonEP forward/backward overlap integration."""

from .transformer_block import moonep_transformer_block_fb_overlap_init_wrapper
from .adaptor import get_forward_backward_func_moonep_wrapper

__all__ = ['get_forward_backward_func_moonep_wrapper', 'moonep_transformer_block_fb_overlap_init_wrapper']
