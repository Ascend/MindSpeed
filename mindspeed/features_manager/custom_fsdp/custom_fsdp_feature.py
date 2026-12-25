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
from mindspeed.features_manager.feature import MindSpeedFeature


class CustomFSDPFeature(MindSpeedFeature):
    """Enable Megatron FSDP.

    The legacy ``use_custom_fsdp`` argument is accepted and normalized to ``use_megatron_fsdp``
    before Megatron validation. Patches MCore FSDP gradient reduction for HCCL separate output
    buffers; ``--fsdp-memory-compatibility`` requires optimization level >= 2 and disables extra
    all-gather prefetch.
    """

    def __init__(self):
        super(CustomFSDPFeature, self).__init__('use-custom-fsdp')

    def register_patches(self, patch_manager, args):
        from mindspeed.core.distributed.custom_fsdp.param_and_grad_buffer import gradient_reduce_preprocessing, mark_bucket_ready
        from mindspeed.moe.router import gating

        patch_manager.register_patch('megatron.core.distributed.custom_fsdp.param_and_grad_buffer.gradient_reduce_preprocessing',
                                        gradient_reduce_preprocessing)
        patch_manager.register_patch('megatron.core.distributed.custom_fsdp.param_and_grad_buffer.GradReducePipeline.mark_bucket_ready',
                                        mark_bucket_ready)
        patch_manager.register_patch('megatron.core.transformer.moe.router.Router.gating', gating)
