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

from argparse import ArgumentParser

from mindspeed.features_manager.feature import MindSpeedFeature


class LlavaModel(MindSpeedFeature):
    """Mark LLaVA language and vision TransformerConfigs so MindSpeed patches recognize them.

    Always active; wraps ``LLaVAModel.__init__`` to set ``is_llava`` on both
    configs before Megatron initializes the model.
    """

    def __init__(self):
        super().__init__('llava-multimodal', 0)

    def register_patches(self, patch_manager, args):
        from mindspeed.core.models.multimodal.llava_model import llava_init_wrapper
        patch_manager.register_patch('megatron.core.models.multimodal.llava_model.LLaVAModel.__init__', llava_init_wrapper)
