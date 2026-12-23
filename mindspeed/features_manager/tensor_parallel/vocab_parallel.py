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


from argparse import ArgumentParser  # noqa: F401

from mindspeed.features_manager.feature import MindSpeedFeature


class ReplaceIndexPutFeature(MindSpeedFeature):
    """Replace VocabParallelEmbedding.forward with an NPU-friendly implementation.

    Applied whenever optimization_level >= 2; there is no separate CLI switch.
    """

    def __init__(self):
        super().__init__('vocab-parallel', optimization_level=2)

    def is_need_apply(self, args):
        """Check the feature is need to apply."""
        return self.optimization_level <= args.optimization_level

    def register_patches(self, patch_manager, args):
        from mindspeed.core.tensor_parallel.vocab_parallel.adaptor import mindspeed_vocab_parallel_embedding_forward

        patch_manager.register_patch(
            'megatron.core.tensor_parallel.layers.VocabParallelEmbedding.forward',
            mindspeed_vocab_parallel_embedding_forward,
        )
