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

from mindspeed.features_manager.feature import MindSpeedFeature


class EnableRecomputeLayersPerPPRank(MindSpeedFeature):
    """Make ``--recompute-num-layers`` count per pipeline-parallel rank instead of per VPP rank.

    Disabled by default, so recompute counts apply to each virtual pipeline stage.
    """

    def __init__(self):
        super().__init__('enable-recompute-layers-per-pp-rank')

    def register_args(self, parser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--enable-recompute-layers-per-pp-rank',
            action='store_true',
            default=False,
            help='interpret --recompute-num-layers as layers recomputed per pipeline-parallel rank instead of per virtual pipeline rank',
        )
