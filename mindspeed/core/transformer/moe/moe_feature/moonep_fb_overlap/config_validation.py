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

"""FB configuration extends the shared MoonEP argument contract."""

from ...moonep import moonep_contract as common


def validate_recompute_config(config):
    """Reuse fixed original FB recompute without partial microbatch policies."""
    if getattr(config, 'num_microbatches_with_partial_activation_checkpoints', None) is not None:
        raise ValueError('MoonEP FB does not support partial activation checkpoints')
    granularity = getattr(config, 'recompute_granularity', None)
    if granularity is None:
        return
    method = getattr(config, 'recompute_method', None)
    layers = getattr(config, 'recompute_num_layers', None)
    if granularity != 'full' or method not in ('uniform', 'block') or type(layers) is not int or layers <= 0:  # pylint: disable=unidiomatic-typecheck
        raise ValueError('MoonEP FB requires fixed full/uniform or full/block recompute')
    if method == 'uniform' and layers != 1:
        raise ValueError('MoonEP FB uniform recompute requires recompute_num_layers=1')


def validate_moonep_args(args):
    validate_recompute_config(args)
    common.validate_moonep_args(args, for_fb_overlap=True)
