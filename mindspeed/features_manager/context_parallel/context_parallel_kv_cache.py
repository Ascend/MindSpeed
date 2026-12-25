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

from argparse import ArgumentParser

from mindspeed.features_manager.feature import MindSpeedFeature


class ContextParallelKvCacheFeature(MindSpeedFeature):
    """Configure context-parallel KV caching and Ulysses allgather-KV.

    ``--context-parallel-kv-cache-policy`` caches K/V across CP layers and requires CP > 1
    with flash attention; ``--context-parallel-cache-interval`` controls the layer interval.
    ``--use-ulysses-allgather-kv`` requires CP > 1, ``ulysses_cp_algo``, and
    ``--group-query-attention``.
    """

    def __init__(self):
        super().__init__('context-parallel-kv-cache-policy')

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        # context parallelism kv cache
        group.add_argument('--context-parallel-kv-cache-policy', type=str, default=None,
                           choices=['full', 'half'],
                           help='KV cache policy for context parallelism (default: None, disabled); '
                           "'full' caches all K and V, 'half' caches only K")
        group.add_argument('--context-parallel-cache-interval', type=int, default=0,
                           help='cache every N layers in context parallelism (default: 0, cache all layers)')
        group.add_argument('--use-ulysses-allgather-kv', action='store_true',
                           help='enable allgather KV and repeat all2all Q in Ulysses CP')


    def validate_args(self, args):
        # context parallelism kv cache
        if args.context_parallel_kv_cache_policy:
            if args.context_parallel_size == 1:
                raise AssertionError(
                    'context parallel size must larger than 1 when --context-parallel-kv-cache-policy is set.')
            if not args.use_flash_attn:
                raise AssertionError(
                    '--context-parallel-kv-cache-policy only support use flash attention.'
                )

        if args.context_parallel_cache_interval != 0:
            if not args.context_parallel_kv_cache_policy:
                raise AssertionError(
                    '--context-parallel-cache-interval only can be used when --context-parallel-kv-cache-policy is set.'
                )
            if args.context_parallel_cache_interval >= args.num_layers:
                raise AssertionError(
                    '--context-parallel-cache-interval should be smaller than the number of layers.'
                )
            if args.context_parallel_cache_interval < 0:
                raise AssertionError(
                    '--context-parallel-cache-interval cannot be negative number.'
                )

        if args.use_ulysses_allgather_kv:
            if args.context_parallel_size == 1:
                raise AssertionError(
                    'context parallel size must larger than 1 when --use-ulysses-allgather-kv is set.')
            if args.context_parallel_algo != 'ulysses_cp_algo':
                raise AssertionError(
                    '--context_parallel-algo should be ulysses_cp_algo when using --use-ulysses-allgather-kv.'
                )
            if not args.group_query_attention:
                raise AssertionError(
                    '--use-ulysses-allgather-kv needs to enable --group-query-attention.'
                )
