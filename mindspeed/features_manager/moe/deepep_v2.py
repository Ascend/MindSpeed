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

from argparse import SUPPRESS, ArgumentParser

from mindspeed.features_manager.feature import MindSpeedFeature


class DeepEPV2Feature(MindSpeedFeature):
    """Enable Ascend DeepEP V2 as the Flex MoE token-dispatcher backend.

    Selected by ``--moe-flex-dispatcher-backend deepepv2``. Requires the Flex
    token dispatcher and must not be combined with ``--moe-enable-deepep``.
    """

    def __init__(self):
        super().__init__('deepep-v2', optimization_level=2)

    def register_args(self, parser: ArgumentParser):
        backend_arg = '--moe-flex-dispatcher-backend'
        group = parser.add_argument_group(title=self.feature_name)
        if self._is_arg_registered(parser, backend_arg):
            self.add_parser_argument_choices_value(parser, backend_arg, 'deepepv2')
        else:
            group.add_argument(
                backend_arg,
                choices=('deepep', 'hybridep', 'deepepv2'),
                default=SUPPRESS,
                help='Communication backend for the Flex MoE token dispatcher.',
            )
        group.add_argument(
            '--moe-deepep-v2-max-tokens-per-rank',
            type=int,
            help='Override the inferred V2 ElasticBuffer capacity in source tokens per rank.',
        )
        group.add_argument(
            '--moe-deepep-v2-machine-type',
            choices=('auto', 'global_clos'),
            default='auto',
            help=(
                'V2 ElasticBuffer topology selection. '
                'Set global_clos to select that topology explicitly if auto detection is unavailable.'
            ),
        )

    def is_need_apply(self, args):
        return getattr(args, 'moe_flex_dispatcher_backend', None) == 'deepepv2'

    def validate_args(self, args):
        if not self.is_need_apply(args):
            return
        if getattr(args, 'moe_token_dispatcher_type', 'flex') != 'flex':
            raise ValueError('DeepEP V2 requires the Flex token dispatcher.')
        if getattr(args, 'moe_enable_deepep', False):
            raise ValueError('Use the Flex backend setting alone to select DeepEP V2.')
        max_tokens = getattr(args, 'moe_deepep_v2_max_tokens_per_rank', None)
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError('--moe-deepep-v2-max-tokens-per-rank must be positive when provided.')

    def register_patches(self, patch_manager, args):
        from mindspeed.core.transformer.moe.deepep_v2_dispatcher import (
            deepep_v2_dispatch_postprocess_wrapper,
            deepep_v2_flex_init_wrapper,
            deepep_v2_token_dispatch_wrapper,
            should_free_input_deepep_v2_wrapper,
        )

        flex_dispatcher = 'megatron.core.transformer.moe.token_dispatcher.MoEFlexTokenDispatcher'
        patch_manager.register_patch(f'{flex_dispatcher}.__init__', deepep_v2_flex_init_wrapper)
        patch_manager.register_patch(f'{flex_dispatcher}.token_dispatch', deepep_v2_token_dispatch_wrapper)
        patch_manager.register_patch(
            f'{flex_dispatcher}.dispatch_postprocess',
            deepep_v2_dispatch_postprocess_wrapper,
        )
        patch_manager.register_patch(
            'megatron.core.models.gpt.fine_grained_callables.should_free_input',
            should_free_input_deepep_v2_wrapper,
        )
