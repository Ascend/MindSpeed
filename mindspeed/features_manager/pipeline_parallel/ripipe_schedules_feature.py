# coding=utf-8
# Copyright 2024 Huawei Technologies Co., Ltd.
# Copyright (c) 2022-2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


class RiPipeSchedulesFeature(MindSpeedFeature):
    """Shared validation and patches for RiPipe recompute schedules.

    Patches activate only when ``--recompute-in-bubble`` or
    ``--recompute-in-advance`` is set, replacing the interleaved schedule's
    checkpoint and linear paths to support early recomputation. Incompatible
    with ``--optimize-send-recv-comm``, ``--ampipe-degree > 1`` and adaptive
    selective recompute.
    """

    def validate_args(self, args):
        if getattr(args, "adaptive_recompute_device_size", None) is not None:
            adaptive_recompute_enable = args.adaptive_recompute_device_size > 0 or getattr(
                args, 'adaptive_recompute_device_swap', False
            )
            if adaptive_recompute_enable:
                if args.recompute_in_advance or args.recompute_in_bubble:
                    raise AssertionError('adaptive selective recompute is not compatible with ripipe schedule.')
        self.incompatible_check(args, "optimize_send_recv_comm")
        if (
            getattr(args, "ampipe_degree", None) is not None
            and args.ampipe_degree > 1
            and getattr(args, self.feature_name, None)
        ):
            raise AssertionError('{} and {} are incompatible.'.format(self.feature_name, "ampipe"))

    def register_patches(self, patch_manager, args):
        if not args.recompute_in_bubble and not args.recompute_in_advance:
            return
        from mindspeed.core.tensor_parallel.random import checkpoint_wrapper
        from mindspeed.core.memory.common import linear_forward_main_grad_wrapper, linear_backward_main_grad_wrapper

        patch_manager.register_patch('megatron.core.tensor_parallel.random.checkpoint', checkpoint_wrapper)
        from mindspeed.core.pipeline_parallel.ripipe_schedules import get_forward_backward_func_ripipe_patch

        patch_manager.register_patch(
            'megatron.core.pipeline_parallel.schedules.get_forward_backward_func',
            get_forward_backward_func_ripipe_patch,
        )
        patch_manager.register_patch(
            'megatron.core.tensor_parallel.layers.LinearWithGradAccumulationAndAsyncCommunication.forward',
            linear_forward_main_grad_wrapper,
        )
        patch_manager.register_patch(
            'megatron.core.tensor_parallel.layers.LinearWithGradAccumulationAndAsyncCommunication.backward',
            linear_backward_main_grad_wrapper,
        )


class RiPipeSchedulesBubbleFeature(RiPipeSchedulesFeature):
    """Use pipeline bubbles to recompute activations and reduce peak memory.

    Requires interleaved pipeline parallelism, ``--overlap-p2p-comm`` and ``--align-grad-reduce``.
    Incompatible with ``--adaptive-memory-optimization``, ``--swap-attention``, adaptive selective
    recompute, and a non-matching ``--recompute-num-layers``. Sets recompute_granularity=full and
    recompute_method=block (swap attention is rejected).
    """

    def __init__(self):
        super().__init__("recompute-in-bubble")

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            "--recompute-in-bubble",
            action="store_true",
            help="use pipeline bubbles to recompute activations and reduce memory",
        )

    def validate_args(self, args):
        super().validate_args(args)
        self.incompatible_check(args, "adaptive_memory_optimization")
        if args.recompute_in_bubble:
            # Check if recompute_num_layers is set to the value we expect
            expected_recompute_num_layers = None
            if getattr(args, "enable_recompute_layers_per_pp_rank", False):
                expected_recompute_num_layers = args.num_layers // args.pipeline_model_parallel_size
            else:
                expected_recompute_num_layers = args.num_layers_per_virtual_pipeline_stage

            # Only raise error when recompute_num_layers is set and not equal to our expected value
            if args.recompute_num_layers and args.recompute_num_layers != expected_recompute_num_layers:
                raise AssertionError('recompute_num_layers must be None or 0 when using recompute_in_bubble')
            if args.pipeline_model_parallel_size <= 1 or args.num_layers_per_virtual_pipeline_stage is None:
                raise AssertionError('recompute_in_bubble only support pipelining with interleaving')
            if not getattr(args, "swap_attention", False):
                # Following is a trick to realize bubble recomputation. We first enable all recomputation,
                # and then disable recomputation for all layers except the ones chosen for bubble recomputation.
                # Only set these values if they haven't been set already to ensure idempotency
                if getattr(args, 'recompute_granularity', None) != "full":
                    args.recompute_granularity = "full"
                if getattr(args, 'recompute_method', None) != "block":
                    args.recompute_method = "block"
            if expected_recompute_num_layers is not None and args.recompute_num_layers != expected_recompute_num_layers:
                args.recompute_num_layers = expected_recompute_num_layers

            if getattr(args, "swap_attention", False):
                raise AssertionError('recompute-in-bubble dont support swap-attention')

            if not getattr(args, "overlap_p2p_comm", True):
                raise AssertionError(
                    'recompute_in_bubble does not yet support scenarios where '
                    'overlap_p2p_comm is False, as it has not been made compatible.'
                )

            if not getattr(args, "align_grad_reduce", True):
                raise AssertionError(
                    'Due to compatibility limitations between nanopipe and ripipe, '
                    'recompute-in-bubble can only be used in scenarios where align_grad_reduce is True.'
                )


class RiPipeSchedulesAdvanceFeature(RiPipeSchedulesFeature):
    """Recompute activations in advance to fill pipeline bubbles.

    Only effective for interleaved pipeline with one layer per virtual stage. Requires
    ``--recompute-num-layers`` or adaptive memory optimization, enabled ``--align-grad-reduce``, and a
    non-uniform recompute method. Incompatible with ``--optimize-send-recv-comm``, ``--ampipe-degree >
    1`` and adaptive selective recompute.
    """

    def __init__(self):
        super().__init__("recompute-in-advance")

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument(
            '--recompute-in-advance',
            action='store_true',
            help='start recompute early to reduce pipeline bubble and improve throughput',
        )

    def validate_args(self, args):
        super().validate_args(args)
        args.reduce_recompute_for_last_chunk = False
        if args.recompute_in_advance:
            args.reduce_recompute_for_last_chunk = True
            if args.recompute_method == "uniform":
                raise AssertionError('recompute_in_advance does not support uniform recompute_method')
            if not args.recompute_num_layers and not getattr(args, "adaptive_memory_optimization", None):
                raise AssertionError('recompute_num_layers can not be None or 0 when using recompute_in_advance')
            if args.pipeline_model_parallel_size <= 1 or args.num_layers_per_virtual_pipeline_stage is None:
                raise AssertionError('recompute_in_advance only support pipelining with interleaving')
            if args.num_layers_per_virtual_pipeline_stage != 1:
                args.recompute_in_advance = False

            if not getattr(args, "align_grad_reduce", True):
                raise AssertionError(
                    'Due to compatibility limitations between nanopipe and ripipe, '
                    'recompute-in-advance can only be used in scenarios where align_grad_reduce is True.'
                )
