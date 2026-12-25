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

from functools import wraps
from importlib.util import find_spec

from mindspeed.features_manager.feature import MindSpeedFeature


def flex_init_wrapper(original):
    """Wrap ``MoEFlexTokenDispatcher.__init__`` to initialize the selected Ascend Flex backend."""

    @wraps(original)
    def init(dispatcher, num_local_experts, local_expert_indices, config):
        import torch.distributed as dist
        from megatron.core.transformer.moe.token_dispatcher import MoETokenDispatcher
        from mindspeed.args_utils import get_full_args

        args = get_full_args()
        backend = args.moe_flex_dispatcher_backend
        if backend is None:
            original(dispatcher, num_local_experts, local_expert_indices, config)
            return

        # Initialize the existing Flex dispatcher through its base class.
        MoETokenDispatcher.__init__(dispatcher, config)  # pylint: disable=unnecessary-dunder-call
        dispatcher.num_local_experts = num_local_experts
        dispatcher.local_expert_indices = local_expert_indices
        group = dispatcher.tp_ep_group
        if dispatcher.tp_size != 1 or dist.get_world_size(group) != dispatcher.ep_size:
            raise ValueError("Ascend Flex requires the expert communication group to match EP.")
        if dist.get_process_group_ranks(group) != dist.get_process_group_ranks(dispatcher.ep_group):
            raise ValueError("Ascend Flex requires matching expert owner rank order.")
        rank = dist.get_rank(group)
        if list(local_expert_indices) != list(range(rank * num_local_experts, (rank + 1) * num_local_experts)):
            raise ValueError("Local expert indices do not match the EP rank.")
        if backend == "deepepv2":
            from mindspeed.core.transformer.moe.deepep.deepep_v2_dispatcher import _DeepEPV2Manager

            dispatcher._comm_manager = _DeepEPV2Manager(
                group,
                config.moe_router_topk,
                config.num_moe_experts,
                args.moe_deepep_v2_max_tokens_per_rank,
                config,
            )
        else:
            from mindspeed.core.transformer.moe.moonep.virtual_expert_load_balancer import VirtualExpertLoadBalancer

            dispatcher._comm_manager = VirtualExpertLoadBalancer(
                group=group,
                num_local_experts=num_local_experts,
                num_experts=config.num_moe_experts,
                config=config,
            )

    return init


def close_ascend_flex(args):
    backend = getattr(args, "moe_flex_dispatcher_backend", None)
    if backend == "deepepv2":
        from mindspeed.core.transformer.moe.deepep.deepep_v2 import close_elastic_buffer

        close_elastic_buffer()
    elif backend == "moonep":
        from mindspeed.core.transformer.moe.moonep.moonep_runtime import close_moonep

        close_moonep()


class AscendFlexFeature(MindSpeedFeature):
    """Select the Ascend Flex token dispatcher backend for MoE communication.

    Active when ``--moe-flex-dispatcher-backend`` is set to ``deepepv2`` or ``moonep``;
    requires ``--moe-token-dispatcher-type flex``, BF16, EP > 1, TP/ETP/CP = 1, and no
    synchronous MoE overlap or capacity options. Patches ``MoEFlexTokenDispatcher.__init__``
    to create the selected backend manager; MoonEP also patches MoE, checkpoint, and
    parallel-state hooks.
    """

    def __init__(self):
        super().__init__("ascend-flex", optimization_level=2)

    def register_args(self, parser):
        group = parser.add_argument_group("Ascend Flex")
        group.add_argument(
            "--moe-flex-dispatcher-backend",
            choices=("deepepv2", "moonep"),
            help="Ascend Flex token dispatcher backend (default: None, disabled); choices: deepepv2, moonep",
        )
        group.add_argument(
            "--moe-deepep-v2-max-tokens-per-rank",
            type=int,
            default=8192,
            help="maximum source tokens per rank in the DeepEP V2 elastic buffer (default: 8192)",
        )

    def is_need_apply(self, args):
        return getattr(args, "moe_flex_dispatcher_backend", None) is not None

    def validate_args(self, args):
        if not self.is_need_apply(args):
            return
        backend = args.moe_flex_dispatcher_backend
        dispatcher_type = args.moe_token_dispatcher_type
        if dispatcher_type != "flex" or args.moe_enable_deepep:
            raise ValueError("Select Ascend Flex with --moe-token-dispatcher-type flex and omit --moe-enable-deepep.")
        if (
            not args.bf16
            or not args.num_experts
            or args.expert_model_parallel_size < 2
            or args.num_experts % args.expert_model_parallel_size
        ):
            raise ValueError("Ascend Flex requires BF16 and a divisible expert count with EP > 1.")
        for key in ("tensor_model_parallel_size", "expert_tensor_parallel_size", "context_parallel_size"):
            if getattr(args, key) != 1:
                raise ValueError(f"Ascend Flex requires {key}=1.")
        for key in (
            "moe_fb_overlap",
            "moe_permutation_async_comm",
            "moe_shared_expert_overlap",
            "moe_layer_recompute",
            "moe_pad_expert_input_to_capacity",
            "add_bias_linear",
        ):
            if getattr(args, key, False):
                raise ValueError(f"Ascend Flex synchronous mode is incompatible with {key}.")
        if backend == "deepepv2":
            from deep_ep import ElasticBuffer, EPHandle  # noqa: F401

            expected = args.seq_length * args.micro_batch_size
            if args.moe_deepep_v2_max_tokens_per_rank < expected:
                raise ValueError(f"DeepEP V2 requires buffer capacity >= {expected} source tokens.")
        else:
            if find_spec("npu_patch") is None:
                raise ImportError("MoonEP requires Ascend/MoonEP and its SHMEM runtime.")
            from mindspeed.core.transformer.moe.moonep.moonep_contract import validate_moonep_args

            validate_moonep_args(args)

    def register_patches(self, patch_manager, args):
        patch_manager.register_patch(
            "megatron.core.transformer.moe.token_dispatcher.MoEFlexTokenDispatcher.__init__", flex_init_wrapper
        )
        if args.moe_flex_dispatcher_backend == "moonep":
            from mindspeed.core.transformer.moe.moonep.moonep import (
                destroy_model_parallel_wrapper,
                moonep_moe_layer_forward_wrapper,
                moonep_moe_layer_init_wrapper,
                save_checkpoint_wrapper,
                setup_wrapper,
            )
            from mindspeed.core.transformer.moe.moonep.moonep_executor import moonep_grouped_mlp_forward_wrapper

            for target, wrapper in (
                ("core.transformer.moe.moe_layer.MoELayer.__init__", moonep_moe_layer_init_wrapper),
                ("core.transformer.moe.moe_layer.MoELayer.forward", moonep_moe_layer_forward_wrapper),
                ("core.transformer.moe.experts.TEGroupedMLP.forward", moonep_grouped_mlp_forward_wrapper),
                ("training.training.setup_model_and_optimizer", setup_wrapper),
                ("training.checkpointing.save_checkpoint", save_checkpoint_wrapper),
                ("training.training.save_checkpoint", save_checkpoint_wrapper),
                ("core.parallel_state.destroy_model_parallel", destroy_model_parallel_wrapper),
            ):
                patch_manager.register_patch(f"megatron.{target}", wrapper)
