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

"""Feature gate for the private synchronous Ascend MoonEP adapter."""

from argparse import ArgumentParser
from importlib.util import find_spec
from mindspeed.core.transformer.moe.moonep.moonep_contract import (
    MOONEP_TRANSPORT_OPS,
    moonep_enabled,
    validate_moonep_args,
)
from mindspeed.features_manager.feature import MindSpeedFeature


def _register_moonep_core_patches(patch_manager, dispatcher):
    """Register the existing Core hooks with the selected unbound dispatcher."""
    from mindspeed.core.transformer.moe.moonep.moonep import (
        moonep_moe_layer_init_wrapper,
        moonep_moe_layer_postprocess_wrapper,
        moonep_moe_layer_route_wrapper,
    )
    from mindspeed.core.transformer.moe.moonep.moonep_executor import (
        moonep_grouped_mlp_forward_wrapper,
    )

    for target in (
        "megatron.core.transformer.moe.token_dispatcher.MoEFlexTokenDispatcher",
        "megatron.core.transformer.moe.moe_layer.MoEFlexTokenDispatcher",
    ):
        patch_manager.register_patch(target, dispatcher, force_patch=True)
    patch_manager.register_patch(
        "megatron.core.transformer.moe.moe_layer.MoELayer.__init__",
        moonep_moe_layer_init_wrapper,
    )
    patch_manager.register_patch(
        "megatron.core.transformer.moe.moe_layer.MoELayer.route",
        moonep_moe_layer_route_wrapper,
    )
    patch_manager.register_patch(
        "megatron.core.transformer.moe.moe_layer.MoELayer.postprocess",
        moonep_moe_layer_postprocess_wrapper,
    )
    patch_manager.register_patch(
        "megatron.core.transformer.moe.experts.TEGroupedMLP.forward",
        moonep_grouped_mlp_forward_wrapper,
    )


class MoonepFeature(MindSpeedFeature):
    """Enable the Ascend MoonEP synchronous MoE transport backend.

    Selected by ``--moe-flex-dispatcher-backend moonep`` with the Flex token
    dispatcher. Per-operation switches choose UDMA instead of MTE; the
    zero-copy switch enforces caller-owned activation buffers. Replaced by
    ``MoonEPFwdBwdOverlapFeature`` when ``--moe-fb-overlap`` is also enabled.
    """

    def __init__(self):
        super().__init__("moonep", 2)

    def is_need_apply(self, args):
        return moonep_enabled(args)

    def register_args(self, parser: ArgumentParser):
        self.add_parser_argument_choices_value(parser, "--moe-flex-dispatcher-backend", "moonep")
        group = parser.add_argument_group(title="Ascend MoonEP")
        for operation in MOONEP_TRANSPORT_OPS:
            group.add_argument(
                "--moonep-" + operation.replace("_", "-") + "-use-udma",
                action="store_true",
                default=False,
                help=f"Use UDMA for MoonEP {operation} (default: MTE).",
            )
        group.add_argument(
            "--moonep-activation-zero-copy",
            action="store_true",
            help="Require strict caller-owned Z1-Z4/R1 activation buffers (default: COPY-SYNC).",
        )

    def validate_args(self, args):
        if moonep_enabled(args) and getattr(args, 'moe_fb_overlap', False):
            from mindspeed.features_manager.moe.moonep_fb_overlap import MoonEPFwdBwdOverlapFeature

            MoonEPFwdBwdOverlapFeature().validate_args(args)
        else:
            validate_moonep_args(args)

    def register_patches(self, patch_manager, args):
        if not moonep_enabled(args) or getattr(args, 'moe_fb_overlap', False):
            return
        # Missing optional Bridge is valid for Core-only training. A present
        # package still follows normal patch resolution: do not hide its errors.
        bridge_available = find_spec("megatron.bridge") is not None
        from mindspeed.core.transformer.moe.moonep.moonep import (
            build_moonep_flex_token_dispatcher,
            destroy_model_parallel_wrapper,
            save_checkpoint_wrapper,
            setup_wrapper,
        )

        _register_moonep_core_patches(patch_manager, build_moonep_flex_token_dispatcher())
        setup_targets = (
            "megatron.training.training.setup_model_and_optimizer",
            "mindspeed.training.setup_model_and_optimizer",
        )
        checkpoint_targets = (
            "megatron.training.training.save_checkpoint",
            "megatron.training.checkpointing.save_checkpoint",
            "mindspeed.training.save_checkpoint",
        )
        if bridge_available:
            setup_targets += ("megatron.bridge.training.setup.setup",)
            checkpoint_targets += ("megatron.bridge.training.checkpointing.save_checkpoint",)
        for target in setup_targets:
            patch_manager.register_patch(target, setup_wrapper)
        for target in checkpoint_targets:
            patch_manager.register_patch(target, save_checkpoint_wrapper)
        patch_manager.register_patch(
            "megatron.core.parallel_state.destroy_model_parallel",
            destroy_model_parallel_wrapper,
        )
