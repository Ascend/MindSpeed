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

import torch

from mindspeed.features_manager.feature import MindSpeedFeature


class VirtualOptimizerFeature(MindSpeedFeature):
    """Offload Adam optimizer states to virtual (swapped) memory.

    Requires torch_npu ``empty_with_swapped_memory`` and only supports the Adam optimizer. Incompatible
    with fused_ema_adamw, swap-optimizer, quant-states/quant-grads, optimizer CPU offload, and the
    precision-aware optimizer.
    """

    def __init__(self):
        super().__init__("virtual-optimizer", 2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)

        def parse_list_for_virtual_optimizer(value):
            if value == "all":
                return 65.0  # Maximum NPU memory
            try:
                return float(value)
            except ValueError as e:
                print(f"--virtual-optimizer has invalid value: {value}. Expected 'all' or a float/int numer.")
                raise e

        group.add_argument(
            "--virtual-optimizer",
            type=parse_list_for_virtual_optimizer,
            nargs="+",
            help="virtual memory budget in GB for swapping optimizer states (default: disabled); "
            "one value applies to all PP stages, or one per PP stage when count matches PP size; "
            "'all' maps to 65.0 GB, e.g. 'all' or '1 2'",
        )

    def validate_args(self, args):
        if args.virtual_optimizer is not None:
            import torch_npu

            if not hasattr(torch_npu, "empty_with_swapped_memory"):
                raise AssertionError("`--virtual-optimizer` is invalid, please update the latest PTA version.")
        self.incompatible_check(args, "fused_ema_adamw")
        self.incompatible_check(args, "swap_optimizer")
        self.incompatible_check(args, "quant_states")
        self.incompatible_check(args, "quant_grads")
        if args.virtual_optimizer is not None:
            if getattr(args, "optimizer", "adam") != "adam":
                raise AssertionError("--virtual-optimizer only supports the Adam optimizer.")
            if getattr(args, "optimizer_cpu_offload", False):
                raise AssertionError("--virtual-optimizer is incompatible with optimizer CPU offload.")
            if getattr(args, "use_precision_aware_optimizer", False):
                raise AssertionError("--virtual-optimizer is incompatible with the precision-aware optimizer.")

    def register_patches(self, patch_manager, args):
        from mindspeed.core.optimizer.virtual_optimizer.adaptor import (
            get_optimizer_builder_wrapper,
            replace_swap_tensor_wrapper,
            virtual_optimizer_step,
        )

        if getattr(args, self.feature_name, None):
            patch_manager.register_patch("mindspeed.core.optimizer.adamw.AdamW.step", virtual_optimizer_step)
            patch_manager.register_patch(
                "megatron.core.optimizer._get_megatron_optimizer_based_on_param_groups",
                get_optimizer_builder_wrapper,
                force_patch=True,
            )
            patch_manager.register_patch(
                "megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.load_parameter_state_from_dp_zero_legacy",
                replace_swap_tensor_wrapper,
            )
            patch_manager.register_patch(
                "megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.load_parameter_state_from_dp_zero",
                replace_swap_tensor_wrapper,
            )
            patch_manager.register_patch(
                "megatron.core.optimizer.optimizer.Float16OptimizerWithFloat16Params.load_state_dict",
                replace_swap_tensor_wrapper,
            )
            # adapt to save/load ckpt
            torch.Tensor.copy_ = swap_tensor_copy_wrapper(torch.Tensor.copy_)
            torch.Tensor.cpu = swap_tensor_func_wrapper(torch.Tensor.cpu, "cpu")
            torch.Tensor.clone = swap_tensor_func_wrapper(torch.Tensor.clone, "clone")
            torch.Tensor.npu = swap_tensor_func_wrapper(torch.Tensor.npu, "npu")
            torch.Tensor.detach = swap_tensor_func_wrapper(torch.Tensor.detach, "detach")


def is_swap_tensor(tensor: torch.Tensor):
    return hasattr(tensor, "swap_tensor") and tensor.swap_tensor


def swap_tensor_copy_wrapper(func):
    def wrapped(*args, **kwargs):
        dst, src = args[0], args[1]
        dst_swap, src_swap = is_swap_tensor(dst), is_swap_tensor(src)
        if dst_swap or src_swap:
            if dst.device == src.device:
                dst.fill_(1).mul_(src)
            elif dst_swap:
                src_npu = src.to(dst.device)
                dst.fill_(1).mul_(src_npu)
            elif src_swap:
                src_npu = torch.ones_like(src).mul(src)
                dst.copy_(src_npu)
            else:
                raise TypeError
        else:
            return func(*args, **kwargs)
        return dst

    return wrapped


def swap_tensor_func_wrapper(org_func, func_type):
    def wrapped(*args, **kwargs):
        if is_swap_tensor(args[0]):
            if func_type == "detach":
                detach = org_func(*args, **kwargs)
                setattr(detach, "swap_tensor", True)
                setattr(detach.data, "swap_tensor", True)
                return detach
            src = torch.empty_like(args[0])
            src.copy_(args[0])
            if func_type == "cpu":
                return src.cpu()
            elif func_type in ("npu", "clone"):
                return src
            else:
                raise ValueError(f"func_type {func_type} not supported")
        else:
            return org_func(*args, **kwargs)

    return wrapped
