# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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

# pylint: skip-file

import os
from functools import wraps

from megatron.core import mpu
from megatron.training.checkpointing import ensure_directory_exists, get_checkpoint_name
from mindspeed.args_utils import get_full_args as get_args

_CHECKPOINT_NAME = ""
_RELEASE = False


def save_checkpoint_layer_wise_optimizer_wrapper(func):
    """Wrap ``save_checkpoint`` to also save per-DP-rank layer-wise optimizer state.

    Applies only to ``use_layer_wise_distributed_optimizer`` with the ``torch`` checkpoint
    format; each DP rank writes ``layer_wise_optimizer_<dp_rank>.pt`` next to the checkpoint.
    """

    @wraps(func)
    def save_checkpoint_layer_wise_optimizer(*func_args, **kwargs):
        args = get_args()
        iteration = kwargs["iteration"] if "iteration" in kwargs else func_args[0]
        optimizer = kwargs["optimizer"] if "optimizer" in kwargs else func_args[2]
        checkpoint_name = get_checkpoint_name(
            args.save, iteration, return_base_dir=getattr(args, "use_dist_ckpt", False)
        )
        ckpt_format = getattr(args, "ckpt_format", None)
        if ckpt_format is None:
            ckpt_format = (
                "torch" if not getattr(args, "use_dist_ckpt", False) else getattr(args, "dist_ckpt_format", None)
            )

        # LayerWiseDistributedOptimizer save optimizer state to file on different ranks
        if getattr(args, "use_layer_wise_distributed_optimizer", False) and ckpt_format == 'torch':
            dp_rank = mpu.get_data_parallel_rank()
            optim_checkpoint_name = os.path.join(os.path.dirname(checkpoint_name), f"layer_wise_optimizer_{dp_rank}.pt")
            ensure_directory_exists(optim_checkpoint_name)
            if optimizer is not None and not getattr(optimizer, "is_stub_optimizer", False):
                optimizer.save_state_dict_to_file(optim_checkpoint_name)

        return func(*func_args, **kwargs)

    return save_checkpoint_layer_wise_optimizer


def load_base_checkpoint_layer_wise_optimizer_wrapper(func):
    """Wrap ``_load_base_checkpoint`` to record the returned checkpoint path and release flag."""

    @wraps(func)
    def load_base_checkpoint_layer_wise_optimizer(*args, **kwargs):
        global _CHECKPOINT_NAME, _RELEASE
        result = func(*args, **kwargs)
        if isinstance(result, tuple) and len(result) >= 3:
            _CHECKPOINT_NAME = result[1]
            _RELEASE = result[2]
        return result

    return load_base_checkpoint_layer_wise_optimizer


def load_checkpoint_layer_wise_optimizer_wrapper(func):
    """Wrap ``load_checkpoint`` to restore per-DP-rank layer-wise optimizer state.

    For ``use_layer_wise_distributed_optimizer`` with the ``torch`` checkpoint format, the
    inline optimizer state load is skipped and each rank loads its own state file after the
    regular checkpoint load completes.
    """

    @wraps(func)
    def load_checkpoint_layer_wise_optimizer(*func_args, **kwargs):
        global _CHECKPOINT_NAME, _RELEASE
        args = get_args()
        optimizer = kwargs["optimizer"] if "optimizer" in kwargs else func_args[1]
        ckpt_format = getattr(args, "ckpt_format", None)
        if ckpt_format is None:
            ckpt_format = (
                "torch" if not getattr(args, "use_dist_ckpt", False) else getattr(args, "dist_ckpt_format", None)
            )

        if (
            getattr(args, "use_layer_wise_distributed_optimizer", False)
            and ckpt_format == 'torch'
            and optimizer is not None
            and not getattr(optimizer, "is_stub_optimizer", False)
            and not getattr(args, "no_load_optim", False)
            and not getattr(args, "finetune", False)
        ):
            _CHECKPOINT_NAME = ""
            _RELEASE = False
            optimizer_load_state_dict = optimizer.load_state_dict

            def load_state_dict(*_args, **_kwargs):
                return None

            # Skip Megatron's inline optimizer restore; the layer-wise state loads below.
            optimizer.load_state_dict = load_state_dict
            try:
                result = func(*func_args, **kwargs)
            finally:
                optimizer.load_state_dict = optimizer_load_state_dict

            if _CHECKPOINT_NAME and not _RELEASE:
                # LayerWiseDistributedOptimizer load optimizer state from file on different ranks
                dp_rank = mpu.get_data_parallel_rank()
                optim_checkpoint_name = os.path.join(
                    os.path.dirname(_CHECKPOINT_NAME), f"layer_wise_optimizer_{dp_rank}.pt"
                )
                optimizer.load_state_dict_from_file(optim_checkpoint_name)
            return result

        return func(*func_args, **kwargs)

    return load_checkpoint_layer_wise_optimizer
