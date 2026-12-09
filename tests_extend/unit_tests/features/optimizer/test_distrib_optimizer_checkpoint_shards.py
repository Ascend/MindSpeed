# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

"""Unit tests for the distributed optimizer checkpoint shard-order wrappers."""

import torch

from mindspeed.core.optimizer.distrib_optimizer import (
    distributed_optimizer_checkpoint_init_wrapper,
    restore_optimizer_parameter_state_wrapper,
)


class StubDistributedOptimizer:
    """Minimal stand-in for Megatron's DistributedOptimizer."""

    def __init__(self, build_shard_map=True):
        self.fp32_0 = torch.nn.Parameter(torch.zeros(1))
        self.fp32_1 = torch.nn.Parameter(torch.zeros(1))
        self.bf16_0 = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.bf16_1 = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        if not build_shard_map:
            return
        # Buffer order, as built before the native FP32 shards are moved ahead of
        # the BF16-derived shards inside each optimizer group.
        self.model_param_group_index_map = {
            self.bf16_0: (0, 0),
            self.fp32_0: (0, 1),
            self.bf16_1: (0, 2),
        }
        self.model_fp32_groups = [[self.fp32_0], [self.fp32_1]]
        self.model_float16_groups = [[self.bf16_0, self.bf16_1], []]


def init_stub_optimizer(self):
    pass


def test_init_wrapper_rebuilds_checkpoint_shard_order():
    optimizer = StubDistributedOptimizer()
    wrapper = distributed_optimizer_checkpoint_init_wrapper(init_stub_optimizer)

    wrapper(optimizer)

    assert optimizer.model_param_group_index_map[optimizer.fp32_0] == (0, 0)
    assert optimizer.model_param_group_index_map[optimizer.bf16_0] == (0, 1)
    assert optimizer.model_param_group_index_map[optimizer.bf16_1] == (0, 2)
    assert optimizer.model_param_group_index_map[optimizer.fp32_1] == (1, 0)
    assert len(optimizer.model_param_group_index_map) == 4


def test_init_wrapper_keeps_stub_and_custom_fsdp_optimizers_untouched():
    optimizer = StubDistributedOptimizer(build_shard_map=False)
    wrapper = distributed_optimizer_checkpoint_init_wrapper(init_stub_optimizer)

    assert wrapper(optimizer) is None
    assert not hasattr(optimizer, "model_param_group_index_map")


def test_restore_wrapper_disables_grad_recording():
    def restore(self, model_param, tensors):
        assert not torch.is_grad_enabled()
        model_param.copy_(tensors)
        return "restored"

    wrapper = restore_optimizer_parameter_state_wrapper(restore)
    model_param = torch.nn.Parameter(torch.zeros(2))

    assert wrapper(object(), model_param, torch.ones(2)) == "restored"
    assert torch.equal(model_param.detach(), torch.ones(2))
