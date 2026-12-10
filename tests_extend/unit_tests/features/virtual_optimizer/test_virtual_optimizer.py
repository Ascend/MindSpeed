# Copyright (c) 2025, Huawei Technologies Co., Ltd.  All rights reserved.
import argparse
import copy
import os
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu

import mindspeed.megatron_adaptor
from mindspeed.core.optimizer.adamw import AdamW
from mindspeed.core.optimizer.virtual_optimizer.adaptor import bind_virtual_optimizer
from mindspeed.core.optimizer.virtual_optimizer.virtual_adam import virtual_optimizer_step_impl, VirtualAllocator
from mindspeed.features_manager.optimizer.virtual_optimizer import VirtualOptimizerFeature


def virtual_optimizer_step(self, closure=None):
    if not hasattr(self, "virtual_allocator"):
        self.virtual_allocator = VirtualAllocator(0, 1, [1.0])
    if not hasattr(self, "print_swap_flag"):
        self.print_swap_flag = False
    with torch.no_grad():
        loss = virtual_optimizer_step_impl(self, closure)
    return loss


class SimpleLayer(nn.Module):

    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleLayer, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out = self.linear1(x)
        out = F.relu(out)
        out = self.linear2(out)
        return out


class SimpleModel(nn.Module):

    def __init__(self, input_size=64, hidden_size=128, output_size=64):
        super(SimpleModel, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.dense_layer = SimpleLayer(input_size, hidden_size, output_size)
        self.model = nn.Sequential(self.dense_layer, self.dense_layer, self.dense_layer)

    def forward(self, x):
        out = self.model(x)
        return out


def train_model(model, optimizer, input_tensor, target, steps=5):
    for _ in range(steps):
        optimizer.zero_grad()
        output = model(input_tensor)
        loss = nn.MSELoss()(output, target)
        loss.backward()
        optimizer.step()
    expect_grad = []
    for _, param in model.named_parameters():
        if param.grad is not None:
            expect_grad.append(param.grad)
    return output, expect_grad


@pytest.mark.skipif(
    not hasattr(torch_npu, "empty_with_swapped_memory"),
    reason="Skip UT due to missing torch_npu APIs in CI"
)
class TestVirtualOptimizer:

    def test_VirtualOptimizer(self):
        input_tensor = torch.randn(1024, 64).to("npu:0")
        input_tensor.requires_grad_(True)
        target = torch.randn(1024, 64).to("npu:0")
        model = SimpleModel().to("npu:0")
        optimizer = AdamW(model.parameters(), lr=0.01)

        model_ = copy.deepcopy(model)
        optimizer_ = AdamW(model_.parameters(), lr=0.01)
        input_tensor_ = input_tensor.clone()
        input_tensor_.requires_grad_(True)
        target_ = target.clone()

        output, grad = train_model(model, optimizer, input_tensor, target)
        with mock.patch.object(optimizer_, "step", virtual_optimizer_step.__get__(optimizer_, AdamW)):
            output_, grad_ = train_model(model_, optimizer_, input_tensor_, target_)

        assert (torch.allclose(output, output_, atol=1e-6))
        for g1, g2 in zip(grad, grad_):
            assert (torch.allclose(g1, g2, atol=1e-6))


def test_virtual_optimizer_parser_uses_supported_option_name():
    parser = argparse.ArgumentParser()
    VirtualOptimizerFeature().register_args(parser)
    args = parser.parse_args(["--virtual-optimizer", "2"])
    assert args.virtual_optimizer == [2.0]


def test_virtual_optimizer_binds_actual_raw_optimizer_instance():
    class RawOptimizer:
        def __init__(self):
            self.param_groups = [{"params": [], "betas": (0.9, 0.999)}]
            self.state = {}

        def step(self):
            raise AssertionError("original step should be replaced")

    raw_optimizer = RawOptimizer()
    assert bind_virtual_optimizer(raw_optimizer) is raw_optimizer
    assert raw_optimizer._mindspeed_virtual_optimizer_bound
    assert raw_optimizer.param_groups[0]["amsgrad"] is False
    assert raw_optimizer.param_groups[0]["maximize"] is False


def test_virtual_copy_returns_destination():
    from mindspeed.features_manager.optimizer.virtual_optimizer import swap_tensor_copy_wrapper

    class Scalar:
        def __init__(self, value):
            self.value = float(value)

        def copy_(self, other):
            self.value = other.value
            return self

    destination, source = Scalar(0), Scalar(5)
    result = swap_tensor_copy_wrapper(Scalar.copy_)(destination, source)
    assert result is destination
    assert destination.value == 5
