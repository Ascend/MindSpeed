# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

import io
from argparse import Namespace

import pytest
import torch
import torch_npu

import megatron_adaptor  # noqa: F401 - apply NPU adaptation before importing MCore
import mindspeed.megatron_adaptor  # noqa: F401 - register MindSpeed features
from megatron.core import optimizer as mcore_optimizer
from megatron.core.optimizer import OptimizerConfig

from mindspeed.core.optimizer.virtual_optimizer import adaptor
from mindspeed.features_manager.optimizer.virtual_optimizer import (
    swap_tensor_copy_wrapper,
    swap_tensor_func_wrapper,
)


pytestmark = pytest.mark.skipif(
    not hasattr(torch_npu, "empty_with_swapped_memory"), reason="Requires NPU swapped-memory support"
)


@pytest.fixture
def runtime(monkeypatch):
    args = Namespace(virtual_optimizer=[1.0])
    monkeypatch.setattr(adaptor, "get_args", lambda: args)
    monkeypatch.setattr(adaptor, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(adaptor, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mcore_optimizer.parallel_state, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(torch.Tensor, "copy_", swap_tensor_copy_wrapper(torch.Tensor.copy_))
    for name in ("cpu", "clone", "npu", "detach"):
        monkeypatch.setattr(torch.Tensor, name, swap_tensor_func_wrapper(getattr(torch.Tensor, name), name))
    return args


def make_optimizer(param, *, skip_megatron_wrapping=False, bf16=False):
    config = OptimizerConfig(lr=0.001, weight_decay=0.01, clip_grad=0.0, bf16=bf16)
    groups = [
        {"params": [param], "wd_mult": 1.0, "lr_mult": 1.0, "is_expert_parallel": False, "is_decoupled_lr": False}
    ]
    result = adaptor.get_optimizer_builder_wrapper(mcore_optimizer._get_megatron_optimizer_based_on_param_groups)(
        config, [], groups, skip_megatron_wrapping=skip_megatron_wrapping
    )
    raw = result[0] if isinstance(result, tuple) else result.optimizer
    raw.print_swap_flag = False
    return result, raw


def checkpoint_roundtrip(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    return torch.load(buffer, map_location="cpu", weights_only=True)


def cpu_state(value):
    if torch.is_tensor(value):
        return value.cpu()
    if isinstance(value, dict):
        return {key: cpu_state(child) for key, child in value.items()}
    if isinstance(value, list):
        return [cpu_state(child) for child in value]
    return value


def assert_materialized(value):
    if torch.is_tensor(value):
        if getattr(value, "swap_tensor", False):
            raise AssertionError("Materialize virtual storage before serialization")
    elif isinstance(value, dict):
        for child in value.values():
            assert_materialized(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            assert_materialized(child)


def assert_swapped(raw):
    assert raw.state
    for state in raw.state.values():
        for name in ("exp_avg", "exp_avg_sq"):
            assert getattr(state[name], "swap_tensor", False), name


def test_allocator_is_shared_without_serializing_runtime(runtime):
    allocator = adaptor.get_global_virtual_allocator()
    assert adaptor.get_global_virtual_allocator() is allocator
    with torch.serialization.safe_globals([Namespace]):
        loaded = checkpoint_roundtrip({"args": runtime})
    assert loaded["args"].virtual_optimizer == [1.0]
    assert not hasattr(runtime, "virtual_allocator")


def test_allocator_follows_current_training_context(runtime, monkeypatch):
    first = adaptor.get_global_virtual_allocator()
    updated_args = Namespace(virtual_optimizer=[2.0])
    monkeypatch.setattr(adaptor, "get_args", lambda: updated_args)
    second = adaptor.get_global_virtual_allocator()
    assert second is not first
    assert second.swap_size_this_pp_rank == 2 * 1024**3
    updated_args.virtual_optimizer = [3.0]
    assert adaptor.get_global_virtual_allocator().swap_size_this_pp_rank == 3 * 1024**3


def test_raw_optimizers_share_one_swap_budget(runtime):
    # The first optimizer exhausts the shared budget with two FP32 moments.
    runtime.virtual_optimizer = [64 / 1024**3]
    params = [torch.nn.Parameter(torch.ones(8, device="npu")) for _ in range(2)]
    optimizers = [make_optimizer(param, skip_megatron_wrapping=True)[1] for param in params]
    for param, raw in zip(params, optimizers):
        param.grad = torch.ones_like(param)
        raw.step()

    assert_swapped(optimizers[0])
    assert optimizers[0].virtual_allocator is optimizers[1].virtual_allocator
    assert optimizers[0].virtual_allocator.actually_swap_size == 64 / 1024**2
    for name in ("exp_avg", "exp_avg_sq"):
        assert not getattr(optimizers[1].state[params[1]][name], "swap_tensor", False)


@pytest.mark.parametrize("bf16", [False, True])
def test_checkpoint_restores_moments_and_next_update(runtime, bf16):
    param = torch.nn.Parameter(torch.ones(8, device="npu", dtype=torch.bfloat16 if bf16 else torch.float32))
    wrapped, raw = make_optimizer(param, bf16=bf16)
    raw_param = raw.param_groups[0]["params"][0]
    raw_param.grad = torch.full_like(raw_param, 0.25)
    raw.step()
    saved_param = param.detach().clone()
    saved_state = checkpoint_roundtrip(cpu_state(wrapped.state_dict()))

    restored_param = torch.nn.Parameter(saved_param)
    restored, restored_raw = make_optimizer(restored_param, bf16=bf16)
    restored_raw_param = restored_raw.param_groups[0]["params"][0]
    restored.load_state_dict(saved_state)
    assert_swapped(restored_raw)
    assert restored_raw.param_groups[0]["step"] == 1

    raw_param.grad = torch.full_like(raw_param, 0.5)
    restored_raw_param.grad = torch.full_like(restored_raw_param, 0.5)
    raw.step()
    restored_raw.step()
    torch.testing.assert_close(raw_param, restored_raw_param, rtol=0, atol=0)
    for name in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(raw.state[raw_param][name].cpu(), restored_raw.state[restored_raw_param][name].cpu())


def test_repeated_raw_restore_reuses_swapped_storage(runtime):
    # Exactly two FP32 moment tensors, with no budget left for a third allocation.
    runtime.virtual_optimizer = [64 / 1024**3]
    param = torch.nn.Parameter(torch.ones(8, device="npu"))
    _, raw = make_optimizer(param, skip_megatron_wrapping=True)
    param.grad = torch.full_like(param, 0.25)
    raw.step()
    assert_swapped(raw)
    original = {name: raw.state[param][name].data_ptr() for name in ("exp_avg", "exp_avg_sq")}
    saved_state = checkpoint_roundtrip(cpu_state(raw.state_dict()))
    allocator = raw.virtual_allocator
    for _ in range(3):
        raw.load_state_dict(saved_state)
        assert_swapped(raw)
        for name, pointer in original.items():
            assert raw.state[param][name].data_ptr() == pointer
            torch.testing.assert_close(raw.state[param][name].cpu(), saved_state["state"][0][name])
        assert allocator.actually_swap_size == 64 / 1024**2


def test_state_dict_materializes_virtual_storages(runtime):
    param = torch.nn.Parameter(torch.ones(8, device="npu"))
    _, raw = make_optimizer(param)
    param.grad = torch.ones_like(param)
    raw.step()
    state = raw.state_dict()
    assert_materialized(state)
    for name in ("exp_avg", "exp_avg_sq"):
        assert state["state"][0][name].device.type == "cpu"
    restored = checkpoint_roundtrip(state)
    assert restored["state"][0]["exp_avg"].shape == param.shape
    assert_swapped(raw)


def test_step_counter_reuses_device_storage(runtime):
    param = torch.nn.Parameter(torch.ones(8, device="npu"))
    _, raw = make_optimizer(param)
    param.grad = torch.ones_like(param)
    raw.step()
    counter = raw.param_groups[0]["step"]
    raw.step()
    assert raw.param_groups[0]["step"].data_ptr() == counter.data_ptr()
    assert raw.param_groups[0]["step"].item() == 2


def test_no_gradient_preserves_group_step(runtime):
    param = torch.nn.Parameter(torch.ones(8, device="npu"))
    _, raw = make_optimizer(param)
    param.grad = torch.ones_like(param)
    raw.step()
    param.grad = None
    raw.step()
    assert raw.param_groups[0]["step"].item() == 1


@pytest.mark.parametrize("bf16,skip_wrapping", [(False, False), (True, False), (False, True)])
def test_real_mcore_factory_binds_raw_optimizer(runtime, bf16, skip_wrapping):
    param = torch.nn.Parameter(torch.ones(8, device="npu", dtype=torch.bfloat16 if bf16 else torch.float32))
    _, raw = make_optimizer(param, bf16=bf16, skip_megatron_wrapping=skip_wrapping)
    raw_param = raw.param_groups[0]["params"][0]
    raw_param.grad = torch.ones_like(raw_param)
    raw.step()
    assert raw._mindspeed_virtual_optimizer_bound
    assert_swapped(raw)
