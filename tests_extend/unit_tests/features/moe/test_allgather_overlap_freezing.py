# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from mindspeed.core.transformer.moe.moe_feature.overlap import grouped_mlp_with_comp_and_comm_overlap_allgather as gmm
from mindspeed.core.transformer.moe.moe_feature.overlap.moe_layer import AllGatherOverlapMoeLayer, MoELayerOverlapAllGather


@pytest.mark.parametrize('checkpointed', [False, True])
def test_trainable_moe_after_frozen_backbone(monkeypatch, checkpointed):
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.ones(1))
    layer.moe_layer_recompute = checkpointed
    # Model the outer custom autograd boundary, whose only Tensor input is the hidden state.
    class MultiplyByWeight(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, module, grad_enabled):
            return hidden * module.weight, None

        @staticmethod
        def backward(ctx, grad, unused):
            layer.weight.grad = grad.clone()
            return grad, None, None

    monkeypatch.setattr(MoELayerOverlapAllGather, 'apply', MultiplyByWeight.apply)
    layer._checkpoint = lambda fn, x: checkpoint(fn, x, use_reentrant=True)
    hidden = torch.ones(1)
    output, _ = AllGatherOverlapMoeLayer.forward(layer, hidden)
    output.sum().backward()
    torch.testing.assert_close(layer.weight.grad, torch.ones(1))
    assert not hidden.requires_grad


@pytest.mark.parametrize('tokens', [0, 2])
@pytest.mark.parametrize('recompute', [False, True])
@pytest.mark.parametrize('train_fc1,train_fc2', [(False, True), (True, False), (False, False), (True, True)])
def test_only_trainable_experts_receive_fused_wgrad(monkeypatch, train_fc1, train_fc2, recompute, tokens):
    # Model a single expert on CPU. The production backward schedules both weight
    # gradients and propagates the input gradient through token unpermutation.
    ops = SimpleNamespace(
        op_forward=lambda ctx, x, w, groups: (x @ w,),
        op_dx=lambda ctx, dy, w, groups: (dy @ w.T,),
    )
    updated = []

    def accumulate(x, w, dy, groups, parameter, **kwargs):
        updated.append(id(parameter))
        return x.T @ dy

    ops.op_gmm_add = accumulate
    monkeypatch.setattr(gmm, 'get_gmm_op_cls', lambda: ops)
    monkeypatch.setattr(gmm, 'should_recompute_activation', lambda *a, **kw: False)
    routed_group = object()

    def collective(x, group):
        assert group is routed_group
        return x, x.clone(), Mock()

    monkeypatch.setattr(gmm, 'async_all_gather', collective)
    monkeypatch.setattr(gmm, 'async_reduce_scatter', collective)
    monkeypatch.setattr(gmm, 'permute', lambda x, *a, **kw: (x.clone(), None, None, None, None))
    saved_rs = Mock()
    monkeypatch.setattr(gmm, 'set_rs_global_hidden_states_grad_with_handle', saved_rs)

    local = torch.tensor([[-1., 1.], [1., -1.]])[:tokens]
    gathered = local.clone().requires_grad_()
    permuted = gathered.index_select(0, torch.arange(tokens))
    mask = torch.ones(tokens, 1, dtype=torch.bool)
    monkeypatch.setattr(gmm, 'get_gemm_backward_need_tensors', lambda: (permuted, gathered, mask, local, routed_group))
    fc1 = torch.eye(2).requires_grad_(train_fc1)
    fc2 = torch.eye(2).requires_grad_(train_fc2)
    config = SimpleNamespace(
        recompute_granularity='selective' if recompute else None, recompute_modules=['moe_act'],
        gemm_gradient_accumulation_fusion=True,
    )
    args = (fc1, fc2, torch.relu, None, 1, config, None, False)
    output, _ = gmm.grouped_mlp_with_comp_and_comm_overlap_allgather(permuted.detach().requires_grad_(), fc1, fc2, args)
    output.backward(torch.ones_like(output))

    assert updated == [id(w) for w in (fc2, fc1) if tokens and w.requires_grad]
    if train_fc1:
        torch.testing.assert_close(fc1.grad, local.T @ (local > 0).float())
    if train_fc2:
        torch.testing.assert_close(fc2.grad, local.relu().T @ torch.ones_like(local))
    torch.testing.assert_close(saved_rs.call_args.args[0][0], (local > 0).float())
