# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mindspeed.core.transformer.moe.moe_feature.overlap import moe_layer_overlap_allgather as overlap


@pytest.mark.parametrize('reuse_shared_gather', [False, True])
def test_shared_and_routed_gradients(monkeypatch, reuse_shared_gather):
    """Check both the routed gradient and the number of communication calls."""
    handle = Mock()
    shared_group = Mock()
    shared_group.size.return_value = 2

    gathered = []

    def all_gather(tensor, group):
        gathered.append(group)
        size = {shared_group: 2, 'routed': 1}[group]
        return tensor, torch.cat([tensor] * size), handle

    def reduce_scatter(tensor, group):
        assert group == 'routed'
        return tensor, tensor.chunk(routed_size)[0].clone(), handle

    monkeypatch.setattr(overlap, 'async_all_gather', all_gather)
    monkeypatch.setattr(overlap, 'async_reduce_scatter', reduce_scatter)
    monkeypatch.setattr(overlap, 'set_gemm_backward_need_tensors', Mock())

    local = torch.ones(1, 4, requires_grad=True)
    scores = local * 2
    routed_size = 2 if reuse_shared_gather else 1
    routed_input = local.detach().repeat(routed_size, 1).requires_grad_()
    routed_probs = scores.detach().repeat(routed_size, 1).requires_grad_()
    routed_output = routed_input * routed_probs
    shared_output = local.repeat(2, 1) * 3
    monkeypatch.setattr(overlap, 'get_rs_global_hidden_states_grad_with_handle', lambda: (routed_input.grad.chunk(routed_size)[0], handle))
    ctx = SimpleNamespace(
        shared_and_routed_groups_match=reuse_shared_gather, shared_group=shared_group, routed_group='routed',
        saved_tensors=(scores, None, routed_probs, routed_input, None, local, routed_output, shared_output),
        token_unpermutation_output_shape=routed_output.shape,
        input_shape=local.shape,
    )
    grad = torch.arange(1., 5.).view_as(local)

    dx, _, _ = overlap.MoELayerOverlapAllGather.backward(ctx, grad)
    # Two shared gradients of 3*grad, one router gradient of 2*grad, and one expert gradient of 2*grad.
    torch.testing.assert_close(dx, 10 * grad)
    assert gathered == ([shared_group] if reuse_shared_gather else [shared_group, 'routed'])


@pytest.mark.parametrize('expert_tp,expect_expert_buffer', [(1, True), (2, False)])
def test_ep1_expert_weights_use_the_correct_ddp_buffer(monkeypatch, expert_tp, expect_expert_buffer):
    from megatron.core.distributed.param_and_grad_buffer import group_params_for_buffers
    from mindspeed.core.transformer.moe import grouped_mlp

    config = SimpleNamespace(
        add_bias_linear=False, hidden_size=4, moe_ffn_hidden_size=4, activation_func=torch.relu,
        gated_linear_unit=False, tensor_model_parallel_size=2, use_cpu_initialization=True,
        perform_initialization=False, params_dtype=torch.float32,
    )
    groups = SimpleNamespace(ep=1, expt_tp=expert_tp)
    monkeypatch.setattr(grouped_mlp.utils, 'get_pg_size', lambda group: group)
    monkeypatch.setattr(grouped_mlp.gg, 'assert_grouped_gemm_is_available', lambda: None)
    layer = grouped_mlp.GroupedMLP(2, config, pg_collection=groups)
    buffers = group_params_for_buffers(list(layer.parameters()), grad_reduce_in_fp32=True)
    assert len(buffers) == 1
    assert next(iter(buffers)).is_expert_parallel is expect_expert_buffer
    if expect_expert_buffer:
        from megatron.core.tensor_parallel.layers import param_is_not_tensor_parallel_duplicate

        dense_tp_rank_one = SimpleNamespace(rank=lambda: 1)
        assert all(param_is_not_tensor_parallel_duplicate(weight, dense_tp_rank_one) for weight in layer.parameters())


def test_fused_wgrad_placeholder_defers_allocation_until_accumulation(monkeypatch):
    from mindspeed.core.transformer.moe.grouped_matmul_util import BaseGMMFunction

    weight = torch.nn.Parameter(torch.zeros(4, 6, dtype=torch.bfloat16))
    weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
    weight.grad_added_to_main_grad = False
    weight.zero_out_wgrad = True
    packed = weight.view(2, 2, 6)
    monkeypatch.setattr(BaseGMMFunction, 'gmm_add_impl', lambda x, dy, groups, p, shape: p.main_grad.fill_(2))
    placeholder = BaseGMMFunction.op_gmm_add(packed, packed, packed, None, weight, defer_dummy_grad=True)

    assert placeholder.untyped_storage().nbytes() == weight.element_size()
    assert weight.grad_added_to_main_grad
    torch.testing.assert_close(weight.main_grad, torch.full_like(weight.main_grad, 2))
    packed.backward(placeholder)
    assert weight.grad.is_contiguous()
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


@pytest.mark.parametrize(
    'use_shared,recompute_shared,routed_ranks,expected_gathers,expect_backward_reuse',
    [
        (False, False, [0, 1], ['routed'], False),
        (True, False, [0, 1], ['shared'], True),
        (True, True, [0, 1], ['routed'], True),
        (True, True, [0], ['routed'], False),
        (True, True, [1, 0], ['routed'], False),
    ],
)
def test_forward_gather_reuse_and_output_dtype(
    monkeypatch, use_shared, recompute_shared, routed_ranks, expected_gathers, expect_backward_reuse
):
    shared_group = Mock()
    shared_group.size.return_value = 2
    groups = {shared_group: [0, 1], 'routed': routed_ranks}
    monkeypatch.setattr(torch.distributed, 'get_process_group_ranks', groups.__getitem__)
    monkeypatch.setattr(overlap, 'AG_SHARED_EXPERTS_INPUTS', [])
    handle = Mock()
    input_gathers = []
    reductions = {}

    def gather(tensor, group, **kwargs):
        if tensor.ndim == 3:
            input_gathers.append('shared' if group is shared_group else group)
        return tensor, torch.cat([tensor] * len(groups[group])), handle

    def scatter(tensor, group):
        reductions[group] = tensor.dtype
        return tensor, tensor.chunk(len(groups[group]))[0].clone(), handle

    monkeypatch.setattr(overlap, 'async_all_gather', gather)
    monkeypatch.setattr(overlap, 'async_reduce_scatter', scatter)
    config = SimpleNamespace(n_shared_experts=int(use_shared), moe_shared_expert_intermediate_size=None,
                             sequence_parallel=True)
    layer = SimpleNamespace(
        config=config, shared_experts_recompute=recompute_shared,
        pg_collection=SimpleNamespace(tp=shared_group, tp_ep='routed'),
    )
    # One token, one expert. The FP32 router weights promote the BF16 expert output.
    layer.router = lambda x: (torch.ones(1, 1), torch.ones(1, 1, dtype=torch.bool))
    layer.experts = lambda x, counts, probs: (x, None)

    def permute(mask, probs, hidden):
        layer.token_dispatcher.probs = probs[0]
        return hidden[0].clone(), mask[0].sum(0), mask[0], None

    def unpermute(expert_output, bias, order):
        return expert_output * layer.token_dispatcher.probs, bias

    layer.token_dispatcher = SimpleNamespace(token_permutation=permute, token_unpermutation=unpermute)
    layer.shared_experts_forward = lambda x: (
        torch.cat([x, x]) if recompute_shared else overlap.AG_SHARED_EXPERTS_INPUTS.pop().clone()
    )
    ctx = SimpleNamespace(save_for_backward=Mock())
    hidden = torch.ones(1, 1, 4, dtype=torch.bfloat16)
    with torch.no_grad():
        output, _ = overlap.MoELayerOverlapAllGather.forward(ctx, hidden, layer, True)
    assert input_gathers == expected_gathers
    assert ctx.shared_and_routed_groups_match is expect_backward_reuse
    assert reductions['routed'] == torch.float32
    assert output.dtype == torch.bfloat16
