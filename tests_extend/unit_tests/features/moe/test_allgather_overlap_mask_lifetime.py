# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Regression for the probability-mask lifetime in the AllGather overlap dispatcher.

With one local expert, ``local_map.T`` is already contiguous, so
``.contiguous()`` returns a view that shares the routing map's storage. The
expert backward releases that storage before ``MaskedSelectBackward`` runs (the
probability select was moved before the experts), so the mask must own a copy in
that degenerate case. Releasing the routing map storage and running the backward
with the aliasing mask segfaults on CPU torch, so these tests pin the
non-aliasing invariant without crashing the test process.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from mindspeed.core.transformer.moe.moe_feature.overlap.token_dispatcher import (  # noqa: E402
    MoEAllGatherOverLapDispatcher,
    _mask_for_masked_select,
)


def _local_map(tokens, experts):
    return torch.ones(tokens, experts, dtype=torch.bool)


def test_single_local_expert_mask_owns_its_storage():
    local_map = _local_map(4, 1)
    mask = _mask_for_masked_select(local_map)
    assert mask.untyped_storage().data_ptr() != local_map.untyped_storage().data_ptr()
    assert mask.shape == (1, 4)
    assert mask.dtype == torch.bool


def test_multi_local_expert_mask_is_a_correct_contiguous_copy():
    local_map = _local_map(4, 2)
    mask = _mask_for_masked_select(local_map)
    assert mask.shape == (2, 4)
    assert torch.equal(mask, local_map.T)


def test_masked_select_probs_uses_the_decoupled_mask():
    dispatcher = object.__new__(MoEAllGatherOverLapDispatcher)
    dispatcher.local_map = _local_map(4, 1)
    dispatcher.local_probs = torch.full((4, 1), 0.5)
    selected = dispatcher._masked_select_probs()
    assert selected.shape == (4,)
    assert torch.equal(selected, torch.full((4,), 0.5))


def test_independent_expert_tp_waits_for_routing_metadata():
    dispatcher = object.__new__(MoEAllGatherOverLapDispatcher)
    dispatcher.config = SimpleNamespace(tensor_model_parallel_size=1, expert_model_parallel_size=1)
    dispatcher.local_expert_indices = [0]
    routing_map = torch.zeros(2, 1, dtype=torch.bool)
    probs = torch.zeros(2, 1)
    hidden = torch.tensor([[1.0], [2.0]])
    mask_work, prob_work, hidden_work = Mock(), Mock(), Mock()
    mask_work.wait.side_effect = lambda: routing_map.fill_(True)
    prob_work.wait.side_effect = lambda: probs.fill_(0.5)

    permuted, counts, _, _ = dispatcher.token_permutation(
        (routing_map, mask_work), (probs, prob_work), (hidden, hidden_work)
    )

    torch.testing.assert_close(permuted, hidden)
    torch.testing.assert_close(counts, torch.tensor([2]))
    torch.testing.assert_close(dispatcher.permuted_probs, torch.full((2,), 0.5))


def test_unpermutation_releases_cached_probs_and_preserves_gradients():
    dispatcher = object.__new__(MoEAllGatherOverLapDispatcher)
    dispatcher.local_expert_indices = [0, 1]
    dispatcher.tp_size = dispatcher.ep_size = 1
    dispatcher.add_bias = False
    routing_map = torch.tensor([[False, True], [True, False]])
    probs = torch.tensor([[0.0, 0.25], [0.75, 0.0]], requires_grad=True)
    hidden = torch.tensor([[2.0], [4.0]], requires_grad=True)
    work = Mock()
    permuted, _, _, indices = dispatcher.token_permutation(
        (routing_map, work), (probs, work), (hidden, work)
    )

    output, _ = dispatcher.token_unpermutation(permuted, reversed_local_input_permutation_mapping=indices)
    assert dispatcher.permuted_probs is None
    torch.testing.assert_close(output, torch.tensor([[0.5], [3.0]]))
    output.sum().backward()
    torch.testing.assert_close(probs.grad, torch.tensor([[0.0, 2.0], [4.0, 0.0]]))
    torch.testing.assert_close(hidden.grad, torch.tensor([[0.25], [0.75]]))
