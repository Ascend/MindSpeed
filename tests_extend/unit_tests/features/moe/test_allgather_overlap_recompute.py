# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mindspeed.core.transformer.moe.moe_feature.overlap import grouped_mlp_with_comp_and_comm_overlap_allgather as gmm
from mindspeed.core.transformer.moe.moe_feature.overlap.moe_layer import AllGatherOverlapMoeLayer, MoELayerOverlapAllGather


@pytest.mark.parametrize("target", ["moe", "shared_experts"])
@pytest.mark.parametrize("selected", [False, True])
def test_selected_forward_is_checkpointed(monkeypatch, target, selected):
    hidden = torch.ones(2, requires_grad=True)
    shared = Mock(side_effect=lambda x: x.square())
    checkpoint = Mock(side_effect=lambda fn, x: fn(x))
    layer = SimpleNamespace(
        training=True, config=object(), moe_layer_recompute=selected, shared_experts_recompute=selected,
        shared_experts=shared, _checkpoint=checkpoint,
    )
    if target == "moe":
        monkeypatch.setattr(MoELayerOverlapAllGather, "apply", lambda x, config, layer: (x.square(), None))
        output, _ = AllGatherOverlapMoeLayer.forward(layer, hidden)
    else:
        output = AllGatherOverlapMoeLayer.shared_experts_forward(layer, hidden)

    output.sum().backward()
    torch.testing.assert_close(hidden.grad, 2 * hidden)
    assert checkpoint.call_count == int(selected)


@pytest.mark.parametrize("modules,expected", [(["shared_experts"], False), (["moe_act", "shared_experts"], True)])
def test_native_moe_act_selects_routed_activation_without_mindspeed_recompute(monkeypatch, modules, expected):
    config = SimpleNamespace(
        recompute_granularity="selective", recompute_modules=modules, recompute_activation_function=False,
    )
    ctx = SimpleNamespace(save_for_backward=Mock())
    weight = torch.eye(2)
    args = (weight, weight, torch.relu, None, 1, config, None, False)
    monkeypatch.setattr(gmm, "get_gmm_op_cls", Mock())
    gmm.GroupedMlpWithCompAndCommOverlapAllGather.forward(ctx, torch.empty(0, 2), weight, weight, args)
    assert ctx.recompute_activation is expected
