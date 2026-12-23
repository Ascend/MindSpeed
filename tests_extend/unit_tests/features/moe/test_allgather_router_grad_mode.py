# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from mindspeed.core.transformer.moe.moe_feature.overlap.moe_layer import AllGatherOverlapMoeLayer


@pytest.mark.parametrize('grad_enabled', [False, True])
def test_router_preserves_grad_mode_across_custom_autograd(grad_enabled):
    # Run the real MoE entry point up to the router, before any collective is launched.
    class RouterObserved(Exception):
        pass

    def observe_router(hidden):
        assert torch.is_grad_enabled() is grad_enabled
        assert (hidden * 2).requires_grad is grad_enabled
        raise RouterObserved

    layer = SimpleNamespace(
        training=True,
        pg_collection=SimpleNamespace(tp=None, tp_ep=None),
        moe_layer_recompute=False,
        config=SimpleNamespace(n_shared_experts=0, moe_shared_expert_intermediate_size=None),
        router=observe_router,
    )
    hidden = torch.ones(2, 1, 4, requires_grad=True)
    with torch.set_grad_enabled(grad_enabled), pytest.raises(RouterObserved):
        AllGatherOverlapMoeLayer.forward(layer, hidden)
