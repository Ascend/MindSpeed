# Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""CPU contract tests for FP8 recompute context and TENPU GroupedLinear API fallback."""

import importlib.util
import sys
from contextlib import AbstractContextManager, ContextDecorator, contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


def _mindspeed_root() -> Path:
    try:
        spec = importlib.util.find_spec("mindspeed")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidate = Path(loc)
            if (candidate / "core/fp8_checkpoint.py").is_file():
                return candidate
    return Path(__file__).resolve().parents[4] / "mindspeed"


def _make_fake_te_distributed(qstate):
    """Build a CPU stub with the current TENPU public recompute-region contract."""
    mod = ModuleType("transformer_engine.pytorch.distributed")
    mod._IN_ACTIVATION_RECOMPUTE_REGION = False
    mod._ACTIVATION_RECOMPUTE_PHASE = False

    class _TEActivationRecomputeForward(AbstractContextManager, ContextDecorator):
        _is_first_fp8_module = []

        def __init__(self, activation_recompute: bool = False, recompute_phase: bool = False):
            super().__init__()
            self.activation_recompute = activation_recompute
            self.recompute_phase = recompute_phase
            self._previous_flags = []

        def __enter__(self):
            self._previous_flags.append(
                (mod._IN_ACTIVATION_RECOMPUTE_REGION, mod._ACTIVATION_RECOMPUTE_PHASE)
            )
            mod._IN_ACTIVATION_RECOMPUTE_REGION = self.activation_recompute
            mod._ACTIVATION_RECOMPUTE_PHASE = self.recompute_phase
            if self.activation_recompute and not self.recompute_phase:
                _TEActivationRecomputeForward._is_first_fp8_module.append(qstate.is_first_fp8_module)
            if self.activation_recompute and self.recompute_phase:
                qstate.is_first_fp8_module = _TEActivationRecomputeForward._is_first_fp8_module.pop(0)

        def __exit__(self, *exc_details):
            mod._IN_ACTIVATION_RECOMPUTE_REGION, mod._ACTIVATION_RECOMPUTE_PHASE = (
                self._previous_flags.pop()
            )

    @contextmanager
    def fp8_activation_recompute_region(activation_recompute: bool = False, recompute_phase: bool = False):
        previous = (mod._IN_ACTIVATION_RECOMPUTE_REGION, mod._ACTIVATION_RECOMPUTE_PHASE)
        mod._IN_ACTIVATION_RECOMPUTE_REGION = bool(activation_recompute)
        mod._ACTIVATION_RECOMPUTE_PHASE = bool(recompute_phase)
        mod.region_context_calls += 1
        try:
            yield
        finally:
            mod._IN_ACTIVATION_RECOMPUTE_REGION, mod._ACTIVATION_RECOMPUTE_PHASE = previous

    mod.activation_recompute_forward = _TEActivationRecomputeForward
    mod.fp8_activation_recompute_region = fp8_activation_recompute_region
    mod.region_context_calls = 0
    mod.is_fp8_activation_recompute_enabled = lambda: (
        mod._IN_ACTIVATION_RECOMPUTE_REGION and qstate.fp8_enabled
    )
    mod.in_fp8_activation_recompute_phase = lambda: mod._ACTIVATION_RECOMPUTE_PHASE
    return mod


@pytest.fixture
def fp8_ckpt_env(monkeypatch):
    root = _mindspeed_root()
    qstate = SimpleNamespace(fp8_enabled=True, is_first_fp8_module=True)
    te_distributed = _make_fake_te_distributed(qstate)

    class _FakeFP8GlobalStateManager:
        quantization_state = qstate

        @staticmethod
        def is_fp8_enabled():
            return qstate.fp8_enabled

    te_pkg = ModuleType("transformer_engine")
    te_pytorch = ModuleType("transformer_engine.pytorch")
    te_pytorch.fp8_autocast = lambda **kwargs: None
    te_pytorch.distributed = te_distributed
    te_quant = ModuleType("transformer_engine.pytorch.quantization")
    te_manager = ModuleType("transformer_engine.pytorch.quantization.manager")
    te_manager.FP8GlobalStateManager = _FakeFP8GlobalStateManager

    megatron_pkg = ModuleType("megatron")
    megatron_core = ModuleType("megatron.core")
    megatron_tp = ModuleType("megatron.core.tensor_parallel")
    megatron_tp_random = ModuleType("megatron.core.tensor_parallel.random")
    megatron_tp_random._get_cuda_rng_state = lambda **kwargs: None
    megatron_utils = ModuleType("megatron.core.utils")
    megatron_utils.safely_set_viewless_tensor_data = lambda *args, **kwargs: None
    megatron_ps = ModuleType("megatron.core.parallel_state")
    megatron_ps.get_tensor_model_parallel_group = lambda **kwargs: None

    stubs = {
        "transformer_engine": te_pkg,
        "transformer_engine.pytorch": te_pytorch,
        "transformer_engine.pytorch.distributed": te_distributed,
        "transformer_engine.pytorch.quantization": te_quant,
        "transformer_engine.pytorch.quantization.manager": te_manager,
        "megatron": megatron_pkg,
        "megatron.core": megatron_core,
        "megatron.core.tensor_parallel": megatron_tp,
        "megatron.core.tensor_parallel.random": megatron_tp_random,
        "megatron.core.utils": megatron_utils,
        "megatron.core.parallel_state": megatron_ps,
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location(
        "_test_fp8_checkpoint", root / "core/fp8_checkpoint.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    return SimpleNamespace(
        mod=module,
        te_distributed=te_distributed,
        qstate=qstate,
    )


def _raw_flags(env):
    return (
        env.te_distributed._IN_ACTIVATION_RECOMPUTE_REGION,
        env.te_distributed._ACTIVATION_RECOMPUTE_PHASE,
    )


def test_stateful_recompute_restores_flags_and_pairs_state(fp8_ckpt_env):
    env = fp8_ckpt_env
    ctx_cls = env.mod.activation_recompute_forward
    state_cls = env.mod.FP8RecomputeState
    te_queue = env.te_distributed.activation_recompute_forward._is_first_fp8_module

    env.qstate.is_first_fp8_module = True
    state = state_cls()

    with ctx_cls(True, False, state=state):
        assert _raw_flags(env) == (True, False)
        assert env.mod.is_fp8_activation_recompute_enabled()
        assert state.is_first_module is True
        # A TE module flips the flag after the first FP8 module of this checkpoint.
        env.qstate.is_first_fp8_module = False

    assert _raw_flags(env) == (False, False)
    assert env.qstate.is_first_fp8_module is False

    with ctx_cls(True, True, state=state):
        assert _raw_flags(env) == (True, True)
        assert env.mod.in_fp8_activation_recompute_phase()
        assert env.qstate.is_first_fp8_module is True

    assert _raw_flags(env) == (False, False)
    assert env.qstate.is_first_fp8_module is False
    assert len(te_queue) == 0


def test_stateless_context_delegates_to_te_and_balances_fifo(fp8_ckpt_env):
    env = fp8_ckpt_env
    ctx_cls = env.mod.activation_recompute_forward
    queue = env.te_distributed.activation_recompute_forward._is_first_fp8_module

    env.qstate.is_first_fp8_module = True
    with ctx_cls(True, False):
        assert _raw_flags(env) == (True, False)
        assert len(queue) == 1
        env.qstate.is_first_fp8_module = False

    assert _raw_flags(env) == (False, False)
    assert len(queue) == 1

    with ctx_cls(True, True):
        assert _raw_flags(env) == (True, True)
        assert env.qstate.is_first_fp8_module is True
        assert len(queue) == 0

    assert _raw_flags(env) == (False, False)
    assert env.qstate.is_first_fp8_module is False
    assert env.te_distributed.region_context_calls == 2


def test_nested_contexts_restore_enclosing_flags(fp8_ckpt_env):
    env = fp8_ckpt_env
    ctx_cls = env.mod.activation_recompute_forward
    state = env.mod.FP8RecomputeState()

    with ctx_cls(True, False, state=state):
        with ctx_cls(False, False):
            assert _raw_flags(env) == (False, False)
        assert _raw_flags(env) == (True, False)

        with ctx_cls(True, True, state=state):
            assert _raw_flags(env) == (True, True)
        assert _raw_flags(env) == (True, False)

    assert _raw_flags(env) == (False, False)
    assert len(env.te_distributed.activation_recompute_forward._is_first_fp8_module) == 0


def test_context_errors_leave_flags_untouched(fp8_ckpt_env, monkeypatch):
    env = fp8_ckpt_env
    ctx_cls = env.mod.activation_recompute_forward
    state_cls = env.mod.FP8RecomputeState

    with pytest.raises(RuntimeError, match="matching checkpoint forward state"):
        with ctx_cls(True, True, state=state_cls()):
            pass
    assert _raw_flags(env) == (False, False)

    monkeypatch.delattr(env.te_distributed, "fp8_activation_recompute_region")
    with pytest.raises(AttributeError, match="fp8_activation_recompute_region"):
        with ctx_cls(True, False, state=state_cls()):
            pass
    assert _raw_flags(env) == (False, False)


def test_restore_expert_input_public_and_private_api_fallback():
    root = _mindspeed_root()
    spec = importlib.util.spec_from_file_location(
        "_test_recomputed_input",
        root / "core/transformer/moe/moe_feature/overlap/recomputed_input.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _Linear:
        single_grouped_weight = True
        fp8 = False
        debug = False

        def __init__(self):
            self.received = None

        def set_recomputed_input_for_delayed_wgrad(self, tensor):
            self.received = ("public", tensor)

    class _PrivateLinear:
        single_grouped_weight = True
        fp8 = False
        debug = False

        def __init__(self):
            self.received = None

        def _set_recomputed_input_for_delayed_wgrad(self, tensor):
            self.received = ("private", tensor)

    class _NonDenseLinear:
        single_grouped_weight = False
        fp8 = False
        debug = False

    original = torch.zeros(4, 4, dtype=torch.bfloat16)
    recomputed = torch.ones(4, 4, dtype=torch.bfloat16)

    public_linear = _Linear()
    mod.restore_expert_input(public_linear, original, recomputed)
    assert public_linear.received == ("public", recomputed)

    private_linear = _PrivateLinear()
    mod.restore_expert_input(private_linear, original, recomputed)
    assert private_linear.received == ("private", recomputed)

    restored = torch.zeros(4, 4, dtype=torch.bfloat16)
    restored.untyped_storage().resize_(0)
    mod.restore_expert_input(_NonDenseLinear(), restored, recomputed)
    assert torch.equal(restored, recomputed)
