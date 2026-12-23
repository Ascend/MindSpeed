# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Check AllGather overlap requirements and the checks owned by other components."""

from argparse import ArgumentParser
from types import SimpleNamespace
import warnings

import pytest

from megatron.core.transformer.enums import CudaGraphModule
from mindspeed.features_manager.moe.moe_allgather_overlap import MoEAllGatherOverLapFeature


def _valid_args(**overrides):
    """A namespace that satisfies every check in ``validate_args``."""
    args = SimpleNamespace(
        moe_allgather_overlap_comm=True,
        moe_token_dispatcher_type='allgather',
        transformer_impl='transformer_engine',
        sequence_parallel=True,
        tensor_model_parallel_size=2,
        expert_model_parallel_size=2,
        hybrid_layer_pattern=None,
        recompute_activation_function=False,
        moe_permutation_async_comm=True,
        moe_grouped_gemm=True,
        gemm_gradient_accumulation_fusion=False,
        moe_apply_probs_on_input=False,
        add_bias_linear=False,
        cuda_graph_impl='none',
        cuda_graph_modules=None,
        n_shared_experts=None,
        moe_shared_expert_intermediate_size=None,
        moe_shared_expert_gate=False,
        moe_ffn_hidden_size=49152,
        ffn_hidden_size=49152,
        moe_npu_fast_ops=False,
        use_ascend_mc2=False,
        variable_seq_lengths=False,
    )
    args.__dict__.update(overrides)
    return args


def _feature():
    return MoEAllGatherOverLapFeature()


# --------------------------------------------------------------------------
# gating
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    'enabled,expected',
    (pytest.param(True, True, id='enabled'), pytest.param(False, False, id='disabled')),
)
def test_feature_is_parameter_controlled(enabled, expected):
    args = SimpleNamespace(moe_allgather_overlap_comm=enabled)
    assert _feature().is_need_apply(args) is expected


def test_argument_defaults_to_disabled():
    parser = ArgumentParser()
    _feature().register_args(parser)
    assert not parser.parse_args([]).moe_allgather_overlap_comm


def test_disabled_feature_skips_every_check():
    """With the flag off, a namespace missing every MoE argument must still validate."""
    _feature().validate_args(SimpleNamespace(moe_allgather_overlap_comm=False))


# --------------------------------------------------------------------------
# rejected combinations (the S-1 ~ S-8c matrix)
# --------------------------------------------------------------------------

REJECTED = (
    pytest.param(
        {'moe_token_dispatcher_type': 'alltoall'}, '--moe-token-dispatcher-type allgather', id='S-3-wrong-dispatcher'
    ),
    pytest.param(
        {'sequence_parallel': False, 'expert_model_parallel_size': 1},
        'sequence-parallel',
        id='S-2a-neither-sp-nor-ep',
    ),
    pytest.param(
        {'sequence_parallel': True, 'tensor_model_parallel_size': 1, 'expert_model_parallel_size': 1},
        'at least one of TP, expert TP or EP',
        id='S-2b-sp-only-with-tp1-ep1',
    ),
    pytest.param(
        {'moe_permutation_async_comm': False},
        'moe-permutation-async-comm',
        id='S-5-no-async-permutation',
    ),
    pytest.param({'moe_grouped_gemm': False}, 'moe-grouped-gemm', id='no-grouped-gemm'),
    pytest.param({'quick_geglu': True}, 'quick-geglu', id='quick-geglu'),
    pytest.param({'moe_tp_extend_ep': True, 'expert_tensor_parallel_size': 2}, 'moe-tp-extend-ep',
                 id='extend-ep-with-sharded-experts'),
    pytest.param({'moe_tp_extend_ep': True, 'expert_tensor_parallel_size': None}, 'moe-tp-extend-ep',
                 id='extend-ep-with-expert-tp-defaulting-to-dense-tp'),
    pytest.param({'moe_apply_probs_on_input': True}, 'moe-apply-probs-on-input', id='S-8a-probs-on-input'),
    pytest.param({'use_ascend_mc2': True}, 'incompatible', id='S-7-ascend-mc2'),
    pytest.param(
        {'moe_shared_expert_gate': True, 'moe_shared_expert_intermediate_size': 2048},
        'moe-shared-expert-gate',
        id='shared-expert-gate-with-TP',
    ),
    pytest.param(
        {'hybrid_layer_pattern': [1, 0, 1], 'recompute_activation_function': True},
        'hybrid-layer-pattern',
        id='hybrid-pattern-with-selective-recompute',
    ),
    pytest.param(
        {'sequence_parallel': False, 'tensor_model_parallel_size': 2, 'expert_model_parallel_size': 2},
        'sequence-parallel',
        id='TP-2-without-SP',
    ),
)


@pytest.mark.parametrize('overrides,needle', REJECTED)
def test_rejected_combinations(overrides, needle):
    with pytest.raises(AssertionError, match=needle):
        _feature().validate_args(_valid_args(**overrides))


def test_gmm_validates_transformer_backend():
    from mindspeed.features_manager.moe.gmm import MoEGmmFeature

    args = _valid_args(transformer_impl='local')
    _feature().validate_args(args)
    with pytest.raises(AssertionError, match='transformer_engine'):
        MoEGmmFeature().validate_args(args)


def test_megatron_validates_variable_lengths_for_allgather():
    from megatron.core.transformer.transformer_config import TransformerConfig
    from mindspeed.features_manager.pipeline_parallel.variable_seq_length import VariableSequenceLengthFeature

    args = _valid_args(variable_seq_lengths=True)
    variable_length = VariableSequenceLengthFeature()
    variable_length.pre_validate_args(args)
    args.variable_seq_lengths = False  # Megatron resets this CLI value before MindSpeed restores it.
    variable_length.post_validate_args(args)
    _feature().validate_args(args)
    with pytest.raises(ValueError, match='variable sequence length'):
        TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=2,
            moe_ffn_hidden_size=128,
            moe_token_dispatcher_type=args.moe_token_dispatcher_type,
            variable_seq_lengths=args.variable_seq_lengths,
        )


def test_grouped_experts_reject_bias_even_with_unsharded_experts():
    from mindspeed.core.transformer.moe.grouped_mlp import GroupedMLP

    args = _valid_args(add_bias_linear=True, expert_tensor_parallel_size=1)
    _feature().validate_args(args)
    with pytest.raises(ValueError, match='add_bias_linear'):
        GroupedMLP._validate_supported_config(args)


def test_legacy_shared_experts_also_require_ungated_tp():
    from mindspeed.features_manager.moe.shared_expert import MoESharedExpertsFeature

    args = _valid_args(n_shared_experts=1, moe_shared_expert_gate=True)
    MoESharedExpertsFeature().validate_args(args)
    with pytest.raises(AssertionError, match='moe-shared-expert-gate'):
        _feature().validate_args(args)


def test_extend_ep_with_unsharded_experts():
    _feature().validate_args(_valid_args(moe_tp_extend_ep=True, expert_tensor_parallel_size=1))


@pytest.mark.parametrize('backend', ['local', 'transformer_engine'])
@pytest.mark.parametrize(
    'scopes',
    [
        pytest.param('moe_router', id='router'),
        pytest.param('moe_preprocess', id='preprocess'),
        pytest.param('moe_router,moe_preprocess', id='comma-separated'),
        pytest.param([CudaGraphModule.moe_router, CudaGraphModule.moe_preprocess], id='normalized-enums'),
    ],
)
def test_staged_moe_graphs_rejected_for_both_backends(backend, scopes):
    with pytest.raises(AssertionError, match=f'staged MoE CUDA graph.*--cuda-graph-impl {backend}'):
        _feature().validate_args(_valid_args(cuda_graph_impl=backend, cuda_graph_modules=scopes))


@pytest.mark.parametrize('backend', ['local', 'transformer_engine'])
def test_disabled_overlap_does_not_restrict_shared_gate_or_partial_graphs(backend):
    _feature().validate_args(
        _valid_args(
            moe_allgather_overlap_comm=False,
            moe_shared_expert_gate=True,
            moe_shared_expert_intermediate_size=2048,
            cuda_graph_impl=backend,
            cuda_graph_modules='moe_router,moe_preprocess',
        )
    )


# --------------------------------------------------------------------------
# accepted combinations
# --------------------------------------------------------------------------

ACCEPTED = (
    pytest.param({}, id='canonical'),
    pytest.param({'moe_shared_expert_gate': True}, id='unused-gate-without-shared-experts'),
    pytest.param(
        {'tensor_model_parallel_size': 1, 'expert_tensor_parallel_size': 2,
         'expert_model_parallel_size': 1, 'sequence_parallel': False},
        id='independent-expert-TP-without-SP',
    ),
    pytest.param({'tensor_model_parallel_size': 2}, id='TP-2-with-SP'),
    pytest.param(
        {'sequence_parallel': True, 'expert_model_parallel_size': 1},
        id='EP-1-with-SP',
    ),
    pytest.param(
        {'sequence_parallel': False, 'tensor_model_parallel_size': 1, 'expert_model_parallel_size': 2},
        id='EP-2-without-SP',
    ),
    pytest.param(
        # `--cuda-graph-impl local` alone captures whole layers and never goes
        # through `intermediate_tensors`, which is what the feature cannot support.
        {'cuda_graph_impl': 'local', 'cuda_graph_modules': 'full'},
        id='whole-layer-cudagraph',
    ),
    pytest.param(
        {'cuda_graph_impl': 'local', 'cuda_graph_modules': 'attn,mlp'},
        id='non-moe-cudagraph-scopes',
    ),
    pytest.param(
        {'cuda_graph_impl': 'transformer_engine', 'cuda_graph_modules': 'attn'},
        id='TE-attention-cudagraph',
    ),
    pytest.param(
        {'cuda_graph_impl': 'none', 'cuda_graph_modules': 'moe_router,moe_preprocess'},
        id='inactive-staged-cudagraph-scopes',
    ),
    pytest.param(
        {
            'tensor_model_parallel_size': 1,
            'sequence_parallel': False,
            'moe_shared_expert_gate': True,
            'moe_shared_expert_intermediate_size': 2048,
        },
        id='shared-expert-gate-with-TP-1',
    ),
)


@pytest.mark.parametrize('overrides', ACCEPTED)
def test_accepted_combinations(overrides):
    _feature().validate_args(_valid_args(**overrides))


# --------------------------------------------------------------------------
# side effects
# --------------------------------------------------------------------------


def test_fast_ops_warning_is_emitted_exactly_once():
    """The end-to-end validation emits exactly one `moe-npu-fast-ops` warning.

    `MoENpuFastOpsFeature` disables itself (and warns) because AllGather overlap
    conflicts with it; this feature must stay silent so the user sees one warning,
    and the switch must actually be off when validation finishes.
    """
    from mindspeed.features_manager.moe.moe_npu_fast_ops import MoENpuFastOpsFeature

    args = _valid_args(moe_npu_fast_ops=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MoENpuFastOpsFeature().validate_args(args)
        _feature().validate_args(args)
    hits = [w for w in caught if "moe-npu-fast-ops" in str(w.message)]
    assert len(hits) == 1, [str(w.message) for w in hits]
    assert args.moe_npu_fast_ops is False


def test_shared_expert_size_is_converted_to_n_shared_experts():
    """`--moe-shared-expert-intermediate-size` is integer-divided by the ffn size.

    Sizes below one ffn block therefore yield ``n_shared_experts == 0`` while
    ``moe_shared_expert_intermediate_size`` stays truthy -- the mismatch that used
    to crash the first MoE layer with ``IndexError: pop from empty list``. Pin the
    derivation so a future change to it is a visible decision, not a silent one.
    """
    args = _valid_args(n_shared_experts=None, moe_shared_expert_intermediate_size=2048, moe_ffn_hidden_size=49152)
    _feature().validate_args(args)
    assert args.n_shared_experts == 2048 // 49152 == 0


def test_shared_expert_conversion_falls_back_to_ffn_hidden_size():
    args = _valid_args(
        n_shared_experts=None,
        moe_shared_expert_intermediate_size=49152,
        moe_ffn_hidden_size=None,
        ffn_hidden_size=24576,
    )
    _feature().validate_args(args)
    assert args.n_shared_experts == 2


def test_existing_n_shared_experts_is_left_alone():
    args = _valid_args(n_shared_experts=3, moe_shared_expert_intermediate_size=49152)
    _feature().validate_args(args)
    assert args.n_shared_experts == 3
