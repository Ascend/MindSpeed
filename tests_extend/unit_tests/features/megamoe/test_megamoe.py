# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

# The contracts this side has with the operator package, and with itself once someone else
# edits the code: the receive-row bound and the dispatch-output layout, the rebuilt row order,
# the pair derivation, the masked shared-expert path and the argument surface.

import ast
import contextlib
import inspect
import math
import pathlib
from types import SimpleNamespace

import pytest
import torch

from mindspeed.core.transformer.moe.moe_feature import permute
from mindspeed.core.transformer.moe.moe_feature.megamoe import dispatch_recompute as module
from mindspeed.core.transformer.moe.moe_feature.megamoe import moe_layer as layer_mod
from mindspeed.core.transformer.moe.moe_feature.megamoe import session as session_mod
from mindspeed.core.transformer.moe.moe_feature.megamoe.dispatch_recompute import (
    _DISPATCH_OUTPUT_ALIGNMENT,
    _rebuild_dispatch_buffer,
    recompute_dispatch,
)
from mindspeed.core.transformer.moe.moe_feature.megamoe.moe_layer import MegaMoeLayer
from mindspeed.features_manager.moe.moe_megamoe import MoEMegaMoeFeature

try:
    from deep_ep_experimental.megamoe import SymmBuffer, bf16_mega_moe

    HAS_OPERATOR_PACKAGE = True
except ImportError:
    # The operator package is a build product of the operator repo and is not one of this repo's
    # CI dependencies, so this module has to be importable without it. The interface we depend
    # on is pinned by the contract below instead.
    HAS_OPERATOR_PACKAGE = False
    SymmBuffer = None
    bf16_mega_moe = None


# The operator interface this side depends on: the keywords the session passes to SymmBuffer and
# the buffer fields the layer writes and the session reads.
OPERATOR_BUFFER_PARAMS = (
    "gmm1_save_type",
    "hidden",
    "intermediate_hidden",
    "max_recv_tokens",
    "mma_type",
    "need_grad",
    "num_experts",
    "num_max_tokens_per_rank",
    "num_topk",
    "save_dispatched_x",
)
OPERATOR_BUFFER_FIELDS = (
    "dispatch_rebuilder",
    "gmm1_save_type",
    "max_recv_tokens",
    "save_dispatched_x",
    "symmetric_buffer_bytes",
    "topk_idx",
    "topk_weights",
    "workspace_bytes",
    "x",
)


def _module_ast(module):
    return ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))


def _is_buffer_expr(node):
    if isinstance(node, ast.Name):
        return node.id == "buffer"
    if isinstance(node, ast.Attribute):
        return node.attr in ("buffer", "_buffer")
    return False


def _symm_buffer_keywords():
    # The keyword arguments the session passes to the operator's SymmBuffer.
    for node in ast.walk(_module_ast(session_mod)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "SymmBuffer":
            return {keyword.arg for keyword in node.keywords}
    raise AssertionError("no SymmBuffer call in session.py")


def _buffer_fields_used():
    # The buffer attributes this side sets or reads, in the session and in the layer.
    names = set()
    for source_module in (session_mod, layer_mod):
        for node in ast.walk(_module_ast(source_module)):
            if isinstance(node, ast.Attribute) and _is_buffer_expr(node.value):
                names.add(node.attr)
            elif (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "getattr"
                and node.args
                and _is_buffer_expr(node.args[0])
                and len(node.args) > 1
                and isinstance(node.args[1], ast.Constant)
            ):
                names.add(node.args[1].value)
    return names


class TestOperatorContract:
    # What we call in the operator package: the constructor keywords, the fused call and the
    # buffer fields the layer writes and the session reads.

    def test_the_operator_surface_is_what_we_call(self):
        # What we pass to the operator and what we read from its buffer is pinned by the contract
        # above, so a change on one side that the other does not know about shows up here.
        assert _symm_buffer_keywords() == set(OPERATOR_BUFFER_PARAMS)
        assert _buffer_fields_used() == set(OPERATOR_BUFFER_FIELDS)

    @pytest.mark.skipif(not HAS_OPERATOR_PACKAGE, reason="the operator package is not installed")
    def test_the_operator_package_matches_the_contract(self):
        # Where the operator package is installed, the contract is checked against the package.
        parameters = inspect.signature(SymmBuffer.__init__).parameters
        for name in OPERATOR_BUFFER_PARAMS:
            assert name in parameters, name

        source = inspect.getsource(SymmBuffer)
        for name in ("max_recv_tokens", "save_dispatched_x", "dispatch_rebuilder"):
            assert name in source, name

        assert callable(bf16_mega_moe)


class TestReceiveRowBound:
    # The bound the operator sizes its window with, and the layout the rebuild hands back.

    @staticmethod
    def session_bound(monkeypatch, m, topk, num_local_experts, ep_world, fix_router=False):
        captured = {}

        class _Session:
            def initialize(self, **kw):
                captured.update(kw)
                return SimpleNamespace(symmetric_buffer_bytes=0, workspace_bytes=0)

        monkeypatch.setattr(session_mod, "_PROCESS_SESSION", _Session())
        monkeypatch.setattr(
            session_mod,
            "get_full_args",
            lambda: SimpleNamespace(
                fix_router=fix_router,
                moe_megamoe_recompute_dispatch=True,
                moe_megamoe_gmm1_save=None,
            ),
        )
        monkeypatch.setattr(
            session_mod.parallel_state, "get_expert_model_parallel_group", lambda: "ep-group", raising=False
        )
        monkeypatch.setattr(session_mod.torch.distributed, "get_process_group_ranks", lambda _g: list(range(ep_world)))
        monkeypatch.setattr(session_mod, "log_rank_0", lambda *a, **k: None)
        monkeypatch.setenv("DEEPEP_SHMEM_ENDPOINT", "tcp://127.0.0.1:29500")

        session_mod._create_buffer_singleton(
            m, topk, 7168, 3072, num_local_experts, ep_world * num_local_experts, ep_world
        )
        return captured["max_recv_tokens"]

    @pytest.mark.parametrize("m,topk,ep_world,num_local_experts", [(4096, 6, 2, 6), (100, 7, 2, 6)])
    def test_the_bound_follows_the_operator_rule(self, monkeypatch, m, topk, ep_world, num_local_experts):
        # Generic top-k: M x EP x min(topk, experts per rank). Fix router: the pairs are routed
        # round-robin over the experts, so the EP factor drops out.
        num_global_experts = ep_world * num_local_experts

        generic = self.session_bound(monkeypatch, m, topk, num_local_experts, ep_world)
        assert generic == m * ep_world * min(topk, num_local_experts), generic

        fixed = self.session_bound(monkeypatch, m, topk, num_local_experts, ep_world, fix_router=True)
        assert fixed == num_global_experts * math.ceil(m * topk / num_global_experts), fixed
        assert fixed < generic

    @pytest.mark.parametrize("k", [256, 250])
    def test_the_rebuild_buffer_follows_the_operator_layout(self, monkeypatch, k):
        # Both segments aligned up to 512 bytes, the weight segment at the aligned token offset.
        # k=250 leaves a remainder in the token segment, k=256 does not.
        class _FakeParallelState:
            @staticmethod
            def get_expert_model_parallel_group():
                return None

            @staticmethod
            def get_expert_model_parallel_world_size():
                return 1

        m, topk, max_recv, rows = 8, 2, 400, 400
        hidden = torch.randn(m, k, dtype=torch.bfloat16)
        routing_map = torch.zeros(m, 4, dtype=torch.bool)
        routing_map[0, 0] = True
        ids = torch.zeros(m, topk, dtype=torch.int32)
        weights = torch.rand(m, topk, dtype=torch.bfloat16)
        tokens = torch.randn(rows, k, dtype=torch.bfloat16)
        carried = torch.rand(rows, dtype=torch.bfloat16)

        monkeypatch.setattr(module, "parallel_state", _FakeParallelState())
        monkeypatch.setattr(module, "recompute_dispatch", lambda *a, **kw: (tokens, carried))

        buf = _rebuild_dispatch_buffer(hidden, routing_map, ids, weights, max_recv)

        align = _DISPATCH_OUTPUT_ALIGNMENT
        tokens_bytes = math.ceil(max_recv * k * 2 / align) * align
        weights_bytes = math.ceil(max_recv * 2 / align) * align
        assert buf.numel() == tokens_bytes + weights_bytes
        # The tokens sit at offset 0 with no row padding; only the region end is aligned up.
        assert torch.equal(buf[: rows * k * 2].view(torch.bfloat16).view(rows, k), tokens)
        assert torch.equal(buf[tokens_bytes : tokens_bytes + rows * 2].view(torch.bfloat16), carried)


class TestRebuildContract:
    # The rows and weights the operator backward expects, and where the shared-expert replay
    # has to start.

    @staticmethod
    def dropless_case(M, E, topk, seed):
        generator = torch.Generator().manual_seed(seed)
        ids = torch.stack([torch.randperm(E, generator=generator)[:topk].sort().values for _ in range(M)])
        routing_map = torch.zeros(M, E, dtype=torch.bool)
        routing_map.scatter_(1, ids, True)
        hidden = torch.randn(M, 8, generator=generator)
        probs = torch.rand(M, E, generator=generator) * routing_map
        topk_ids, topk_weights = MegaMoeLayer.topk_pairs_from_routing_map(probs, routing_map, topk)
        return hidden, routing_map, probs, topk_ids, topk_weights

    @pytest.mark.parametrize("M,E,topk", [(16, 6, 2), (37, 12, 6)])
    def test_the_rebuilt_rows_follow_the_dispatcher_permute(self, M, E, topk):
        # The rebuilt rows are the ones the dispatcher own permute produces, weights included.
        hidden, routing_map, probs, topk_ids, topk_weights = self.dropless_case(M, E, topk, seed=M)
        # megatron 0.18 returns (tokens, probs, row_map, pad_offsets, counts)
        upstream = permute(hidden, routing_map, probs, num_out_tokens=M * topk)

        got_rows, got_weights = recompute_dispatch(
            hidden,
            routing_map,
            num_local_experts=E,  # ep_world == 1: every expert is local
            topk_weights_flat=topk_weights.reshape(-1),
            topk_ids=topk_ids,
        )

        assert got_rows.shape == (M * topk, hidden.shape[1])
        assert got_weights.numel() == M * topk
        assert torch.equal(got_rows, upstream[0]), (M, E, topk)
        assert torch.equal(got_weights, upstream[1].to(got_weights.dtype)), (M, E, topk)

    def test_the_pairs_match_the_sparse_selection(self):
        # The pairs are the sparse selection read row by row, in the dtypes the operator wants.
        M, E, topk = 16, 6, 2
        _hidden, routing_map, probs, _ids, _weights = self.dropless_case(M, E, topk, seed=M)
        nz = routing_map.nonzero(as_tuple=False)
        want_ids = nz[:, 1].view(M, topk).to(torch.int32).contiguous()
        want_weights = probs[routing_map].view(M, topk).to(torch.bfloat16).contiguous()

        got_ids, got_weights = MegaMoeLayer.topk_pairs_from_routing_map(probs, routing_map, topk)
        assert torch.equal(got_ids, want_ids)
        assert torch.equal(got_weights, want_weights)
        assert got_ids.dtype == torch.int32 and got_weights.dtype == torch.bfloat16
        assert got_ids.shape == (M, topk) and got_ids.is_contiguous() and got_weights.is_contiguous()

    def test_the_replay_hook_runs_between_post_and_wait(self, monkeypatch):
        # Only one order is correct: both legs posted -> the hook fires -> both handles closed.
        ep_world, e_local, topk, m = 2, 2, 2, 6
        dest = 1
        sources, all_counts, staged = self.ep_sources(ep_world, e_local, topk, m)
        log = []
        transport = self.patch_ep_branch(monkeypatch, sources, all_counts, staged, dest, ep_world, e_local, log)

        def hook():
            log.append(("hook", "shared"))

        rows, weights = recompute_dispatch(
            sources[dest]["hidden"],
            sources[dest]["routing_map"],
            num_local_experts=e_local,
            topk_ids=sources[dest]["topk_ids"],
            ep_group=object(),
            topk_weights_flat=sources[dest]["weights"],
            on_a2a_issued=hook,
        )

        assert [kind for kind, _ in log] == ["post", "post", "hook", "wait", "wait"], log
        assert [handle.waits for handle in transport.handles] == [1, 1], "a posted leg was left un-awaited"
        assert rows.size(0) > 0 and weights.numel() == rows.size(0)

    @staticmethod
    def ep_sources(ep_world, e_local, topk, m):
        # Each source rank inputs plus the two payloads it puts on the wire.
        sources = []
        for rank in range(ep_world):
            hidden, routing_map, probs, topk_ids, topk_weights = TestRebuildContract.dropless_case(
                m, e_local * ep_world, topk, seed=200 + rank
            )
            sources.append(
                dict(
                    hidden=hidden,
                    routing_map=routing_map,
                    probs=probs,
                    topk_ids=topk_ids,
                    permuted=permute(hidden, routing_map, num_out_tokens=m * topk)[0],
                    weights=topk_weights.reshape(-1),
                )
            )
        all_counts = torch.cat([source["routing_map"].sum(dim=0).long() for source in sources])

        def expert_major_pairs(src):
            # The sender on-wire pairing order: its own expert-major order.
            nz = src["routing_map"].nonzero(as_tuple=False)
            order = torch.argsort(nz[:, 1], stable=True)
            return src["probs"][nz[:, 0], nz[:, 1]][order].to(torch.bfloat16)

        staged = {
            "rows": [source["permuted"] for source in sources],
            "weights": [expert_major_pairs(source) for source in sources],
        }
        return sources, all_counts, staged

    @staticmethod
    def patch_ep_branch(monkeypatch, sources, all_counts, staged, dest, ep_world, e_local, log):
        # Replace only the distributed primitives: the group queries, the counts allgather, the a2a.
        transport = TestRebuildContract._FakeEpTransport(sources, staged, dest, e_local, log)

        def fake_async_all_gather(input_, group=None, output_split_sizes=None, event=None, stream=None, **kw):
            return input_, all_counts, SimpleNamespace(wait=lambda: None)

        monkeypatch.setattr(
            module,
            "dist",
            SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                get_world_size=lambda _group=None: ep_world,
                get_rank=lambda _group=None: dest,
            ),
        )
        monkeypatch.setattr(module, "async_all_gather", fake_async_all_gather)
        monkeypatch.setattr(module, "async_all_to_all", transport.post)
        return transport

    class _FakeHandle:
        # The handle async_all_to_all returns: it only logs its wait into the shared sequence.

        def __init__(self, log, key):
            self.log = log
            self.key = key
            self.waits = 0

        def wait(self):
            self.waits += 1
            self.log.append(("wait", self.key))

    class _FakeEpTransport:
        # An ep_world-wide EP link staged inside one process, with the async_all_to_all interface.

        def __init__(self, sources, staged, dest, e_local, log):
            self.sources = sources
            self.staged = staged
            self.dest = dest
            self.e_local = e_local
            self.log = log
            self.handles = []

        def post(self, input_, output_split_sizes, input_split_sizes, group, event=None, stream=None):
            # event must stay None: a non-None event spins up a separate COMM_STREAM and one
            # communicator per EP group, which has nothing to do with the wait window.
            assert event is None, "the posted a2a must stay on the current stream"
            # the module posts token rows first, then packed weights; the payload rank tells them apart
            key = "rows" if input_.dim() == 2 else "weights"
            assert input_.size(0) == sum(input_split_sizes), "this rank outgoing split is wrong"
            lo, hi = self.dest * self.e_local, (self.dest + 1) * self.e_local
            blocks = []
            for src in range(len(self.sources)):
                counts_src = self.sources[src]["routing_map"].sum(dim=0).long().tolist()
                start, take = sum(counts_src[:lo]), sum(counts_src[lo:hi])
                assert take == output_split_sizes[src], (src, take, output_split_sizes[src])
                blocks.append(self.staged[key][src][start : start + take])
            self.log.append(("post", key))
            handle = TestRebuildContract._FakeHandle(self.log, key)
            self.handles.append(handle)
            return input_, torch.cat(blocks, dim=0), handle


class TestSharedExpertPath:
    # The masked forward goes through the repo checkpoint, and the replay has to reach the
    # parameters, so the shared-expert gradients are not silently dropped.

    def test_the_replay_populates_param_grads_and_fires_their_hooks(self, monkeypatch):
        import megatron.core.tensor_parallel.random as mg_random

        monkeypatch.setattr(torch, "npu", _npu_stub(), raising=False)
        monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None, raising=False)
        monkeypatch.setattr(mg_random, "checkpoint", lambda fn, flag, x: fn(x))

        shared = _RecordingSharedExpert(8, 16)
        params = list(shared.parameters())
        ready = []
        torch.autograd.graph.register_multi_grad_hook(params, lambda ps: ready.append(len(ps)))

        x = torch.randn(4, 8, requires_grad=True)
        out, holder = MegaMoeLayer._build_shared_subgraph(shared, x, _StubStream())
        MegaMoeLayer._arm_shared_replay(holder, torch.ones_like(out))
        MegaMoeLayer._launch_shared_replay(holder)

        for name, param in shared.named_parameters():
            assert param.grad is not None and float(param.grad.abs().sum()) > 0.0, name
        assert ready == [len(params)], "AccumulateGrad hooks did not fire for every shared parameter"
        assert MegaMoeLayer._take_shared_dx(holder) is not None, "the replay must leave an input gradient on the leaf"


class TestFeatureArguments:
    # The switches exist and the structural conflicts are refused.

    @staticmethod
    def megamoe_args(**over):
        # A ds4-shaped args namespace that passes validate_args, with overrides on top.
        args = SimpleNamespace(
            moe_megamoe=True,
            moe_megamoe_recompute_dispatch=False,
            moe_megamoe_gmm1_save=None,
            moe_token_dispatcher_type="alltoall",
            expert_tensor_parallel_size=1,
            tensor_model_parallel_size=1,
            sequence_parallel=False,
            expert_model_parallel_size=2,
            moe_expert_capacity_factor=None,
            hidden_size=7168,
            moe_ffn_hidden_size=2048,
            ffn_hidden_size=2048,
            num_experts=12,
            moe_router_topk=6,
            moe_zero_memory="disable",
            moe_shared_expert_overlap=False,
            moe_shared_expert_gate=False,
            moe_layer_recompute=False,
            recompute_granularity=None,
            recompute_modules=None,
            moe_latent_size=None,
            moe_mlp_glu_interleave_size=None,
            glu_linear_offset=0.0,
            activation_func_clamp_value=None,
            transformer_impl="transformer_engine",
        )
        for key, value in over.items():
            setattr(args, key, value)
        return args

    def test_the_switches_require_the_main_flag(self):
        # The two switches are read only by the layer --moe-megamoe installs: alone they do nothing.
        MoEMegaMoeFeature().validate_args(self.megamoe_args())
        with pytest.raises(AssertionError, match="only support with `--moe-megamoe`"):
            MoEMegaMoeFeature().validate_args(self.megamoe_args(moe_megamoe=False, moe_megamoe_recompute_dispatch=True))
        with pytest.raises(AssertionError, match="only support with `--moe-megamoe`"):
            MoEMegaMoeFeature().validate_args(self.megamoe_args(moe_megamoe=False, moe_megamoe_gmm1_save="none"))

    def test_the_patch_conflicts_are_refused(self):
        # These features patch the MoE layer as well, so the run cannot start at all.
        for name in (
            "use_ascend_mc2",
            "moe_alltoall_overlap_comm",
            "moe_allgather_overlap_comm",
            "moe_fb_overlap",
            "moe_tp_extend_ep",
            "moe_alltoall_mc2",
            "delay_wgrad_compute",
            "moe_latent_size",
        ):
            with pytest.raises(AssertionError):
                MoEMegaMoeFeature().validate_args(self.megamoe_args(**{name: True}))

    def test_the_bypassed_switches_only_warn(self):
        # These switches are read inside the MoE layer, which this feature replaces: the run
        # works, but the switch has no effect, so it is reported instead of refused.
        for name in (
            "moe_grouped_gemm",
            "moe_permutation_async_comm",
            "moe_shared_expert_overlap",
            "overlap_dispatch_backward_with_experts_wgrad",
            "moe_single_grouped_weight",
            "moe_single_grouped_bias",
            "moe_mlp_glu_interleave_size",
            "glu_linear_offset",
            "activation_func_clamp_value",
        ):
            with pytest.warns(UserWarning, match=f"`--{name.replace('_', '-')}` has no effect"):
                MoEMegaMoeFeature().validate_args(self.megamoe_args(**{name: True}))

    def test_tensor_parallelism_is_refused(self):
        # The fused operator drives the dispatch over SHMEM; with TP>1 it fails on device.
        with pytest.raises(AssertionError, match="only support with `--tensor-model-parallel-size 1`"):
            MoEMegaMoeFeature().validate_args(self.megamoe_args(tensor_model_parallel_size=2))

    def test_the_inference_optimized_implementation_is_refused(self):
        # transformer_impl picks the model implementation; the inference stack brings its own MoE.
        for impl in ("transformer_engine", "local"):
            MoEMegaMoeFeature().validate_args(self.megamoe_args(transformer_impl=impl))
        with pytest.raises(AssertionError, match="inference_optimized"):
            MoEMegaMoeFeature().validate_args(self.megamoe_args(transformer_impl="inference_optimized"))

    def test_a_gated_shared_expert_is_accepted_with_the_rebuild_mode(self):
        # The masked path replays the shared-expert module itself, so the gate applies there too.
        MoEMegaMoeFeature().validate_args(
            self.megamoe_args(moe_megamoe_recompute_dispatch=True, moe_shared_expert_gate=True)
        )


class _RecordingSharedExpert(torch.nn.Module):
    # Whatever the spec builds, shrunk to what masking depends on: gradient-carrying linears.

    def __init__(self, hidden, ffn, gate=False):
        super().__init__()
        self.linear_fc1 = torch.nn.Linear(hidden, 2 * ffn, bias=False)
        self.linear_fc2 = torch.nn.Linear(ffn, hidden, bias=False)
        self.use_shared_expert_gate = gate
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        gate_out, up = torch.chunk(self.linear_fc1(x), 2, dim=-1)
        return self.linear_fc2(torch.nn.functional.silu(gate_out) * up)


class _StubStream:
    def wait_stream(self, other):
        pass

    def wait_event(self, event):
        pass


class _StubEvent:
    def record(self, stream=None):
        pass


def _npu_stub():
    # Device-free stand-in for the masking side stream.
    return SimpleNamespace(
        Stream=_StubStream,
        Event=_StubEvent,
        current_stream=_StubStream,
        stream=lambda s: contextlib.nullcontext(),
    )
