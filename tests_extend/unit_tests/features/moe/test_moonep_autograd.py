# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU Autograd behavior; native GMM/PUSH/GR below are explicit test oracles.

The real Dispatch/Combine/Experts, manager, plan and _VirtualExperts run here.
The tiny identity-routing Buffer and DDP-rule fixture are not native/collective
or real Core DDP evidence. These tests do not import or call the device backend;
optional backend modules may already be loaded by other tests in the process.
Distributed initialization and NPU execution are outside this CPU fixture.
"""

from collections import deque
from contextlib import contextmanager, nullcontext
import gc
import importlib.util
from itertools import count
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import weakref

import pytest
import torch
import torch.nn.functional as F
import mindspeed.ops as ops

from mindspeed.core.transformer.moe.moonep import moonep_executor as executor
from mindspeed.core.transformer.moe.moonep import moonep_runtime as runtime
from mindspeed.core.transformer.moe.moonep import virtual_expert_load_balancer as ve


_LIBRARY_IDS = count()


def _load_real_gmm_wrappers(monkeypatch, tmp_path):
    """Execute the MoonEP wrappers with an inert builder and CPU oracles."""
    native = SimpleNamespace(npu_gmm_v5_out=_grouped_oracle,
                             npu_grouped_matmul_add_fp32_out=_producer_oracle)

    class Builder:
        def load(self):
            return native

    builder = ModuleType('mindspeed.op_builder.moonep_gmm_builder')
    builder.MoonEPGMMOpBuilder = Builder
    monkeypatch.setitem(sys.modules, builder.__name__, builder)
    path = Path(ops.__file__).resolve().with_name('moonep_gmm.py')
    spec = importlib.util.spec_from_file_location('mindspeed.ops.moonep_gmm', path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setattr(ops, 'moonep_gmm', module, raising=False)
    spec.loader.exec_module(module)
    selected = tmp_path/'libopapi.so'
    selected.write_bytes(b'CPU oracle path-validation placeholder; never loaded')
    monkeypatch.setenv('MINDSPEED_MOONEP_OPAPI', str(selected))
    monkeypatch.setenv('MINDSPEED_MOONEP_OPAPI_DEPENDENCIES', '')
    assert Path(module.npu_gmm_v5_out.__code__.co_filename).resolve() == path
    return module


def _grouped_oracle(x, refs, out, counts):
    """Per-group CPU matmul is an oracle, never the production grouped call."""
    runtime._GMM_BACKEND.calls += 1
    assert all(value.device.type == 'cpu' for value in (x, out, counts, *refs))
    assert not any(value.requires_grad for value in (x, out, counts, *refs))
    begin = 0
    with torch.no_grad():
        for count, weight in zip(counts.tolist(), refs):
            end = begin + count
            out[begin:end].copy_(x[begin:end] @ weight)
            begin = end
    assert begin == len(x)
    return out


def _producer_oracle(dy, x, scratch, prefix):
    """Emulate one independent FP32 full-G native producer, not publication."""
    runtime._GMM_BACKEND.calls += 1
    assert all(value.device.type == 'cpu' for value in (dy, x, scratch, prefix))
    assert dy.dtype == x.dtype == torch.bfloat16
    assert not any(value.requires_grad for value in (dy, x, scratch, prefix))
    assert scratch.dtype == torch.float32 and not torch.count_nonzero(scratch)
    assert scratch.untyped_storage()._cdata not in (
        dy.untyped_storage()._cdata, x.untyped_storage()._cdata)
    begin = 0
    with torch.no_grad():
        for index, end in enumerate(prefix.tolist()):
            scratch[index].add_(dy[begin:end].float().t() @ x[begin:end].float())
            begin = end
    return scratch


class _BufferOracle:
    """One-rank identity routing with two groups; slot is a self contribution.

    This deliberately exercises a nonzero slot and additive GR, not remote RMA.
    Only the fixed PR20 public methods used by the real VE are exposed.
    """

    def __init__(self):
        self.events = []
        self._ctx = dict(group=object(), hidden_buf_local=torch.empty(4, 2, dtype=torch.bfloat16),
                         S=4, H=2, K=1, E=2, B=1, NvS=4)
        self.error = None

    def dispatch(self, hidden, *, plan=None, route_weights_sk=None, **kwargs):
        assert kwargs["zero_copy"] is runtime.strict_zero_copy_enabled()
        if plan is None:
            cu = torch.tensor([2, 2, 4], dtype=torch.int32)
            plan = SimpleNamespace(
                dst=torch.arange(4, dtype=torch.int32),
                experts_to_copy=torch.tensor([[0], [-1]], dtype=torch.int32),
                zero_fill_ranges=torch.zeros(3, 2, dtype=torch.int32),
                remote_stats=torch.zeros(2, dtype=torch.int32),
                dup_groups=torch.zeros(4, 3, dtype=torch.int32),
                dup_loffs=torch.zeros(4, dtype=torch.int32),
                dup_counts=torch.zeros(2, dtype=torch.int32),
                N=4, R=2, E=2, B=1, NvS=4, K=1)
        else:
            cu = None
        self.events.append(("dispatch", id(plan)))
        probs = None if route_weights_sk is None else route_weights_sk.detach().reshape(4).clone()
        return hidden.detach().clone(), probs, cu, plan

    def combine(self, *, plan, hidden_nvsh, route_weights_nvs=None, **kwargs):
        assert kwargs["zero_copy"] is runtime.strict_zero_copy_enabled()
        self.events.append(("combine", id(plan)))
        probs = None if route_weights_nvs is None else route_weights_nvs.reshape(4, 1).clone()
        return hidden_nvsh.clone(), probs, None

    def prepare_expert_binding(self, refs, source):
        signatures = tuple(ve.tensor_identity(t, version=False) for t in refs)
        def validate(actual):
            if tuple(ve.tensor_identity(t, version=False) for t in actual) != signatures:
                raise ValueError("prepared storage was rebound or its layout changed")
        return SimpleNamespace(expert_tensors=tuple(refs), comm_buffer=source,
            comm_buffer_source=source,
            expert_ptrs=torch.tensor([t.data_ptr() for t in refs], dtype=torch.int64),
            validate_expert_tensors=validate)

    def prefetch_weight_from_ptrs(self, plan, binding, async_finish=False):
        assert async_finish is False
        with torch.no_grad():
            binding.comm_buffer[0].copy_(binding.expert_tensors[0])
        self.events.append(("push", tuple(binding.expert_tensors[0].shape)))

    def reduce_grad_to_ptrs(self, plan, binding, async_finish=False):
        assert async_finish is False
        self.events.append(("gr", tuple(binding.expert_tensors[0].shape)))
        if self.error is not None:
            raise self.error
        with torch.no_grad():
            binding.expert_tensors[0].add_(binding.comm_buffer[0])


class _RoutedBufferOracle(_BufferOracle):
    """CPU route permutation with three natives and three self-borrow slots.

    Slots deliberately map to owners [2, 0, 1], not their slot indices. This
    checks framework publication/reduction, without claiming remote EP coverage.
    """

    slot_owners = (2, 0, 1)
    native_limits = (1, 2, 0)

    def __init__(self):
        super().__init__()
        self._ctx.update(S=5, K=2, E=6, B=3, NvS=10,
                         hidden_buf_local=torch.empty(10, 2, dtype=torch.bfloat16),
                         weights_buf_local=torch.empty(10, dtype=torch.int32))

    def dispatch(self, hidden, *, plan=None, route_weights_sk=None,
                 topk_experts_sk=None, **kwargs):
        assert kwargs['zero_copy'] is runtime.strict_zero_copy_enabled()
        if plan is None:
            assert topk_experts_sk.shape == route_weights_sk.shape == (5, 2)
            # Bucket token/choice pairs by physical expert; do not assume the
            # caller already supplied expert-major rows or ascending IDs.
            buckets = [[] for _ in range(6)]
            seen = [0, 0, 0]
            for token, choices in enumerate(topk_experts_sk.tolist()):
                for column, owner in enumerate(choices):
                    assert 0 <= owner < 3
                    group = owner if seen[owner] < self.native_limits[owner] else 3 + self.slot_owners.index(owner)
                    buckets[group].append((token, column))
                    seen[owner] += 1
            pairs = [pair for bucket in buckets for pair in bucket]
            rows, columns = zip(*pairs)
            counts = [len(bucket) for bucket in buckets]
            global_counts = counts[:3] + [0, 0, 0] + counts[3:]
            plan = SimpleNamespace(rows=torch.tensor(rows, dtype=torch.int64),
                columns=torch.tensor(columns, dtype=torch.int64),
                cu=torch.tensor(global_counts, dtype=torch.int32).cumsum(0, dtype=torch.int32))
            cu = plan.cu
        else:
            cu = None
        self.events.append(('dispatch', id(plan)))
        data = hidden.detach().index_select(0, plan.rows)
        probs = None if route_weights_sk is None else route_weights_sk.detach()[plan.rows, plan.columns].clone()
        if kwargs['zero_copy']:
            self._ctx['hidden_buf_local'].copy_(data)
            data = self._ctx['hidden_buf_local']
        return data, probs, cu, plan

    def combine(self, *, plan, hidden_nvsh, route_weights_nvs=None, **kwargs):
        assert kwargs['zero_copy'] is runtime.strict_zero_copy_enabled()
        if kwargs['zero_copy']:
            assert hidden_nvsh.data_ptr() == self._ctx['hidden_buf_local'].data_ptr()
        self.events.append(('combine', id(plan)))
        output = hidden_nvsh.new_zeros(5, 2)
        output.index_add_(0, plan.rows, hidden_nvsh)
        probs = None
        if route_weights_nvs is not None:
            probs = route_weights_nvs.new_zeros(5, 2)
            probs[plan.rows, plan.columns] = route_weights_nvs
        return output, probs, None

    def prefetch_weight_from_ptrs(self, plan, binding, async_finish=False):
        assert async_finish is False
        binding.validate_expert_tensors(binding.expert_tensors)
        with torch.no_grad():
            for slot, owner in enumerate(self.slot_owners):
                binding.comm_buffer[slot].copy_(binding.expert_tensors[owner])
        self.events.append(('push', tuple(binding.expert_tensors[0].shape)))

    def reduce_grad_to_ptrs(self, plan, binding, async_finish=False):
        assert async_finish is False
        binding.validate_expert_tensors(binding.expert_tensors)
        with torch.no_grad():
            for slot, owner in enumerate(self.slot_owners):
                binding.expert_tensors[owner].add_(binding.comm_buffer[slot])
        self.events.append(('gr', tuple(binding.expert_tensors[0].shape)))


class _DDPRuleFixture:
    """Core-style accumulator rule, not actual DDP/communication evidence.

    Models grad_added_to_main_grad/zero_out and last-microbatch readiness.
    Real CPU AccumulateGrad invokes these hooks; no hand-written dummy dispatch.
    """

    def __init__(self, parameters, *, zero_out, overlap):
        self.sync = True
        self.seen = []
        self.ready = []
        self.handles = []
        for parameter in parameters:
            parameter.zero_out_wgrad = zero_out
            parameter.grad_added_to_main_grad = False
            def hook(value, overlap=overlap):
                if overlap:
                    assert value.grad is not None
                assert value.grad_added_to_main_grad
                self.seen.append((id(value), value.grad.detach().clone()))
                if not value.grad_added_to_main_grad or value.zero_out_wgrad:
                    value.main_grad.add_(value.grad.float())
                value.grad = None
                if overlap and self.sync:
                    self.ready.append(id(value))
            self.handles.append(parameter.register_post_accumulate_grad_hook(hook))

    @contextmanager
    def no_sync(self):
        previous, self.sync = self.sync, False
        try:
            yield
        finally:
            self.sync = previous


class _SubmissionOracle:
    """Model ordered Host submissions and independently completed device events."""
    def __init__(self):
        self.failed = False
        self.calls = self.flushes = self.waits = 0
        self.completions = []
        self.record_error = None
        self.query_error = None
        self.on_record = lambda: None
        self.stream = SimpleNamespace(synchronize=self.synchronize)

    def synchronize(self):
        self.waits += 1
        for event in self.completions:
            if event.recorded:
                event.ready = True

    def moonep_standard_stream_handle(self, drain):
        assert not self.failed
        self.flushes += int(drain)
        return 17

    def event(self):
        event = SimpleNamespace(ready=False, recorded=False)

        def record(stream):
            assert stream is self.stream and not event.recorded
            if self.record_error is not None:
                raise self.record_error
            self.on_record()
            event.recorded = True

        def query():
            assert event.recorded
            if self.query_error is not None:
                raise self.query_error
            return event.ready

        event.record = record
        event.query = query
        self.completions.append(event)
        return event

    def moonep_standard_abort_submissions(self):
        self.failed = True

    def moonep_standard_take_workspace_tensors(self):
        return ()


@pytest.fixture
def chain(monkeypatch, tmp_path):
    # Scope factory defaults even when another test changed the default device.
    with torch.device('cpu'):
        yield _make_chain(monkeypatch, tmp_path)


def _make_chain(monkeypatch, tmp_path, *, buffer=None, local_experts=1, topk=1):
    _load_real_gmm_wrappers(monkeypatch, tmp_path)
    monkeypatch.setattr(executor, "_AUTOGRAD_TYPES", None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    buffer = _BufferOracle() if buffer is None else buffer
    backend = _SubmissionOracle()
    buffer._ctx.update(_mindspeed_stream=17, device=0)
    monkeypatch.setattr(runtime, '_GMM_BACKEND', backend)
    monkeypatch.setattr(torch, 'npu', SimpleNamespace(current_stream=lambda: backend.stream,
        current_device=lambda: 0, Event=backend.event), raising=False)
    monkeypatch.setattr(buffer, 'barrier_on_stream', lambda stream: None, raising=False)
    monkeypatch.setattr(runtime, '_DEFER_EXPERTS_BACKWARD', True)
    monkeypatch.setattr(runtime, '_PENDING_COMPLETIONS', deque())
    monkeypatch.setattr(runtime, "_BUFFER", buffer)
    monkeypatch.setattr(runtime, "_FATAL_ERROR", None)
    monkeypatch.setattr(runtime, "_QUARANTINE", [])
    monkeypatch.setattr(runtime, "_MANAGERS", [])
    monkeypatch.setattr(runtime, "_STRICT_ZERO_COPY", False)
    for name in ("_COPY_LEDGER", "_METADATA_COPY_LEDGER", "_SAVED_ACTIVATION_COPY_LEDGER"):
        monkeypatch.setattr(runtime, name, {
            key: dict(calls=0, bytes=0) for key in getattr(runtime, name)
        })
    model = torch.nn.Module()
    model.activation_func = F.silu
    for name, values in (
        ("linear_fc1", [[.25, -.5], [.75, .125], [-.25, .5], [.5, .25]]),
        ("linear_fc2", [[.5, -.25], [.125, .75]])):
        linear = torch.nn.Module()
        for index in range(local_experts):
            weight = torch.nn.Parameter(torch.tensor(values, dtype=torch.bfloat16) + index * .125)
            weight.main_grad = torch.full_like(weight, .375 + index * .125, dtype=torch.float32)
            linear.register_parameter(f'weight{index}', weight)
        model.add_module(name, linear)
    manager = ve.VirtualExpertLoadBalancer(group=buffer._ctx['group'], num_local_experts=local_experts,
        num_experts=2 * local_experts, config=SimpleNamespace(moe_router_topk=topk))
    manager.bind_experts(model)
    for attribute, dtype in (("_weight_sources", torch.bfloat16), ("_grad_sources", torch.float32)):
        sources = {}
        for projection, shape in zip(("fc1", "fc2"), manager.virtual_experts.projection_shapes):
            tensor = torch.zeros((local_experts, *shape), dtype=dtype)
            tensor._vmm_allocation = SimpleNamespace(_destroyed=False)
            sources[projection] = tensor
        monkeypatch.setattr(ve._VirtualExperts, attribute, sources)
        monkeypatch.setattr(ve._VirtualExperts, attribute.replace("sources", "slots"), sources)
    elements = 2 * local_experts * max(a * b for a, b in manager.virtual_experts.projection_shapes)
    monkeypatch.setattr(ve._VirtualExperts, "_scratch", torch.empty(elements, dtype=torch.float32))
    monkeypatch.setattr(ve._VirtualExperts, '_view_owners', weakref.WeakSet())
    monkeypatch.setattr(ve._VirtualExperts, "active_exact_plan_count", 0)
    manager.virtual_experts.prepare_bindings(buffer)
    wrapper = executor.moonep_grouped_mlp_forward_wrapper(lambda *args: pytest.fail("fallback"))
    def run(x, p, routing=None):
        # Real compact-metadata and manager path; no fake Autograd shell.
        if routing is None:
            routing = torch.zeros(buffer._ctx['S'], topk, dtype=torch.int32)
        manager.setup_metadata(routing, p)
        dispatched = manager.dispatch(x)
        result, _ = wrapper(model, dispatched, manager.tokens_per_expert, manager.dispatched_probs)
        output = manager.combine(result)
        return manager.finalize_output(output)
    return SimpleNamespace(model=model, manager=manager, buffer=buffer, backend=backend, run=run,
        parameters=manager.virtual_experts.source_parameters)


def _inputs(x_grad=True, p_grad=True, scale=1):
    x = (torch.tensor([[.25, -.5], [.75, .125], [-.25, .5], [.5, .25]],
                      dtype=torch.bfloat16) * scale).requires_grad_(x_grad)
    p = torch.tensor([[.7], [.9], [.35], [.6]], dtype=torch.float32, requires_grad=p_grad)
    dy = torch.tensor([[.25, -.125], [.5, .25], [-.25, .5], [.125, -.5]], dtype=torch.bfloat16)
    return x, p, dy


def _reference(x, p, dy, parameters):
    """Independent stage-rounded CPU mathematical reference for the two groups."""
    w1, w2 = (weight.detach() for weight in parameters)
    z = (x.detach() @ w1.t()).requires_grad_(True)
    gate, linear = z.chunk(2, dim=-1)
    a = F.silu(gate) * linear
    weighted = (a.detach().float() * p.detach()).to(torch.bfloat16)
    y = weighted @ w2.t()
    u = dy @ w2
    dz, = torch.autograd.grad(a, z, (u.float() * p.detach()).to(torch.bfloat16))
    return dict(y=y, dx=dz @ w1, dp=(u.float()*a.detach().float()).sum(-1).view(4, 1),
        dw=(dz.float().t() @ x.detach().float(), dy.float().t() @ weighted.float()))


def independent(tensor):
    header=torch.empty(0,dtype=tensor.dtype).set_(tensor.untyped_storage(),tensor.storage_offset(),tuple(tensor.shape),tuple(tensor.stride()))
    assert header._base is None and header.data_ptr()==tensor.data_ptr()
    assert header is not tensor
    return header


def _strict_chain(chain,monkeypatch,view_bank):
    b=chain.buffer;backing=torch.empty(4,2,dtype=torch.bfloat16)
    b._ctx['hidden_buf_local']=backing[:] if view_bank else backing
    b._ctx['weights_buf_local']=torch.empty(4,dtype=torch.int32)
    b._ctx['NvS']=4
    original=b.dispatch;seen=[]
    def dispatch(hidden,**kwargs):
        assert kwargs.get('zero_copy') is True
        data,probs,cu,plan=original(hidden,**kwargs)
        with torch.no_grad():b._ctx['hidden_buf_local'].copy_(data)
        return b._ctx['hidden_buf_local'],probs,cu,plan
    def combine(*,plan,hidden_nvsh,route_weights_nvs=None,**kwargs):
        assert kwargs.get('zero_copy') is True
        assert hidden_nvsh.data_ptr()==b._ctx['hidden_buf_local'].data_ptr()
        b.events.append(('combine',id(plan)))
        return hidden_nvsh.detach().clone(),None if route_weights_nvs is None else route_weights_nvs.reshape(4,1).clone(),None
    monkeypatch.setattr(b,'dispatch',dispatch);monkeypatch.setattr(b,'combine',combine)
    def from_pointer(tensor):
        alias=independent(tensor);seen.append(alias);return alias
    monkeypatch.setattr(runtime,'_activation_tensor_from_pointer',from_pointer)
    monkeypatch.setattr(runtime,'_STRICT_ZERO_COPY',True)
    return SimpleNamespace(**vars(chain),headers=seen,provider_bank=b._ctx['hidden_buf_local'],copy_before=runtime.copy_ledger())


@pytest.mark.parametrize('mode', ['copy','root','view'])
@pytest.mark.parametrize('xg,pg', [(False,False),(False,True),(True,False),(True,True)])
@pytest.mark.parametrize('zero_out,overlap', [(False,False),(True,True)])
def test_forward_backward_and_microbatch_accumulation(chain,monkeypatch,mode,xg,pg,zero_out,overlap):
    c=chain if mode=='copy' else _strict_chain(chain,monkeypatch,mode=='view')
    monkeypatch.setattr(runtime, '_DEFER_EXPERTS_BACKWARD', not overlap)
    ddp=_DDPRuleFixture(c.parameters,zero_out=zero_out,overlap=overlap)
    expected=[p.main_grad.clone() for p in c.parameters]
    for microbatch in range(2):
        x,p,dy=_inputs(xg,pg,scale=microbatch+1)
        reference=_reference(x,p,dy,c.parameters)
        with ddp.no_sync() if microbatch==0 else nullcontext():
            output=c.run(x,p)
            plan=output.grad_fn.callback_args[0]
            assert plan.saved_input is not None
            if mode!='copy':assert plan.saved_input.data_ptr()!=c.buffer._ctx['hidden_buf_local'].data_ptr()
            output.backward(dy)
        torch.testing.assert_close(output,reference['y'],rtol=0,atol=0)
        if xg:torch.testing.assert_close(x.grad,reference['dx'],rtol=0,atol=0)
        if pg:torch.testing.assert_close(p.grad,reference['dp'],rtol=0,atol=0)
        expected=[old+dw for old,dw in zip(expected,reference['dw'])]
        assert plan.retired and plan.saved_input is None
        assert c.backend.waits == int(overlap) * (microbatch + 1)
        assert len(c.backend.completions) == 2 * (microbatch + 1)
    for parameter,value in zip(c.parameters,expected):
        torch.testing.assert_close(parameter.main_grad,value,rtol=0,atol=1e-7)
        assert parameter.grad is None
    assert len(ddp.ready)==(len(c.parameters) if overlap else 0)
    assert ve._VirtualExperts.active_exact_plan_count==0


@pytest.mark.parametrize("dispatch_backward", [False, True])
@pytest.mark.parametrize("zero_copy", [False, True])
def test_backward_retires_expert_activations_before_the_final_event(chain, monkeypatch, dispatch_backward, zero_copy):
    if zero_copy:
        chain = _strict_chain(chain, monkeypatch, view_bank=False)
    x, p, dy = _inputs(dispatch_backward, dispatch_backward)
    output = chain.run(x, p)
    plan = output.grad_fn.callback_args[0]
    combine_backward = output.grad_fn.next_functions[0][0]
    experts_backward = combine_backward.next_functions[0][0]
    saved_activations = tuple(weakref.ref(value) for value in experts_backward.saved_tensors[:5])
    assert saved_activations[0]() is plan.saved_input
    last_operations = []
    combine = chain.buffer.combine

    def check_backward_combine(**kwargs):
        assert plan.saved_input is None and not plan.retired
        return combine(**kwargs)

    def check_event():
        assert plan.saved_input is None
        last_operations.append(chain.buffer.events[-1][0])

    monkeypatch.setattr(chain.buffer, 'combine', check_backward_combine)
    workspace = torch.empty(8, dtype=torch.uint8)
    monkeypatch.setattr(chain.backend, 'moonep_standard_take_workspace_tensors', lambda: (workspace,))
    chain.backend.on_record = check_event
    output.backward(dy)
    assert last_operations == ['combine' if dispatch_backward else 'gr']
    assert plan.retired and plan.saved_input is None and plan.backward_resources is None
    assert chain.backend.waits == 0
    assert len(runtime._PENDING_COMPLETIONS) == 2  # Forward and backward.
    forward, completion = chain.backend.completions
    forward.ready = True
    runtime._reap_completions()
    assert len(runtime._PENDING_COMPLETIONS) == 1
    assert all(reference() is None for reference in saved_activations)
    _, pins = runtime._PENDING_COMPLETIONS[0]
    assert pins[1].data_ptr() == pins[2].data_ptr() == dy.data_ptr()
    assert len(pins[4]) == len(chain.parameters)
    assert all(value is weight for value, weight in zip(pins[4], chain.parameters))
    assert pins[-1] is workspace
    completion.ready = True
    runtime._reap_completions()
    gc.collect()
    assert not runtime._PENDING_COMPLETIONS


def test_forward_event_retires_after_combine_without_waiting(chain):
    x, p, _ = _inputs()
    last_operations = []
    chain.backend.on_record = lambda: last_operations.append(chain.buffer.events[-1][0])
    output = chain.run(x, p)
    plan = output.grad_fn.callback_args[0]
    assert last_operations == ['combine']
    assert plan.forward_resources is None and chain.backend.waits == 0
    event, pins = runtime._PENDING_COMPLETIONS[0]
    assert any(value is plan for value in pins)
    runtime._reap_completions()
    assert runtime._PENDING_COMPLETIONS[0][0] is event
    event.ready = True
    runtime._reap_completions()
    assert not runtime._PENDING_COMPLETIONS


@pytest.mark.parametrize("failure", ["record", "query"])
def test_backward_event_failure_closes_admission_and_retains_resources(chain, failure):
    x, p, dy = _inputs()
    output = chain.run(x, p)
    plan = output.grad_fn.callback_args[0]
    error = RuntimeError(f"injected event {failure} failure")
    chain.backend.completions[0].ready = True
    if failure == "record":
        chain.backend.record_error = error
        with pytest.raises(RuntimeError) as caught:
            output.backward(dy)
        assert not plan.retired and plan.backward_resources is not None
        assert any(value is plan.backward_resources[0] for value in runtime._PENDING_COMPLETIONS[0][1])
    else:
        output.backward(dy)
        chain.backend.query_error = error
        with pytest.raises(RuntimeError) as caught:
            runtime._reap_completions()
        assert plan.retired
    assert caught.value is error and runtime._FATAL_ERROR is error
    assert chain.backend.failed and len(runtime._PENDING_COMPLETIONS) == 1


@pytest.mark.parametrize('mode', ['copy', 'root', 'view'])
@pytest.mark.parametrize('gradient_layout', ['sum', 'transpose', 'contiguous'])
def test_combine_backward_accepts_upstream_gradient_layouts(chain, monkeypatch, mode, gradient_layout):
    c = chain if mode == 'copy' else _strict_chain(chain, monkeypatch, mode == 'view')
    ddp = _DDPRuleFixture(c.parameters, zero_out=False, overlap=True)
    x, p, dy = _inputs()
    if gradient_layout == 'sum':
        dy = torch.ones_like(dy)
    elif gradient_layout == 'transpose':
        dy = dy.t().contiguous().t()
        assert not dy.is_contiguous()
    reference = _reference(x, p, dy, c.parameters)
    initial = [parameter.main_grad.clone() for parameter in c.parameters]
    original_dispatch = c.buffer.dispatch
    replay_sources = []

    def dispatch(hidden, **kwargs):
        if kwargs.get('plan') is not None:
            assert hidden.is_contiguous()
            replay_sources.append(hidden)
        return original_dispatch(hidden, **kwargs)

    monkeypatch.setattr(c.buffer, 'dispatch', dispatch)
    output = c.run(x, p)
    plan = output.grad_fn.callback_args[0]
    upstream_layouts = []
    output.register_hook(lambda grad: upstream_layouts.append(grad.is_contiguous()))
    if gradient_layout == 'sum':
        output.sum().backward()
    else:
        output.backward(dy)
    assert upstream_layouts == [gradient_layout == 'contiguous']
    assert len(replay_sources) == 1
    if gradient_layout == 'contiguous':
        assert replay_sources[0].data_ptr() == dy.data_ptr()
    torch.testing.assert_close(output, reference['y'], rtol=0, atol=0)
    torch.testing.assert_close(x.grad, reference['dx'], rtol=0, atol=0)
    torch.testing.assert_close(p.grad, reference['dp'], rtol=0, atol=0)
    for parameter, old, dw in zip(c.parameters, initial, reference['dw']):
        torch.testing.assert_close(parameter.main_grad, old + dw, rtol=0, atol=1e-7)
        assert parameter.grad is None
    assert len(ddp.ready) == len(c.parameters)
    assert plan.retired and plan.saved_input is None
    assert ve._VirtualExperts.active_exact_plan_count == 0
    assert runtime._FATAL_ERROR is None


@pytest.mark.parametrize('fault', ['foreign','retired','duplicate'])
def test_basic_plan_lifecycle_rejects_before_backward_push(chain,fault):
    x,p,_=_inputs();output=chain.run(x,p);plan=output.grad_fn.callback_args[0]
    if fault=='foreign':plan.manager_cookie=object()
    elif fault=='retired':plan.retired=True
    else:chain.manager._start_backward(plan)
    before=list(chain.buffer.events)
    with pytest.raises(RuntimeError):chain.manager._start_backward(plan)
    assert chain.buffer.events==before and runtime._QUARANTINE


@pytest.mark.parametrize('operand',['weight','saved_input'])
def test_autograd_rejects_modified_saved_operand(chain,operand):
    x,p,dy=_inputs();output=chain.run(x,p)
    value=chain.parameters[0] if operand=='weight' else output.grad_fn.callback_args[0].saved_input
    with torch.no_grad():value.add_(1)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):
        output.backward(dy)
    assert runtime._FATAL_ERROR is not None and runtime._QUARANTINE


def test_saved_z1_makes_original_input_tracking_unnecessary(chain):
    x,p,dy=_inputs();reference=_reference(x,p,dy,chain.parameters)
    before=[w.main_grad.clone() for w in chain.parameters]
    output=chain.run(x,p);plan=output.grad_fn.callback_args[0]
    assert not hasattr(plan,'source_pins') and not hasattr(chain.manager,'_forward_source')
    x.data=torch.full_like(x,7);p.data=torch.zeros_like(p)
    output.backward(dy)
    for w,old,dw in zip(chain.parameters,before,reference['dw']):
        torch.testing.assert_close(w.main_grad,old+dw,rtol=0,atol=1e-7)


@pytest.mark.parametrize('zero_copy',[False,True])
def test_two_pending_forwards_reverse_backward_keep_saved_inputs(chain,monkeypatch,zero_copy):
    c=_strict_chain(chain,monkeypatch,False) if zero_copy else chain
    pending=[];expected=[w.main_grad.clone() for w in c.parameters]
    for scale in (1,2):
        x,p,dy=_inputs(scale=scale);gold=_reference(x,p,dy,c.parameters)
        output=c.run(x,p);plan=output.grad_fn.callback_args[0]
        pending.append((x,p,dy,gold,output,plan))
    assert pending[0][-1].saved_input.data_ptr()!=pending[1][-1].saved_input.data_ptr()
    for x,p,dy,gold,output,plan in reversed(pending):
        output.backward(dy)
        torch.testing.assert_close(x.grad,gold['dx'],rtol=0,atol=0)
        torch.testing.assert_close(p.grad,gold['dp'],rtol=0,atol=0)
        expected=[old+dw for old,dw in zip(expected,gold['dw'])]
        assert plan.retired
    for w,gold in zip(c.parameters,expected):
        torch.testing.assert_close(w.main_grad,gold,rtol=0,atol=1e-7)
    assert ve._VirtualExperts.active_exact_plan_count==0


def test_strict_hidden_zero_copy_keeps_owned_route_probs_and_passes_original_gradient(chain, monkeypatch):
    c = _strict_chain(chain, monkeypatch, False)
    dispatch = c.buffer.dispatch
    combine = c.buffer.combine
    owned_probs = []
    saved = []
    route_grads = []
    combine_inputs = []

    def watch_dispatch(hidden, **kwargs):
        output = dispatch(hidden, **kwargs)
        if output[1] is not None:
            assert kwargs['router_weights_zero_copy'] is False
            owned_probs.append(output[1])
        return output

    def watch_expert_input(hidden, **kwargs):
        result = manager_dispatch(hidden, **kwargs)
        c.manager.dispatched_probs.register_hook(route_grads.append)
        return result

    def watch_combine(**kwargs):
        route = kwargs.get('route_weights_nvs')
        if route is not None:
            assert kwargs['router_weights_zero_copy'] is False
            assert route.data_ptr() != c.buffer._ctx['weights_buf_local'].data_ptr()
            combine_inputs.append(route)
        return combine(**kwargs)

    def pack(tensor):
        saved.append(tensor)
        return tensor

    manager_dispatch = c.manager.dispatch
    monkeypatch.setattr(c.buffer, 'dispatch', watch_dispatch)
    monkeypatch.setattr(c.buffer, 'combine', watch_combine)
    monkeypatch.setattr(c.manager, 'dispatch', watch_expert_input)
    x, probs, dy = _inputs()
    expected = _reference(x, probs, dy, c.parameters)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        output = c.run(x, probs)
        assert len(owned_probs) == 1
        assert any(tensor.data_ptr() == owned_probs[0].data_ptr() for tensor in saved)
        output.backward(dy)

    assert len(route_grads) == len(combine_inputs) == 1
    assert route_grads[0].data_ptr() == combine_inputs[0].data_ptr()
    torch.testing.assert_close(probs.grad, expected['dp'], rtol=0, atol=0)
    assert runtime.metadata_copy_ledger() == {
        'autograd_saved_route_probs': dict(calls=0, bytes=0),
        'dispatch_backward_route_grad': dict(calls=1, bytes=16),
    }


def test_combine_retires_after_host_flush_without_an_extra_peer_barrier(chain, monkeypatch):
    events = []
    begin_combine_flushes = []

    def watch(name, operation):
        def run(*args, **kwargs):
            events.append(name)
            if name == 'combine':
                begin_combine_flushes.append(chain.backend.flushes)
            return operation(*args, **kwargs)
        return run

    def watch_record():
        assert chain.backend.flushes > begin_combine_flushes[-1]
        events.append('event')

    monkeypatch.setattr(chain.backend, 'on_record', watch_record)
    monkeypatch.setattr(chain.buffer, 'dispatch', watch('dispatch', chain.buffer.dispatch))
    monkeypatch.setattr(chain.buffer, 'combine', watch('combine', chain.buffer.combine))
    monkeypatch.setattr(chain.buffer, 'reduce_grad_to_ptrs', watch('gr', chain.buffer.reduce_grad_to_ptrs))
    monkeypatch.setattr(chain.buffer, 'barrier_on_stream', lambda stream: events.append('barrier'))
    x, probs, dy = _inputs()
    chain.run(x, probs).backward(dy)

    assert events == [
        'dispatch', 'barrier', 'combine', 'event',
        'dispatch', 'barrier', 'barrier', 'gr', 'barrier', 'gr', 'combine', 'event',
    ]


def test_uninitialized_dispatch_tails_are_cleared_on_all_three_edges(chain, monkeypatch):
    """Poison forward/Z3 suffixes; saved Z1 must retain the cleared tail."""
    original_dispatch = chain.buffer.dispatch
    edges = []

    def poisoned_dispatch(hidden, **kwargs):
        carrier, probs, cu, provider_plan = original_dispatch(hidden, **kwargs)
        assert not hasattr(provider_plan, 'cu_seqlens')
        if cu is not None:
            cu[-1] = 3
        carrier[-1].fill_(float('nan'))
        if probs is not None:
            probs[-1] = float('nan')
        edges.append((carrier, probs, cu))
        return carrier, probs, cu, provider_plan

    monkeypatch.setattr(chain.buffer, 'dispatch', poisoned_dispatch)
    x, p, dy = _inputs()
    reference_x, reference_p = x.detach().clone(), p.detach().clone()
    reference_x[-1].zero_()
    reference_p[-1].zero_()
    expected = _reference(reference_x, reference_p, dy, chain.parameters)
    initial = tuple(weight.main_grad.clone() for weight in chain.parameters)
    output = chain.run(x, p)
    plan = output.grad_fn.callback_args[0]
    assert plan.cu_seqlens is edges[0][2]
    assert plan.padding_mask.tolist() == [False, False, False, True]
    torch.testing.assert_close(output, expected['y'], rtol=0, atol=0)
    output.backward(dy)
    assert len(edges) == 2 and edges[1][2] is None
    for carrier, probs, _ in edges:
        assert not torch.count_nonzero(carrier[-1])
        if probs is not None:
            assert probs[-1] == 0
    torch.testing.assert_close(x.grad, expected['dx'], rtol=0, atol=0)
    torch.testing.assert_close(p.grad, expected['dp'], rtol=0, atol=0)
    for weight, before, contribution in zip(chain.parameters, initial, expected['dw']):
        torch.testing.assert_close(weight.main_grad, before + contribution, rtol=0, atol=1e-7)
    assert plan.retired and ve._VirtualExperts.active_exact_plan_count == 0


def test_gr_failure_preserves_original_error_resources_and_closes_admission(chain):
    x, p, dy = _inputs()
    original = RuntimeError("injected CPU GR-oracle failure")
    chain.buffer.error = original
    with pytest.raises(RuntimeError, match="CPU GR-oracle") as caught:
        chain.run(x, p).backward(dy)
    assert caught.value is original and runtime._FATAL_ERROR is original
    assert runtime._QUARANTINE and chain.manager._plan is not None
    assert ve._VirtualExperts.active_exact_plan_count == 1
    assert all(not getattr(weight, 'grad_added_to_main_grad', False) for weight in chain.parameters)
    with pytest.raises(RuntimeError, match="admission is closed"):
        runtime.ensure_admission()


@pytest.mark.parametrize('selected', [0, 2])
def test_invalid_dense_routes_stop_before_plan_publication_push_and_gmm(chain, selected):
    x, _, _ = _inputs()
    mask = torch.tensor([[True, False]] * 4)
    mask[1].zero_()
    mask[1, :selected] = True
    probs = torch.full((4, 2), .5, dtype=torch.float32, requires_grad=True)
    chain.manager.setup_metadata(mask, probs)
    assert chain.manager._pending_route_invalid.item() is True
    with pytest.raises(ValueError, match='invalid dense Top-K routing') as caught:
        chain.manager.dispatch(x)
    # Bounded planning/transport is permitted; no expert work or plan is published.
    assert [name for name, _ in chain.buffer.events] == ['dispatch']
    assert chain.backend.calls == 0 and not chain.backend.completions
    assert chain.manager._plan is None and ve._VirtualExperts.active_exact_plan_count == 0
    assert runtime._FATAL_ERROR is caught.value and runtime._QUARANTINE
    with pytest.raises(RuntimeError, match='admission is closed'):
        chain.manager.setup_metadata(mask, probs)


@pytest.mark.parametrize("resolvers", [(0,), (0, 1, 2, 3)])
def test_gtp_resolvers_reject_before_resolver_or_finalize_execution(chain, resolvers):
    def unsupported():
        pytest.fail("unsupported GTP resolver or finalize executed")
    names = ("moonep_gathered_weight_resolver", "moonep_wgrad_target_resolver")
    for index in resolvers:
        setattr(chain.manager.virtual_experts.linears[index // 2], names[index % 2], unsupported)
    chain.model.finalize_group_grads = unsupported
    with pytest.raises(RuntimeError, match="GTP is not adapted"):
        ve._VirtualExperts(chain.model, chain.manager)


@pytest.mark.parametrize('activation_mode', ['copy', 'zero-copy-root', 'zero-copy-view'])
def test_default_submission_no_grad_completes_and_retires_plan(chain, monkeypatch, activation_mode):
    c = chain if activation_mode == 'copy' else _strict_chain(
        chain, monkeypatch, activation_mode == 'zero-copy-view')
    x, p, dy = _inputs(False, False)
    reference = _reference(x, p, dy, c.parameters)
    initial = [weight.main_grad.clone() for weight in c.parameters]
    with torch.no_grad():
        output = c.run(x, p)
    torch.testing.assert_close(output, reference['y'], rtol=0, atol=0)
    assert not output.requires_grad and output.grad_fn is None
    for weight, value in zip(c.parameters, initial):
        torch.testing.assert_close(weight.main_grad, value, rtol=0, atol=0)
    assert c.backend.calls == 2 and c.backend.waits == 0
    assert len(runtime._PENDING_COMPLETIONS) == 1 and c.backend.completions[0].recorded
    assert c.manager._plan is None
    assert ve._VirtualExperts.active_exact_plan_count == 0


@pytest.mark.parametrize('zero_copy', [False, True])
def test_preloaded_backends_and_bindings_survive_cpu_fixture(monkeypatch, tmp_path, zero_copy):
    """A preloaded backend is not evidence that this test uses the device."""
    for name in ('torch_npu', 'npu_patch'):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
    loaded = {name: sys.modules[name] for name in ('torch_npu', 'npu_patch')}
    existing_gmm = ModuleType('mindspeed.ops.gmm')
    monkeypatch.setitem(sys.modules, 'mindspeed.ops.gmm', existing_gmm)
    monkeypatch.setattr(ops, 'gmm', existing_gmm, raising=False)
    existing_moonep_gmm = ModuleType('mindspeed.ops.moonep_gmm')
    monkeypatch.setitem(sys.modules, existing_moonep_gmm.__name__, existing_moonep_gmm)
    monkeypatch.setattr(ops, 'moonep_gmm', existing_moonep_gmm, raising=False)
    modules = {name: sys.modules.get(name) for name in (
        'mindspeed.op_builder', 'mindspeed.op_builder.builder',
        'mindspeed.op_builder.moonep_gmm_builder', 'mindspeed.ops.gmm', 'mindspeed.ops.moonep_gmm')}
    before = (runtime._BUFFER, runtime._FATAL_ERROR, runtime._PENDING_COMPLETIONS,
              executor._AUTOGRAD_TYPES, ve._VirtualExperts._scratch)
    with monkeypatch.context() as patch, torch.device('cpu'):
        c = _make_chain(patch, tmp_path)
        if zero_copy:
            c = _strict_chain(c, patch, False)
        from mindspeed.ops import gmm, moonep_gmm
        assert gmm is existing_gmm
        assert moonep_gmm is sys.modules['mindspeed.ops.moonep_gmm'] and moonep_gmm is not existing_moonep_gmm
        x, p, dy = _inputs()
        expected = _reference(x, p, dy, c.parameters)
        output = c.run(x, p)
        output.backward(dy)
        torch.testing.assert_close(output, expected['y'], rtol=0, atol=0)
        torch.testing.assert_close(x.grad, expected['dx'], rtol=0, atol=0)
        torch.testing.assert_close(p.grad, expected['dp'], rtol=0, atol=0)
    assert all(sys.modules[name] is module for name, module in loaded.items())
    assert ops.gmm is existing_gmm
    assert ops.moonep_gmm is existing_moonep_gmm
    assert all(sys.modules.get(name) is module for name, module in modules.items())
    after = (runtime._BUFFER, runtime._FATAL_ERROR, runtime._PENDING_COMPLETIONS,
             executor._AUTOGRAD_TYPES, ve._VirtualExperts._scratch)
    assert all(actual is expected for actual, expected in zip(after, before))


@pytest.fixture
def routed_chain(monkeypatch, tmp_path):
    with torch.device('cpu'):
        yield _make_chain(monkeypatch, tmp_path, buffer=_RoutedBufferOracle(),
                          local_experts=3, topk=2)


def _routed_reference(x, probs, dy, ids, parameters, dense):
    """Token/choice reference, independent of physical groups and slot mapping.

    Evaluate each logical expert once, round at the same BF16 boundaries, then
    sum the two route contributions in FP32. No Buffer/GMM helper is reused.
    """
    y = torch.zeros_like(x, dtype=torch.float32)
    dx = torch.zeros_like(x, dtype=torch.float32)
    dp = torch.zeros_like(probs)
    dw = [torch.zeros_like(weight, dtype=torch.float32) for weight in parameters]
    for expert in range(3):
        token, choice = torch.where(ids == expert)
        columns = ids[token, choice].long() if dense else choice
        inputs = x.detach()[token]
        probability = probs.detach()[token, columns].unsqueeze(-1)
        w1, w2 = parameters[expert].detach(), parameters[3 + expert].detach()
        z = (inputs @ w1.t()).requires_grad_(True)
        gate, linear = z.chunk(2, dim=-1)
        activation = F.silu(gate) * linear
        weighted = (activation.detach().float() * probability).to(torch.bfloat16)
        edge_y = weighted @ w2.t()
        u = dy[token] @ w2
        dz, = torch.autograd.grad(activation, z, (u.float() * probability).to(torch.bfloat16))
        y.index_add_(0, token, edge_y.float())
        dx.index_add_(0, token, (dz @ w1).float())
        dp[token, columns] = (u.float() * activation.detach().float()).sum(-1)
        dw[expert] = dz.float().t() @ inputs.float()
        dw[3 + expert] = dy[token].float().t() @ weighted.float()
    return dict(y=y.to(x.dtype), dx=dx.to(x.dtype), dp=dp, dw=dw)


@pytest.mark.parametrize('mode', ['copy', 'root', 'view'])
@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('backward_order', ['forward', 'reverse'])
def test_topk_multiple_experts_permutation_and_all_gradients(
        routed_chain, monkeypatch, mode, dense, backward_order):
    c = routed_chain
    if mode != 'copy':
        if mode == 'view':
            c.buffer._ctx['hidden_buf_local'] = c.buffer._ctx['hidden_buf_local'][:]
        monkeypatch.setattr(runtime, '_STRICT_ZERO_COPY', True)
        monkeypatch.setattr(runtime, '_activation_tensor_from_pointer', independent)
    ddp = _DDPRuleFixture(c.parameters, zero_out=True, overlap=True)
    ids = torch.tensor([[2, 0], [1, 2], [0, 1], [2, 1], [0, 2]], dtype=torch.int32)
    routing = ids
    if dense:
        routing = torch.zeros(5, 6, dtype=torch.bool).scatter_(1, ids.long(), True)
        ids = ids.sort(dim=1).values
    expected = [weight.main_grad.clone() for weight in c.parameters]
    pending = []
    for microbatch in range(2):
        x = (torch.tensor([[.25, -.5], [.75, .125], [-.25, .5], [.5, .25], [-.5, .75]],
                          dtype=torch.bfloat16) * (microbatch + 1)).requires_grad_(True)
        width = 6 if dense else 2
        probs = (torch.arange(1, 5 * width + 1, dtype=torch.float32).view(5, width) / 32).requires_grad_(True)
        dy = torch.tensor([[.25, -.125], [.5, .25], [-.25, .5], [.125, -.5], [.5, -.25]], dtype=torch.bfloat16)
        gold = _routed_reference(x, probs, dy, ids, c.parameters, dense)
        output = c.run(x, probs, routing)
        plan = output.grad_fn.callback_args[0]
        assert plan.group_counts_2l.tolist() == [1, 2, 0, 4, 2, 1]
        assert plan.saved_input.shape == (10, 2)
        assert plan.provider_plan.rows.tolist() != sorted(plan.provider_plan.rows.tolist())
        if mode != 'copy':
            assert plan.saved_input.data_ptr() != c.buffer._ctx['hidden_buf_local'].data_ptr()
        torch.testing.assert_close(output, gold['y'], rtol=0, atol=0)
        pending.append((x, probs, dy, gold, output, plan))
    assert pending[0][-1].saved_input.data_ptr() != pending[1][-1].saved_input.data_ptr()
    if backward_order == 'reverse':
        pending.reverse()
    for index, (x, probs, dy, gold, output, plan) in enumerate(pending):
        with ddp.no_sync() if index == 0 else nullcontext():
            output.backward(dy)
        torch.testing.assert_close(x.grad, gold['dx'], rtol=0, atol=0)
        torch.testing.assert_close(probs.grad, gold['dp'], rtol=0, atol=0)
        expected = [old + delta for old, delta in zip(expected, gold['dw'])]
        # Check every Parameter after each microbatch, including each slot owner.
        assert len(c.parameters) == len(expected) == 6
        for parameter, value in zip(c.parameters, expected):
            torch.testing.assert_close(parameter.main_grad, value, rtol=0, atol=1e-6)
            assert parameter.grad is None
        assert plan.retired and plan.saved_input is None
    assert len(ddp.ready) == len(c.parameters)
    assert set(ddp.ready) == {id(parameter) for parameter in c.parameters}
    # Both projections are prefetched in forward and again in backward.
    assert sum(name == 'push' for name, _ in c.buffer.events) == 8
    assert sum(name == 'gr' for name, _ in c.buffer.events) == 4
    assert runtime._FATAL_ERROR is None
    assert ve._VirtualExperts.active_exact_plan_count == 0


def test_wgrad_slot_copy_overwrites_stale_active_and_empty_slots(routed_chain, monkeypatch):
    c = routed_chain
    experts = c.manager.virtual_experts
    produce_and_publish = experts.produce_and_publish
    slot_activity = {'fc1': [], 'fc2': []}

    def check_slot_write(buffer, projection, plan, dy, x):
        slots = experts.grad_slots(projection)
        slots.fill_(37.0)
        version = slots._version
        produce_and_publish(buffer, projection, plan, dy, x)
        assert slots._version == version + 1
        contributions = experts._projection_views[projection]['slot_contributions']
        previous_result = torch.zeros_like(contributions).add_(contributions)
        assert torch.equal(slots.view(torch.int32), previous_result.view(torch.int32))
        slot_activity[projection].append(bool(torch.count_nonzero(slots[0])))

    monkeypatch.setattr(experts, 'produce_and_publish', check_slot_write)
    active = torch.tensor([[2, 0], [1, 2], [0, 1], [2, 1], [0, 2]], dtype=torch.int32)
    empty = torch.tensor([[0, 1]] * 5, dtype=torch.int32)
    initial_x = torch.tensor([[.25, -.5], [.75, .125], [-.25, .5], [.5, .25], [-.5, .75]],
                             dtype=torch.bfloat16)
    dy = torch.tensor([[.25, -.125], [.5, .25], [-.25, .5], [.125, -.5], [.5, -.25]], dtype=torch.bfloat16)
    for ids in (active, empty, active):
        x = initial_x.clone().requires_grad_()
        probs = (torch.arange(1, 11, dtype=torch.float32).view(5, 2) / 32).requires_grad_()
        c.run(x, probs, ids).backward(dy)

    assert slot_activity == {'fc1': [True, False, True], 'fc2': [True, False, True]}
