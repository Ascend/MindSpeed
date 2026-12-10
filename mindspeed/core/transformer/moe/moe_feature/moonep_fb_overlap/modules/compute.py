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

"""Thread-bound GMM ownership for FB, independent of synchronous transport."""

from collections import deque
from contextlib import contextmanager
from threading import get_ident

from ..release import observe_max


def prepare_backend():
    from mindspeed.ops.moonep_gmm import _standard_binding

    backend = _standard_binding()
    for name in ('stream_handle', 'take_workspace_tensors', 'abort_submissions', 'begin_fb_backing', 'take_fb_backing'):
        if not callable(getattr(backend, 'moonep_standard_' + name, None)):
            raise RuntimeError('MoonEP FB requires the standard GMM workspace interface')
    return backend


def _same(left, right):
    return len(left) == len(right) and all(a is b for a, b in zip(left, right))


def bind_experts(session, experts):
    owner = experts._experts_ref()
    if owner is None:
        raise RuntimeError('MoonEP FB canonical expert module disappeared')
    groups = tuple((tuple(experts.weight_refs(proj)), tuple(experts.grad_targets(proj))) for proj in ('fc1', 'fc2'))
    session['compute_bindings'][id(experts)] = (experts, owner, experts.linears, groups)
    validate_bindings(session, experts)


def validate_bindings(session, experts):
    binding = session['compute_bindings'].get(id(experts))
    if binding is None or binding[0] is not experts:
        raise RuntimeError('MoonEP FB expert compute binding was not prepared')
    _, owner, linears, groups = binding
    if (
        experts._experts_ref() is not owner
        or owner.linear_fc1 is not linears[0]
        or owner.linear_fc2 is not linears[1]
        or not _same(experts.linears, linears)
    ):
        raise RuntimeError('MoonEP FB canonical expert module changed')
    for projection, linear, (weights, targets) in zip(('fc1', 'fc2'), linears, groups):
        if (
            not _same(experts.weight_refs(projection), weights)
            or not _same(experts.grad_targets(projection), targets)
            or any(
                linear._parameters.get('weight' + str(i)) is not p
                or not p.requires_grad
                or getattr(p, 'main_grad', None) is not g
                for i, (p, g) in enumerate(zip(weights, targets))
            )
        ):
            raise RuntimeError('MoonEP FB Parameter/main_grad binding identity changed')


def _stream(session):
    import torch

    current, expected = torch.npu.current_stream(), session['q1']
    if (current.device, current.npu_stream) != (expected.device, expected.npu_stream):
        raise RuntimeError('MoonEP FB compute requires the fixed Q1 device and stream')
    return expected


def drain_submissions(session):
    stream = _stream(session)
    if int(session['compute_backend'].moonep_standard_stream_handle(True)) != stream.npu_stream:
        raise RuntimeError('MoonEP FB native compute stream differs from Q1')


def _fail(session, error, state, previous=None):
    from ..runtime import fail_stop

    secondary = None
    backend = session.get('compute_backend')
    if backend is not None:
        try:
            backend.moonep_standard_abort_submissions()
        except BaseException as exc:
            secondary = exc
    # Retain Python/external owners too, including partial preparation and
    # failed end/abort. Never replace the original failure or reopen admission.
    fail_stop(error, session, state, previous, backend, secondary)


def check_idle(session):
    try:
        if session.get('compute_segment') is not None:
            raise RuntimeError('MoonEP FB compute segment is still active')
        backend = session.get('compute_backend')
        if backend is None:
            raise RuntimeError('MoonEP FB compute backend was not prepared')
        pending = session.get('deferred_compute')
        while pending:
            _reap_compute(pending, wait_oldest=True)
        backend.moonep_standard_stream_handle(False)
    except BaseException as error:
        _fail(session, error, session.get('compute_segment'))
        raise


def _reap_compute(pending, *, wait_oldest=False):
    while pending:
        event, _ = pending[0]
        if not event.query():
            if not wait_oldest:
                break
            event.synchronize()
        wait_oldest = False
        pending.popleft()


def require_segment(targets=None):
    from ..session import get_session

    session = get_session(require_active=True)
    state = session.get('compute_segment')
    if state is None or state['thread'] != get_ident():
        raise RuntimeError('MoonEP FB compute requires this host thread to own its segment')
    _stream(session)
    experts = state['experts']
    validate_bindings(session, experts)
    if targets is not None and not any(_same(targets, experts.grad_targets(proj)) for proj in ('fc1', 'fc2')):
        raise RuntimeError('MoonEP FB wgrad task has foreign canonical targets')
    return state


@contextmanager
def segment(experts, *owners):
    from ..session import get_session

    session = get_session(require_active=True)
    previous = session.get('compute_segment')
    state = dict(thread=get_ident(), experts=experts, owners=owners)
    try:
        if previous is not None:
            raise RuntimeError('MoonEP FB nested or unfinished compute segment')
        validate_bindings(session, experts)
        stream = _stream(session)
        backend = session['compute_backend']
        pending = session.setdefault('deferred_compute', deque())
        _reap_compute(pending, wait_oldest=len(pending) >= 2)
        # Publish roots before begin/flush, either of which can fail partially.
        session['compute_segment'] = state
        drain_submissions(session)
        state['workspaces'] = backend.moonep_standard_take_workspace_tensors()
        if state['workspaces']:
            raise RuntimeError('MoonEP FB found unretired GMM workspaces at segment entry')
        backend.moonep_standard_begin_fb_backing()
        yield
        require_segment()
        if session['compute_segment'] is not state:
            raise RuntimeError('MoonEP FB compute owner was replaced')
        drain_submissions(session)
        # Allocator-owned backing is tracked on Q1. Keep only foreign
        # backing until device completion, independent of the Python graph.
        state['backing'] = backend.moonep_standard_take_fb_backing()
        pending.append((stream.record_event(), state['backing']))
        observe_max(session, 'pending_compute_segments', len(pending))
        backend.moonep_standard_stream_handle(False)
        session['compute_segment'] = None
    except BaseException as error:
        _fail(session, error, state, previous)
        raise
