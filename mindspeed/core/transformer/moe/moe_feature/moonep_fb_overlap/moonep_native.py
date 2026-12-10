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

"""Native event plumbing for call-local release records, without provider receipts.

There is one frozen schedule cursor and one bank ownership map in the existing
runtime. Completion/final-use/release events stay in the active schedule's
local release records; no communication handles are retained by LayerGraph.
"""

from .runtime import activation_alias as _activation_view, fail_stop
from dataclasses import dataclass
from threading import get_ident

from .schedule_plan import (
    BACKWARD_RELEASE_ORDER,
    BACKWARD_SLOTS,
    FORWARD_RELEASE_ORDER,
    FORWARD_SLOTS,
    get_operation_ordinal,
)
from .release import observe_max


_KIND_BY_ROLE = {role: kind for kind, role in (*FORWARD_SLOTS, *BACKWARD_SLOTS)}


@dataclass
class ReleaseRecord:
    generation: tuple
    kind: str
    role: str
    bank_index: int
    release_ordinal: int
    event: object = None
    final_use_event: object = None
    barrier_event: object = None
    released: bool = False
    queued_on_q0: bool = False
    successor: tuple | None = None


def get_session(session=None):
    from . import session as fb_session

    if session is None:
        return fb_session.get_session()
    if session is not fb_session._SESSION:
        raise RuntimeError('MoonEP native call received a stale or foreign session')
    if fb_session.runtime.process._FATAL_ERROR is not None:
        return fb_session.get_session()  # Preserve canonical fail-stop admission.
    return session


def _validate_step(session, generation, ordinal, action, kind, next_ordinal):
    base = session['step_plan'].get('ordinal_base', 0)
    steps = session['step_plan']['q0_steps']
    if session['submit_thread'] != get_ident():
        raise RuntimeError('MoonEP requires one host submission thread')
    if type(ordinal) is not int or ordinal != next_ordinal:  # pylint: disable=unidiomatic-typecheck
        raise ValueError('out-of-order Q0 ordinal')
    index = ordinal - base
    if not 0 <= index < len(steps):
        raise ValueError('Q0 step outside frozen work')
    expected = steps[index]
    if (expected[0], expected[1].value, expected[2]) != (action, kind, generation):
        raise ValueError('Q0 step differs from frozen rank-comparable schedule')


def claim_step(generation, ordinal, action, kind, *, _session=None):
    session = get_session(_session)
    _validate_step(session, generation, ordinal, action, kind, session['next_ordinal'])
    session['next_ordinal'] += 1
    if action == 'submit':
        session['outstanding_operations'] += 1


def claim_bank(role, index, generation, *, _session=None):
    from .plan_types import BankKey

    session = get_session(_session)
    key = BankKey(role, index)
    spec = session['step_plan']['capacity'].pools.get(role)
    if spec is None or type(index) is not int or not 0 <= index < spec.count:  # pylint: disable=unidiomatic-typecheck
        raise ValueError('bank outside frozen capacity')
    physical = session['resource_capacity'].physical_key(key)
    if physical in session['bank_owners']:
        previous = session.get('pending_bank_releases', {}).get(physical)
        if (
            previous is None
            or previous.successor is not None
            or session['bank_owners'][physical] != previous.generation
        ):
            raise RuntimeError('bank still has a live consumer')
        if role == 'Z2' and previous.role == 'Z3':
            previous.successor = generation
            session.setdefault('z2_write_waits', {})[(physical, generation)] = previous.barrier_event
        else:
            confirm_releases((previous,))
    session['bank_owners'][physical] = generation
    return key


def get_projection_binding(generation, role, index, *, _session=None):
    return get_session(_session)['projection_bindings'][(generation[3], role, index)]


def submit_dispatch(
    hidden,
    *,
    generation,
    ordinal,
    activation_role,
    bank_index,
    route_weights_sk=None,
    topk_experts_sk=None,
    tokens_per_expert=None,
    comm_plan=None,
):
    session = get_session()
    claim_step(generation, ordinal, 'submit', _KIND_BY_ROLE[activation_role], _session=session)
    zc = session['step_plan'].get('strict_zero_copy', False)
    kwargs = {}
    comm_buffers = None
    if zc:
        key = claim_bank(activation_role, bank_index, generation, _session=session)
        comm_buffers = session['comm_buffers'][key]
        # Keep the old private Dispatch's single post-completion fence.
        kwargs['inter_rank_sync'] = False
    session['buffer'].set_comm_buffers(comm_buffers)
    values = session['buffer'].dispatch(
        hidden,
        route_weights_sk,
        topk_experts_sk,
        tokens_per_expert,
        plan=comm_plan,
        async_finish=True,
        zero_copy=zc,
        router_weights_zero_copy=zc,
        **kwargs,
    )
    z, route, cu, comm_plan, event = values
    if zc:
        z = _activation_view(z)
        if route is not None:
            route = _activation_view(route)
    return event, z, route, cu, comm_plan


def acquire_activation(*, role, bank_index, generation, comm_plan):
    from .plan_types import BankKey
    import torch

    session = get_session()
    key = BankKey(role, bank_index)
    if session['step_plan'].get('strict_zero_copy', False):
        key = claim_bank(role, bank_index, generation, _session=session)
        bank = session['comm_buffers'][key]
        return (
            key,
            _activation_view(bank.hidden, (int(comm_plan.NvS), bank.hidden.shape[1]), torch.bfloat16),
            _activation_view(bank.route, (int(comm_plan.NvS),), torch.float32),
        )
    hidden = torch.empty(
        int(comm_plan.NvS), session['step_plan']['input_shape'][1], dtype=torch.bfloat16, device=comm_plan.dst.device
    )
    route = torch.empty(int(comm_plan.NvS), dtype=torch.float32, device=hidden.device)
    return key, hidden, route


def submit_combine(comm_plan, bank_key, *, generation, ordinal, hidden_nvsh, route_weights_nvs=None, backward=False):
    session = get_session()
    claim_step(generation, ordinal, 'submit', _KIND_BY_ROLE['Z4' if backward else 'Z2'], _session=session)
    zc = session['step_plan'].get('strict_zero_copy', False)
    comm_buffers = None
    if zc:
        physical = session['resource_capacity'].physical_key(bank_key)
        if session['bank_owners'].get(physical) != generation:
            raise ValueError('combine does not own its activation bank')
        if (physical, generation) in session.get('z2_write_waits', {}):
            raise RuntimeError('combine requires the Z2 writer to have installed its release wait')
        comm_buffers = session['comm_buffers'][bank_key]
    session['buffer'].set_comm_buffers(comm_buffers)
    output, route, event = session['buffer'].combine(
        comm_plan, hidden_nvsh, route_weights_nvs, async_finish=True, zero_copy=zc, router_weights_zero_copy=zc
    )
    return event, output, route


def _validate_expert_refs(binding, refs):
    # The provider checks bound storage/layout on every submit. Only changed
    # references need the extra caller-side check (including main_grad aliases).
    refs = tuple(refs)
    if len(refs) != len(binding.expert_tensors) or any(
        ref is not bound for ref, bound in zip(refs, binding.expert_tensors)
    ):
        binding.validate_expert_tensors(refs)


def submit_prefetch(comm_plan, expert_weights, *, projection, bank_index, generation, ordinal):
    session = get_session()
    role = projection + '_weight'
    binding = get_projection_binding(generation, role, bank_index, _session=session)
    _validate_expert_refs(binding, expert_weights)
    claim_step(generation, ordinal, 'submit', _KIND_BY_ROLE[role], _session=session)
    claim_bank(role, bank_index, generation, _session=session)
    event = session['buffer'].prefetch_weight_from_ptrs(comm_plan, binding, async_finish=True)
    return event, binding.comm_buffer


def acquire_grad(*, projection, bank_index, generation):
    session = get_session()
    role = projection + '_grad'
    key = claim_bank(role, bank_index, generation, _session=session)
    return key, get_projection_binding(generation, role, bank_index, _session=session).comm_buffer


def submit_reduce(comm_plan, expert_grads, *, projection, grad_lease, generation, ordinal):
    session = get_session()
    role = projection + '_grad'
    if grad_lease.role != role or session['bank_owners'].get(grad_lease) != generation:
        raise ValueError('reduce does not own its projection slot')
    binding = get_projection_binding(generation, role, grad_lease.index, _session=session)
    _validate_expert_refs(binding, expert_grads)
    claim_step(generation, ordinal, 'submit', _KIND_BY_ROLE[role], _session=session)
    return session['buffer'].reduce_grad_to_ptrs(comm_plan, binding, async_finish=True)


def z2_write_dependency(bank_key, generation):
    session = get_session()
    physical = session['resource_capacity'].physical_key(bank_key)
    key = physical, generation
    reserved = session.get('z2_write_waits', {})
    if key not in reserved:
        return None

    def install_wait():
        if session['bank_owners'].get(physical) != generation:
            raise RuntimeError('Z2 writer lost its reserved bank')
        # The caller invokes this on fixed Q1, immediately before FC2 writes.
        session['q1'].wait_event(reserved[key])
        del reserved[key]

    return install_wait


def wait(event, *, required='peer_visible', consumer_stream):
    if required != 'peer_visible' or event is None or consumer_stream is not get_session()['q1']:
        raise ValueError('wait requires a native completion event on fixed Q1')
    consumer_stream.wait_event(event)


def record_final_use(record, *, consumer_stream):
    if consumer_stream is not get_session()['q1'] or record.event is None:
        raise ValueError('final use requires fixed Q1 and a completion event')
    if record.final_use_event is not None:
        raise RuntimeError('final use must be recorded exactly once')
    record.final_use_event = consumer_stream.record_event()


def _queue_release(session, record):
    if record.barrier_event is not None:
        return
    claim_step(record.generation, record.release_ordinal, 'release', record.kind)
    q0 = session['buffer'].comm_stream
    import torch_npu

    with torch_npu.npu.stream(q0):
        q0.wait_event(record.final_use_event)
        session['buffer'].barrier_on_stream(q0)
        record.barrier_event = q0.record_event()
        record.queued_on_q0 = True


def _complete_release(session, record):
    """Commit metadata after the batch fences and all owner checks succeed."""
    from .plan_types import BankKey

    if record.released:
        return
    if record.role.startswith(('fc1', 'fc2')) or session['step_plan'].get('strict_zero_copy', False):
        bank = session['resource_capacity'].physical_key(BankKey(record.role, record.bank_index))
        if record.successor is None:
            del session['bank_owners'][bank]
        pending_banks = session.get('pending_bank_releases', {})
        if pending_banks.get(bank) is record:
            del pending_banks[bank]
    session['outstanding_operations'] -= 1
    record.released = True


def _submit_releases(session, records):
    records = tuple(records)
    next_ordinal = session['next_ordinal']
    seen = set()
    # Validate the whole segment before enqueueing even its first barrier.
    for record in records:
        identity = id(record.event)
        if record.event is None or identity in seen or record.final_use_event is None:
            raise ValueError('batch needs unique events with recorded final use')
        seen.add(identity)
        if record.barrier_event is None:
            _validate_step(session, record.generation, record.release_ordinal, 'release', record.kind, next_ordinal)
            next_ordinal += 1
    pending = tuple(record for record in records if not record.released)
    fresh = all(record.barrier_event is None for record in pending)
    try:
        for record in pending:
            _queue_release(session, record)
    except BaseException as error:
        fail_stop(error, session, pending)
        raise
    return pending, fresh


def confirm_releases(records, *, block=True, fresh=False):
    from .plan_types import BankKey

    session = get_session()
    pending = tuple(record for record in records if not record.released)
    if not pending:
        return True
    try:
        if any(record.barrier_event is None for record in pending):
            raise RuntimeError('MoonEP FB completion requires a submitted release')
        if fresh:
            fences = (pending[-1],)
        elif all(record.queued_on_q0 for record in pending):
            # All queued events share the fixed Q0. Ordinals are assigned in
            # actual submission order, including an earlier deferred Z3.
            fences = (max(pending, key=lambda record: record.release_ordinal),)
        else:
            fences = pending
        for record in fences:
            if block:
                record.barrier_event.synchronize()
            elif not record.barrier_event.query():
                return False
        for record in pending:
            if record.role.startswith(('fc1', 'fc2')) or session['step_plan'].get('strict_zero_copy', False):
                bank = session['resource_capacity'].physical_key(BankKey(record.role, record.bank_index))
                owner = record.generation if record.successor is None else record.successor
                if session['bank_owners'].get(bank) != owner:
                    raise RuntimeError('bank ownership changed before release')
        for record in pending:
            _complete_release(session, record)
        return True
    except BaseException as error:
        # Keep the original error, backing and native events rooted. Submitted
        # collectives/ordinals cannot be rolled back or retried after failure.
        fail_stop(error, session, pending)
        raise


def release_batch(records):
    pending, fresh = _submit_releases(get_session(), records)
    confirm_releases(pending, fresh=fresh)


def defer_releases(records):
    from .plan_types import BankKey

    session = get_session()
    pending, _ = _submit_releases(session, records)
    banks = session.setdefault('pending_bank_releases', {})
    try:
        for record in pending:
            if record.role.startswith(('fc1', 'fc2')) or session['step_plan'].get('strict_zero_copy', False):
                key = session['resource_capacity'].physical_key(BankKey(record.role, record.bank_index))
                if banks.get(key, record) is not record:
                    raise RuntimeError('MoonEP FB already has a queued release for the bank')
                banks[key] = record
        observe_max(session, 'pending_bank_releases', len(banks))
    except BaseException as error:
        fail_stop(error, session, pending)
        raise
    return pending


def make_release_records(step_plan, key, banks, *, backward=False):
    slots = BACKWARD_SLOTS if backward else FORWARD_SLOTS
    generation = key.as_tuple()
    return tuple(
        ReleaseRecord(
            generation,
            kind,
            role,
            banks[position],
            get_operation_ordinal(step_plan, key, position, backward=backward, release=True),
        )
        for position, (kind, role) in enumerate(slots)
    )


def release_records(records, *, backward=False):
    order = BACKWARD_RELEASE_ORDER if backward else FORWARD_RELEASE_ORDER
    release_batch(tuple(records[position] for position in order if not records[position].released))


def defer_records(records, *, backward=False):
    order = BACKWARD_RELEASE_ORDER if backward else FORWARD_RELEASE_ORDER
    return defer_releases(tuple(records[position] for position in order if not records[position].released))


def validate_activation_alias(role, tensor, *, owner, generation, record):
    """Alias admission against the existing framework bank owner and manifest."""
    from .plan_types import BankKey

    session = get_session()
    if (
        record is None  # pylint: disable=too-many-boolean-expressions
        or generation is None
        or role not in ('Z1', 'Z2', 'Z3', 'Z4', 'R1')
        or record.role != role
        or record.generation != generation
        or record.released
        or record.kind != _KIND_BY_ROLE[role]
        or type(record.release_ordinal) is not int  # pylint: disable=unidiomatic-typecheck
    ):
        raise ValueError('activation belongs to stale or foreign release work')
    steps = session['step_plan']['q0_steps']
    index = record.release_ordinal - session['step_plan'].get('ordinal_base', 0)
    if (
        not 0 <= index < len(steps)
        or steps[index] != ('release', record.kind, generation)
        or type(record.bank_index) is not int  # pylint: disable=unidiomatic-typecheck
        or record.bank_index < 0
    ):
        raise ValueError('activation record differs from frozen release work')
    bank_key = BankKey(role, record.bank_index)
    if bank_key not in session['comm_buffers']:
        raise ValueError('activation bank is outside registered resources')
    bank = session['comm_buffers'][bank_key].hidden
    physical = session['resource_capacity'].physical_key(bank_key)
    if (
        session['bank_owners'].get(physical) != generation  # pylint: disable=too-many-boolean-expressions
        or tensor.dtype != bank.dtype
        or tensor.device != bank.device
        or tensor.ndim != bank.ndim
        or not 0 < tensor.shape[0] <= bank.shape[0]
        or tuple(tensor.shape[1:]) != tuple(bank.shape[1:])
        or tuple(tensor.stride()) != tuple(bank.stride())
        or tensor.data_ptr() != bank.data_ptr()
        or tensor.storage_offset() != bank.storage_offset()
    ):
        raise ValueError('STRICT-ZC activation must alias its exact live bank')
    acquired = isinstance(owner, BankKey)
    if (acquired and owner != bank_key) or (not acquired and (owner is None or owner is not record.event)):
        raise ValueError('activation bank role differs from its exact owner')
    return bank_key
