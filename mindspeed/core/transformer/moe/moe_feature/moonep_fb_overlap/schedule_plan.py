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

"""Compile frozen Q0 work, bank assignments and operation ordinals for MoonEP FB."""

from itertools import islice, zip_longest
from types import MappingProxyType

from .plan_types import GenerationKey


# Slot positions describe bank roles. Release order follows Q0 submission
# order within each call, which differs from backward slot position order.
FORWARD_SLOTS = (
    ('DISPATCH', 'Z1'),
    ('PREFETCH_FC1', 'fc1_weight'),
    ('PREFETCH_FC2', 'fc2_weight'),
    ('COMBINE', 'Z2'),
)
BACKWARD_SLOTS = (
    ('DISPATCH_BWD', 'Z3'),
    ('PREFETCH_FC2', 'fc2_weight'),
    ('PREFETCH_FC1', 'fc1_weight'),
    ('REDISPATCH', 'R1'),
    ('COMBINE_BWD', 'Z4'),
    ('REDUCE_FC2', 'fc2_grad'),
    ('REDUCE_FC1', 'fc1_grad'),
)
FORWARD_RELEASE_ORDER = tuple(range(len(FORWARD_SLOTS)))
BACKWARD_RELEASE_ORDER = (0, 2, 1, 3, 4, 6, 5)


def get_moonep_pipeline_work(
    pp_rank, num_microbatches, pipeline_size=2, chunks=2, *, use_layout=False, group_size=None
):
    """Build exact work from the same coordinates/table and warmup as original FB."""
    from ..fb_overlap.vpp_schedules import (
        get_interleaved_coordinates,
        get_interleaved_warmup_base,
        get_layout_warmup,
        get_schedule_table,
    )

    if (
        any(type(value) is not int for value in (pp_rank, num_microbatches, pipeline_size, chunks))  # pylint: disable=too-many-boolean-expressions,unidiomatic-typecheck
        or pipeline_size < 2
        or not 0 <= pp_rank < pipeline_size
        or chunks < 1
        or num_microbatches < pipeline_size
        or num_microbatches % pipeline_size
    ):
        raise ValueError('regular pipeline work requires positive chunks and microbatches divisible by PP')

    if use_layout:
        group_size = pipeline_size if group_size is None else group_size
        if type(group_size) is not int or group_size <= 0:  # pylint: disable=unidiomatic-typecheck
            raise ValueError('layout requires a positive microbatch group size')
        table = get_schedule_table(num_microbatches, chunks, group_size)
        forward = tuple((chunk, mb) for mb, chunk in table)
        backward = tuple((chunks - chunk - 1, mb) for mb, chunk in table)
        warmup = get_layout_warmup(pp_rank, num_microbatches, pipeline_size, chunks, group_size)
    else:
        warmup = get_interleaved_warmup_base(pp_rank, num_microbatches, pipeline_size, chunks) + 1
        forward = tuple(
            get_interleaved_coordinates(index, pipeline_size, chunks) for index in range(num_microbatches * chunks)
        )
        backward = tuple(
            get_interleaved_coordinates(index, pipeline_size, chunks, forward=False)
            for index in range(num_microbatches * chunks)
        )
    total = num_microbatches * chunks
    if warmup > total:
        raise ValueError('original FB warmup exceeds total forward work; no exact MoonEP work can be compiled')
    paired = total - warmup
    return (
        tuple((coord, None) for coord in forward[:warmup])
        + tuple(zip(forward[warmup:], backward[:paired]))
        + tuple((None, coord) for coord in backward[paired:])
    )


def compile_q0_plan(
    keys,
    *,
    tokens,
    hidden,
    topk,
    local_experts,
    projection_shapes,
    backward_keys=(),
    pipeline=None,
    recompute=None,
    dense_layers=(),
):
    """Freeze FB training work, or forward-only work when no backward is needed."""
    if pipeline is not None and pipeline.get('num_microbatches_with_partial_activation_checkpoints') is not None:
        raise ValueError('MoonEP FB does not support partial activation checkpoints')
    dense_layers = tuple(dense_layers)
    keys = tuple(keys)
    if not keys or any(type(key) is not GenerationKey for key in keys):  # pylint: disable=unidiomatic-typecheck
        raise TypeError("provide nonempty exact GenerationKey work")
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate forward generation")
    backward_keys = tuple(backward_keys)
    if len(set(backward_keys)) != len(backward_keys) or any(key not in keys for key in backward_keys):
        raise ValueError("backward work must select unique frozen forward keys")
    for key in keys:
        if (
            any(
                type(value) is not int or value < 0  # pylint: disable=unidiomatic-typecheck
                for value in (key.step_id, key.pp_rank, key.vpp_chunk, key.microbatch_id, key.replay_id)
            )
            or not isinstance(key.layer_key, str)
            or not key.layer_key
        ):
            raise ValueError("invalid generation coordinates")
        if (pipeline is None and (key.pp_rank or key.vpp_chunk)) or key.replay_id or key.step_id != keys[0].step_id:
            raise ValueError("initial work requires one session epoch and matching pipeline coordinates")
    if any(type(value) is not int or value <= 0 for value in (tokens, hidden, topk, local_experts)):  # pylint: disable=unidiomatic-typecheck
        raise ValueError("positive integer forward layout required")
    from .capacity import LeaseInterval, derive_capacity
    from .plan_types import OperationKind

    shapes = tuple(tuple(shape) for shape in projection_shapes)
    if (
        len(shapes) != 2  # pylint: disable=too-many-boolean-expressions
        or any(len(shape) != 2 for shape in shapes)
        or any(type(dim) is not int or dim <= 0 for shape in shapes for dim in shape)  # pylint: disable=unidiomatic-typecheck
        or shapes[0][1] != hidden
        or shapes[1][0] != hidden
        or shapes[0][0] != 2 * shapes[1][1]
    ):
        raise ValueError("MoonEP requires standard bias-free SwiGLU projection shapes")
    if recompute and not backward_keys:
        raise ValueError('recompute requires explicit training backward work')
    if backward_keys or pipeline is not None:
        return _compile_paired_q0(
            keys,
            backward_keys,
            tokens,
            hidden,
            topk,
            local_experts,
            shapes,
            pipeline=pipeline,
            recompute=recompute,
            dense_layers=dense_layers,
        )
    kinds = tuple(OperationKind(kind) for kind, _ in FORWARD_SLOTS)
    roles = tuple(role for _, role in FORWARD_SLOTS)
    forward_slots = len(FORWARD_SLOTS)
    bank_shapes = (
        (tokens * topk, hidden),
        (local_experts, *shapes[0]),
        (local_experts, *shapes[1]),
        (tokens * topk, hidden),
    )
    intervals, steps, forward_ordinals = [], [], {}
    for index, key in enumerate(keys):
        if key.layer_key in dense_layers:
            continue
        base, generation = len(steps), key.as_tuple()
        forward_ordinals[key] = tuple(range(base, base + 2 * forward_slots))
        steps.extend(("submit", kind, generation) for kind in kinds)
        steps.extend(("release", kinds[position], generation) for position in FORWARD_RELEASE_ORDER)
        for position, (role, shape) in enumerate(zip(roles, bank_shapes)):
            intervals.append(
                LeaseInterval(role, generation, base + position, base + forward_slots + position + 1, shape, "bf16")
            )
    backward_bases, backward_ordinals = {}, {}
    capacity = derive_capacity(intervals)
    routed_keys = tuple(key for key in keys if key.layer_key not in dense_layers)
    forward_banks = {
        key: tuple(bank.index for bank in capacity.assignments[i * forward_slots : (i + 1) * forward_slots])
        for i, key in enumerate(routed_keys)
    }
    banks = tuple(forward_banks.get(key, ()) for key in keys)
    backward_banks = {}
    return MappingProxyType(
        dict(
            keys=keys,
            capacity=capacity,
            q0_steps=tuple(steps),
            banks=banks,
            backward_keys=backward_keys,
            backward_bases=backward_bases,
            backward_ordinals=MappingProxyType(backward_ordinals),
            backward_banks=backward_banks,
            projection_shapes=shapes,
            local_experts=local_experts,
            input_shape=(tokens, hidden),
            topk=topk,
            **(
                dict(dense_layers=dense_layers, forward_ordinals=MappingProxyType(forward_ordinals))
                if dense_layers
                else {}
            ),
        )
    )


def _compile_paired_q0(
    keys, backward_keys, tokens, hidden, topk, local_experts, shapes, *, pipeline=None, recompute=None, dense_layers=()
):
    """Derive layer F/B cycles from the outer work and freeze Q0 rows/capacity."""
    from .capacity import LeaseInterval, derive_capacity
    from .plan_types import OperationKind

    if pipeline is not None:
        pp_rank, microbatches, chunks, work = (pipeline[name] for name in ('pp_rank', 'microbatches', 'chunks', 'work'))
        chunks = tuple(tuple(chunk) for chunk in chunks)
        pp_size = pipeline.get('pipeline_size', 2)
        forward_only = bool(pipeline.get('forward_only', False))
        if (
            not chunks
            or any(not chunk for chunk in chunks)
            or (not pipeline.get('use_layout', False) and any(len(chunk) != len(chunks[0]) for chunk in chunks))
            or len(set(name for chunk in chunks for name in chunk)) != sum(map(len, chunks))
        ):
            raise ValueError('unsupported regular PP/VPP work')
        forward_keys, reverse_keys, cycles = iter(keys), iter(backward_keys), []
        for forward, backward in work:
            f = () if forward is None else tuple(islice(forward_keys, len(chunks[forward[0]])))
            b = () if backward is None else tuple(islice(reverse_keys, len(chunks[backward[0]])))
            # Match original Block: pair available layers, then finish the remaining F or B.
            cycles.extend(zip_longest(f, b))
        cycles = tuple(cycles)
        if pipeline.get('cp_recipe'):
            raise ValueError('MoonEP overlap requires context parallel size 1')
        pipeline = dict(
            pp_rank=pp_rank,
            pipeline_size=pp_size,
            microbatches=microbatches,
            chunks=chunks,
            use_layout=bool(pipeline.get('use_layout', False)),
            group_size=pipeline.get('group_size'),
            **(dict(forward_only=True) if forward_only else {}),
            work=tuple(tuple(None if coord is None else tuple(coord) for coord in pair) for pair in work),
        )
        layers = sum(map(len, chunks))
    else:
        layers = sum(key.microbatch_id == 0 for key in keys)
    microbatches = len(keys) // layers if layers else 0
    if (
        pipeline is None  # pylint: disable=too-many-boolean-expressions
        and (
            layers < 1
            or microbatches < 1
            or len(keys) != microbatches * layers
            or tuple(key.microbatch_id for key in keys)
            != tuple(mb for mb in range(microbatches) for _ in range(layers))
            or len({key.layer_key for key in keys[:layers]}) != layers
            or any(
                tuple(key.layer_key for key in keys[index : index + layers])
                != tuple(key.layer_key for key in keys[:layers])
                for index in range(layers, len(keys), layers)
            )
            or backward_keys
            != tuple(key for index in range(0, len(keys), layers) for key in reversed(keys[index : index + layers]))
        )
    ):
        raise ValueError("paired work requires complete positive layer/microbatch work with reversed B layers")
    if pipeline is None:
        # The PP1 engine warms up one complete block, pairs subsequent block
        # forwards with the preceding backward, then drains the final block.
        cycles = (
            tuple((key, None) for key in keys[:layers])
            + tuple(
                (keys[layers * mb + layer], keys[layers * (mb - 1) + layers - 1 - layer])
                for mb in range(1, microbatches)
                for layer in range(layers)
            )
            + tuple((None, key) for key in reversed(keys[-layers:]))
        )
    primal_keys = keys
    replay_of = {}
    groups = tuple(tuple(group) for group in (recompute or ()))
    chunks = pipeline['chunks'] if pipeline else (tuple(key.layer_key for key in keys[:layers]),)
    names = [name for group in groups for name in group]
    if len(set(names)) != len(names) or any(
        len(group) != 1 or not any(group[0] in chunk for chunk in chunks) for group in groups
    ):
        raise ValueError('fixed recompute requires unique single-layer segments within a chunk')
    if groups:
        from dataclasses import replace

        checkpoint_layers = set(names)
        lowered = []
        for forward, backward in cycles:
            if backward is not None:
                if backward.layer_key in checkpoint_layers:
                    replay = replace(backward, replay_id=1)
                    replay_of[replay] = backward
                    lowered.append((replay, None))
                    backward = replay
            lowered.append((forward, backward))
        cycles = tuple(lowered)
        keys = tuple(f for f, _ in cycles if f is not None)
        backward_keys = tuple(b for _, b in cycles if b is not None)
        if not set(replay_of) <= set(backward_keys):
            raise ValueError('recompute does not cover exact backward work')
    forward_kinds = tuple(OperationKind(kind) for kind, _ in FORWARD_SLOTS)
    backward_kinds = tuple(OperationKind(kind) for kind, _ in BACKWARD_SLOTS)
    steps, forward_ordinals, backward_ordinals = [], {}, {}

    def append_q0_step(action, key, position, backward):
        kinds = backward_kinds if backward else forward_kinds
        target = backward_ordinals if backward else forward_ordinals
        values = target.setdefault(key, [None] * (2 * len(kinds)))
        values[position + (len(kinds) if action == "release" else 0)] = len(steps)
        steps.append((action, kinds[position], key.as_tuple()))

    for forward, backward in cycles:
        forward = forward if forward is not None and forward.layer_key not in dense_layers else None
        backward = backward if backward is not None and backward.layer_key not in dense_layers else None
        # Z3 covers F attention/router. Weight prefetch and R1 then cover
        # shared dX/dW before F dispatch; event positions stay canonical.
        if backward is not None:
            for position in (0, 2, 1, 3):
                append_q0_step("submit", backward, position, True)
        if forward is not None:
            append_q0_step("submit", forward, 0, False)
        if forward is not None:
            for position in (1, 2):
                append_q0_step("submit", forward, position, False)
        if backward is not None:
            append_q0_step("submit", backward, 4, True)
            # Delayed FC2/FC1 dW has consumed Z3/R1 before the reductions.
            # Retire Z3 here, including its EP fence, before F can acquire Z2.
            append_q0_step("release", backward, 0, True)
            for position in (6, 5):
                append_q0_step("submit", backward, position, True)
        if forward is not None:
            append_q0_step("submit", forward, 3, False)
        if backward is not None:
            for position in BACKWARD_RELEASE_ORDER:
                if position != 0:
                    append_q0_step("release", backward, position, True)
        if forward is not None:
            for position in FORWARD_RELEASE_ORDER:
                append_q0_step("release", forward, position, False)
    forward_roles = tuple(role for _, role in FORWARD_SLOTS)
    backward_roles = tuple(role for _, role in BACKWARD_SLOTS)
    activation = (tokens * topk, hidden)
    fc1_bank_shape, fc2_bank_shape = (local_experts, *shapes[0]), (local_experts, *shapes[1])
    intervals = []
    for work, roles, layouts in (
        (forward_ordinals, forward_roles, (activation, fc1_bank_shape, fc2_bank_shape, activation)),
        (
            backward_ordinals,
            backward_roles,
            (activation, fc2_bank_shape, fc1_bank_shape, activation, activation, fc2_bank_shape, fc1_bank_shape),
        ),
    ):
        for key, ordinals in work.items():
            for position, (role, shape) in enumerate(zip(roles, layouts)):
                # Q0 submits acquire dispatch/weight banks. Q1 writers acquire
                # activation/grad banks before the next Q0 combine/reduce ordinal;
                # both dW writers precede the first (FC1) reduce. A pending native
                # release retains this interval and its ordinal until closure.
                start_ordinal = min(ordinals[5:7]) if role.endswith('_grad') else ordinals[position]
                intervals.append(
                    LeaseInterval(
                        role,
                        key.as_tuple(),
                        start_ordinal,
                        ordinals[len(roles) + position] + 1,
                        shape,
                        "fp32" if role.endswith("_grad") else "bf16",
                    )
                )
    roles = {lease.role for lease in intervals}
    capacity = derive_capacity(intervals, aliases={'Z2': 'Z3'} if {'Z2', 'Z3'} <= roles else {})
    forward_banks, backward_banks, cursor = {}, {}, 0
    for work, roles, target in (
        (forward_ordinals, forward_roles, forward_banks),
        (backward_ordinals, backward_roles, backward_banks),
    ):
        for key in work:
            target[key] = tuple(bank.index for bank in capacity.assignments[cursor : cursor + len(roles)])
            cursor += len(roles)
    return MappingProxyType(
        dict(
            microbatches=microbatches,
            layers=layers,
            keys=keys,
            backward_keys=backward_keys,
            cycles=cycles,
            forward_ordinals=MappingProxyType({k: tuple(v) for k, v in forward_ordinals.items()}),
            backward_ordinals=MappingProxyType({k: tuple(v) for k, v in backward_ordinals.items()}),
            banks=tuple(forward_banks.get(key, ()) for key in keys),
            backward_banks=MappingProxyType(backward_banks),
            backward_bases=MappingProxyType({k: min(v) for k, v in backward_ordinals.items()}),
            capacity=capacity,
            q0_steps=tuple(steps),
            projection_shapes=shapes,
            local_experts=local_experts,
            input_shape=(tokens, hidden),
            topk=topk,
            **(dict(dense_layers=tuple(dense_layers)) if dense_layers else {}),
            projections=("routed_fc1", "routed_fc2"),
            redispatch_purpose="routed_dw_activation",
            zero_input="reject",
            empty_payload="same native kind and ordinal",
            **({"pipeline": MappingProxyType(dict(pipeline))} if pipeline is not None else {}),
            **(
                dict(primal_keys=primal_keys, recompute=groups, replay_of=MappingProxyType(replay_of)) if groups else {}
            ),
        )
    )


def get_operation_ordinal(step_plan, key, position, *, backward=False, release=False):
    offset = step_plan.get("ordinal_base", 0)
    if backward:
        values = step_plan["backward_ordinals"][key]
        return offset + values[position + (len(BACKWARD_SLOTS) if release else 0)]
    forward_slots = len(FORWARD_SLOTS)
    if "forward_ordinals" in step_plan:
        values = step_plan["forward_ordinals"][key]
        return offset + values[position + (forward_slots if release else 0)]
    return offset + step_plan["keys"].index(key) * (2 * forward_slots) + position + (forward_slots if release else 0)


def compile_layer_plan(layout, *, microbatch_ids, tokens, step_id=0, backward_keys=(), pipeline=None):
    """Compile actual work using the setup-owned model layout; allocate nothing."""
    ids = tuple(microbatch_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('provide unique nonempty microbatch ids')
    if pipeline is None:
        keys = tuple(GenerationKey(step_id, 0, 0, name, mb) for mb in ids for name in layout['names'])
    else:
        keys, backward_keys = [], []
        for forward, backward in pipeline['work']:
            if forward is not None:
                keys.extend(
                    GenerationKey(step_id, pipeline['pp_rank'], forward[0], name, forward[1])
                    for name in pipeline['chunks'][forward[0]]
                )
            if backward is not None:
                backward_keys.extend(
                    GenerationKey(step_id, pipeline['pp_rank'], backward[0], name, backward[1])
                    for name in reversed(pipeline['chunks'][backward[0]])
                )
        keys, backward_keys = tuple(keys), tuple(backward_keys)
    segments = layout['recompute'] if backward_keys else ()
    step_plan = compile_q0_plan(
        keys,
        tokens=tokens,
        hidden=layout['hidden'],
        topk=layout['topk'],
        local_experts=layout['local_experts'],
        projection_shapes=layout['projection_shapes'],
        backward_keys=backward_keys,
        pipeline=pipeline,
        recompute=segments,
        dense_layers=layout['dense_layers'],
    )
    return step_plan


def compile_step_plan(
    layout, *, num_microbatches, tokens, step_id=0, forward_only=False, pipeline=None, eval_group_size=None
):
    """Generate one schedule's work from the setup-owned layout description."""
    if pipeline is not None:
        pipeline = dict(pipeline, microbatches=num_microbatches)
        if forward_only:
            from megatron.core.pipeline_parallel.schedules import get_schedule_table

            pipeline.update(
                forward_only=True,
                work=tuple(
                    ((chunk, mb), None)
                    for mb, chunk in get_schedule_table(
                        num_microbatches,
                        len(pipeline['chunks']),
                        pipeline['pipeline_size'] if eval_group_size is None else eval_group_size,
                    )
                ),
            )
        else:
            pipeline['work'] = get_moonep_pipeline_work(
                pipeline['pp_rank'],
                num_microbatches,
                pipeline['pipeline_size'],
                len(pipeline['chunks']),
                use_layout=pipeline.get('use_layout', False),
                group_size=pipeline.get('group_size'),
            )
    backward = (
        ()
        if forward_only or pipeline is not None
        else tuple(
            GenerationKey(step_id, 0, 0, name, mb)
            for mb in range(num_microbatches)
            for name in reversed(layout['names'])
        )
    )
    return compile_layer_plan(
        layout,
        microbatch_ids=range(num_microbatches),
        tokens=tokens,
        step_id=step_id,
        backward_keys=backward,
        pipeline=pipeline,
    )


def advance_step_plan(step_plan):
    """Advance the frozen template without recompiling or touching physical pools."""
    from collections.abc import Mapping
    from dataclasses import replace

    # One advanced object per logical key in this call; never retained across steps.
    advanced_keys = {}

    def advance(value):
        if type(value) is GenerationKey:  # pylint: disable=unidiomatic-typecheck
            key = advanced_keys.get(value)
            if key is None:
                key = advanced_keys[value] = replace(value, step_id=value.step_id + 1)
            return key
        if isinstance(value, Mapping):
            return MappingProxyType({advance(key): advance(item) for key, item in value.items()})
        if isinstance(value, tuple):
            return tuple(advance(item) for item in value)
        return value

    new = {name: advance(value) for name, value in step_plan.items() if name != 'q0_steps'}
    new['q0_steps'] = tuple(
        (action, kind, (generation[0] + 1, *generation[1:])) for action, kind, generation in step_plan['q0_steps']
    )
    return MappingProxyType(new)
