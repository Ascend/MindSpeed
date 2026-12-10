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

"""Deterministic pre-init bank sizing from exact lease/final-use intervals.

The FB schedule supplies intervals through each bank's final use. Setup owns
fixed physical pools; each schedule's interval demand must fit those pools.
"""

from dataclasses import dataclass, field
import hashlib
import heapq
import json

from .plan_types import BankKey


_DTYPE_BYTES = {"bf16": 2, "fp32": 4, "int32": 4}


@dataclass(frozen=True, slots=True)
class LeaseInterval:
    role: str
    generation: object
    start_ordinal: int
    end_ordinal: int
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True, slots=True)
class PoolSpec:
    count: int
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True, slots=True)
class CapacityPlan:
    pools: dict[str, PoolSpec]
    assignments: tuple[BankKey, ...]
    aliases: dict[str, str] = field(default_factory=dict)

    @property
    def physical_pools(self):
        return {role: spec for role, spec in self.pools.items() if role not in self.aliases}

    def physical_key(self, key):
        return BankKey(self.aliases.get(key.role, key.role), key.index)

    def manifest(self, *, granularity, topology=None):
        if type(granularity) is not int or granularity <= 0:  # pylint: disable=unidiomatic-typecheck
            raise ValueError("VMM granularity must be a positive integer")
        return {
            "schema": 2 if self.aliases else 1,
            "lane_count": 1,
            "granularity": granularity,
            **({"topology": dict(topology)} if topology is not None else {}),
            "banks": {
                role: {"count": spec.count, "shape": list(spec.shape), "dtype": spec.dtype}
                for role, spec in sorted(self.physical_pools.items())
            },
            **({"aliases": dict(self.aliases)} if self.aliases else {}),
        }

    def physical_bytes(self, granularity):
        if type(granularity) is not int or granularity <= 0:  # pylint: disable=unidiomatic-typecheck
            raise ValueError("VMM granularity must be a positive integer")
        total = 0
        for spec in self.physical_pools.values():
            logical = _DTYPE_BYTES[spec.dtype]
            for dimension in spec.shape:
                logical *= dimension
            total += spec.count * ((logical + granularity - 1) // granularity * granularity)
        return total


def derive_capacity(intervals, *, aliases=None):
    """Color half-open intervals, including explicitly shared physical pools.

    Intervals ending at T release their bank before intervals beginning at T.
    Equal-start intervals retain caller work order, which is the Q0 schedule's
    semantic order.  Shapes of one role may vary only within one rank; the
    physical bank uses the dimension-wise maximum shape.
    """
    intervals = tuple(intervals)
    aliases = dict(aliases or {})
    roles = {lease.role for lease in intervals if isinstance(lease, LeaseInterval)}
    if any(
        source not in roles or target not in roles or source == target or target in aliases
        for source, target in aliases.items()
    ):
        raise ValueError('bank aliases must name present roles and direct physical pools')
    grouped = {}
    for position, lease in enumerate(intervals):
        if not isinstance(lease, LeaseInterval):
            raise TypeError("expected LeaseInterval")
        if not isinstance(lease.role, str) or not lease.role:
            raise ValueError("lease role must be nonempty")
        if lease.generation is None or type(lease.start_ordinal) is not int or type(lease.end_ordinal) is not int:  # pylint: disable=unidiomatic-typecheck
            raise ValueError("lease needs exact generation and integer boundaries")
        if lease.start_ordinal < 0 or lease.end_ordinal <= lease.start_ordinal:
            raise ValueError("final use must follow acquisition")
        if (
            not isinstance(lease.shape, tuple)
            or not lease.shape
            or any(type(dimension) is not int or dimension <= 0 for dimension in lease.shape)  # pylint: disable=unidiomatic-typecheck
        ):
            raise ValueError("lease shape must contain positive integer dimensions")
        if lease.dtype not in _DTYPE_BYTES:
            raise ValueError("unsupported bank dtype")
        grouped.setdefault(aliases.get(lease.role, lease.role), []).append((position, lease))
    assignments = [None] * len(intervals)
    pools = {}
    for role, entries in grouped.items():
        dtype = entries[0][1].dtype
        rank = len(entries[0][1].shape)
        if any(lease.dtype != dtype or len(lease.shape) != rank for _, lease in entries):
            raise ValueError("one bank role needs one dtype and shape rank")
        shape = tuple(max(lease.shape[axis] for _, lease in entries) for axis in range(rank))
        active, free = [], []
        count = 0
        for position, lease in sorted(entries, key=lambda pair: (pair[1].start_ordinal, pair[0])):
            while active and active[0][0] <= lease.start_ordinal:
                _, available = heapq.heappop(active)
                heapq.heappush(free, available)
            if free:
                index = heapq.heappop(free)
            else:
                index = count
                count += 1
            assignments[position] = BankKey(lease.role, index)
            heapq.heappush(active, (lease.end_ordinal, index))
        pools[role] = PoolSpec(count, shape, dtype)
    for source, target in aliases.items():
        pools[source] = pools[target]
    return CapacityPlan(pools, tuple(assignments), aliases)


def manifest_digest(manifest):
    """Address-free digest; callers compare it before one-shot SHMEM init."""
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def local_token_capacity(tokens, *, tp_size=1, sequence_parallel=False):
    """Normalize the existing local token count for the sequence-parallel shard."""
    if type(tp_size) is not int or tp_size <= 0:  # pylint: disable=unidiomatic-typecheck
        raise ValueError('MoonEP requires positive TP size')
    factor = tp_size if sequence_parallel else 1
    if type(tokens) is not int or tokens <= 0 or tokens % factor:  # pylint: disable=unidiomatic-typecheck
        raise ValueError('MoonEP requires positive tokens divisible by the SP factor')
    return tokens // factor


def static_resource_capacity(layout, tokens, *, activation_zero_copy):
    """Allocate the supported FB upper bound without inventing microbatch work."""
    if type(tokens) is not int or tokens <= 0:  # pylint: disable=unidiomatic-typecheck
        raise ValueError('positive token capacity required')
    if not layout['has_moe']:
        return CapacityPlan({}, ())
    local_experts = layout['local_experts']
    fc1, fc2 = layout['projection_shapes']
    pools = {
        role: PoolSpec(count, (local_experts, *shape), dtype)
        for role, count, shape, dtype in (
            ('fc1_weight', 2, fc1, 'bf16'),
            ('fc2_weight', 2, fc2, 'bf16'),
            ('fc1_grad', 1, fc1, 'fp32'),
            ('fc2_grad', 1, fc2, 'fp32'),
        )
    }
    aliases = {}
    if activation_zero_copy:
        shape = (tokens * layout['topk'], layout['hidden'])
        pools.update({role: PoolSpec(1, shape, 'bf16') for role in ('Z1', 'R1', 'Z4', 'Z3', 'Z2')})
        aliases['Z2'] = 'Z3'
    return CapacityPlan(pools, (), aliases)


def admit_plan_capacity(needed, available, *, activation_zero_copy):
    """Check demand against fixed backing and keep the resource's alias identity."""
    pools = dict(needed.pools)
    aliases = dict(available.aliases) if activation_zero_copy else {}
    for source, target in aliases.items():
        if source in pools and target not in pools:
            pools[target] = pools[source]
    for role, spec in pools.items():
        if role in ('Z1', 'Z2', 'Z3', 'Z4', 'R1') and not activation_zero_copy:
            continue
        physical = aliases.get(role, role)
        limit = available.physical_pools.get(physical)
        if (
            limit is None
            or spec.dtype != limit.dtype
            or spec.count > limit.count
            or len(spec.shape) != len(limit.shape)
            or any(value > maximum for value, maximum in zip(spec.shape, limit.shape))
        ):
            raise ValueError(f'MoonEP plan exceeds initialized capacity: {role}')
    return CapacityPlan(
        pools, needed.assignments, {source: target for source, target in aliases.items() if source in pools}
    )
