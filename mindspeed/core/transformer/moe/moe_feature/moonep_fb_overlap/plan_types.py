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

"""Address-free schedule/capacity values; no operation or lifetime protocol."""

from dataclasses import dataclass
from enum import Enum


class OperationKind(str, Enum):
    PLAN_DISPATCH = "PLAN_DISPATCH"
    DISPATCH = "DISPATCH"
    PREFETCH_FC1 = "PREFETCH_FC1"
    PREFETCH_FC2 = "PREFETCH_FC2"
    COMBINE = "COMBINE"
    DISPATCH_BWD = "DISPATCH_BWD"
    REDISPATCH = "REDISPATCH"
    REDUCE_FC2 = "REDUCE_FC2"
    REDUCE_FC1 = "REDUCE_FC1"
    COMBINE_BWD = "COMBINE_BWD"
    EMPTY = "EMPTY"


@dataclass(frozen=True, slots=True)
class BankKey:
    role: str
    index: int


@dataclass(frozen=True)
class GenerationKey:
    """Rank-comparable identity for one forward or replay execution."""

    step_id: int
    pp_rank: int
    vpp_chunk: int
    layer_key: str
    microbatch_id: int
    replay_id: int = 0

    def as_tuple(self):
        return (self.step_id, self.pp_rank, self.vpp_chunk, self.layer_key, self.microbatch_id, self.replay_id)
