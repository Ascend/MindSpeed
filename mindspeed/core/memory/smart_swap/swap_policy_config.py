# Copyright 2024-2025 Huawei Technologies Co., Ltd.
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

from enum import Enum, auto


class SwapPolicyPref(Enum):
    """
    Available swap policy preference.
    BETTER_PERFORMANCE:
        Swap all swappable activation tensors to save more memory. Overlap memcpy and computation to maximize
        performance.
    BETTER_MEMORY_SAVING:
        Swap optimizer and all swappable activation tensors to save memory. May cause significant performance
        degradation due to event wait.
    """

    BETTER_PERFORMANCE = auto()
    BETTER_MEMORY_SAVING = auto()


class SwapPolicyConfig:
    def __init__(self):
        # utils
        self.rank = 0  # current global rank

        self.save_policy = False
        self.save_profiler_data = False

        self.print_level = 1  # print level: DEBUG=0, INFO=1, NONE=2
        self.print_rank = 0  # rank to print on; -1 prints on all ranks
        self.output_root_path = "./swap_output"

        # execution
        self.warmup_step = 2  # steps before entering SEARCHING_POLICY_STAGE
        self.stable_step = 3  # steps before entering STABLE_STAGE

        self.op_diff_thresh = 0.05
        self.tensor_size_thresh = 2**31 - 1

        self.enable_custom_record_stream = True
        self.free_stage_delay = 4  # delay forced release of swap-out memory by N stages
        self.swap_in_free_stage_delay = 2  # delay forced release of swap-in memory by N stages

        # bandwidth settings
        self.D2H_bandwidth = 64 / 2.5 * 1000
        self.H2D_bandwidth = 64 / 2.5 * 1000

        # memory target settings
        # OOM mode: target = device max memory - redundant_memory; if OOM swaps still
        # occur, redundant_memory increases by adjust_memory per step (lowering the target).
        # Non-OOM mode: target_mode=True uses target_memory; False only reduces by
        # reduction_memory.
        self.target_mode = False
        self.reduction_memory = 3 * 1024 * 1024 * 1024  # manual reduction target
        self.target_memory = 40 * 1024 * 1024 * 1024  # manual memory target
        self.tensor_size_filter = 20 * 1024 * 1024  # tensors smaller than 20MB are not candidates

        self.redundant_memory = 2 * 1024 * 1024 * 1024
        self.size_coverage_weight = 2  # weight of size relative to coverage
        self.adjust_memory = 300 * 1024 * 1024  # automatic step to adjust redundant_memory
        self.adjust_step_duration = 1  # multiplier on measured step duration, min over history
        self.adjust_size_coverage_weight = 0  # increment applied to size_coverage_weight

        self.policy_v2 = True
        self.policy_pref = SwapPolicyPref.BETTER_PERFORMANCE  # swap policy preference
        self.swap_bucket_size = -1  # per-layer swap tensor size in bytes; < 0 selects all
        self.num_attn_layers_per_stage = 1  # layers per SwapStage; default 1 attention layer

    def __str__(self):
        return str(self.__dict__)


swap_policy_config = SwapPolicyConfig()
