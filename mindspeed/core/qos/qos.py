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

"""QoS (Quality of Service) communication domain management.

Computes communication domains and conflict degrees between overlapping
collectives, then configures per-domain bandwidth/priority limits so that
time-critical communication is not starved by background traffic.
"""

import os
import sys
import threading
import re
from logging import getLogger

from megatron.training import get_args
from mindspeed.log_config import log_rank_0
from mindspeed.core.qos.domain_info import (
    get_tensor_parallel_comm_domain,
    get_pipeline_parallel_comm_domain,
    get_data_parallel_comm_domain,
    get_context_parallel_comm_domain,
    get_expert_parallel_comm_domain,
    get_overlap_time_dict,
    get_overlap_space_dict,
)
from mindspeed.ops.npu_matmul_add import get_npu_version, NPUVersion

LOG = getLogger()

_DEFAULT_QOS = 4
_DEFAULT_QOS_HCCL_LOW = os.environ.get('QOS_HCCL_LOW', 2)
_DEFAULT_QOS_HCCL_MIDDLE = os.environ.get('QOS_HCCL_MIDDLE', 4)
_DEFAULT_QOS_HCCL_HIGH = os.environ.get('QOS_HCCL_HIGH', 6)

_DEFAULT_QOS_ROCE_LOW = os.environ.get('QOS_ROCE_LOW', 3)
_DEFAULT_QOS_ROCE_MIDDLE = os.environ.get('QOS_ROCE_MIDDLE', 4)
_DEFAULT_QOS_ROCE_HIGH = os.environ.get('QOS_ROCE_HIGH', 5)

hccl_qos_str_to_value = {
    'low': _DEFAULT_QOS_HCCL_LOW,
    'middle': _DEFAULT_QOS_HCCL_MIDDLE,
    'high': _DEFAULT_QOS_HCCL_HIGH,
}

roce_qos_str_to_value = {
    'low': _DEFAULT_QOS_ROCE_LOW,
    'middle': _DEFAULT_QOS_ROCE_MIDDLE,
    'high': _DEFAULT_QOS_ROCE_HIGH,
}

_PARALLEL_TYPES = [
    'dp',
    'dp-cp',
    'intra-dp-cp',
    'inter-dp-cp',
    'cp',
    'mp',
    'tp',
    'pp',
    'embd',
    'pos-embd',
    'tp-dp-cp',
    'tp-dp',
    'tp-cp',
    'ep',
    'ep-tp',
    'tp-ep-mp',
    'tp-ep-pp',
    'ep-dp',
    'hcp',
]

domains = ('tp', 'dp', 'pp', 'ep', 'cp')


class Qos:
    """Singleton facade for AI-QoS configuration.

    Parses manual or auto-computed per-domain schedules for composite parallel
    domains and maps them to HCCL/RoCE queue priorities used by the runtime.
    """

    _instance = None
    _lock = threading.Lock()
    _initialize = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                cls._instance = super(Qos, cls).__new__(cls)
        return cls._instance

    def __init__(self, hccl_queue_list=None, roce_queue_list=None):
        if Qos._initialize:
            return
        if hccl_queue_list is None:
            self.hccl_queue_list = [_DEFAULT_QOS_HCCL_LOW, _DEFAULT_QOS_HCCL_MIDDLE, _DEFAULT_QOS_HCCL_HIGH]
        if roce_queue_list is None:
            self.roce_queue_list = [_DEFAULT_QOS_ROCE_LOW, _DEFAULT_QOS_ROCE_MIDDLE, _DEFAULT_QOS_ROCE_HIGH]
        else:
            self.hccl_queue_list = hccl_queue_list
            self.roce_queue_list = roce_queue_list

        self.args = get_args()
        self.aiqos_mode = (
            self.args.aiqos_mode if hasattr(self.args, 'aiqos_mode') and self.args.aiqos_mode is not None else "auto"
        )
        if self.aiqos_mode.lower() not in ['auto', 'manual']:
            raise ValueError('aiqos mode must be "auto or manual"')
        self.roce_aiqos_schedule = {}
        self.hccl_aiqos_schedule = {}
        self.init_qos()
        Qos._initialize = True

    def init_qos(self):
        def parse_args(arg_str, target_dict):
            # Check if the input argument string is empty or None
            if arg_str is None or arg_str.strip() == "":
                raise ValueError("aiqos-schedule parameter cannot be empty")

            # Remove leading and trailing whitespace characters
            clean_str = arg_str.strip()

            # Define valid string values and update regex pattern to match them (case-insensitive)
            valid_values = r'(high|low|middle)'
            # Regex pattern: matches {key:value, key:value,...} format with valid string values
            pattern = rf'^\{{\s*([a-zA-Z0-9_-]+:\s*{valid_values}\s*(,\s*[a-zA-Z0-9_-]+:\s*{valid_values}\s*)*)?\}}$'

            # Validate the overall format with case-insensitive matching
            if not re.match(pattern, clean_str, re.IGNORECASE):
                raise ValueError(
                    f"Invalid aiqos-schedule format. Only {{key:value,key:value,...}} is supported (value must be high/low/middle). Current input: {arg_str}\n"
                    "Correct example: {tp:high,pp:low,dp:middle}"
                )

            # Remove the leading '{' and trailing '}' from the string
            clean_str = clean_str.lstrip('{').rstrip('}')

            # Split the string by comma, remove empty items and strip whitespace for each item
            items = [item.strip() for item in clean_str.split(',') if item.strip()]

            # Define the set of allowed valid values (lowercase for unified validation)
            allowed_values = {'high', 'low', 'middle'}
            seen_keys = set()
            # Iterate through each key-value pair for further validation and processing
            for item in items:
                # Ensure each item has exactly one colon (standard key:value format)
                if item.count(':') != 1:
                    raise ValueError(f"Invalid key-value pair format. Must be key:value. Current: {item}")

                # Split the item into key (parallel_type) and value, split only at the first colon
                parallel_type, value = item.split(':', 1)

                # Convert key to lowercase and strip whitespace for unified storage
                parallel_type = parallel_type.strip().lower()
                # Convert value to lowercase and strip whitespace for unified validation
                value_str = value.strip().lower()
                if parallel_type in seen_keys:
                    raise ValueError(
                        f"Duplicate parallel strategy '{parallel_type}' "
                        f"in --aiqos-schedule. Each strategy must be configured only once."
                    )

                seen_keys.add(parallel_type)
                # Validate if the value is in the allowed set
                if value_str not in allowed_values:
                    raise ValueError(
                        f"Invalid value for {parallel_type}. Only 'high', 'low', 'middle' are allowed. Current: {value_str}"
                    )

                # Store the valid key-value pair into the target dictionary
                target_dict[parallel_type] = value_str

        if self.aiqos_mode.lower() == 'manual':
            parse_args(self.args.aiqos_schedule, self.roce_aiqos_schedule)
            parse_args(self.args.aiqos_schedule, self.hccl_aiqos_schedule)
            for key, priority_str in self.roce_aiqos_schedule.items():
                priority_str_lower = priority_str.strip().lower()
                if priority_str_lower not in roce_qos_str_to_value:
                    raise ValueError(
                        f"Invalid QoS priority string: {priority_str}, only 'high'/'low'/'middle' are allowed"
                    )
                self.roce_aiqos_schedule[key] = roce_qos_str_to_value[priority_str_lower]

            for key, priority_str in self.hccl_aiqos_schedule.items():
                priority_str_lower = priority_str.strip().lower()
                if priority_str_lower not in hccl_qos_str_to_value:
                    raise ValueError(
                        f"Invalid QoS priority string: {priority_str}, only 'high'/'low'/'middle' are allowed"
                    )
                self.hccl_aiqos_schedule[key] = hccl_qos_str_to_value[priority_str_lower]
        elif self.aiqos_mode.lower() == 'auto':
            self.cal_auto_qos()
            self.init_domain_qos_schedule_rules()
        log_rank_0(LOG.info, f'qos roce schedule: {self.roce_aiqos_schedule}')
        if get_npu_version() in (NPUVersion.A3, NPUVersion.A5):
            log_rank_0(LOG.info, f'qos hccl schedule: {self.hccl_aiqos_schedule}')

    def set_parallel_roce_qos(self, parallel_type):
        if parallel_type is None:
            return _DEFAULT_QOS
        if not self.args.aiqos_enable_roce:
            return _DEFAULT_QOS
        if parallel_type.lower() not in _PARALLEL_TYPES or parallel_type.lower() not in self.roce_aiqos_schedule:
            return _DEFAULT_QOS
        return self.roce_aiqos_schedule[parallel_type.lower()]

    def set_parallel_hccl_qos(self, parallel_type):
        if parallel_type is None:
            return _DEFAULT_QOS
        if parallel_type.lower() not in _PARALLEL_TYPES or parallel_type.lower() not in self.hccl_aiqos_schedule:
            return _DEFAULT_QOS
        return self.hccl_aiqos_schedule[parallel_type.lower()]

    def cal_auto_qos(self):
        parallel_comm_domain_list = [
            get_tensor_parallel_comm_domain(),
            get_data_parallel_comm_domain(),
            get_pipeline_parallel_comm_domain(),
            get_expert_parallel_comm_domain(),
            get_context_parallel_comm_domain(),
        ]

        if get_npu_version() == NPUVersion.A5:
            from mindspeed.core.qos.a5_node_qos import cal_a5_auto_qos

            time_overlap = get_overlap_time_dict()
            qos_res = cal_a5_auto_qos(
                parallel_comm_domain_list,
                time_overlap,
                tuple(self.hccl_queue_list),
                queue_nums=len(self.hccl_queue_list),
            )
            for parallel_type, qos in qos_res.items():
                self.hccl_aiqos_schedule[parallel_type] = qos
            return

        domain_partition_information = {
            key: domain.rank_list for key, domain in zip(domains, parallel_comm_domain_list)
        }

        if self.args.aiqos_enable_roce:
            roce_qos_res = self.combination(parallel_comm_domain_list, domain_partition_information, link_type="ROCE")
            for parallel_type, qos in roce_qos_res.items():
                self.roce_aiqos_schedule[parallel_type] = qos

        hccl_qos_res = self.combination(parallel_comm_domain_list, domain_partition_information, link_type="SDMA")
        for parallel_type, qos in hccl_qos_res.items():
            self.hccl_aiqos_schedule[parallel_type] = qos

    def combination(self, parallel_comm_domain_list=None, domain_partition_information=None, link_type="SDMA"):
        """Find the queue assignment with minimal communication conflict degree.

        Enumerates ordered partitions of the parallel domains into at most the
        available number of queues, scores each partition, and converts the best
        partition into a per-domain QoS schedule.
        """
        if parallel_comm_domain_list is None or domain_partition_information is None:
            raise ValueError("parallel_comm_domain_list  or domain_partition_information is None")
        domain_nums = len(parallel_comm_domain_list)
        queue_nums = 0
        if link_type == "ROCE":
            queue_nums = len(self.roce_queue_list)
        elif link_type == "SDMA":
            queue_nums = len(self.hccl_queue_list)
        time_overlap = get_overlap_time_dict()
        space_overlap = get_overlap_space_dict(domain_partition_information, link_type=link_type)
        comb = generate_distributions(domain_nums, queue_nums)
        min_single_comb = comb[0]
        degree = sys.maxsize
        for each_comb in comb:
            cur_degree = cal_conflict_degree(each_comb, parallel_comm_domain_list, time_overlap, space_overlap)
            if cur_degree < degree:
                degree = cur_degree
                min_single_comb = each_comb
        min_single_comb_log_info = [[domains[idx] for idx in num_list] for num_list in min_single_comb]
        log_rank_0(LOG.info, f'{link_type} min_single_comb: {min_single_comb_log_info}')
        return self.auto_qos_priority(min_single_comb, parallel_comm_domain_list, link_type=link_type)

    def auto_qos_priority(self, min_single_comb, parallel_comm_domain_list, link_type="SDMA"):
        """Score each queue by its non-overlapping communication ratio and map
        queues to QoS values (highest ratio first).
        """
        rate = [0] * len(min_single_comb)
        for each_queue in min_single_comb:
            sum_comm_amount = 0
            sum_comm_amount_no_overlap = 0
            for each_flow in each_queue:
                sum_comm_amount += parallel_comm_domain_list[each_flow].comm_amount
                sum_comm_amount_no_overlap += parallel_comm_domain_list[each_flow].comm_amount_no_overlap
            if sum_comm_amount == 0:
                continue
            cur_rate = sum_comm_amount_no_overlap / sum_comm_amount
            rate[min_single_comb.index(each_queue)] = cur_rate
        sorted_rate = dict(sorted(zip(rate, min_single_comb), key=lambda x: x[0], reverse=True))
        length = len(sorted_rate)
        qos_res = {}
        queue_index = 1 if length <= 2 else 0
        q_list = self.hccl_queue_list if link_type == "SDMA" else self.roce_queue_list
        if not q_list:
            raise ValueError(f"Queue list is empty for link_type '{link_type}'.")
        for value in sorted_rate.values():
            for flow in value:
                qos_res[domains[flow]] = q_list[queue_index]
            queue_index += 1
        return qos_res

    def init_domain_qos_schedule_rules(self):
        # Composite domains inherit base-domain QoS values; tp-ep-mp takes the
        # stronger of pp and tp values, and ep-dp/tp-ep-pp get their own entries
        # only when expert parallelism is enabled.
        if self.args.num_experts is None:
            self.hccl_aiqos_schedule['dp-cp'] = self.hccl_aiqos_schedule['dp']
            self.hccl_aiqos_schedule['mp'] = self.hccl_aiqos_schedule['pp']
        else:
            self.hccl_aiqos_schedule['dp-cp'] = self.hccl_aiqos_schedule['dp']
            self.hccl_aiqos_schedule['ep-dp'] = self.hccl_aiqos_schedule['dp']
            self.hccl_aiqos_schedule['mp'] = self.hccl_aiqos_schedule['pp']
            self.hccl_aiqos_schedule['tp-ep-pp'] = self.hccl_aiqos_schedule['pp']
            self.hccl_aiqos_schedule['tp-ep-mp'] = max(self.hccl_aiqos_schedule['pp'], self.hccl_aiqos_schedule['tp'])

        if not self.args.aiqos_enable_roce or not self.roce_aiqos_schedule:
            return
        if self.args.num_experts is None:
            self.roce_aiqos_schedule['dp-cp'] = self.roce_aiqos_schedule['dp']
            self.roce_aiqos_schedule['mp'] = self.roce_aiqos_schedule['pp']
            return
        self.roce_aiqos_schedule['dp-cp'] = self.roce_aiqos_schedule['dp']
        self.roce_aiqos_schedule['ep-dp'] = self.roce_aiqos_schedule['dp']
        self.roce_aiqos_schedule['mp'] = self.roce_aiqos_schedule['pp']
        self.roce_aiqos_schedule['tp-ep-pp'] = self.roce_aiqos_schedule['pp']
        self.roce_aiqos_schedule['tp-ep-mp'] = max(self.roce_aiqos_schedule['pp'], self.roce_aiqos_schedule['tp'])


def generate_distributions(m, n):
    """Enumerate all ordered partitions of range(m) into at most n non-empty groups."""
    if m < 0 or n < 0:
        return []

    results = []
    groups = []

    def dfs(idx):
        if idx == m:
            results.append([group[:] for group in groups])
            return

        for group in groups:
            if group and group[-1] < idx:
                group.append(idx)
                dfs(idx + 1)
                group.pop()

        if len(groups) < n:
            groups.append([idx])
            dfs(idx + 1)
            groups.pop()

    dfs(0)
    return results


def cal_conflict_degree(single_comb_info, parallel_comm_domain_list, time_overlap, space_overlap):
    """Sum the smaller communication amount for every pair of flows in the same
    queue that overlap in both time and space; lower degree means less contention.
    """
    degree = 0
    for each_queue in single_comb_info:
        for i, elem_i in enumerate(each_queue):
            for j, elem_j in enumerate(each_queue[i + 1 :], start=i + 1):
                key = (domains[elem_i], domains[elem_j])
                conflict_state = time_overlap[key] * space_overlap[key]
                if conflict_state == 1:
                    degree += min(parallel_comm_domain_list[i].comm_amount, parallel_comm_domain_list[j].comm_amount)
    return degree
