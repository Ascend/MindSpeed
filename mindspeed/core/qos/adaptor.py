# coding=utf-8
# Copyright 2024 Huawei Technologies Co., Ltd.
# Copyright (c) 2022-2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from functools import wraps
from logging import getLogger

import torch_npu

from megatron.training import get_args
from mindspeed.core.qos.qos import Qos
from mindspeed.log_config import log_rank_0
from mindspeed.ops.npu_matmul_add import get_npu_version, NPUVersion

LOG = getLogger(__name__)

# Map get_nccl_options(pg_name, ...) to QoS parallel_type.
# Covers Megatron create_group path and MindSpeed direct new_group paths.
PG_NAME_TO_PARALLEL_TYPE = {
    # Megatron core groups
    'dp': 'dp',
    'dp_cp': 'dp-cp',
    'intra_dp_cp': 'intra-dp-cp',
    'inter_dp_cp': 'inter-dp-cp',
    'cp': 'cp',
    'hcp': 'hcp',
    'mp': 'mp',
    'tp': 'tp',
    'pp': 'pp',
    'embd': 'embd',
    'pos_embd': 'pos-embd',
    'tp_dp_cp': 'tp-dp-cp',
    'tp_dp': 'tp-dp',
    'tp_cp': 'tp-cp',
    'ep': 'ep',
    'ep_tp': 'ep-tp',
    'tp_ep_mp': 'tp-ep-mp',
    'tp_ep_pp': 'tp-ep-pp',
    'ep_dp': 'ep-dp',
    # MindSpeed extensions that call torch.distributed.new_group directly
    'cp2': 'cp',
    'cp_ulysses': 'cp',
    'cp_ring': 'cp',
    'cp_ring_intra': 'cp',
    'cp_ring_intra_overlap': 'cp',
    'pp_new_stream': 'pp',
    'exp': 'ep',
    'tp_exp': 'tp-ep-mp',
    'inner_dp': 'dp',
    'nd1_dim1': 'tp',
    'nd1_dim2': 'tp',
    'nd2_dim1': 'tp',
    'nd2_dim2': 'tp',
    'ag_x_sd_rcv_overlap': 'tp',
    'ag_y_sd_rcv_overlap': 'tp',
}


def resolve_parallel_type(pg_name):
    """Map a Megatron/MindSpeed process-group name to its QoS parallel type."""
    if pg_name is None:
        return None
    return PG_NAME_TO_PARALLEL_TYPE.get(pg_name)


def apply_qos_to_pg_options(pg_options, parallel_type):
    """Inject QoS fields into ProcessGroupHCCL options. Returns the options object."""
    if pg_options is None or not hasattr(pg_options, 'hccl_config'):
        pg_options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()

    ai_qos = Qos()
    roce_qos = ai_qos.set_parallel_roce_qos(parallel_type)
    hccl_qos = ai_qos.set_parallel_hccl_qos(parallel_type)
    if not (0 <= roce_qos <= 7) or not (0 <= hccl_qos <= 7):
        error_msg_parts = []
        if not (0 <= roce_qos <= 7):
            error_msg_parts.append(f"roce_qos={roce_qos} (valid range: 0-7)")
        if not (0 <= hccl_qos <= 7):
            error_msg_parts.append(f"hccl_qos={hccl_qos} (valid range: 0-7)")
        raise ValueError(f"Invalid QoS value for parallel type '{parallel_type}'! " + " | ".join(error_msg_parts))

    qos_config = {}
    args = get_args()
    npu_version = get_npu_version()
    if npu_version == NPUVersion.A5:
        qos_config['hccl_sdma_qos'] = hccl_qos
        log_rank_0(LOG.info, f"{parallel_type} hccl_qos: {hccl_qos}")
    elif npu_version == NPUVersion.A3:
        qos_config['hccl_sdma_qos'] = hccl_qos
        if args.aiqos_enable_roce:
            qos_config['qos_service_level'] = roce_qos
            qos_config['qos_traffic_class'] = roce_qos * 32
            log_rank_0(LOG.info, f"{parallel_type} roce_qos: {roce_qos}, hccl_qos: {hccl_qos}")
        else:
            log_rank_0(LOG.info, f"{parallel_type} hccl_qos: {hccl_qos}")
    else:
        qos_config['qos_service_level'] = roce_qos
        qos_config['qos_traffic_class'] = roce_qos * 32
        log_rank_0(LOG.info, f"{parallel_type} roce_qos: {roce_qos}")

    # Other features may have already written settings such as hccl_buffer_size
    # into hccl_config. Copy those settings first instead of replacing them.
    #
    # getattr(..., None) returns None when hccl_config does not exist.
    # `or {}` turns None (or an empty value) into an empty dictionary.
    # dict(...) creates a new dictionary so the original one is not modified
    # directly while the QoS settings are being added.
    merged_config = dict(getattr(pg_options, 'hccl_config', None) or {})

    # Add the QoS settings to the copied configuration. If the same key already
    # exists, the QoS value takes precedence because update() is called last.
    merged_config.update(qos_config)

    # Assign the complete configuration back to the HCCL process-group options.
    pg_options.hccl_config = merged_config
    return pg_options


def get_nccl_options_qos_wrapper(get_nccl_options):
    """Wrap megatron.core.parallel_state.get_nccl_options to inject HCCL QoS."""

    @wraps(get_nccl_options)
    def wrapper(pg_name, nccl_comm_cfgs):
        options = get_nccl_options(pg_name, nccl_comm_cfgs)

        parallel_type = resolve_parallel_type(pg_name)
        if parallel_type is None:
            return options

        return apply_qos_to_pg_options(options, parallel_type)

    return wrapper
