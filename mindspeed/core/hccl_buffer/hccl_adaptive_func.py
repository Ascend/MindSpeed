# Copyright 2025 Huawei Technologies Co., Ltd.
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

import math

_HCCL_GROUP_BUFFER = {}
_HCCL_OP_MODE = {}


# Megatron 0.18 renamed or split several process groups. Keep the master
# configuration names as aliases so existing launch scripts continue to apply
# to the corresponding 0.18 groups. An explicitly configured 0.18 name always
# takes precedence over its alias.
_HCCL_GROUP_ALIASES = {
    "ep": ("exp",),
    "ep_dp": ("dp_modulo_exp", "dp"),
    "ep_tp": ("tp_exp",),
    "hcp": ("cp",),
    "inter_dp_cp": ("dp_cp",),
    "inter_ep_dp": ("ep_dp", "dp_modulo_exp", "dp"),
    "inner_dp": ("dp",),
    "intra_dist_opt_instance": ("dp",),
    "intra_dp_cp": ("dp_cp",),
    "intra_ep_dp": ("ep_dp", "dp_modulo_exp", "dp"),
    "pos_embd": ("embd",),
    "tp_ep_mp": ("mp_exp",),
    "tp_ep_pp": ("mp_exp",),
}


_SUPPORTED_HCCL_GROUPS = {
    "dp",
    "dp_cp",
    "cp",
    "mp",
    "mp_exp",
    "tp",
    "pp",
    "embd",
    "tp_dp_cp",
    "tp_dp",
    "tp_cp",
    "tp_exp",
    "tp_ep_mp",
    "exp",
    "ep",
    "dp_modulo_exp",
    "pp_new_stream",
    "cp2",
    "cp_ulysses",
    "cp_ring",
    "cp_ring_intra",
    "cp_ring_intra_overlap",
    "nd1_dim1",
    "ag_x_sd_rcv_overlap",
    "nd1_dim2",
    "ag_y_sd_rcv_overlap",
    "nd2_dim1",
    "nd2_dim2",
    "default_group",
    # Megatron 0.18 process groups.
    "ep_dp",
    "ep_tp",
    "hcp",
    "inter_dp_cp",
    "inter_ep_dp",
    "inner_dp",
    "intra_dist_opt_instance",
    "intra_dp_cp",
    "intra_ep_dp",
    "pos_embd",
    "tp_ep_pp",
}


def _parse_key_value_string(input_string, target_dict, dict_name="config"):
    if input_string is None or not input_string:
        return

    # a string seperated by ';' will result in a error for running verl, so "," is added to support that case
    parts = input_string.split(';') if "," not in input_string else input_string.split(',')

    for part in parts:
        key_value = part.split(':')
        if len(key_value) == 2:
            key = key_value[0].strip().replace(' ', '')
            value_str = key_value[1].strip().replace(' ', '')

            if key in _SUPPORTED_HCCL_GROUPS:
                try:
                    value = int(value_str)
                    if value <= 0:
                        raise RuntimeError(f"Value {value} for key '{key}' must be greater than 0")
                    target_dict[key] = value
                except ValueError as e:
                    raise RuntimeError(f"'{value_str}' is not a valid positive integer for key '{key}'") from e
            else:
                raise RuntimeError(f"Key '{key}' is not allowed in {dict_name}")
        else:
            raise RuntimeError(
                f"The value format of {dict_name} is not valid. Expected 'key:value' pairs separated by ';'"
            )


def parse_hccl_buffer_string(hccl_group_buffer):
    """Parse ``group:size`` pairs into the process-group buffer table."""
    _parse_key_value_string(hccl_group_buffer, _HCCL_GROUP_BUFFER, "--hccl-group-buffer")


def parse_hccl_op_mode_string(hccl_op_mode_string):
    """Parse ``group:mode`` pairs into the process-group op-mode table."""
    _parse_key_value_string(hccl_op_mode_string, _HCCL_OP_MODE, "--hccl-op-mode")


def get_hccl_group_config(target_dict, pg_name):
    """Return an explicit group value or its Megatron 0.18 compatibility alias."""
    if pg_name in target_dict:
        return target_dict[pg_name]
    for alias in _HCCL_GROUP_ALIASES.get(pg_name, ()):
        if alias in target_dict:
            return target_dict[alias]
    return None


def hccl_buffer_auto_adaptive(args):
    """Fill ``_HCCL_GROUP_BUFFER`` from model shape, parallelism and dispatcher settings."""
    seq_length = args.seq_length
    micro_batch_size = args.micro_batch_size
    hidden_size = args.hidden_size

    context_parallel_size = args.context_parallel_size
    tensor_model_parallel_size = args.tensor_model_parallel_size
    expert_model_parallel_size = args.expert_model_parallel_size

    moe_router_topk = args.moe_router_topk
    moe_token_dispatcher_type = args.moe_token_dispatcher_type

    context_parallel_algo = args.context_parallel_algo
    num_attention_heads = args.num_attention_heads
    group_query_attention = args.group_query_attention
    num_query_groups = args.num_query_groups

    # The DP group, DP-CP group, and DP-EP group .Here, we take the default value of 200M.

    # Calculation of the maximum communication volume of the TP group.
    if moe_token_dispatcher_type is not None and moe_token_dispatcher_type == 'alltoall_seq':  # nosec B105
        # No MoE + no SP: AllReduce MaxComm S/CP * B * H * 2; no MoE + SP: AllGather MaxComm S/CP * B * H
        hccl_tp_buffer_size_mlp = 2 * math.ceil(
            seq_length / context_parallel_size * micro_batch_size * hidden_size / 1024 / 1024
        )
        if args.sequence_parallel:
            _HCCL_GROUP_BUFFER['tp'] = hccl_tp_buffer_size_mlp
        else:
            _HCCL_GROUP_BUFFER['tp'] = hccl_tp_buffer_size_mlp * 2
        # MOE and AlltoAll_seq MaxComm: (S/CP/TP * B * H * topK).
        if args.hccl_ep_group_buffer_adaptive_factor > 0:
            hccl_tp_buffer_size_moe = 2 * math.ceil(
                args.hccl_ep_group_buffer_adaptive_factor
                * seq_length
                / context_parallel_size
                / tensor_model_parallel_size
                * micro_batch_size
                * hidden_size
                / 1024
                / 1024
                * moe_router_topk
            )
        else:
            hccl_tp_buffer_size_moe = 200
        _HCCL_GROUP_BUFFER['tp'] = max(hccl_tp_buffer_size_moe, _HCCL_GROUP_BUFFER['tp'])
    else:
        # MoE + SP: AllReduce MaxComm S/CP * B * H * 2; no MoE + SP: AllGather MaxComm S/CP * B * H
        hccl_tp_buffer_size_mlp = 2 * math.ceil(
            seq_length / context_parallel_size * micro_batch_size * hidden_size / 1024 / 1024
        )
        if args.sequence_parallel:
            _HCCL_GROUP_BUFFER['tp'] = hccl_tp_buffer_size_mlp
        else:
            _HCCL_GROUP_BUFFER['tp'] = hccl_tp_buffer_size_mlp * 2

    # Calculation of the maximum communication volume of the PP group.
    # P2P MaxComm::S/CP/TP * B *H
    if args.sequence_parallel:
        hccl_pp_buffer_size = 2 * math.ceil(
            seq_length
            / context_parallel_size
            / tensor_model_parallel_size
            * micro_batch_size
            * hidden_size
            / 1024
            / 1024
        )
    else:
        hccl_pp_buffer_size = 2 * math.ceil(
            seq_length / context_parallel_size * micro_batch_size * hidden_size / 1024 / 1024
        )
    _HCCL_GROUP_BUFFER['pp'] = hccl_pp_buffer_size
    _HCCL_GROUP_BUFFER['pp_new_stream'] = hccl_pp_buffer_size

    # MP & MP-EXP groups for optimizer, based on num of zero gradients and max grad_norm. Just set a constant (default 10M).
    # It won't be used after the distributed optimizer is enabled.
    _HCCL_GROUP_BUFFER['mp'] = 10
    _HCCL_GROUP_BUFFER['mp_exp'] = 10

    # Calculation of the maximum communication volume of the EP group.
    # Moe of alltoall_seq, MaxComm:S/CP/TP * B * H * Topk
    if args.hccl_ep_group_buffer_adaptive_factor > 0:
        hccl_ep_buffer_size = 2 * math.ceil(
            seq_length
            / context_parallel_size
            / tensor_model_parallel_size
            * micro_batch_size
            * hidden_size
            / 1024
            / 1024
            * moe_router_topk
        )
    else:
        hccl_ep_buffer_size = 200
    _HCCL_GROUP_BUFFER['exp'] = hccl_ep_buffer_size

    # Calculation of the maximum communication volume of the EP-TP group.
    # Moe of allgather, MaxComm:S/CP/TP * B * H * EP * TP
    # Moe of alltoall_seq + moe-tp-extend-ep , MaxComm:S/CP/TP * B * H * topK
    if moe_token_dispatcher_type is not None and moe_token_dispatcher_type == 'allgather':  # nosec B105
        if args.hccl_ep_group_buffer_adaptive_factor > 0:
            hccl_tp_ep_buffer_size = 2 * math.ceil(
                args.hccl_ep_group_buffer_adaptive_factor
                * seq_length
                / context_parallel_size
                * micro_batch_size
                * hidden_size
                * expert_model_parallel_size
                / 1024
                / 1024
            )
        else:
            hccl_tp_ep_buffer_size = 200
        _HCCL_GROUP_BUFFER['tp_exp'] = hccl_tp_ep_buffer_size
    elif (
        moe_token_dispatcher_type is not None and moe_token_dispatcher_type == 'alltoall_seq' and args.moe_tp_extend_ep  # nosec B105
    ):
        if args.hccl_ep_group_buffer_adaptive_factor > 0:
            hccl_tp_ep_buffer_size = 2 * math.ceil(
                args.hccl_ep_group_buffer_adaptive_factor
                * seq_length
                / context_parallel_size
                / tensor_model_parallel_size
                * micro_batch_size
                * hidden_size
                * moe_router_topk
                / 1024
                / 1024
            )
        else:
            hccl_tp_ep_buffer_size = 200
        _HCCL_GROUP_BUFFER['tp_exp'] = hccl_tp_ep_buffer_size

    # TP-CP group in 8.0 for seq count by experts & Router bal_loss. Small comm vol, set const (default 10M).
    _HCCL_GROUP_BUFFER['tp_cp'] = 10

    # Calculate the maximum communication volume of the CP, CP2, CP_Ring and CP_Ulysses groups.
    # RingAttention CP, SendRecv: MaxComm S/CP * B * (H / headcount * GQA / TP) * 2
    # Ulysses CP, All2All: MaxComm S/CP * B * (H / TP)
    # CP_ulysess & CP_ring like CP in max comm. CP2 is half of CP.
    if context_parallel_algo == 'ulysses_cp_algo' or context_parallel_algo is None:
        hccl_cp_buffer_size = 2 * math.ceil(
            seq_length
            / context_parallel_size
            * micro_batch_size
            * hidden_size
            / tensor_model_parallel_size
            / 1024
            / 1024
        )
        _HCCL_GROUP_BUFFER['cp'] = hccl_cp_buffer_size
    elif context_parallel_algo == 'megatron_cp_algo':
        if group_query_attention:
            hccl_cp2_buffer_size = 2 * math.ceil(
                seq_length
                / context_parallel_size
                * micro_batch_size
                * hidden_size
                / num_attention_heads
                * num_query_groups
                / tensor_model_parallel_size
                / 1024
                / 1024
            )
            hccl_cp_buffer_size = (
                2
                * 2
                * math.ceil(
                    seq_length
                    / context_parallel_size
                    * micro_batch_size
                    * hidden_size
                    / num_attention_heads
                    * num_query_groups
                    / tensor_model_parallel_size
                    / 1024
                    / 1024
                )
            )
        else:
            hccl_cp2_buffer_size = 2 * math.ceil(
                seq_length
                / context_parallel_size
                * micro_batch_size
                * hidden_size
                / num_attention_heads
                / tensor_model_parallel_size
                / 1024
                / 1024
            )
            hccl_cp_buffer_size = (
                2
                * 2
                * math.ceil(
                    seq_length
                    / context_parallel_size
                    * micro_batch_size
                    * hidden_size
                    / num_attention_heads
                    / tensor_model_parallel_size
                    / 1024
                    / 1024
                )
            )

        if args.cp_window_size > 1:
            if args.use_cp_send_recv_overlap:
                _HCCL_GROUP_BUFFER['cp2'] = hccl_cp2_buffer_size
                _HCCL_GROUP_BUFFER['cp'] = hccl_cp2_buffer_size
                _HCCL_GROUP_BUFFER['cp_ring_intra'] = hccl_cp2_buffer_size
                _HCCL_GROUP_BUFFER['cp_ring_intra_overlap'] = hccl_cp2_buffer_size
            else:
                _HCCL_GROUP_BUFFER['cp'] = hccl_cp_buffer_size
                _HCCL_GROUP_BUFFER['cp_ring_intra'] = hccl_cp_buffer_size
        else:
            if args.use_cp_send_recv_overlap:
                _HCCL_GROUP_BUFFER['cp2'] = hccl_cp2_buffer_size
                _HCCL_GROUP_BUFFER['cp'] = hccl_cp2_buffer_size
            else:
                _HCCL_GROUP_BUFFER['cp'] = hccl_cp_buffer_size
    elif context_parallel_algo == 'hybrid_cp_algo':
        ulysses_context_parallel_size = args.ulysses_degree_in_cp
        ring_context_parallel_size = context_parallel_size / ulysses_context_parallel_size
        hccl_cp_ulysess_buffer_size = 2 * math.ceil(
            seq_length
            / ulysses_context_parallel_size
            * micro_batch_size
            * hidden_size
            / tensor_model_parallel_size
            / 1024
            / 1024
        )
        if group_query_attention:
            hccl_cp_ring_buffer_size = 2 * math.ceil(
                seq_length
                / ring_context_parallel_size
                * micro_batch_size
                * hidden_size
                / num_attention_heads
                * num_query_groups
                / tensor_model_parallel_size
                / 1024
                / 1024
            )
        else:
            hccl_cp_ring_buffer_size = 2 * math.ceil(
                seq_length
                / ring_context_parallel_size
                * micro_batch_size
                * hidden_size
                / num_attention_heads
                / tensor_model_parallel_size
                / 1024
                / 1024
            )
        if args.cp_window_size > 1:
            if args.use_cp_send_recv_overlap:
                _HCCL_GROUP_BUFFER['cp_ulysses'] = hccl_cp_ulysess_buffer_size
                _HCCL_GROUP_BUFFER['cp_ring'] = hccl_cp_ring_buffer_size
                _HCCL_GROUP_BUFFER['cp2'] = hccl_cp_ring_buffer_size
                _HCCL_GROUP_BUFFER['cp_ring_intra'] = hccl_cp_ring_buffer_size
                _HCCL_GROUP_BUFFER['cp_ring_intra_overlap'] = hccl_cp_ring_buffer_size
                # The CP group is used to calculate losses. The traffic volume is very small and is given a fixed value of 10M.
                _HCCL_GROUP_BUFFER['cp'] = 10
            else:
                _HCCL_GROUP_BUFFER['cp_ulysses'] = hccl_cp_ulysess_buffer_size
                _HCCL_GROUP_BUFFER['cp_ring'] = hccl_cp_ring_buffer_size * 2
                _HCCL_GROUP_BUFFER['cp_ring_intra'] = hccl_cp_ring_buffer_size * 2
                # The CP group is used to calculate losses. The traffic volume is very small and is given a fixed value of 10M.
                _HCCL_GROUP_BUFFER['cp'] = 10
        else:
            if args.use_cp_send_recv_overlap:
                _HCCL_GROUP_BUFFER['cp_ulysses'] = hccl_cp_ulysess_buffer_size
                _HCCL_GROUP_BUFFER['cp_ring'] = hccl_cp_ring_buffer_size
                _HCCL_GROUP_BUFFER['cp2'] = hccl_cp_ring_buffer_size
                # The CP group is used to calculate losses. The traffic volume is very small and is given a fixed value of 10M.
                _HCCL_GROUP_BUFFER['cp'] = 10
            else:
                _HCCL_GROUP_BUFFER['cp_ulysses'] = hccl_cp_ulysess_buffer_size
                _HCCL_GROUP_BUFFER['cp_ring'] = hccl_cp_ring_buffer_size * 2
                # The CP group is used to calculate losses. The traffic volume is very small and is given a fixed value of 10M.
                _HCCL_GROUP_BUFFER['cp'] = 10
