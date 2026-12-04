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

"""MindSpeed-to-TENPU runtime options for context-parallel attention."""

from functools import wraps


def set_tenpu_cp_runtime_options(attention, args):
    """Attach MindSpeed-only CP options to a TENPU attention instance.

    Megatron forwards the public CP process-group arguments to TENPU, but the
    double-ring window, send/recv overlap and ALiBi initialization are MindSpeed
    extensions. TENPU reads these attributes when preparing each Ring forward.
    """
    attention.cp_window_size = int(getattr(args, "cp_window_size", 1))
    attention.use_cp_send_recv_overlap = bool(getattr(args, "use_cp_send_recv_overlap", False))
    attention.megatron_cp_in_bnsd = bool(getattr(args, "megatron_cp_in_bnsd", False))

    # ``a2a+p2p`` applies the window to its p2p subgroup.  Preserve both the
    # public Megatron hierarchy and the legacy spelling so TENPU can derive
    # that subgroup without consulting MindSpeed global arguments.
    hierarchy = getattr(args, "hierarchical_context_parallel_sizes", None)
    attention.hierarchical_context_parallel_sizes = hierarchy
    attention.ulysses_degree_in_cp = (
        hierarchy[0] if hierarchy and len(hierarchy) == 2 else getattr(args, "ulysses_degree_in_cp", None)
    )

    if int(getattr(args, "context_parallel_size", 1)) > 1 and getattr(args, "position_embedding_type", None) == "alibi":
        from mindspeed.core.transformer.flash_attention.alibi.alibi import AlibiForFusionAttnSingleton

        # Like MindSpeed master, pass global Q heads: the helper selects this
        # TP rank's slopes. Megatron has already initialized self.config here.
        attention.pse_type = args.alibi_fusion_attn_type
        attention.pse = AlibiForFusionAttnSingleton.get_alibi_slopes_for_fusion_attn(
            attention.config.num_attention_heads
        )


def te_dot_product_attention_init_wrapper(init_func):
    """Publish MindSpeed CP options after Megatron creates TENPU attention."""

    @wraps(init_func)
    def wrapper(self, *args, **kwargs):
        init_func(self, *args, **kwargs)

        # Import lazily: this module is registered before Megatron finishes
        # importing, while the global argument namespace is available by the
        # time a model attention module is constructed.
        from mindspeed.args_utils import get_full_args

        set_tenpu_cp_runtime_options(self, get_full_args())

    return wrapper
