# Copyright 2025 Huawei Technologies Co., Ltd.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from dataclasses import dataclass
from typing import Optional, Union

import torch

try:
    from einops import rearrange

    HAVE_EINOPS = True
except ImportError:
    HAVE_EINOPS = False

from megatron.core import tensor_parallel
from megatron.core.dist_checkpointing.mapping import (
    ShardedStateDict,
    ShardedTensor,
    ShardedTensorFactory,
)
from megatron.core.dist_checkpointing.utils import apply_prefix_mapping
from megatron.core.models.backends import BackendSpecProvider
from megatron.core.models.common.embeddings import apply_rotary_pos_emb
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    fine_grained_offloading_group_commit,
    fine_grained_offloading_group_start,
    FineGrainedActivationOffloadingInterface,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig
from megatron.core.utils import deprecate_inference_params, get_pg_size
from megatron.core.transformer.experimental_attention_variant.dsa import (
    bwd_fused_indexer_loss_naive as _megatron_bwd_fused_indexer_loss_naive,
    DSAIndexer,
    DSAIndexerSubmodules,
    DSAttention,
    DSAttentionSubmodules,
)
from megatron.core.transformer.multi_latent_attention import (
    MLASelfAttention,
    MLASelfAttentionSubmodules,
)
from megatron.core.transformer.multi_latent_attention import MultiLatentAttention

try:
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TELinear
    from megatron.core.post_training.modelopt.layers import Linear

    HAVE_TE = True
except ImportError:
    TEColumnParallelLinear, TELinear, Linear, set_save_original_input = None, None, None, None
    HAVE_TE = False

from mindspeed.args_utils import get_full_args as get_args
from mindspeed.core.transformer.experimental_attention_variant.dsa_rope import apply_rope_in_complex
from mindspeed.core.transformer.experimental_attention_variant.utils import expand_dsa_kv_heads


def bwd_fused_indexer_loss_naive_absorb(
    q,
    weights,
    k,
    query,
    key,
    topk_indices,
    softmax_scale,
    loss_coeff,
    sparse_loss,
    grad_loss,
    pg_collection,
):
    """Run Megatron's native indexer-loss backward with absorbed KV heads.

    Matrix absorption keeps the main-attention key in grouped-query form, commonly
    with one KV head, while Megatron's manual backward reshapes it using the query
    head count. Materialize the same KV-head expansion already used by the patched
    forward loss before delegating to Megatron's implementation.
    """
    if query.ndim != 4 or key.ndim != 4:
        raise ValueError(
            "DSA matrix-absorption backward expects query/key in [S, B, N, H] layout, "
            f"but got query.ndim={query.ndim}, key.ndim={key.ndim}."
        )
    key = expand_dsa_kv_heads(key, query.size(2))
    return _megatron_bwd_fused_indexer_loss_naive(
        q,
        weights,
        k,
        query,
        key,
        topk_indices,
        softmax_scale,
        loss_coeff,
        sparse_loss,
        grad_loss,
        pg_collection,
    )


def compute_dsa_indexer_loss(
    index_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    softmax_scale: float,
    loss_coeff: float,
    sparse_loss: bool,
    pg_collection: ProcessGroupCollection,
) -> torch.Tensor:
    """
    Extended to support a mismatched number of key and query heads.
    This enables functionality such as cross-attention with matrix absorption.
    """
    sq, b, np, hn = query.size()
    skv, b, nkv, hn = key.size()
    sk = key.size(0)
    key = expand_dsa_kv_heads(key, np)
    nkv = np

    # [sq, b, np, hn] -> [b, np, sq, hn] -> [b * np, sq, hn]
    query = query.permute(1, 2, 0, 3).reshape(b * np, sq, hn)
    # [sk, b, np, hn] -> [b, np, hn, sk] -> [b * np, hn, sk]
    key = key.permute(1, 2, 3, 0).reshape(b * nkv, hn, sk)
    # Compute attention scores [b * np, sq, sk]
    attention_scores = torch.bmm(query.float(), key.float()) * softmax_scale
    # Reshape to [b, np, sq, sk]
    attention_scores = attention_scores.reshape(b, np, sq, sk)

    # shape causal_mask [sq, sk]
    causal_mask = torch.triu(
        torch.full((sq, sk), float('-inf'), dtype=torch.float32, device=attention_scores.device),
        diagonal=1,
    )
    # shape index_mask [b, sq, sk]
    index_mask = torch.full((b, sq, sk), float("-inf"), dtype=torch.float32, device=causal_mask.device).scatter_(
        -1, topk_indices, 0
    )

    # [b, np, sq, skv] + [1, 1, sq, skv] -> [b, np, sq, skv]
    attention_scores += causal_mask.view(1, 1, sq, sk)
    if sparse_loss:
        # [b, np, sq, sk] + [b, 1, sq, sk] -> [b, np, sq, sk]
        attention_scores += index_mask.view(b, 1, sq, sk)
        # [b, sq, sk] + [b, sq, sk] -> [b, sq, sk]
        index_scores += index_mask

    # [b, np, sq, sk] -> [b, np, sq, sk]
    attention_scores = torch.nn.functional.softmax(attention_scores, dim=-1, dtype=torch.float32)
    # [b, sq, sk] -> [b, sq, sk]
    index_scores = torch.nn.functional.softmax(index_scores, dim=-1, dtype=torch.float32)

    # Sum attention scores across heads.
    # [batch, heads, seqlen_q, seqlen_k] -> [batch, seqlen_q, seqlen_k]
    attention_scores = attention_scores.sum(dim=1)
    if pg_collection.tp.size() > 1:
        # attention scores are scattered to TP ranks in head dimension.
        torch.distributed.all_reduce(attention_scores.contiguous(), group=pg_collection.tp)
    # L1 normalize target on the last dimension. Doesn't use abs() because attention_scores are
    # obtained from softmax so they are already non-negative.
    attention_scores = attention_scores / attention_scores.sum(dim=-1, keepdim=True)

    # Compute KL divergence: KL(target || index) = target(x) * log(target(x) / index(x))
    # shape kl_per_element [b, sq, sk]
    kl_per_element = attention_scores * (torch.log(attention_scores + 1e-10) - torch.log(index_scores + 1e-10))

    # [b, sq, sk] -> [b, sq] -> [1]
    # Each token has same weight in the loss.
    kl_div = kl_per_element.sum(dim=-1).mean()

    # Scale by coefficient.
    indexer_loss = kl_div * loss_coeff

    return indexer_loss


def unfused_dsa_fn(query, key, value, topk_indices, softmax_scale):
    """
    Extended to support a mismatched number of key and query heads.
    This enables functionality such as cross-attention with matrix absorption.
    """
    sq, b, np, hn = query.size()
    skv, b, nkv, hn = key.size()
    skv = key.size(0)
    hnv = value.size(3)
    key = expand_dsa_kv_heads(key, np)
    value = expand_dsa_kv_heads(value, np)
    nkv = np
    # ===================================
    # Raw attention scores [b, np, sq, skv]
    # ===================================
    # [sq, b, np, hn] -> [b, np, sq, hn] -> [b * np, sq, hn]
    query = query.permute(1, 2, 0, 3).reshape(b * np, sq, hn)
    # [skv, b, np, hn] -> [b, np, hn, skv] -> [b * np, hn, skv]
    key = key.permute(1, 2, 3, 0).reshape(b * nkv, hn, skv)
    # Compute attention scores [b * np, sq, skv]
    attention_scores = torch.bmm(query.float(), key.float()) * softmax_scale
    # Reshape to [b, np, sq, skv]
    attention_scores = attention_scores.reshape(b, np, sq, skv)

    # ===================================
    # Apply sparse mask from indexer
    # ===================================
    index_mask = torch.full((b, sq, skv), float("-inf"), device=attention_scores.device)
    index_mask.scatter_(-1, topk_indices, 0)
    causal_mask = torch.triu(
        torch.full((sq, skv), float('-inf'), dtype=torch.float32, device=index_mask.device),
        diagonal=1,
    )
    # [b, sq, skv] + [1, sq, skv] -> [b, sq, skv]
    index_mask += causal_mask.view(1, sq, skv)
    # [b, np, sq, skv] + [b, 1, sq, skv] -> [b, np, sq, skv]
    attention_scores += index_mask.unsqueeze(1)
    attention_scores = torch.nn.functional.softmax(attention_scores, dim=-1, dtype=torch.float32)

    # ===================================
    # Output
    # ===================================
    # [skv, b, np, hnv] -> [b, np, skv, hnv] -> [b * np, skv, hnv]
    value = value.permute(1, 2, 0, 3).reshape(b * nkv, skv, hnv)
    # Reshape attention_scores: [b, np, sq, skv] -> [b * np, sq, skv]
    attention_scores = attention_scores.reshape(b * np, sq, skv)
    # Compute output: [b * np, sq, hnv]
    output = torch.bmm(attention_scores.to(value.dtype), value)
    # Reshape output: [b * np, sq, hnv] -> [b, np, sq, hnv] -> [sq, b, np, hnv]
    output = output.reshape(b, np, sq, hnv).permute(2, 0, 1, 3).contiguous()
    # Flatten: [sq, b, np, hnv] -> [sq, b, np * hnv]
    output = output.reshape(sq, b, np * hnv)
    return output


@dataclass
class MLASelfAttentionAbsorbSubmodules:
    """Submodules for the MLA self-attention layer."""

    linear_q_proj: Union[ModuleSpec, type] = None
    linear_q_down_proj: Union[ModuleSpec, type] = None
    linear_q_up_proj: Union[ModuleSpec, type] = None
    linear_kv_down_proj: Union[ModuleSpec, type] = None
    linear_k_up_proj: Union[ModuleSpec, type] = None
    linear_v_up_proj: Union[ModuleSpec, type] = None
    core_attention: Union[ModuleSpec, type] = None
    linear_proj: Union[ModuleSpec, type] = None
    q_layernorm: Union[ModuleSpec, type] = None
    kv_layernorm: Union[ModuleSpec, type] = None


def get_dsa_module_spec_for_backend(
    config: TransformerConfig,
    backend: BackendSpecProvider = None,
) -> ModuleSpec:
    """Helper function to get module spec for Sparse Attention (matrix absorption variant).

    Aligned with Megatron's get_dsa_module_spec_for_backend signature and conventions.
    Matrix absorption keeps the independent K/V runtime parameters used by MindSpeed
    0.16. Its sharded state dict maps those parameters to Megatron 0.18's combined
    linear_kv_up_proj checkpoint tensor.
    """
    if not config.multi_latent_attention:
        raise RuntimeError("Currently only MLA supports sparse attention.")
    if config.qk_l2_norm is True:
        raise RuntimeError("qk_l2_norm is not supported with MLA.")

    # Absorb forward accesses .weight directly (bypasses module forward()),
    # so fused LayerNormColumnParallelLinear cannot be used — its internal
    # layer_norm_weight would never participate in the computation graph.
    # Use standalone layer_norm + column_parallel_linear instead.
    rms_norm = config.normalization == "RMSNorm"
    qk_norm = backend.layer_norm(rms_norm=rms_norm, for_qk=True) if config.qk_layernorm else IdentityOp
    linear_q_up_proj = backend.column_parallel_linear()
    linear_k_up_proj = backend.column_parallel_linear()
    linear_v_up_proj = backend.column_parallel_linear()
    q_layernorm = qk_norm
    kv_layernorm = qk_norm

    # Because TransformerEngine does not support sparse attention yet, we use local
    # implementation whether the backend is TransformerEngine or not.
    core_attention = ModuleSpec(
        module=DSAttention,
        submodules=DSAttentionSubmodules(
            indexer=ModuleSpec(
                module=DSAIndexer,
                submodules=DSAIndexerSubmodules(
                    linear_wq_b=backend.linear(),
                    linear_wk=backend.linear(),
                    k_norm=backend.layer_norm(rms_norm=False, for_qk=True),
                    linear_weights_proj=backend.linear(),
                ),
            )
        ),
    )

    attention = ModuleSpec(
        module=MLASelfAttentionAbsorb,
        params={"attn_mask_type": AttnMaskType.causal},
        submodules=MLASelfAttentionAbsorbSubmodules(
            linear_q_proj=backend.column_parallel_linear(),
            linear_q_down_proj=backend.linear(),
            linear_q_up_proj=linear_q_up_proj,
            linear_kv_down_proj=backend.linear(),
            linear_k_up_proj=linear_k_up_proj,
            linear_v_up_proj=linear_v_up_proj,
            core_attention=core_attention,
            linear_proj=backend.row_parallel_linear(),
            q_layernorm=q_layernorm,
            kv_layernorm=kv_layernorm,
        ),
    )

    # Set metainfo for block builder compatibility
    attention.metainfo["fuse_input_layernorm"] = False

    return attention


class MLASelfAttentionAbsorb(MLASelfAttention):
    """MLASelfAttention replacement performing training-time matrix absorption for DSA.

    Absorbs the KV projection weights into the query/latent path so the indexer and
    main attention operate on the compressed latent representation.
    """

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: MLASelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type=AttnMaskType.padding,
        cp_comm_type: Optional[str] = None,
        pg_collection: ProcessGroupCollection = None,
        pp_layer_offset: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()

        MultiLatentAttention.__init__(
            self,
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            attention_type="self",
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
            pp_layer_offset=pp_layer_offset,
            name=name,
        )

        if self.config.q_lora_rank is None:
            # Not projecting query
            self.linear_q_proj = build_module(
                submodules.linear_q_proj,
                self.config.hidden_size,
                self.config.num_attention_heads * self.q_head_dim,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name='q_proj',
                name=(name + ".linear_q_proj") if name is not None else None,
            )

        else:
            q_down_proj_kwargs = {}
            if submodules.linear_q_down_proj in [TELinear]:
                q_down_proj_kwargs['parallel_mode'] = 'duplicated'
            elif submodules.linear_q_down_proj in [
                Linear,
                TEColumnParallelLinear,
                ColumnParallelLinear,
            ]:
                q_down_proj_kwargs['gather_output'] = False
            else:
                raise ValueError(f"Unsupported linear_q_down_proj: {submodules.linear_q_down_proj}")

            self.linear_q_down_proj = build_module(
                submodules.linear_q_down_proj,
                self.config.hidden_size,
                self.config.q_lora_rank,
                config=self.config,
                init_method=self.config.init_method,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name='q_down_proj',
                skip_weight_param_allocation=False,
                tp_group=(pg_collection.tp if q_down_proj_kwargs.get('parallel_mode') != 'duplicated' else None),
                name=(name + ".linear_q_down_proj") if name is not None else None,
                **q_down_proj_kwargs,
            )

            self.linear_q_up_proj = build_module(
                submodules.linear_q_up_proj,
                self.config.q_lora_rank,
                self.config.num_attention_heads * self.q_head_dim,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name='q_up_proj',
                tp_group=pg_collection.tp,
                name=(name + ".linear_q_up_proj") if name is not None else None,
            )

        kv_down_proj_kwargs = {}
        if submodules.linear_kv_down_proj in [TELinear]:
            kv_down_proj_kwargs['parallel_mode'] = 'duplicated'
        elif submodules.linear_kv_down_proj in [
            Linear,
            TEColumnParallelLinear,
            ColumnParallelLinear,
        ]:
            kv_down_proj_kwargs['gather_output'] = False
        else:
            raise ValueError(f"Unsupported linear_kv_down_proj: {submodules.linear_kv_down_proj}")

        self.linear_kv_down_proj = build_module(
            submodules.linear_kv_down_proj,
            self.config.hidden_size,
            self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='kv_down_proj',
            skip_weight_param_allocation=False,
            tp_group=(pg_collection.tp if kv_down_proj_kwargs.get('parallel_mode') != 'duplicated' else None),
            name=(name + ".linear_kv_down_proj") if name is not None else None,
            **kv_down_proj_kwargs,
        )

        self.linear_k_up_proj = build_module(
            submodules.linear_k_up_proj,
            self.config.kv_lora_rank,
            self.config.num_attention_heads * self.config.qk_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='k_up_proj',
            tp_group=pg_collection.tp,
            name=(name + ".linear_k_up_proj") if name is not None else None,
        )

        self.linear_v_up_proj = build_module(
            submodules.linear_v_up_proj,
            self.config.kv_lora_rank,
            self.config.num_attention_heads * self.config.v_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='v_up_proj',
            tp_group=pg_collection.tp,
            name=(name + ".linear_v_up_proj") if name is not None else None,
        )

        if self.config.q_lora_rank is not None:
            self.q_layernorm = build_module(
                submodules.q_layernorm,
                hidden_size=self.config.q_lora_rank,
                config=self.config,
                eps=self.config.layernorm_epsilon,
            )

        self.kv_layernorm = build_module(
            submodules.kv_layernorm,
            hidden_size=self.config.kv_lora_rank,
            config=self.config,
            eps=self.config.layernorm_epsilon,
        )

    def _combine_split_kv_up_proj_weights(self, k_weight, v_weight):
        """Convert historical non-distributed MindSpeed split weights to Megatron layout."""
        num_heads = self.num_attention_heads_per_partition
        k_weight = k_weight.view(num_heads, self.config.qk_head_dim, self.config.kv_lora_rank)
        v_weight = v_weight.view(num_heads, self.config.v_head_dim, self.config.kv_lora_rank)
        return (
            torch.cat((k_weight, v_weight), dim=1)
            .contiguous()
            .view(
                num_heads * (self.config.qk_head_dim + self.config.v_head_dim),
                self.config.kv_lora_rank,
            )
        )

    def _split_combined_kv_up_proj_weight(self, weight):
        """Convert Megatron's per-head interleaved KV tensor to runtime K/V tensors."""
        num_heads = self.num_attention_heads_per_partition
        weight = weight.view(
            num_heads,
            self.config.qk_head_dim + self.config.v_head_dim,
            self.config.kv_lora_rank,
        )
        k_weight = (
            weight[:, : self.config.qk_head_dim, :]
            .contiguous()
            .view(num_heads * self.config.qk_head_dim, self.config.kv_lora_rank)
        )
        v_weight = (
            weight[:, self.config.qk_head_dim :, :]
            .contiguous()
            .view(num_heads * self.config.v_head_dim, self.config.kv_lora_rank)
        )
        return k_weight, v_weight

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load Megatron fused-norm keys and historical plain split KV state dicts."""
        if self.config.qk_layernorm:
            norm_projection_pairs = [("kv_layernorm", "linear_kv_up_proj")]
            if self.config.q_lora_rank is not None:
                norm_projection_pairs.append(("q_layernorm", "linear_q_up_proj"))

            for norm_name, projection_name in norm_projection_pairs:
                for parameter_name in ("weight", "bias"):
                    standalone_key = f"{prefix}{norm_name}.{parameter_name}"
                    fused_key = f"{prefix}{projection_name}.layer_norm_{parameter_name}"
                    if standalone_key not in state_dict and fused_key in state_dict:
                        state_dict[standalone_key] = state_dict.pop(fused_key)

                norm_module = getattr(self, norm_name)
                if type(norm_module).get_extra_state is not torch.nn.Module.get_extra_state:
                    state_dict.setdefault(f"{prefix}{norm_name}._extra_state", None)

        combined_key = f"{prefix}linear_kv_up_proj.weight"
        k_key = f"{prefix}linear_k_up_proj.weight"
        v_key = f"{prefix}linear_v_up_proj.weight"
        if combined_key in state_dict and k_key not in state_dict and v_key not in state_dict:
            state_dict[k_key], state_dict[v_key] = self._split_combined_kv_up_proj_weight(state_dict.pop(combined_key))

        combined_extra_state_key = f"{prefix}linear_kv_up_proj._extra_state"
        k_extra_state_key = f"{prefix}linear_k_up_proj._extra_state"
        v_extra_state_key = f"{prefix}linear_v_up_proj._extra_state"
        if combined_extra_state_key in state_dict:
            combined_extra_state = state_dict.pop(combined_extra_state_key)
            state_dict.setdefault(k_extra_state_key, combined_extra_state)
            state_dict.setdefault(v_extra_state_key, combined_extra_state)
        elif k_extra_state_key in state_dict and v_extra_state_key not in state_dict:
            state_dict[v_extra_state_key] = state_dict[k_extra_state_key]

        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def sharded_state_dict(self, prefix: str = '', sharded_offsets: tuple = (), metadata=None) -> ShardedStateDict:
        """Expose the 0.16 runtime layout under Megatron 0.18 checkpoint keys."""
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)

        combined_weight_key = f"{prefix}linear_kv_up_proj.weight"
        component_specs = (
            ("linear_k_up_proj.weight", self.config.qk_head_dim, 0),
            ("linear_v_up_proj.weight", self.config.v_head_dim, self.config.qk_head_dim),
        )
        for local_suffix, head_dim, component_offset in component_specs:
            local_key = f"{prefix}{local_suffix}"
            sharded_tensor = sharded_state_dict[local_key]
            if not isinstance(sharded_tensor, ShardedTensor):
                raise TypeError(f"Expected {local_key} to be a ShardedTensor, got {type(sharded_tensor).__name__}")

            row_axis = sharded_tensor.prepend_axis_num
            global_head_start = sharded_tensor.global_offset[row_axis] // head_dim
            global_num_heads = sharded_tensor.global_shape[row_axis] // head_dim
            base_global_shape = sharded_tensor.global_shape
            base_global_offset = sharded_tensor.global_offset
            prepend_axis_num = sharded_tensor.prepend_axis_num

            def build_fn(
                key,
                tensor,
                replica_id,
                flattened_range,
                *,
                head_dim=head_dim,
                component_offset=component_offset,
                global_head_start=global_head_start,
                global_num_heads=global_num_heads,
                base_global_shape=base_global_shape,
                base_global_offset=base_global_offset,
                prepend_axis_num=prepend_axis_num,
                row_axis=row_axis,
            ):
                if flattened_range is not None:
                    raise RuntimeError(
                        "Flattened optimizer state is incompatible with DSA matrix "
                        "absorption KV checkpoint conversion; use fully_reshardable."
                    )
                local_heads = tensor.size(0) // head_dim
                per_head = tensor.view(local_heads, head_dim, self.config.kv_lora_rank)
                global_shape = list(base_global_shape)
                global_shape[row_axis] = global_num_heads * (self.config.qk_head_dim + self.config.v_head_dim)
                shards = []
                for local_head in range(local_heads):
                    global_offset = list(base_global_offset)
                    global_offset[row_axis] = (global_head_start + local_head) * (
                        self.config.qk_head_dim + self.config.v_head_dim
                    ) + component_offset
                    # CheckpointableShardedTensor passes global_offset and local_shape
                    # directly to PyTorch DCP as shard_offsets and shard_sizes. DCP
                    # requires those tuples to have the same rank. Materialize the
                    # Transformer-layer sharded offsets as singleton local dimensions
                    # instead of relying on MCore's legacy prepend_axis_num metadata.
                    data = (
                        per_head[local_head]
                        .contiguous()
                        .view((1,) * prepend_axis_num + (head_dim, self.config.kv_lora_rank))
                    )
                    shards.append(
                        ShardedTensor(
                            key,
                            data,
                            data.dtype,
                            tuple(data.shape),
                            tuple(global_shape),
                            tuple(global_offset),
                            axis_fragmentations=None,
                            replica_id=replica_id,
                            prepend_axis_num=0,
                        )
                    )
                return shards

            def merge_fn(sub_state_dict, row_axis=prepend_axis_num):
                return torch.cat(sub_state_dict, dim=row_axis).contiguous().view(-1, self.config.kv_lora_rank)

            sharded_state_dict[local_key] = ShardedTensorFactory(
                combined_weight_key,
                sharded_tensor.data,
                build_fn,
                merge_fn,
                sharded_tensor.replica_id,
            )

        k_extra_state_key = f"{prefix}linear_k_up_proj._extra_state"
        v_extra_state_key = f"{prefix}linear_v_up_proj._extra_state"
        combined_extra_state_key = f"{prefix}linear_kv_up_proj._extra_state"
        sharded_state_dict.pop(v_extra_state_key, None)
        apply_prefix_mapping(sharded_state_dict, {k_extra_state_key: combined_extra_state_key})

        if not self.config.qk_layernorm:
            return sharded_state_dict

        norm_projection_pairs = [("kv_layernorm", "linear_kv_up_proj")]
        if self.config.q_lora_rank is not None:
            norm_projection_pairs.append(("q_layernorm", "linear_q_up_proj"))

        prefix_map = {}
        for norm_name, projection_name in norm_projection_pairs:
            # A fused LayerNormLinear owns a single module _extra_state. The plain
            # up-projection already exposes that checkpoint key; the standalone
            # TENorm extra state is redundant and must not become
            # `layer_norm_extra_state`, which Megatron checkpoints never contain.
            sharded_state_dict.pop(f"{prefix}{norm_name}._extra_state", None)
            for parameter_name in ("weight", "bias"):
                standalone_key = f"{prefix}{norm_name}.{parameter_name}"
                fused_key = f"{prefix}{projection_name}.layer_norm_{parameter_name}"
                prefix_map[standalone_key] = fused_key

        apply_prefix_mapping(sharded_state_dict, prefix_map)
        return sharded_state_dict

    def forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        position_ids=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
    ):
        """Forward pass for multi-latent attention"""
        # the shape of hidden_states is [sq, b, h]

        if rotary_pos_emb is not None:
            raise RuntimeError("Rotary position embeddings should not be passed into MLA.")
        if attention_bias is not None:
            raise RuntimeError("Attention bias should not be passed into MLA.")
        if not (rotary_pos_cos is None and rotary_pos_sin is None):
            raise RuntimeError("MLA does not support Flash Decoding")
        if rotary_pos_cos_sin:
            raise RuntimeError("Flash-infer rope has not been tested with MLA.")
        if self.training and self.cache_mla_latents:
            raise RuntimeError("cache_mla_latents conflicts with training.")

        inference_context = deprecate_inference_params(inference_context, inference_params)

        # =====================
        # Query, Key, and Value
        # =====================
        # Get the query, key and value tensors based on the type of attention -
        # self or cross attn.
        # 0.17 always returns 5 values: (query, key, value, q_compressed, kv_compressed)
        query, key, value, q_compressed, _ = self.get_query_key_value_tensors(
            hidden_states,
            key_value_states,
            position_ids,
            packed_seq_params,
            inference_context=inference_context,
        )

        # ===================================================
        # Adjust key, value for inference
        # ===================================================
        query, key, value, _, attn_mask_type, block_table = self._adjust_key_value_for_inference(
            inference_context, query, key, value, rotary_pos_emb=None
        )

        query = query.contiguous()
        key = key.contiguous()

        # Value is none during decode for absorption
        if value is not None:
            value = value.contiguous()

        # ==================================
        # core attention computation
        # ==================================
        # Need corresponding TE change
        if self.checkpoint_core_attention and self.training:
            core_attn_out = self._checkpointed_attention_forward(
                query, key, value, attention_mask, packed_seq_params=packed_seq_params
            )
        else:
            if self.offload_core_attention and self.training:
                query = fine_grained_offloading_group_start(query, name="core_attn")

            if inference_context is None or inference_context.is_static_batching():
                with FineGrainedActivationOffloadingInterface.get_context(self.offload_core_attention):
                    if self.config.experimental_attention_variant is None:
                        core_attn_out = self.core_attention(
                            query,
                            key,
                            value,
                            attention_mask,
                            packed_seq_params=packed_seq_params,
                            attn_mask_type=attn_mask_type,
                        )
                    elif self.config.experimental_attention_variant == "dsa":
                        # For dsa we need to pass in the original hidden states and the compressed
                        # query representation.
                        core_attn_out = self.core_attention(
                            query,
                            key,
                            value,
                            x=hidden_states,
                            qr=q_compressed,
                            attention_mask=attention_mask,
                            attn_mask_type=attn_mask_type,
                            attention_bias=None,
                            packed_seq_params=packed_seq_params,
                        )
                    else:
                        raise ValueError(f"Unsupported attention variant: {self.config.experimental_attention_variant}")
            elif self.cache_mla_latents:
                # Dynamic batching attention kernel.
                q, k, v = (query, key, value)
                cu_query_lengths, max_seqlen_q = inference_context.cu_query_lengths()
                cu_kv_lengths, kv_lengths, max_seqlen_k = inference_context.cu_kv_lengths()

                core_attn_out = self.flash_decode_and_prefill(
                    q,
                    k,
                    v,
                    max_seqlen_q,
                    max_seqlen_k,
                    cu_query_lengths,
                    cu_kv_lengths,
                    kv_lengths,
                    block_table,
                )
                # Only rearrange if not in absorption mode (Flash MLA handles format correctly)
                if not inference_context.is_decode_only():
                    core_attn_out = rearrange(core_attn_out, 's b h d -> s b (h d)')
            if self.offload_core_attention and self.training:
                (core_attn_out,) = fine_grained_offloading_group_commit(
                    core_attn_out, name="core_attn", forced_released_tensors=[query, key, value]
                )

        # Multiply by up v if absorbing
        is_tnd = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        v_weight = self.linear_v_up_proj.weight
        W_UV = v_weight.view(self.num_attention_heads_per_partition, self.config.v_head_dim, -1)
        W_UV_T = W_UV.permute(0, 2, 1).contiguous()

        if is_tnd:
            # TND: core_attn_out is [T, N, D] — no batch dim to reshape
            # einsum: [T, N, v_head_dim] x [N, v_head_dim, hidden] -> [T, N, hidden]
            core_attn_out = torch.einsum("thc,hcv->thv", core_attn_out, W_UV_T)
        else:
            core_attn_out = core_attn_out.view(
                core_attn_out.size(0), core_attn_out.size(1), self.num_attention_heads_per_partition, -1
            )
            core_attn_out = torch.einsum("sbhc,hcv->sbhv", core_attn_out, W_UV_T)
            # Flatten back: [seq, batch, num_heads * v_head_dim]
            core_attn_out = core_attn_out.view(core_attn_out.size(0), core_attn_out.size(1), -1)
        core_attn_out = core_attn_out.contiguous()

        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            # reshape to same output shape as unpacked case
            # (t, np, hn) -> (t, b=1, h=np*hn)
            # t is the pack size = sum (sq_i)
            # note that batch is a dummy dimension in the packed case
            core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)

        if self.recompute_up_proj:
            if self.qkv_up_checkpoint is None:
                raise RuntimeError("qkv_up_checkpoint is None in mla.")
            self.qkv_up_checkpoint.discard_output_and_register_recompute(core_attn_out)
            self.qkv_up_checkpoint = None

        # =================
        # Output. [sq, b, h]
        # =================
        if self.offload_attn_proj:
            core_attn_out = fine_grained_offloading_group_start(core_attn_out, name="attn_proj")
        with FineGrainedActivationOffloadingInterface.get_context(self.offload_attn_proj):
            output, bias = self.linear_proj(core_attn_out)
        if self.offload_attn_proj:
            output, bias = fine_grained_offloading_group_commit(
                output, bias, name="attn_proj", forced_released_tensors=[core_attn_out]
            )

        return output, bias

    def get_query_key_value_tensors(
        self,
        hidden_states,
        key_value_states=None,
        position_ids=None,
        packed_seq_params=None,
        inference_context=None,
        *,
        inference_params=None,
    ):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.

        Aligned with Megatron 0.17 convention: always returns 5 values
        (query, key, value, q_compressed, kv_compressed).
        """
        # s = sequence length, b = batch size, h = hidden size, n = num attention heads
        # Attention heads [s, b, n*h]
        if not hidden_states.ndim == 3:
            raise RuntimeError(f"hidden_states should be 3D, [s, b, n*h], got {hidden_states.ndim}D")
        if packed_seq_params is not None:
            if packed_seq_params.local_cp_size is not None:
                raise RuntimeError(
                    "hybrid_context_parallel is not supported with MLA yet and is planned for future. \
                Please disable hybrid_context_parallel."
                )

        inference_context = deprecate_inference_params(inference_context, inference_params)

        # =========================================
        # Prepare RoPE and seqlen related params
        # =========================================
        rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
            inference_context, None, hidden_states, self.config, packed_seq_params
        )

        # shape rotary_pos_emb [s, b, 1, 64]
        mscale = 1.0
        thd_packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        if self.config.rope_type == "rope":
            rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len, packed_seq=thd_packed_seq)
        else:
            rotary_pos_emb, mscale = self.rotary_pos_emb(rotary_seq_len, packed_seq=thd_packed_seq)

        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            if packed_seq_params.cu_seqlens_q_padded is not None:
                cu_seqlens_q = packed_seq_params.cu_seqlens_q_padded
            else:
                cu_seqlens_q = packed_seq_params.cu_seqlens_q
            if packed_seq_params.cu_seqlens_kv_padded is not None:
                cu_seqlens_kv = packed_seq_params.cu_seqlens_kv_padded
            else:
                cu_seqlens_kv = packed_seq_params.cu_seqlens_kv
        else:
            cu_seqlens_q = cu_seqlens_kv = None

        # =========================================
        # QKV down projection and layernorm
        # =========================================
        if self.config.q_lora_rank is not None:
            # if linear_q_down_proj is ColumnParallelLinear:
            #   shape q_compressed [s, b, q_lora_rank / TP]
            # elif linear_q_down_proj is Linear
            #   shape q_compressed [s / TP, b, q_lora_rank]
            q_compressed, _ = self.linear_q_down_proj(hidden_states)

            # When output is sharded (ColumnParallelLinear), two things are needed to be
            # identical to a normal Linear.
            #   1. Manually gather output to restore output dim q_lora_rank;
            #   2. Scatter sequence back to s / TP if sequence-parallel since it was
            #      gathered by ColumnParallelLinear.
            if q_compressed.size(-1) != self.config.q_lora_rank:
                q_compressed = gather_from_tensor_model_parallel_region(q_compressed)
                if self.config.sequence_parallel:
                    q_compressed = scatter_to_sequence_parallel_region(q_compressed)
        else:
            q_compressed = hidden_states

        # if linear_kv_down_proj is ColumnParallelLinear:
        #   shape kv_combined [s, b, (kv_lora_rank + qk_pos_emb_head_dim) / TP]
        # elif linear_kv_down_proj is Linear
        #   shape kv_combined [s / TP, b, (kv_lora_rank + qk_pos_emb_head_dim)]
        kv_combined, _ = self.linear_kv_down_proj(hidden_states)
        if kv_combined.size(-1) != self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim:
            # shape kv_combined [s, b, (kv_lora_rank + qk_pos_emb_head_dim)]
            kv_combined = gather_from_tensor_model_parallel_region(kv_combined)
            # shape kv_compressed [s, b, kv_lora_rank], k_pos_emb [s, b, qk_pos_emb_head_dim]
            kv_compressed, k_pos_emb = torch.split(
                kv_combined, [self.config.kv_lora_rank, self.config.qk_pos_emb_head_dim], dim=-1
            )
        else:
            # shape: kv_compressed [s / TP, b, kv_lora_rank], k_pos_emb [s / TP, b, qk_pos_emb_head_dim]
            kv_compressed, k_pos_emb = torch.split(
                kv_combined, [self.config.kv_lora_rank, self.config.qk_pos_emb_head_dim], dim=-1
            )
            if get_pg_size(self.tp_group) > 1 and self.config.sequence_parallel:
                # shape k_pos_emb [s, b, qk_pos_emb_head_dim]
                kv_compressed = gather_from_sequence_parallel_region(kv_compressed, group=self.tp_group)
                k_pos_emb = gather_from_sequence_parallel_region(k_pos_emb, group=self.tp_group)

        if packed_seq_params is not None:
            # If sequence packing, TE expect [t, h, d] shaped qkv input.
            # In Megatron-Core, the qkv shape is [t, 1, h, d].
            # So we need to reshape qkv from [t, 1, h, d] to [t, h, d].
            q_compressed = q_compressed.squeeze(1)
            kv_compressed = kv_compressed.squeeze(1)
            k_pos_emb = k_pos_emb.squeeze(1)

        # =========================================
        # Apply norm
        # =========================================

        if self.config.q_lora_rank is not None:
            # shape q_compressed [num_tokens, q_lora_rank]
            q_compressed = self.q_layernorm(q_compressed)

        kv_compressed = self.kv_layernorm(kv_compressed)

        # =========================================
        # QKV up projection and RoPE apply
        # =========================================

        def qkv_up_proj_and_rope_apply(q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb):
            """
            Apply the up projection and RoPE to the query and key.
            When sequence packing enabled, the input tensors adopt a packed shape of [t, ...];
            otherwise, they maintain the unpacked shape [s, b, ...]. In subsequent code comments,
            we uniformly use [num_tokens, ...] to denote [s, b, ...] or [t, ...] for two cases.
            """
            if self.config.q_lora_rank is not None:
                # shape q_compressed [num_tokens, q_lora_rank]
                # shape q [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
                q, _ = self.linear_q_up_proj(q_compressed)
            else:
                # shape q_compressed [num_tokens, hidden_size]
                # shape q [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
                q, _ = self.linear_q_proj(q_compressed)

            # shape q [num_tokens, n, q_head_dim]
            q = q.view(*q.size()[:-1], self.num_attention_heads_per_partition, self.q_head_dim)

            k_lat = torch.unsqueeze(kv_compressed, -2)
            v_lat = torch.unsqueeze(kv_compressed, -2)
            k_no_pe = k_lat
            value = v_lat

            # [num_tokens, qk_pos_emb_head_dim] -> [num_tokens, 1, qk_pos_emb_head_dim]
            k_pos_emb = torch.unsqueeze(k_pos_emb, -2)

            q_len = q.size()[0]
            if inference_context is not None:
                # add offset to the sequence start for inference
                sequence_start = inference_context.sequence_len_offset
                sequence_end = sequence_start + q_len
                rotary_pos_emb = rotary_pos_emb[sequence_start:sequence_end]
            elif packed_seq_params is None or self.config.context_parallel_size == 1:
                # Shorten rotary_pos_emb to the sequence length when inference_params
                # is not provided. This makes sure we can run forward directly with
                # any sequence length. During training, the sequence length is always
                # the full rotary_pos_emb length, except for sequence packing + CP.
                # When sequence packing and context parallel are both enabled, the
                # position embedding will not split rotary_pos_emb, so it may exceed
                # the sequence length on this CP rank, but we need the full rotary_pos_emb
                # to cover the full sequence, so we do not shorten it here.
                rotary_pos_emb = rotary_pos_emb[0:q_len]

            # shape q_no_pe [num_tokens, n, qk_head_dim]
            # shape q_pos_emb [num_tokens, n, qk_pos_emb_head_dim]
            q_no_pe, q_pos_emb = torch.split(q, [self.config.qk_head_dim, self.config.qk_pos_emb_head_dim], dim=-1)

            args = get_args()
            if args.apply_rope_in_complex:
                q_pos_emb = apply_rope_in_complex(q_pos_emb, rotary_pos_emb, mscale=mscale)
                k_pos_emb = apply_rope_in_complex(k_pos_emb, rotary_pos_emb, mscale=mscale)
            else:
                # shape q_pos_emb [num_tokens, n, qk_pos_emb_head_dim]
                q_pos_emb = apply_rotary_pos_emb(
                    q_pos_emb,
                    rotary_pos_emb,
                    config=self.config,
                    cu_seqlens=cu_seqlens_q,
                    mscale=mscale,
                    cp_group=self.pg_collection.cp,
                )
                # shape k_pos_emb [num_tokens, 1, qk_pos_emb_head_dim]
                k_pos_emb = apply_rotary_pos_emb(
                    k_pos_emb,
                    rotary_pos_emb,
                    config=self.config,
                    cu_seqlens=cu_seqlens_kv,
                    mscale=mscale,
                    cp_group=self.pg_collection.cp,
                )

            # Compute query components. Multiply by up k if absorbing
            kv_nope_weight = self.linear_k_up_proj.weight
            W_UK = kv_nope_weight.view(self.num_attention_heads_per_partition, self.config.qk_head_dim, -1)
            # TND: q_no_pe is 3D [T, N, qk_head_dim]; BSND: 4D [S, B, N, qk_head_dim]
            einsum_pattern = "thd,hdk->thk" if q_no_pe.ndim == 3 else "sbhd,hdk->sbhk"
            q_no_pe = torch.einsum(einsum_pattern, q_no_pe, W_UK)
            # shape query [num_tokens, n, (qk_head_dim + v_head_dim)]
            query = torch.cat([q_no_pe, q_pos_emb], dim=-1)

            # key shape [num_tokens, n, (qk_head_dim + v_head_dim)]
            if k_pos_emb.ndim == 4:
                k_pos_emb = k_pos_emb.expand(k_pos_emb.shape[0], k_pos_emb.shape[1], 1, k_pos_emb.shape[3])
            else:
                if not k_pos_emb.ndim == 3:
                    raise RuntimeError("the dim of k_pos_emb should be 3")
                k_pos_emb = k_pos_emb.expand(k_pos_emb.shape[0], 1, k_pos_emb.shape[2])
            key = torch.cat([k_no_pe, k_pos_emb], dim=-1)

            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()

            return query, key, value

        if self.recompute_up_proj:
            quantization = self.config.fp8 or self.config.fp4
            self.qkv_up_checkpoint = tensor_parallel.CheckpointWithoutOutput(fp8=quantization)
            query, key, value = self.qkv_up_checkpoint.checkpoint(
                qkv_up_proj_and_rope_apply, q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb
            )
        else:
            query, key, value = qkv_up_proj_and_rope_apply(q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb)

        return query, key, value, q_compressed, kv_compressed
