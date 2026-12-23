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

from functools import wraps

import torch
from torch._utils import _flatten_dense_tensors
from torch._utils import _unflatten_dense_tensors

from megatron.core.utils import get_attr_wrapped_model
from megatron.core.tensor_parallel.layers import _initialize_affine_weight_gpu
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding as MegatronRotaryEmbedding
from megatron.core.transformer.transformer_config import TransformerConfig as MegatronTransformerConfig
from megatron.core.utils import init_method_normal, scaled_init_method_normal
from megatron.core import parallel_state
from megatron.core.pipeline_parallel import p2p_communication
from megatron.core.pipeline_parallel.schedules import (
    forward_step,
    backward_step,
    deallocate_output_tensor,
    check_first_val_step,
    clear_embedding_activation_buffer,
    finish_embedding_wgrad_compute,
)
from megatron.core.enums import ModelType
from megatron.core.utils import get_model_config, get_model_type
from megatron.core.transformer.attention import Attention as MegatronAttention
from megatron.core.transformer import build_module
from megatron.core.process_groups_config import ProcessGroupCollection

from mindspeed.args_utils import get_full_args as get_args
from mindspeed.core.tensor_parallel.comm_autograd_function import (
    auto_grad_scatter_along_first_dim_then_last_dim,
)
from mindspeed.core.tensor_parallel.comm_autograd_function import (
    auto_grad_sync_gather_along_last_dim,
    auto_grad_sync_gather_along_first_dim,
)
from mindspeed.core.tensor_parallel.tp_2d.group_api_2d import TPXCollectiveComm
from mindspeed.core.tensor_parallel.tp_2d.group_api_2d import TPYCollectiveComm
from mindspeed.core.tensor_parallel.tp_2d.embeddings_2d import RotaryEmbedding as RotaryEmbeddingImpl
from mindspeed.core.tensor_parallel.tp_2d.mlp_2d import mlp_init_2d
from mindspeed.core.tensor_parallel.tp_2d.transformer_config import transformer_config_post_init_impl
from mindspeed.core.tensor_parallel.tp_2d.schedules_2d import forward_backward_pipelining_with_interleaving_tp2d
from mindspeed.core.tensor_parallel.tp_2d.self_attention_2d import attention_init_impl
from mindspeed.core.tensor_parallel.tp_2d.self_attention_2d import self_attention_2d_init as self_attention_init_impl
from mindspeed.core.tensor_parallel.tp_2d.parallel_state_2d import initialize_model_parallel_impl


def mindspeed_self_attention_init_wrapper(fn):
    """Wrap SelfAttention.__init__ and apply the 2D-TP self-attention initialization."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        config = args[0] if len(args) > 0 else kwargs['config']
        if config.overlap_param_gather:
            config.reset_attention_order = True
        fn(self, *args, **kwargs)
        self_attention_init_impl(self, *args, _initialize_affine_weight_gpu=_initialize_affine_weight_gpu, **kwargs)

    return wrapper


# coupling with cp
def mindspeed_attention_init(
    self,
    config,
    submodules,
    layer_number,
    attn_mask_type,
    attention_type,
    cp_comm_type=None,
    pg_collection=None,
    pp_layer_offset=None,
    name=None,
):
    """Attention.__init__ replacement delegating to the 2D-TP attention initializer."""
    super(MegatronAttention, self).__init__(config=config)
    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
    self.pg_collection = pg_collection
    self.tp_group = pg_collection.tp
    return attention_init_impl(
        self,
        config,
        submodules,
        layer_number,
        attn_mask_type,
        attention_type,
        cp_comm_type=cp_comm_type,
        parallel_state=parallel_state,
        build_module_func=build_module,
        pg_collection=pg_collection,
        pp_layer_offset=pp_layer_offset,
        name=name,
    )


# coupling with cp
def mindspeed_initialize_model_parallel_wrapper(fn):
    """Run Megatron model-parallel init followed by 2D-TP parallel group initialization."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        fn(*args, **kwargs)
        initialize_model_parallel_impl(*args, **kwargs, config=get_args())  # megatron api has no `config` param

    return wrapper


# forward method coupling with cp
class MindSpeedRotaryEmbedding2D(RotaryEmbeddingImpl, MegatronRotaryEmbedding):
    """RotaryEmbedding with 2D-TP sequence-length scaling along tp_x."""

    def __init__(self, *args, **kwargs):
        MegatronRotaryEmbedding.__init__(self, *args, **kwargs)
        # Megatron's API has no config argument, so pass it explicitly here.
        RotaryEmbeddingImpl.__init__(self, *args, config=get_args(), **kwargs)

    def get_rotary_seq_len(self, *args, **kwargs):
        rotary_seq_len = MegatronRotaryEmbedding.get_rotary_seq_len(self, *args, **kwargs)
        if self.config.tp_2d:
            rotary_seq_len *= self.config.tp_x
        return rotary_seq_len


def mindspeed_mlp_init_wrapper(fn):
    """Wrap MLP.__init__ and build the 2D-TP MLP projections."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        fn(self, *args, **kwargs)
        mlp_init_2d(self, *args, _initialize_affine_weight_gpu=_initialize_affine_weight_gpu, **kwargs)

    return wrapper


def mindspeed_transformer_config_post_init(self):
    """TransformerConfig.__post_init__ replacement adding 2D-TP config adjustments."""
    super(MegatronTransformerConfig, self).__post_init__()
    return transformer_config_post_init_impl(
        self,
        args=get_args(),
        init_method_normal=init_method_normal,
        scaled_init_method_normal=scaled_init_method_normal,
    )


def mindspeed_forward_backward_pipelining_with_interleaving_tp2d(*args, **kwargs):
    """Interleaved pipeline schedule replacement that injects MindSpeed dependencies for 2D TP."""
    return forward_backward_pipelining_with_interleaving_tp2d(
        *args,
        parallel_state=parallel_state,
        p2p_communication=p2p_communication,
        forward_step=forward_step,
        backward_step=backward_step,
        model_type_enums=ModelType,
        get_model_config=get_model_config,
        get_model_type=get_model_type,
        deallocate_output_tensor=deallocate_output_tensor,
        check_first_val_step=check_first_val_step,
        clear_embedding_activation_buffer=clear_embedding_activation_buffer,
        finish_embedding_wgrad_compute=finish_embedding_wgrad_compute,
        **kwargs,
    )


def mindspeed_transformer_block_forward_wrapper(fn):
    """Gather TransformerBlock outputs across tp_x and tp_y on the last pipeline stage."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        hidden_states = fn(self, *args, **kwargs)
        if self.config.tp_2d and parallel_state.is_pipeline_last_stage():
            hidden_states = auto_grad_sync_gather_along_first_dim(hidden_states, TPXCollectiveComm)
            hidden_states = auto_grad_sync_gather_along_last_dim(hidden_states, TPYCollectiveComm)
        return hidden_states

    return wrapper


def mindspeed_get_tensor_shapes_wrapper(fn):
    """Divide the sequence and hidden dimensions of pipeline tensor shapes by tp_x and tp_y."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        # [s, b, h]
        tensor_shapes = fn(*args, **kwargs)
        # `config` is 5th arg in megatron api
        config = kwargs['config'] if 'config' in kwargs else args[5]
        if config.tp_2d:
            tensor_shapes = [
                [tensor_shape[0] // config.tp_x, tensor_shape[1], tensor_shape[2] // config.tp_y]
                for tensor_shape in tensor_shapes
            ]
        return tensor_shapes

    return wrapper


def mindspeed_language_model_embedding_forward_wrapper(fn):
    """Scatter embedding output across the 2D-TP groups."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        encoder_input = fn(self, *args, **kwargs)
        if self.config.tp_2d:
            encoder_input = auto_grad_scatter_along_first_dim_then_last_dim(
                encoder_input, TPXCollectiveComm, TPYCollectiveComm
            )
        return encoder_input

    return wrapper


def mindspeed_allreduce_layernorm_grads_wrapper(fn):
    """All-reduce gradients of 2D-TP layer norms over the tp-x group."""

    @wraps(fn)
    def wrapper(model, config):
        fn(model, config)
        layer_norm_2d_grads = []
        for model_chunk in model:
            for _, param in get_attr_wrapped_model(model_chunk, "named_parameters")():
                if param.requires_grad and getattr(param, "2d_tp", False):
                    layer_norm_2d_grad = param.main_grad
                    layer_norm_2d_grads.append(layer_norm_2d_grad.data)
        if layer_norm_2d_grads:
            coalesced = _flatten_dense_tensors(layer_norm_2d_grads)
            torch.distributed.all_reduce(coalesced, group=TPXCollectiveComm.get_comm_group())
            for buf, synced in zip(layer_norm_2d_grads, _unflatten_dense_tensors(coalesced, layer_norm_2d_grads)):
                buf.copy_(synced)

    return wrapper
