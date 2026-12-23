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

"""MoonEP block entrypoints and per-instance feature installation."""

import types
from itertools import islice
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.modules.utils import (
    detach_tensor,
)
from functools import wraps
from mindspeed.core.transformer.moe.moe_feature.fb_overlap.transformer_block import (
    transformer_block_fb_overlap_init_wrapper,
    transformer_block_forward_backward_overlaping,
    transformer_block_backward,
)
from .transformer_layer import moonep_transformer_layer_backward, moonep_transformer_layer_forward_backward


def moonep_transformer_block_fb_overlap_init_wrapper(init_fn):
    """Install MoonEP FB block and layer forward entry points on TransformerBlock instances."""
    initialized = transformer_block_fb_overlap_init_wrapper(init_fn)

    @wraps(init_fn)
    def wrapper(self, *args, **kwargs):
        initialized(self, *args, **kwargs)
        self.forward = types.MethodType(moonep_transformer_block_forward_backward, self)
        for layer in self.layers:
            layer.forward = types.MethodType(moonep_transformer_layer_forward_backward, layer)

    return wrapper


def use_original_fb(blocks):
    """Select the original FB methods once at setup for a Dense-only process."""
    from ..fb_overlap.transformer_layer import transformer_layer_forward_backward_overlaping

    for block in blocks:
        block.forward = types.MethodType(transformer_block_forward_backward_overlaping, block)
        for layer in block.layers:
            layer.forward = types.MethodType(transformer_layer_forward_backward_overlaping, layer)


def _require_block_context(block, kwargs):
    from . import session as fb_session

    session = fb_session.get_session(require_active=True)
    step_plan = session['step_plan']
    names = tuple(f'layer{layer.layer_number}' for layer in block.layers)
    chunks = step_plan.get('pipeline', {}).get('chunks', (names,))
    chunk = session.get('block_chunks', {}).get(id(block))
    if chunk is None:
        chunk = chunks.index(names)
    if chunks[chunk] != names or any(
        session['layers'].get(name) is not layer for name, layer in zip(names, block.layers)
    ):
        raise ValueError('MoonEP block differs from registered layers')
    # Both FB training and native Megatron evaluation set this before the model call.
    microbatch = getattr(block.layers[0], 'current_microbatch', None)
    if 'moonep_microbatch_id' not in kwargs:
        kwargs['moonep_microbatch_id'] = microbatch
    elif microbatch is not None and kwargs['moonep_microbatch_id'] != microbatch:
        raise ValueError('MoonEP microbatch differs from the shared schedule')
    kwargs.setdefault('moonep_vpp_chunk', chunk)
    microbatch = kwargs.get('moonep_microbatch_id')
    if type(microbatch) is not int or microbatch < 0 or kwargs['moonep_vpp_chunk'] != chunk:  # pylint: disable=unidiomatic-typecheck
        raise ValueError('MoonEP block requires the actual microbatch and chunk identity')
    return session


def moonep_transformer_block_forward_backward(
    self,
    hidden_states,
    attention_mask,
    *,
    bwd_block_output_grad=None,
    bwd_block_graphs=None,
    pp_comm_params=None,
    bwd_pp_comm_params=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    attention_bias=None,
    input_ids=None,
    context=None,
    context_mask=None,
    packed_seq_params=None,
    inference_params=None,
    inference_context=None,
    padding_mask=None,
    sequence_len_offset=None,
    rotary_pos_cos_sin=None,
    **kwargs,
):
    """Admit one Block call and delegate traversal, single F and F/B to original FB."""
    from . import session as fb_session

    if kwargs.pop('checkpoint_activations_microbatch', None) is not None:
        raise ValueError('MoonEP FB does not support partial activation checkpoints')
    session = _require_block_context(self, kwargs)
    step_plan = session['step_plan']
    if context is not None or any(
        value is not None
        for value in (
            context_mask,
            packed_seq_params,
            inference_params,
            inference_context,
            padding_mask,
            sequence_len_offset,
            rotary_pos_cos_sin,
        )
    ):
        raise RuntimeError('MoonEP private block excludes PP and unsupported model inputs')
    if (pp_comm_params is not None or bwd_pp_comm_params is not None) and 'pipeline' not in step_plan:
        raise RuntimeError('MoonEP PP requires frozen pipeline work')
    pipeline = step_plan.get('pipeline')
    chunk = kwargs['moonep_vpp_chunk'] if pipeline is not None else 0
    microbatch = kwargs['moonep_microbatch_id']
    keys = step_plan['keys']
    work = tuple(
        islice(
            (keys[index] for index in range(session['forward_completed'], len(keys)) if not keys[index].replay_id),
            len(self.layers),
        )
    )
    if (
        type(microbatch) is not int  # pylint: disable=unidiomatic-typecheck
        or len(work) != len(self.layers)
        or any(
            (key.vpp_chunk, key.microbatch_id, key.layer_key) != (chunk, microbatch, f'layer{layer.layer_number}')
            for key, layer in zip(work, self.layers)
        )
    ):
        raise ValueError('block call differs from exact pipeline chunk/microbatch')
    if bwd_block_graphs is not None and not isinstance(bwd_block_graphs, list):
        bwd_block_graphs = list(bwd_block_graphs)
    if bwd_block_graphs:
        bwd_block_output_grad = prepare_moonep_block_backward(bwd_block_output_grad, bwd_block_graphs)
    try:
        output = transformer_block_forward_backward_overlaping(
            self,
            hidden_states,
            attention_mask,
            context=context,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            attention_bias=attention_bias,
            input_ids=input_ids,
            bwd_block_output_grad=bwd_block_output_grad,
            bwd_block_graphs=bwd_block_graphs,
            pp_comm_params=pp_comm_params,
            bwd_pp_comm_params=bwd_pp_comm_params,
            layer_backward=moonep_transformer_layer_backward,
        )
        if pipeline is None and self.pp_comm_output is not None:
            pending = self.pp_comm_output
            if any(
                getattr(pending, name, None) is not None
                for name in ('input_tensor', 'output_tensor_grad', 'fwd_wait_handles', 'bwd_wait_handles')
            ):
                raise RuntimeError('PP1 MoonEP block cannot retain actual P2P work')
            # The original forward_step consumes the receipt after this call.
        if (
            pipeline is not None
            and step_plan['backward_keys']
            and self.config.deallocate_pipeline_outputs
            and not self.post_process
        ):
            output = detach_tensor(output)
        return output
    except BaseException as exc:
        fb_session.poison_session(exc)
        raise


def moonep_transformer_block_backward(block_output_grad, layer_graphs):
    """Run MoonEP block backward with session validation, or fall back to original FB."""
    from . import session as fb_session

    if fb_session._SESSION is None:
        return transformer_block_backward(block_output_grad, layer_graphs)
    grad = prepare_moonep_block_backward(block_output_grad, layer_graphs)
    return transformer_block_backward(grad, layer_graphs, layer_backward=moonep_transformer_layer_backward)


def _layout_layer_numbers(config, pp_rank, chunk):
    """Validate a resolved native/backported layout and return its actual layer IDs."""
    layout = config.pipeline_model_parallel_layout
    stages = getattr(layout, 'layout', None)
    pp_size = config.pipeline_model_parallel_size
    chunks = config.virtual_pipeline_model_parallel_size or 1
    if (
        not isinstance(stages, (list, tuple))
        or len(stages) != pp_size
        or any(len(row) != chunks for row in stages)
        or not callable(getattr(layout, 'get_num_layers_to_build', None))
        or not callable(getattr(layout, 'get_layer_offset', None))
    ):
        raise ValueError('MoonEP requires a resolved layout matching actual PP/VPP sizes')
    counts = [[sum(getattr(kind, 'name', None) == 'decoder' for kind in stage) for stage in row] for row in stages]
    if any(count <= 0 for row in counts for count in row) or sum(map(sum, counts)) != config.num_layers:
        raise ValueError('MoonEP layout requires nonempty decoder chunks covering all model layers')
    count = layout.get_num_layers_to_build(vp_stage=chunk, pp_rank=pp_rank)
    offset = layout.get_layer_offset(vp_stage=chunk, pp_rank=pp_rank)
    expected_offset = sum(counts[p][v] for v in range(chunk) for p in range(pp_size))
    expected_offset += sum(counts[p][chunk] for p in range(pp_rank))
    if (
        type(count) is not int  # pylint: disable=unidiomatic-typecheck
        or type(offset) is not int  # pylint: disable=unidiomatic-typecheck
        or count != counts[pp_rank][chunk]
        or offset != expected_offset
    ):
        raise ValueError('MoonEP layout decoder count or offset differs from its stage list')
    return tuple(range(offset + 1, offset + count + 1))


def validate_moonep_block(block):
    """Validate one MoonEP FB block's config, boundaries and installed entry points."""
    from .config_validation import validate_recompute_config
    from .modules.utils import validate_overlap_parallel_config

    config = block.config
    validate_recompute_config(config)
    topology = validate_overlap_parallel_config(config)
    pipeline = getattr(config, 'pipeline_model_parallel_size', 1) > 1
    if (
        not pipeline  # pylint: disable=too-many-boolean-expressions
        and (not block.pre_process or not block.post_process)
        or not len(block.layers)
        or getattr(config, 'context_parallel_size', 1) != 1
        or getattr(config, 'enable_cuda_graph', False)
        or (getattr(config, 'cuda_graph_impl', 'none') not in (None, 'none'))
        or getattr(config, 'cpu_offloading', False)
        or getattr(config, 'mtp_num_layers', None)
    ):
        raise ValueError('MoonEP block requires valid pipeline boundaries and CP1 without graphs/offload/MTP')
    if not pipeline and getattr(config, 'pipeline_model_parallel_layout', None) is not None:
        if tuple(layer.layer_number for layer in block.layers) != _layout_layer_numbers(config, 0, 0):
            raise ValueError('MoonEP block layers differ from the pipeline layout')
    for layer in block.layers:
        if validate_overlap_parallel_config(layer.config) != topology:
            raise ValueError('block/layer parallel configuration differs')
    if (
        getattr(block.forward, '__func__', None) is not moonep_transformer_block_forward_backward
        or any(
            getattr(layer.forward, '__func__', None) is not moonep_transformer_layer_forward_backward
            for layer in block.layers
        )
        or any(
            not callable(getattr(block, name, None))
            for name in ('set_fwd_layer_graphs', 'get_fwd_layer_graphs', 'set_pp_comm_output', 'get_pp_comm_output')
        )
    ):
        raise RuntimeError('install MoonEP Block/Layer entrypoints before resource setup')
    if block.fwd_layer_graphs is not None or block.pp_comm_output is not None:
        raise RuntimeError('resource setup requires an idle Block')


def validate_moonep_pipeline_setup(blocks, pp_rank):
    """Validate PP/VPP chunk topology, layouts, layer numbering and parameter ownership."""
    blocks = tuple(blocks)
    from megatron.core import parallel_state
    from .modules.utils import validate_overlap_parallel_config

    if not blocks:
        raise ValueError('PP/VPP requires nonempty chunks')
    pp_size = blocks[0].config.pipeline_model_parallel_size
    chunks = len(blocks)
    local_layers = len(blocks[0].layers)
    layout = getattr(blocks[0].config, 'pipeline_model_parallel_layout', None)
    topology = validate_overlap_parallel_config(blocks[0].config)
    if (
        parallel_state.get_pipeline_model_parallel_world_size() != pp_size  # pylint: disable=too-many-boolean-expressions
        or pp_size < 2
        or not local_layers
        or (parallel_state.get_virtual_pipeline_model_parallel_world_size() or 1) != chunks
        or (parallel_state.get_pipeline_model_parallel_rank() != pp_rank)
        or (parallel_state.get_tensor_model_parallel_world_size() != topology[0])
        or (parallel_state.get_expert_model_parallel_world_size() < 2)
        or (parallel_state.get_expert_tensor_parallel_world_size() != 1)
        or (parallel_state.get_context_parallel_world_size() != 1)
    ):
        raise ValueError('pipeline setup requires actual PP/EP/VPP/TP/SP coordinates and ETP1/CP1')
    for chunk, block in enumerate(blocks):
        validate_moonep_block(block)
        if validate_overlap_parallel_config(block.config) != topology or topology[2] != chunks:
            raise ValueError('pipeline chunk parallel configuration differs')
        if (
            block.config.pipeline_model_parallel_size != pp_size
            or (block.config.virtual_pipeline_model_parallel_size or 1) != chunks
            or block.config.num_layers != blocks[0].config.num_layers
        ):
            raise ValueError('pipeline chunk model configuration differs')
        block_layout = getattr(block.config, 'pipeline_model_parallel_layout', None)
        if layout is not None:
            if getattr(block_layout, 'layout', None) != getattr(layout, 'layout', None) or getattr(
                block.config, 'microbatch_group_size_per_vp_stage', None
            ) != getattr(blocks[0].config, 'microbatch_group_size_per_vp_stage', None):
                raise ValueError('pipeline chunk layout or microbatch grouping differs')
            expected = _layout_layer_numbers(block.config, pp_rank, chunk)
        else:
            if (
                block_layout is not None
                or block.config.num_layers != pp_size * chunks * local_layers
                or len(block.layers) != local_layers
            ):
                raise ValueError('pipeline chunks must contain the actual regular layer layout')
            expected = tuple(
                chunk * pp_size * local_layers + pp_rank * local_layers + i + 1 for i in range(local_layers)
            )
        if tuple(layer.layer_number for layer in block.layers) != expected:
            raise ValueError('pipeline chunk layer numbers differ from its layout')
        if (block.pre_process, block.post_process) != (
            pp_rank == 0 and chunk == 0,
            pp_rank == pp_size - 1 and chunk == chunks - 1,
        ):
            raise ValueError('chunk preprocess/postprocess differs from physical/virtual stage')
    parameters = [p for block in blocks for p in block.parameters()]
    if len({id(p) for p in parameters}) != len(parameters):
        raise ValueError('pipeline chunks must have independent Parameters')


def _validate_moonep_saved_graph(graph, layer, key, step_plan):
    from .modules.utils import moonep_graph_key
    from .transformer_layer import validate_dense_graph

    if key.layer_key in step_plan.get('dense_layers', ()):
        primal = step_plan.get('replay_of', {}).get(key)
        validate_dense_graph(
            graph, layer, primal if primal is not None else key, step_plan, checkpointed=primal is not None
        )
        return
    if (
        graph.backend != 'moonep'
        or graph.layer is not layer
        or moonep_graph_key(graph) != step_plan.get('replay_of', {}).get(key, key)
    ):
        raise ValueError('foreign MoonEP paired block work: saved layer')
    if not graph.is_moe_layer:
        raise ValueError('foreign MoonEP logical dense graph')
    expert_plan = graph.expert_plan
    if graph.checkpointed and not expert_plan.retired:
        raise ValueError('checkpoint primal still has native work')
    if expert_plan.exact_graph_ref is None or expert_plan.exact_graph_ref() is not graph:
        raise RuntimeError('MoonEP backward received a foreign or retired exact plan')


def prepare_moonep_block_backward(block_output_grad, layer_graphs):
    """Validate exact MoonEP backward graphs and resolve the block output cotangent."""
    if not layer_graphs or any(getattr(graph, 'backend', None) not in ('moonep', 'a2a') for graph in layer_graphs):
        raise ValueError("exact MoonEP block graphs required")
    last = layer_graphs[-1]
    from mindspeed.core.transformer.moe.moe_feature.moonep_fb_overlap import session as fb_session

    session = fb_session.get_session()
    step_plan = session['step_plan']
    expected = tuple(
        reversed(
            step_plan['backward_keys'][
                session['backward_completed'] : session['backward_completed'] + len(layer_graphs)
            ]
        )
    )
    if len(expected) != len(layer_graphs):
        raise ValueError('foreign MoonEP paired block work')
    for graph, key in zip(layer_graphs, expected):
        _validate_moonep_saved_graph(graph, session['layers'][key.layer_key], key, step_plan)
    leaf = last.get_output_boundary()
    # Original FB logits backward communicates through the saved boundary grad.
    if block_output_grad is None:
        block_output_grad = leaf.grad
    if block_output_grad is None:
        raise ValueError('MoonEP block backward has no output cotangent')
    if (
        block_output_grad.shape != leaf.shape
        or block_output_grad.dtype != leaf.dtype
        or block_output_grad.device != leaf.device
    ):
        raise ValueError('foreign MoonEP block cotangent shape')
    if ('pipeline' not in step_plan or leaf.grad is not None) and block_output_grad is not leaf.grad:
        raise ValueError('foreign MoonEP paired block cotangent')
    if getattr(last, 'block_backward_started', False):
        raise ValueError("duplicate MoonEP block backward")
    last.block_backward_started = True
    return block_output_grad
