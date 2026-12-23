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

"""Connect MoonEP steps to the original FB schedule selector."""

from dataclasses import dataclass
from functools import partial, wraps

import torch

from megatron.core import parallel_state
from megatron.core.utils import get_attr_wrapped_model, get_model_config

from ..fb_overlap.adaptor import get_forward_backward_func_vpp_overlap_wrapper
from . import session as fb_session


def wrap_moonep_forward_step(fn):
    """Adapt model kwargs for MoonEP without partial microbatch recompute."""

    @wraps(fn)
    def wrapper(data_iterator, model, checkpoint_activations_microbatch=None, extra_block_kwargs=None):
        if checkpoint_activations_microbatch is not None:
            raise ValueError('MoonEP FB does not support partial activation checkpoints')
        if extra_block_kwargs is not None and extra_block_kwargs.get('checkpoint_activations_microbatch') is not None:
            raise ValueError('MoonEP FB does not support partial activation checkpoints')
        had_instance_forward = 'forward' in vars(model)
        orig_model_forward_func = model.forward
        try:
            model.forward = partial(orig_model_forward_func, extra_block_kwargs=extra_block_kwargs)
            return fn(data_iterator, model)
        finally:
            if had_instance_forward:
                model.forward = orig_model_forward_func
            else:
                vars(model).pop('forward', None)

    return wrapper


_training_state = None


@dataclass
class _TrainingState:
    models: tuple
    config: object = None
    sequence_shard_factor: int = 1
    grad_finalizer_validated: bool = False


def _validate_optimizer(optimizer):
    """Require Megatron's synchronous parameter gathering; never invoke it here."""
    if not callable(getattr(optimizer, 'step', None)):
        raise TypeError('MoonEP training requires the original optimizer.step')
    config = getattr(optimizer, 'config', None)
    children = getattr(optimizer, 'chained_optimizers', (optimizer,))
    gather_configs = (config, *(getattr(child, 'ddp_config', None) for child in children))
    if any(
        getattr(cfg, name, False)
        for cfg in gather_configs
        for name in ('overlap_param_gather', 'overlap_param_gather_with_optimizer_step')
    ):
        raise TypeError('MoonEP FB requires synchronous optimizer parameter gathering')
    if getattr(config, 'use_distributed_optimizer', False):
        if any(getattr(child, '_defer_param_sync', False) for child in children):
            raise TypeError('ordinary MoonEP training requires optimizer parameter gathering without deferral')


def setup_wrapper(fn):
    """Install MoonEP FB training state after Megatron creates models and optimizer."""
    # MA may pass the same callable back through another training-module alias.
    if getattr(fn, '_moonep_fb_setup_wrapped', False):
        return fn

    @wraps(fn)
    def wrapper(*args, **kwargs):
        global _training_state
        result = fn(*args, **kwargs)

        models = result[0] if isinstance(result, tuple) else getattr(result, 'model', None)
        optimizer = result[1] if isinstance(result, tuple) else getattr(result, 'optimizer', None)
        if models is None or optimizer is None:
            raise TypeError('MoonEP FB setup requires models and an optimizer from setup_model_and_optimizer')
        if _training_state is not None:
            raise RuntimeError('MoonEP FB training is already installed')
        models = tuple(models) if isinstance(models, (tuple, list)) else (models,)
        state = _TrainingState(models)
        try:
            _setup_training_resources(state, optimizer)
        except BaseException as exc:
            if fb_session._SESSION is not None:
                fb_session.poison_session(exc)
            raise

        _training_state = state
        return result

    wrapper._moonep_fb_setup_wrapped = True
    return wrapper


def _close_training():
    global _training_state
    fb_session.close_session()
    _training_state = None


def pretrain_wrapper(fn):
    """Close the MoonEP FB training session after pretraining returns."""
    if getattr(fn, '_moonep_fb_pretrain_wrapped', False):
        return fn

    @wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        if _training_state is not None:
            _close_training()
        return result

    wrapper._moonep_fb_pretrain_wrapped = True
    return wrapper


def save_checkpoint_wrapper(fn):
    """Drain the MoonEP FB session before Megatron saves a checkpoint."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        fb_session.checkpoint_drain()
        return fn(*args, **kwargs)

    return wrapper


def destroy_model_parallel_wrapper(fn):
    """Close MoonEP FB training resources before parallel groups are destroyed."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        _close_training()
        return fn(*args, **kwargs)

    return wrapper


def _setup_training_resources(state, optimizer):
    """Unwrap Megatron models and delegate initialization to the session owner."""
    blocks = tuple(get_attr_wrapped_model(model, 'decoder') for model in state.models)
    block_config = blocks[0].config
    state.config = get_model_config(state.models[0])
    error = None
    try:
        _validate_optimizer(optimizer)
        if block_config.tensor_model_parallel_size != parallel_state.get_tensor_model_parallel_world_size():
            raise ValueError('MoonEP model TP size differs from initialized parallel state')
        state.sequence_shard_factor = block_config.tensor_model_parallel_size if block_config.sequence_parallel else 1
    except Exception as exc:
        error = exc
    fb_session.setup_training_resources(blocks if len(blocks) > 1 else blocks[0], _entry_error=error)


def _prepare_step_plan(arguments):
    """Extract schedule shapes and check the Megatron calling convention."""
    state = _training_state
    forward_only = arguments.get('forward_only', False)
    error, tokens = None, None
    try:
        if forward_only != (not torch.is_grad_enabled()):
            raise ValueError('MoonEP evaluation requires forward_only and no_grad together')
        # Megatron installs this callback after model setup; validate at the first training step.
        if not forward_only and not state.grad_finalizer_validated:
            if not callable(state.config.finalize_model_grads_func):  # pylint: disable=no-member
                raise ValueError('ordinary training must install finalize_model_grads_func before the first schedule')
            state.grad_finalizer_validated = True
        seq, batch, microbatches = arguments['seq_length'], arguments['micro_batch_size'], arguments['num_microbatches']
        if any(type(value) is not int or value <= 0 for value in (seq, batch, microbatches)):  # pylint: disable=unidiomatic-typecheck
            raise ValueError('MoonEP requires positive shapes and microbatch count')
        if arguments.get('decoder_seq_length') not in (None, seq):
            raise ValueError('MoonEP requires matching decoder length')
        if arguments.get('adjust_tensor_shapes_fn') is not None:
            raise ValueError('MoonEP outer loop excludes dynamic tensor shapes')
        if seq % state.sequence_shard_factor:
            raise ValueError('MoonEP requires divisible sequence length')
        tokens = seq * batch // state.sequence_shard_factor
    except Exception as exc:
        error = exc
    return fb_session.prepare_step_plan(
        num_microbatches=arguments.get('num_microbatches'),
        tokens=tokens,
        forward_only=forward_only,
        consumer_stream=torch.npu.current_stream(),
        seq_length=arguments.get('seq_length'),
        micro_batch_size=arguments.get('micro_batch_size'),
        eval_group_size=state.config.microbatch_group_size_per_vp_stage if forward_only else None,  # pylint: disable=no-member
        _entry_error=error,
    )


def get_forward_backward_func_moonep_wrapper(fn):
    """Keep FB selection; prepare, execute and finish each MoonEP step."""
    get_fb_schedule = get_forward_backward_func_vpp_overlap_wrapper(fn)

    @wraps(fn)
    def get_schedule(*args, **kwargs):
        schedule = get_fb_schedule(*args, **kwargs)

        def forward_backward_moonep(**arguments):
            # 1. Prepare the plan and begin the session's execution scope.
            session = _prepare_moonep_step(arguments)
            try:
                # 2. Execute the original schedule with the installed Block/Layer patches.
                result = schedule(**arguments)

                # 3. Check completion and finish the session's execution scope.
                if session is not None:
                    fb_session.complete_moonep_step()
                return result
            except BaseException as exc:
                if session is not None:
                    fb_session.poison_session(exc)
                raise

        return forward_backward_moonep

    return get_schedule


def _prepare_moonep_step(arguments):
    """Validate model identity, prepare/reuse work, adapt inputs and begin execution."""
    state = _training_state
    if state is None:
        raise RuntimeError('MoonEP training setup must finish before selecting schedule work')
    models = arguments['model']
    models = tuple(models) if isinstance(models, (list, tuple)) else (models,)
    if len(models) != len(state.models) or any(model is not saved for model, saved in zip(models, state.models)):
        raise ValueError('MoonEP schedule models differ from setup models')
    forward_only = arguments.get('forward_only', False)
    session = _prepare_step_plan(arguments)

    # The FB training engine indexes one iterator per model chunk.
    if (
        not forward_only
        and parallel_state.get_pipeline_model_parallel_world_size() > 1
        and len(_training_state.models) == 1
        and not isinstance(arguments.get('data_iterator'), list)
    ):
        arguments['data_iterator'] = [arguments.get('data_iterator')]

    if session is not None:
        fb_session.begin_moonep_step(forward_only=forward_only)
    return session


def build_moonep_fb_token_dispatcher():
    """Use the PR dispatcher/manager unchanged and mark its FB backend."""
    from ...moonep.moonep import build_moonep_flex_token_dispatcher

    dispatcher = build_moonep_flex_token_dispatcher()
    dispatcher.fb_overlap_backend = 'moonep'
    return dispatcher
