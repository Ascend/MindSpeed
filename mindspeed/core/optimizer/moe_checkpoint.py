# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Load pre-split MoE Adam checkpoints without changing gradient reduction groups."""

import logging
from functools import wraps
from itertools import chain

import torch


_LOG = logging.getLogger(__name__)


def _group_key(group):
    # Megatron's param_group_identifier_keys, excluding the flag that changed.
    return group['wd_mult'], group['lr_mult'], group['is_decoupled_lr']


def _split_torch_state(saved, optimizers, chunks):
    # The old groups interleaved dense and expert parameters in named_parameters()
    # order. Reconstruct that order per group, even for identical or frozen weights.
    parameters = chain.from_iterable(chunk.parameters() for chunk in chunks)
    order = {id(p): i for i, p in enumerate(parameters)}
    targets = {}
    for opt in optimizers:
        for group, params in zip(opt.optimizer.param_groups, opt.float16_groups, strict=True):
            if len(params) != len(group['params']):
                raise ValueError('Expected BF16 parameters with FP32 master weights.')
            targets.setdefault(_group_key(group), []).extend(params)

    adam = saved['optimizer']
    by_param = {}
    for group, masters in zip(adam['param_groups'], saved['fp32_from_fp16_params'], strict=True):
        params = sorted(targets.pop(_group_key(group)), key=lambda p: order[id(p)])
        for param, index, master in zip(params, group['params'], masters, strict=True):
            by_param[id(param)] = (index, master)
    if targets or len({index for index, _ in by_param.values()}) != len(by_param):
        raise ValueError('Inconsistent optimizer parameter IDs or groups.')

    result = []
    for opt in optimizers:
        groups, state, masters = [], {}, []
        for params in opt.float16_groups:
            entries = [by_param[id(p)] for p in params]
            groups.append({'params': [i for i, _ in entries]})
            masters.append([master for _, master in entries])
            state.update({i: adam['state'].get(i) for i, _ in entries})
        result.append({'optimizer': {'param_groups': groups, 'state': state}, 'fp32_from_fp16_params': masters})
    return result


def _split_legacy_adam(saved, optimizers, chunks, sharded):
    old = saved['optimizer']
    groups = {_group_key(g): g for g in old['param_groups']}
    if len(groups) != len(old['param_groups']) or any(g['is_expert_parallel'] for g in groups.values()):
        raise ValueError('Expected unambiguous single-optimizer groups.')

    # torch_dist has already restored the named tensors and local parameter IDs
    # into the two new shards. Only the common optimizer metadata is still flat.
    if sharded and not {0, 1}.issubset(saved):
        raise ValueError('Expected dense and expert optimizer shards in torch_dist.')
    parts = [saved[0], saved[1]] if sharded else _split_torch_state(saved, optimizers, chunks)
    for part, opt in zip(parts, optimizers, strict=True):
        adam = part['optimizer']
        if sharded:
            # torch_dist omits empty tensor lists on PP stages without local parameters.
            local = iter(part.get('fp32_from_fp16_params', []))
            part['fp32_from_fp16_params'] = [
                next(local, []) if group['params'] else [] for group in adam['param_groups']
            ]
            if next(local, None) is not None:
                raise ValueError('Unexpected master parameter group in torch_dist.')
            adam.setdefault('state', {})
        if 'common_step' in old.get('state', {}):
            adam['state']['common_step'] = old['state']['common_step']
        if 'grad_scaler' in saved:
            part['grad_scaler'] = saved['grad_scaler']
        for loaded, current, masters in zip(
            adam['param_groups'], opt.optimizer.param_groups, part['fp32_from_fp16_params'], strict=True
        ):
            loaded.update(
                groups[_group_key(current)], params=loaded['params'], is_expert_parallel=current['is_expert_parallel']
            )
            for index, master, param in zip(loaded['params'], masters, current['params'], strict=True):
                state = adam['state'].get(index)
                if not state or not {'exp_avg', 'exp_avg_sq'}.issubset(state):
                    raise ValueError(f'Missing Adam moments for parameter {index}.')
                if 'step' not in loaded and 'common_step' not in adam['state'] and 'step' not in state:
                    raise ValueError(f'Missing Adam step for parameter {index}.')
                tensors = (master, state['exp_avg'], state['exp_avg_sq'])
                if any(t.shape != param.shape or t.dtype != torch.float32 for t in tensors):
                    raise ValueError(f'Incompatible Adam tensors for parameter {index}.')
    return parts


@torch.no_grad()
def _sync_expert_replicas(chunks, expert_optimizer):
    # Before expert-DP reduction was fixed, torch could save different copies of
    # one expert shard. Keep its model weight, master and moments from one rank.
    group = getattr(chunks[0], 'expt_dp_group', None)
    if group is None:
        from megatron.core import parallel_state

        group = parallel_state.get_expert_data_parallel_group(check_initialized=False)
    if group is None or group.size() == 1:
        return
    src = torch.distributed.get_global_rank(group, 0)
    _LOG.warning('Restoring legacy MoE checkpoint: using expert replicas from expert DP group rank 0 (global %s).', src)
    for chunk in chunks:
        for param in chunk.parameters():
            if not getattr(param, 'allreduce', True):
                torch.distributed.broadcast(param, src=src, group=group)
    for group_params in expert_optimizer.param_groups:
        for master in group_params['params']:
            state = expert_optimizer.state[master]
            for tensor in (master, state['exp_avg'], state['exp_avg_sq']):
                torch.distributed.broadcast(tensor, src=src, group=group)


def moe_optimizer_checkpoint_wrapper(build_optimizer):
    """Adapt only the EP=1 optimizer chain introduced by independent expert TP."""

    @wraps(build_optimizer)
    def wrapper(config, model_chunks, *args, **kwargs):
        optimizer = build_optimizer(config, model_chunks, *args, **kwargs)
        children = getattr(optimizer, 'chained_optimizers', ())
        if len(children) != 2:
            return optimizer
        model_config = model_chunks[0].config
        tp = model_config.tensor_model_parallel_size
        etp = model_config.expert_tensor_parallel_size or tp
        if model_config.expert_model_parallel_size != 1 or tp == etp:
            return optimizer

        load = optimizer.load_state_dict

        @wraps(load)
        def load_state_dict(state_dict):
            if not isinstance(state_dict, dict) or 'optimizer' not in state_dict:
                return load(state_dict)
            sharded = 0 in state_dict or 1 in state_dict
            try:
                if config.use_distributed_optimizer or config.optimizer != 'adam' or not config.bf16:
                    raise ValueError('Only BF16 non-distributed Adam is supported.')
                parts = _split_legacy_adam(state_dict, children, model_chunks, sharded)
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                raise ValueError(
                    f'Cannot split legacy MoE optimizer checkpoint (TP={tp}, ETP={etp}, EP=1): {error} '
                    'Use the original training configuration and version to resume or export a compatible checkpoint.'
                ) from error
            result = load(parts)
            if not sharded:
                _sync_expert_replicas(model_chunks, children[1].optimizer)
            return result

        optimizer.load_state_dict = load_state_dict
        return optimizer

    return wrapper


def check_moe_torch_checkpoint_wrapper(load_base_checkpoint):
    """Check the legacy file layout only when reading a training checkpoint."""

    @wraps(load_base_checkpoint)
    def wrapper(load_dir, args, *positional, **kwargs):
        if not positional:
            positional = (kwargs.pop('rank0', False),)
        rank0 = positional[0]
        result = load_base_checkpoint(load_dir, args, *positional, **kwargs)
        checkpoint, _, release, kind = result
        if rank0 or release or not checkpoint or args.finetune or args.no_load_optim:
            return result
        # Legacy torch addresses files by dense TP rank, without the expert TP rank.
        # Distinct expert shards can therefore have overwritten one another on disk.
        if kind.name == 'LEGACY' and 'optimizer' in checkpoint:
            tp = args.tensor_model_parallel_size
            etp = args.expert_tensor_parallel_size or tp
            if args.expert_model_parallel_size == 1 and tp % etp:
                raise ValueError(
                    f'Legacy torch checkpoint (TP={tp}, ETP={etp}, EP=1) cannot identify all expert shards. '
                    'Resume from a complete torch_dist checkpoint.'
                )
        return result

    return wrapper
