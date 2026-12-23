# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Run Megatron GPT pretraining with layout-independent initial MoE weights."""

from functools import wraps
import hashlib
import os
from pathlib import Path
import runpy
import sys
from tempfile import NamedTemporaryFile

import torch


def logical_parameters(model):
    """Expose FC1 and FC2 in [out, in] order for each local expert."""
    params = dict(model.named_parameters())
    for name, experts in model.named_modules():
        count = getattr(experts, 'num_local_experts', 0)
        if not count:
            continue
        if hasattr(experts, 'weight1') and hasattr(experts, 'weight2'):
            hidden = experts.config.hidden_size
            fc1 = params.pop(f'{name}.weight1').view(count, hidden, -1)
            fc2 = params.pop(f'{name}.weight2').view(count, -1, hidden)
            for i in range(count):
                params[f'{name}.expert{i}.fc1'] = fc1[i].T
                params[f'{name}.expert{i}.fc2'] = fc2[i].T
        elif f'{name}.linear_fc1.weight' in params or f'{name}.linear_fc1.weight0' in params:
            for fc in ('fc1', 'fc2'):
                prefix = f'{name}.linear_{fc}'
                if f'{prefix}.weight' in params:
                    # TE performance mode stores [expert, out, in] in a single parameter.
                    grouped = params.pop(f'{prefix}.weight')
                    if grouped.ndim != 3 or grouped.shape[0] != count:
                        raise ValueError(f'{prefix}.weight: expected {count} grouped expert matrices')
                    matrices = grouped.unbind(0)
                else:
                    matrices = [params.pop(f'{prefix}.weight{i}') for i in range(count)]
                for i, matrix in enumerate(matrices):
                    params[f'{name}.expert{i}.{fc}'] = matrix
    return params


@torch.no_grad()
def initialize_chunk(model, path, save):
    """Save baseline weights or restore them and verify the resulting parameter bytes."""
    params = logical_parameters(model)
    if save:
        reference = {key: value.detach().cpu().contiguous() for key, value in params.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent) as tmp:
            torch.save(reference, tmp)
            tmp.flush()
            # Hard linking publishes the complete shard without overwriting another run.
            os.link(tmp.name, path)
    else:
        reference = torch.load(str(path), weights_only=True, mmap=True, map_location='cpu')
        if reference.keys() != params.keys():
            raise ValueError(f'{path}: parameter keys differ: {sorted(reference.keys() ^ params.keys())}')

    digest = hashlib.sha256()
    for key in sorted(params):
        param, expected = params[key], reference[key]
        if param.shape != expected.shape or param.dtype != expected.dtype:
            raise ValueError(f'{path}: {key} has incompatible shape or dtype')
        digest.update(f'{key} {param.dtype} {tuple(param.shape)}\n'.encode())
        if not param.numel():
            continue
        if param.ndim == 0:
            param, expected = param.view(1), expected.view(1)
        # Bound the temporary copies for transposed expert weights.
        block_rows = max(1, (16 * 1024**2) // (param[0].numel() * param.element_size()))
        for start in range(0, param.shape[0], block_rows):
            dst = param[start:start + block_rows]
            src = expected[start:start + block_rows]
            if not save:
                dst.copy_(src)
            actual = dst.cpu().contiguous().view(torch.uint8)
            if not torch.equal(actual, src.contiguous().view(torch.uint8)):
                raise ValueError(f'{path}: {key} differs from reference at row {start}')
            digest.update(actual.numpy())
    return digest.hexdigest()


def validate_initial_weight_sources(args):
    # Megatron loads these checkpoints after model_provider returns, overwriting
    # precisely the initial state whose fingerprint this wrapper records.
    sources = {
        '--load': getattr(args, 'load', None) is not None,
        '--pretrained-checkpoint': getattr(args, 'pretrained_checkpoint', None) is not None,
        '--moe-use-upcycling': getattr(args, 'moe_use_upcycling', False),
    }
    for option, enabled in sources.items():
        if enabled:
            raise ValueError(f'{option} can replace the verified initial model weights in strict MoE FPG')


def main():
    import mindspeed.megatron_adaptor  # noqa: F401 -- install before importing Megatron

    # pretrain_gpt.py and its sibling model_provider.py are supplied by Megatron.
    sys.path.insert(0, str(Path.cwd()))
    import model_provider
    from megatron.training import get_args

    provider = model_provider.model_provider
    directory = Path(os.environ['FPG_MOE_WEIGHTS_DIR'])
    mode = os.environ['FPG_MOE_WEIGHTS_MODE']
    if mode not in ('save', 'load'):
        raise ValueError('FPG_MOE_WEIGHTS_MODE must be save or load')
    save = mode == 'save'
    rank = int(os.environ['RANK'])
    chunks = 0

    @wraps(provider)
    def with_reference_weights(*args, **kwargs):
        nonlocal chunks
        validate_initial_weight_sources(get_args())
        model = provider(*args, **kwargs)
        stage = kwargs.get('vp_stage', getattr(model, 'vp_stage', None))
        stage = chunks if stage is None else stage
        path = directory / f'rank{rank}_vp{stage}.pt'
        digest = initialize_chunk(model, path, save)
        print(f'FPG_INITIAL_WEIGHTS rank={rank} vp={stage} sha256={digest}', flush=True)
        chunks += 1
        return model

    model_provider.model_provider = with_reference_weights
    runpy.run_path(str(Path.cwd() / 'pretrain_gpt.py'), run_name='__main__')
    if not chunks:
        raise RuntimeError('pretrain_gpt.py did not build a model through model_provider')
    print(
        f'FPG_PEAK_MEMORY rank={rank} allocated_bytes={torch.npu.max_memory_allocated()} '
        f'reserved_bytes={torch.npu.max_memory_reserved()}',
        flush=True,
    )


if __name__ == '__main__':
    main()
