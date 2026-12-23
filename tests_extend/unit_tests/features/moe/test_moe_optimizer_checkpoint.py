# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU cross-version tests for the old single Adam and the new dense/expert chain."""

from types import SimpleNamespace

import pytest
import torch
from megatron.core.dist_checkpointing.dict_utils import dict_list_map_inplace, merge, nested_values
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.dist_checkpointing.state_dict_utils import load_preprocess, save_preprocess
from megatron.core.dist_checkpointing.utils import extract_sharded_base
from megatron.core.optimizer.optimizer import ChainedOptimizer, Float16OptimizerWithFloat16Params

from mindspeed.core.optimizer.moe_checkpoint import check_moe_torch_checkpoint_wrapper, moe_optimizer_checkpoint_wrapper


def _optimizer(split, tp=4, etp=2, ep=1, empty_group=False):
    # Equal BF16 values with distinct masters and moments cannot be matched by value.
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16)) for _ in range(5)])
    model.config = SimpleNamespace(
        tensor_model_parallel_size=tp, expert_tensor_parallel_size=etp, expert_model_parallel_size=ep
    )
    config = SimpleNamespace(bf16=True, fp16=False, optimizer='adam', use_distributed_optimizer=False)
    model.expt_dp_group = SimpleNamespace(size=lambda: 1)
    layout = [[[0, 2], [4]], [[1, 3]]] if split else [[[0, 1, 2, 3], [4]]]
    if split and empty_group:
        layout[1].append([])
    children = []
    for expert, group_ids in enumerate(layout):
        # Avoid Megatron's device-only constructors, use its real state_dict and load_state_dict.
        child = object.__new__(Float16OptimizerWithFloat16Params)
        child.config = config
        child.grad_scaler = None
        child.init_state_fn = lambda *args: None
        child.float16_groups = [[model[i] for i in ids] for ids in group_ids]
        child.fp32_from_float16_groups = [[p.detach().float() for p in group] for group in child.float16_groups]
        groups = [
            dict(params=params, wd_mult=1 - i, lr_mult=1.0, is_decoupled_lr=False, is_expert_parallel=bool(expert))
            for i, params in enumerate(child.fp32_from_float16_groups)
        ]
        child.optimizer = torch.optim.AdamW(groups, lr=0.01 if split else 0.02)
        for ids, params in zip(group_ids, child.fp32_from_float16_groups):
            for i, p in zip(ids, params):
                model[i].allreduce = not expert
                p.fill_(0 if split else 1 + i * 0.0001)
                child.optimizer.state[p] = dict(exp_avg=p * 2, exp_avg_sq=p * 3, step=torch.tensor(2.0))
        children.append(child)
    chain = ChainedOptimizer(children)
    build = moe_optimizer_checkpoint_wrapper(lambda *_: chain)
    return model, build(config, [model])


def _load_sharded(old_model, old, model, new):
    # Reproduce torch_dist's named tensor transfer and common/local metadata merge in memory.
    def sharded(module, optimizer, loading):
        weights = {name: ShardedTensor.from_rank_offsets(name, p) for name, p in module.named_parameters()}
        return {
            'optimizer': optimizer.sharded_state_dict(
                weights, is_loading=loading, metadata={'chained_optim_avoid_prefix': True}
            )
        }

    old_shards, common = save_preprocess(sharded(old_model, old, False), validate_access_integrity=False)
    current, local, _ = load_preprocess(sharded(model, new, True))
    current, _ = extract_sharded_base(current)
    saved = {s.key: s.data for s in nested_values(old_shards)}
    dict_list_map_inplace(lambda t: saved[t.key], current)
    merge(common, local)
    merge(common, current)
    return common['optimizer']


@pytest.mark.parametrize('tp,etp', [(4, 2), (2, 1), (1, 2)])
@pytest.mark.parametrize('sharded', [False, True], ids=['in_memory', 'torch_dist'])
def test_resume_old_adam_and_reload_new_state(tp, etp, sharded):
    old_model, old = _optimizer(False, tp, etp)
    model, new = _optimizer(True, tp, etp)
    saved = _load_sharded(old_model, old, model, new) if sharded else old.state_dict()
    new.load_state_dict(saved)
    _, reloaded = _optimizer(True, tp, etp)
    reloaded.load_state_dict(new.state_dict())
    for expert, (child, indices) in enumerate(zip(reloaded.chained_optimizers, [[0, 2, 4], [1, 3]])):
        for group in child.optimizer.param_groups:
            assert group['lr'] == 0.02
            assert group['is_expert_parallel'] == bool(expert)
        for p, index in zip(child.get_parameters(), indices, strict=True):
            expected = torch.full_like(p, 1 + index * 0.0001)
            assert torch.equal(p, expected)
            state = child.optimizer.state[p]
            assert torch.equal(state['exp_avg'], expected * 2)
            assert torch.equal(state['exp_avg_sq'], expected * 3)
            assert state['step'] == 2


@pytest.mark.parametrize('tp,etp,ep', [(2, 2, 1), (2, 1, 2), (2, 2, 2)])
def test_unaffected_topologies_keep_native_loader(tp, etp, ep):
    _, optimizer = _optimizer(True, tp, etp, ep)
    assert optimizer.load_state_dict.__func__ is ChainedOptimizer.load_state_dict


@pytest.mark.parametrize('key', ['exp_avg', 'exp_avg_sq', 'step'])
def test_incomplete_legacy_state_fails_before_loading(key):
    _, old = _optimizer(False)
    _, new = _optimizer(True)
    saved = old.state_dict()
    del saved['optimizer']['state'][1][key]
    with pytest.raises(ValueError, match='Cannot split legacy MoE optimizer checkpoint.*parameter 1'):
        new.load_state_dict(saved)
    assert all(torch.count_nonzero(p) == 0 for p in new.get_parameters())


def test_missing_shard_is_not_a_flat_checkpoint():
    old_model, old = _optimizer(False)
    model, new = _optimizer(True)
    saved = _load_sharded(old_model, old, model, new)
    del saved[0]
    with pytest.raises(ValueError, match='optimizer shards'):
        new.load_state_dict(saved)


@pytest.mark.parametrize('split', [False, True])
def test_legacy_torch_file_cannot_distinguish_expert_shards(split):
    model, old = _optimizer(split, tp=1, etp=2)
    args = model.config
    args.finetune = args.no_load_optim = False
    result = ({'optimizer': old.state_dict()}, 'mp_rank_00', False, SimpleNamespace(name='LEGACY'))
    read = check_moe_torch_checkpoint_wrapper(lambda *args: result)
    with pytest.raises(ValueError, match='complete torch_dist checkpoint'):
        read('ckpt', args)
    assert read('ckpt', args, rank0=True) is result
    args.no_load_optim = True
    assert read('ckpt', args) is result


def test_sharded_empty_expert_group_preserves_the_local_layout():
    old_model, old = _optimizer(False)
    model, new = _optimizer(True, empty_group=True)
    new.load_state_dict(_load_sharded(old_model, old, model, new))
    group = new.chained_optimizers[1].optimizer.param_groups[1]
    assert group['params'] == [] and group['wd_mult'] == 0 and group['is_expert_parallel']


def test_legacy_replicas_sync_only_expert_weights_masters_and_moments(monkeypatch):
    _, old = _optimizer(False)
    model, new = _optimizer(True)
    model.expt_dp_group = SimpleNamespace(size=lambda: 4)
    sent = set()
    monkeypatch.setattr(torch.distributed, 'get_global_rank', lambda group, rank: 1)

    def broadcast(tensor, src, group):
        assert src == 1 and group is model.expt_dp_group
        sent.add(id(tensor))

    monkeypatch.setattr(torch.distributed, 'broadcast', broadcast)
    new.load_state_dict(old.state_dict())
    expert = new.chained_optimizers[1]
    expected = {id(model[1]), id(model[3])}
    for p in expert.get_parameters():
        state = expert.optimizer.state[p]
        expected.update(map(id, (p, state['exp_avg'], state['exp_avg_sq'])))
    assert sent == expected
    sent.clear()
    new.load_state_dict(new.state_dict())
    assert not sent
