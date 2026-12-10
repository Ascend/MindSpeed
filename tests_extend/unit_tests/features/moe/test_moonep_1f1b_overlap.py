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

"""Compare synchronous MoonEP and FB in separate eight-rank NPU processes.

CPU collection/comparison tests never import the device stack. Explicitly set
RUN_MOONEP_NPU_TESTS=1 and MEGATRON_ROOT to run the four hardware cases on Linux.
Each arm uses native model setup, DDP, distributed AdamW and schedule selection.
The full/uniform=1 case compares FB recompute against an uncheckpointed
synchronous reference, keeping this comparison independent of sync recompute.
"""
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest


CASES = ('moe', 'mixed', 'uniform', 'updates')


def _training_args(case, overlap):
    if case not in CASES:
        raise ValueError(f'unknown MoonEP test case: {case}')
    args = [
        '--transformer-impl', 'transformer_engine',
        '--tensor-model-parallel-size', '1', '--pipeline-model-parallel-size', '1',
        '--expert-model-parallel-size', '8', '--expert-tensor-parallel-size', '1',
        '--context-parallel-size', '1', '--num-layers', '8' if case == 'mixed' else '4', '--hidden-size', '256',
        '--ffn-hidden-size', '512', '--moe-ffn-hidden-size', '512',
        '--num-attention-heads', '8', '--seq-length', '128', '--max-position-embeddings', '128',
        '--micro-batch-size', '1', '--global-batch-size', '32' if case == 'updates' else '16',
        '--num-experts', '16', '--moe-router-topk', '2', '--moe-router-dtype', 'fp32',
        '--moe-layer-freq', '[1,1,0,0,1,0,1,0]' if case == 'mixed' else '1',
        '--moe-router-load-balancing-type', 'none',
        '--moe-token-dispatcher-type', 'flex', '--moe-flex-dispatcher-backend', 'moonep',
        '--moe-grouped-gemm', '--gemm-gradient-accumulation-fusion',
        '--moe-shared-expert-intermediate-size', '256', '--moonep-activation-zero-copy',
        '--use-distributed-optimizer', '--accumulate-allreduce-grads-in-fp32',
        '--disable-bias-linear', '--swiglu', '--normalization', 'RMSNorm',
        '--hidden-dropout', '0', '--attention-dropout', '0', '--bf16',
        '--no-gradient-accumulation-fusion', '--no-bias-dropout-fusion', '--no-bias-swiglu-fusion',
        '--no-masked-softmax-fusion', '--attention-softmax-in-fp32',
        '--position-embedding-type', 'rope', '--untie-embeddings-and-output-weights',
        '--mock-data', '--tokenizer-type', 'NullTokenizer', '--vocab-size', '128',
        '--train-iters', '3' if case == 'updates' else '1',
        '--lr', '0.001', '--min-lr', '0.001', '--lr-decay-style', 'constant',
        '--weight-decay', '0.01', '--clip-grad', '0', '--seed', '2026',
        '--log-interval', '1', '--eval-iters', '0', '--eval-interval', '1000', '--num-workers', '0',
        '--npu-deterministic', '--deterministic-mode', '--ckpt-format', 'torch',
    ]
    if overlap:
        args.append('--moe-fb-overlap')
        if case == 'uniform':
            args += ['--recompute-granularity', 'full', '--recompute-method', 'uniform',
                     '--recompute-num-layers', '1']
    return args


def _compare_snapshots(actual, expected, path='rank'):
    """A strict deterministic gate, including all tensor values and metadata."""
    import torch

    assert type(actual) is type(expected), path
    if isinstance(expected, torch.Tensor):
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), path
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=path)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _compare_snapshots(actual[key], expected[key], f'{path}/{key}')
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected), path
        for index, (left, right) in enumerate(zip(actual, expected)):
            _compare_snapshots(left, right, f'{path}/{index}')
    else:
        assert actual == expected, path


def _owned_gradients(model, optimizer):
    """Read only this rank's optimizer slices after gradient finalization."""
    gradients = {}
    children = getattr(optimizer, 'chained_optimizers', (optimizer,))
    for name, param in model.named_parameters():
        owners = [child for child in children if param in child.model_param_gbuf_map]
        assert len(owners) <= 1, f'duplicate optimizer ownership: {name}'
        if not owners:
            continue  # Other data-parallel ranks own this parameter.
        span = owners[0]._get_model_param_range_map(param)['param']
        assert param.main_grad is not None
        gradients[name] = dict(range=(span.start, span.end),
            value=param.main_grad.view(-1)[span.start:span.end].detach().cpu().clone())
    return gradients


def test_owned_gradient_capture_reads_only_local_optimizer_slice():
    from types import SimpleNamespace as NS
    import torch

    model = torch.nn.Linear(4, 2)
    model.weight.main_grad = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    optimizer = NS(model_param_gbuf_map={model.weight: object()},
                   _get_model_param_range_map=lambda param: {'param': NS(start=2, end=5)})
    captured = _owned_gradients(model, optimizer)
    assert set(captured) == {'weight'} and captured['weight']['range'] == (2, 5)
    torch.testing.assert_close(captured['weight']['value'], torch.tensor([2., 3., 4.]))
    model.weight.main_grad.zero_()
    torch.testing.assert_close(captured['weight']['value'], torch.tensor([2., 3., 4.]))
    with pytest.raises(AssertionError, match='duplicate optimizer ownership'):
        _owned_gradients(model, NS(chained_optimizers=(optimizer, optimizer)))


@pytest.mark.parametrize('field', ['output', 'input_grad', 'main_grad', 'parameter'])
def test_snapshot_comparison_rejects_tensor_difference_on_cpu(field):
    import torch

    expected = {field: torch.ones(4)}
    _compare_snapshots({field: expected[field].clone()}, expected)
    changed = {field: expected[field].clone()}
    changed[field][-1] += 1
    with pytest.raises(AssertionError, match=field):
        _compare_snapshots(changed, expected)


@pytest.mark.parametrize('case', CASES)
def test_device_recipe_only_changes_overlap_and_selected_recompute(case):
    sync, fb = _training_args(case, False), _training_args(case, True)
    extra = ['--moe-fb-overlap']
    if case == 'uniform':
        extra += ['--recompute-granularity', 'full', '--recompute-method', 'uniform',
                  '--recompute-num-layers', '1']
    assert fb == sync + extra
    assert '--use-distributed-optimizer' in sync
    assert '--deterministic-mode' in sync and '--use-flash-attn' not in sync
    assert '--profile' not in fb and '--recompute-granularity' not in sync


@pytest.mark.parametrize('case', CASES)
@pytest.mark.skipif(os.environ.get('RUN_MOONEP_NPU_TESTS') != '1',
                    reason='requires explicit RUN_MOONEP_NPU_TESTS=1 and eight NPUs')
def test_transformer_block_forward_backward_overlap(tmp_path, case):
    import torch

    assert sys.platform == 'linux', 'MoonEP hardware tests require Linux'
    assert (Path(os.environ['MEGATRON_ROOT']) / 'pretrain_gpt.py').is_file()
    assert not any(name in os.environ for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    root = Path(__file__).resolve().parents[4]
    snapshots = []
    # One-shot SHMEM and process runtime ownership require fresh arms.
    for mode in ('sync', 'fb'):
        output = tmp_path / mode
        output.mkdir()
        env = dict(os.environ, MOONEP_TEST_MODE=mode, MOONEP_TEST_CASE=case,
                   MOONEP_TEST_OUTPUT=str(output), MOONEP_BACKEND='npu',
                   CUDA_DEVICE_MAX_CONNECTIONS='1', NVTE_ALLOW_NONDETERMINISTIC_ALGO='0',
                   HCCL_DETERMINISTIC='TRUE', CLOSE_MATMUL_K_SHIFT='1', NCCL_ALGO='Ring',
                   PYTHONPATH=os.pathsep.join((str(root), os.environ['MEGATRON_ROOT'],
                                              os.environ.get('PYTHONPATH', ''))))
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                   '--nproc-per-node=8', '--max-restarts=0', str(Path(__file__).resolve()), '--worker']
        with (output / 'train.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                status = process.wait(timeout=600)
            finally:
                # Stop the dedicated process group, including workers after a
                # launcher failure. No shared user process or file is touched.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
        assert status == 0, f'{mode} failed; inspect {output / "train.log"}'
        snapshots.append([torch.load(output / f'rank{rank}.pt', map_location='cpu', weights_only=True)
                          for rank in range(8)])
    for rank, (reference, actual) in enumerate(zip(*snapshots)):
        _compare_snapshots(actual, reference, f'rank{rank}')
    # Dense optimizer shards must jointly cover every parameter. Local expert
    # parameters may be fully owned on each rank; duplicate ranges are valid.
    for step in range(3 if case == 'updates' else 1):
        for name, parameter in snapshots[0][0]['initial'].items():
            spans = sorted({tuple(rank['steps'][step]['main_grad'][name]['range'])
                            for rank in snapshots[0] if name in rank['steps'][step]['main_grad']})
            end = 0
            for start, stop in spans:
                assert start <= end, f'uncovered gradient: {name}/{end}:{start}'
                end = max(end, stop)
            assert end == parameter.numel(), f'incomplete gradient coverage: {name}'


def _run_device_worker():
    """Install observations around native pretrain; never used by CPU tests."""
    from functools import wraps
    import runpy

    case, mode = os.environ['MOONEP_TEST_CASE'], os.environ['MOONEP_TEST_MODE']
    sys.argv = [sys.argv[0], *_training_args(case, mode == 'fb')]
    import torch
    torch.use_deterministic_algorithms(True)
    # Give import-time stale-JIT-lock cleanup an empty private directory.
    # Leave the directory intact and restore the caller's cache for operators.
    import tempfile
    previous_cache = os.environ.get('TORCH_EXTENSIONS_DIR')
    os.environ['TORCH_EXTENSIONS_DIR'] = tempfile.mkdtemp(prefix='moonep_fb_test_adaptor_')
    try:
        import mindspeed.megatron_adaptor  # noqa: F401
    finally:
        if previous_cache is None:
            os.environ.pop('TORCH_EXTENSIONS_DIR', None)
        else:
            os.environ['TORCH_EXTENSIONS_DIR'] = previous_cache
    from megatron.core.transformer.module import MegatronModule
    from megatron.training import training
    import megatron.training as entry

    count, updates = (4, 3) if case == 'updates' else (2, 1)
    rank = int(os.environ['RANK'])
    observations, state = [], {}
    pairs = []
    if mode == 'fb':
        from mindspeed.core.transformer.moe.moe_feature.moonep_fb_overlap.overlap_funcs import fwdbwd
        for name in ('forward_moe_backward_moe', 'forward_moe_backward_dense',
                     'forward_dense_backward_moe', 'forward_dense_backward_dense'):
            original = getattr(fwdbwd, name)

            def paired(*args, _original=original, _name=name, **kwargs):
                pairs.append(_name)
                return _original(*args, **kwargs)

            setattr(fwdbwd, name, paired)

    class BlockModel(MegatronModule):
        def __init__(self, decoder):
            super().__init__(config=decoder.config)
            self.decoder, self.config = decoder, decoder.config
            self.share_embeddings_and_output_weights = False
            self.pre_process = self.post_process = True
            parameter = next(decoder.parameters())
            self.upstream = torch.nn.Linear(256, 256, bias=False,
                                           dtype=parameter.dtype, device=parameter.device)
            with torch.no_grad():
                self.upstream.weight.zero_()
                self.upstream.weight.diagonal().fill_(1)

        def set_input_tensor(self, tensors):
            assert tensors == [None], 'this comparison is TP1/PP1'
            self.decoder.set_input_tensor(None)

        def forward(self, hidden, mask, *, extra_block_kwargs=None):
            return self.decoder(self.upstream(hidden), mask, **(extra_block_kwargs or {}))

    class Dataset:
        def __init__(self, size):
            self.size = max(1, int(size))

        def __len__(self):
            return self.size

        def __getitem__(self, index):
            return {'unused': torch.tensor(index)}

    def datasets(samples):
        return Dataset(samples[0]), None, None

    datasets.is_distributed = True

    def forward_step(iterator, model):
        parameter = next(model.parameters())
        if 'inputs' not in state:
            generator = torch.Generator().manual_seed(6100 + rank)
            state['inputs'] = [(torch.randn((128, 1, 256), generator=generator) * .2).to(parameter)
                               for _ in range(count)]
            state['cotangents'] = [(torch.randn((128, 1, 256), generator=generator) * .01).to(parameter)
                                   for _ in range(count)]
        index = len(observations)
        leaf = state['inputs'][index].detach().requires_grad_(True)
        mask = torch.ones((1, 1, 128, 128), dtype=torch.bool, device=parameter.device).triu(1)
        # The MoonEP adapter binds the schedule's extra_block_kwargs to model.forward.
        output = model(leaf, mask)
        observations.append((leaf, output.detach().clone()))

        def loss(value):
            scalar = (value.float() * state['cotangents'][index].float()).sum()
            tokens = scalar.new_ones((), dtype=torch.int64)
            return scalar, tokens, {'block loss': torch.stack((scalar.detach(), tokens.float()))}

        return output, loss

    original_pretrain = entry.pretrain

    @wraps(original_pretrain)
    def pretrain(*args, **kwargs):
        args = list(args)
        assert len(args) >= 5 and callable(args[2]), 'requires matching Megatron 0.18 pretrain API'
        provider = args[2]

        def block_provider(*values, **options):
            decoder = provider(*values, **options).decoder
            kinds = tuple(int(hasattr(layer.mlp, 'experts')) for layer in decoder.layers)
            assert kinds == ((1, 1, 0, 0, 1, 0, 1, 0) if case == 'mixed' else (1, 1, 1, 1))
            return BlockModel(decoder)

        args[1], args[2], args[4] = datasets, block_provider, forward_step
        return original_pretrain(*args, **kwargs)

    entry.pretrain = pretrain
    original_setup, original_train = training.setup_model_and_optimizer, training.train_step

    @wraps(original_setup)
    def setup(*args, **kwargs):
        result = original_setup(*args, **kwargs)
        model, = result[0]
        while not isinstance(model, BlockModel):
            model = model.module
        state['model'] = model
        state['initial'] = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
        optimizer = result[1]
        original_update = optimizer.step

        def update(*args, **kwargs):
            torch.npu.synchronize()
            state['gradients'] = _owned_gradients(model, optimizer)
            result = original_update(*args, **kwargs)
            torch.npu.synchronize()
            state['parameters'] = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
            return result

        optimizer.step = update
        return result

    training.setup_model_and_optimizer = setup
    rows = []

    @wraps(original_train)
    def train(*args, **kwargs):
        result = original_train(*args, **kwargs)
        torch.npu.synchronize()
        assert result[1] == 0 and len(observations) == count, 'skipped update or incomplete microbatches'
        assert all(leaf.grad is not None for leaf, _ in observations)
        if mode == 'fb':
            assert len(pairs) == (count - 1) * (8 if case == 'mixed' else 4), 'incomplete Block pairing'
            expected_pairs = ({'forward_moe_backward_dense', 'forward_dense_backward_moe'}
                              if case == 'mixed' else {'forward_moe_backward_moe'})
            if case == 'mixed':
                expected_pairs |= {'forward_moe_backward_moe', 'forward_dense_backward_dense'}
            assert set(pairs) == expected_pairs
            from mindspeed.core.transformer.moe.moe_feature.moonep_fb_overlap import session
            current = session.get_session()
            assert not current['bank_owners'] and current['outstanding_operations'] == 0
            assert not current['execution_active']
        rows.append(dict(output=[value.cpu() for _, value in observations],
                         input_grad=[leaf.grad.detach().cpu().clone() for leaf, _ in observations],
                         main_grad=state.pop('gradients'), parameter=state.pop('parameters')))
        observations.clear()
        pairs.clear()
        if len(rows) == updates:
            assert any(not torch.equal(value, rows[-1]['parameter'][name])
                       for name, value in state['initial'].items()), 'optimizer did not update parameters'
            torch.save(dict(initial=state['initial'], steps=rows,
                            inputs=[value.cpu() for value in state['inputs']],
                            cotangents=[value.cpu() for value in state['cotangents']]),
                       Path(os.environ['MOONEP_TEST_OUTPUT']) / f'rank{rank}.pt')
        return result

    training.train_step = train
    runpy.run_path(str(Path(os.environ['MEGATRON_ROOT']) / 'pretrain_gpt.py'), run_name='__main__')


if __name__ == '__main__':
    if sys.argv[1:] != ['--worker'] or os.environ.get('RUN_MOONEP_NPU_TESTS') != '1':
        raise SystemExit('use pytest; --worker requires explicit RUN_MOONEP_NPU_TESTS=1')
    _run_device_worker()
