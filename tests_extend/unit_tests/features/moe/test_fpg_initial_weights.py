# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU regressions for the TE-to-packed layout used by the MoE FPG case."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn


def _load(name):
    path = Path(__file__).resolve().parents[4] / 'tests_extend/system_tests/feature_precision_guarding' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


weights = _load('pretrain_moe_same_weights')
driver = _load('pretrain_gpt_fpg')
VALID_STEP = 'iteration 1/1 | lm loss: 2.0 | number of skipped iterations: 0 | number of nan iterations: 0 |'


def _make_model(layout):
    model = nn.Module()
    model.router = nn.Linear(3, 2)
    experts = model.experts = nn.Module()
    experts.num_local_experts = 2
    if layout == 'mindspeed':
        experts.config = SimpleNamespace(hidden_size=3)
        experts.weight1 = nn.Parameter(torch.randn(3, 8))
        experts.weight2 = nn.Parameter(torch.randn(8, 3))
    else:
        experts.linear_fc1 = nn.Module()
        experts.linear_fc2 = nn.Module()
        for layer, width, height in ((experts.linear_fc1, 4, 3), (experts.linear_fc2, 3, 4)):
            if layout == 'performance':
                layer.weight = nn.Parameter(torch.randn(2, width, height))
            for index in range(2):
                param = None if layout == 'performance' else nn.Parameter(torch.randn(width, height))
                layer.register_parameter(f'weight{index}', param)
    return model


@pytest.mark.parametrize('source', ['compatible', 'performance', 'mindspeed'])
def test_reference_round_trips_across_expert_layouts(tmp_path, source):
    path = tmp_path / 'rank2_vp1.pt'
    reference = _make_model(source)
    digest = weights.initialize_chunk(reference, path, save=True)
    logical = torch.load(path, weights_only=True)
    for layout in ('compatible', 'performance', 'mindspeed'):
        model = _make_model(layout)
        assert weights.initialize_chunk(model, path, save=False) == digest
        assert torch.equal(reference.router.weight, model.router.weight)
        for i in range(2):
            fc1, fc2 = (logical[f'experts.expert{i}.{fc}'] for fc in ('fc1', 'fc2'))
            if layout == 'mindspeed':
                assert torch.equal(fc1.T, model.experts.weight1.view(2, 3, 4)[i])
                assert torch.equal(fc2.T, model.experts.weight2.view(2, 4, 3)[i])
            elif layout == 'performance':
                assert torch.equal(fc1, model.experts.linear_fc1.weight[i])
                assert torch.equal(fc2, model.experts.linear_fc2.weight[i])
            else:
                assert torch.equal(fc1, model.experts.linear_fc1.get_parameter(f'weight{i}'))
                assert torch.equal(fc2, model.experts.linear_fc2.get_parameter(f'weight{i}'))


def test_incompatible_reference_fails_before_training(tmp_path):
    path = tmp_path / 'rank0_vp0.pt'
    model = _make_model('mindspeed')
    torch.save({'router.weight': torch.zeros(2, 3)}, path)
    with pytest.raises(ValueError, match='parameter keys differ'):
        weights.initialize_chunk(model, path, save=False)
    with pytest.raises(FileExistsError):
        weights.initialize_chunk(model, path, save=True)


@pytest.mark.parametrize('feature_digest', ['', 'a' * 64, 'b' * 64])
def test_report_requires_matching_initial_weight_fingerprints(tmp_path, feature_digest):
    for name, digest in [('baseline', 'a' * 64), ('feature', feature_digest)]:
        (tmp_path / f'{name}.log').write_text(
            '  world_size ........... 1\n  virtual_pipeline_model_parallel_size ...... None\n'
            f'FPG_INITIAL_WEIGHTS rank=0 vp=0 sha256={digest}\n{VALID_STEP}\n'
        )
    result = driver.compare_loss_with_baseline('feature', 'baseline', tmp_path, compare_initial_weights=True)
    if feature_digest == 'a' * 64:
        assert result['MRE'] == 0.0
    else:
        assert 'weight fingerprints' in result['err_msg']


def test_same_day_moe_run_preserves_legacy_baseline(tmp_path, monkeypatch):
    import time

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('FPG_MOE_WEIGHTS_DIR', raising=False)
    data = 'run_baseline: True\nspec: {}\nbaseline: {}\nfeatures: []\n'
    legacy = tmp_path / 'llama.yaml'
    legacy.write_text(data)
    moe = tmp_path / 'moe.yaml'
    moe.write_text(data + 'compare_initial_weights: True\n')

    def write_log(feat_name, feat_conf, spec_param, logs_dir, report_file, compare_initial_weights=False):
        content = 'moe' if 'initial_weights_dir' in spec_param else 'llama'
        (Path(logs_dir) / 'baseline-run-00.log').write_text(content)

    monkeypatch.setattr(driver, 'run_feature_instance', write_log)
    driver.xtest_pretrain_fpg(str(legacy))
    driver.xtest_pretrain_fpg(str(moe))
    log_dir = tmp_path / time.strftime('%Y_%m_%dlogs')
    assert (log_dir / 'baseline-run-00.log').read_text() == 'llama'
    assert (log_dir / 'moe' / 'baseline-run-00.log').read_text() == 'moe'


@pytest.mark.parametrize('run', ['baseline', 'feature'])
@pytest.mark.parametrize('counter', ['skipped', 'nan'])
@pytest.mark.parametrize('value', ['1', 'missing'])
def test_strict_comparison_requires_successful_optimizer_updates(tmp_path, run, counter, value):
    header = ('world_size .... 1\nvirtual_pipeline_model_parallel_size .... None\n'
              f'FPG_INITIAL_WEIGHTS rank=0 vp=0 sha256={"a" * 64}\n')
    for name in ('baseline', 'feature'):
        step = VALID_STEP.replace('lm loss: 2.0', 'lm loss: 0.0')
        if name == run:
            old = f'number of {counter} iterations: 0 |'
            step = step.replace(old, '' if value == 'missing' else f'number of {counter} iterations: 1 |')
        (tmp_path / f'{name}.log').write_text(header + step + '\n')
    result = driver.compare_loss_with_baseline('feature', 'baseline', tmp_path, compare_initial_weights=True)
    assert f'{run}.log' in result['err_msg']
    assert f'iteration 1: expected zero {counter} iterations' in result['err_msg']


@pytest.mark.parametrize('fault', ['missing', 'conflict', 'unexpected', 'unknown_topology'])
def test_identically_incomplete_or_conflicting_logs_fail_strict_comparison(tmp_path, fault):
    topology = 'world_size ........ 2\nvirtual_pipeline_model_parallel_size .... 2\n'
    shards = [(0, 0), (0, 1), (1, 0), (1, 1)]
    if fault == 'missing':
        shards.pop()
    if fault == 'unexpected':
        shards.append((2, 0))
    records = ''.join(f'FPG_INITIAL_WEIGHTS rank={r} vp={v} sha256={"a" * 64}\n' for r, v in shards)
    if fault == 'conflict':
        records += f'FPG_INITIAL_WEIGHTS rank=0 vp=0 sha256={"b" * 64}\n'
    if fault == 'unknown_topology':
        topology = ''
    for name in ('baseline', 'feature'):
        (tmp_path / f'{name}.log').write_text(f'{topology}{records}{VALID_STEP}\n')
    result = driver.compare_loss_with_baseline('feature', 'baseline', tmp_path, compare_initial_weights=True)
    assert 'weight fingerprints' in result['err_msg']


@pytest.mark.parametrize('source', ['load', 'pretrained_checkpoint', 'moe_use_upcycling'])
def test_strict_wrapper_rejects_later_weight_replacement(source):
    args = SimpleNamespace(finetune=True, load=None, pretrained_checkpoint=None, moe_use_upcycling=False)
    weights.validate_initial_weight_sources(args)
    setattr(args, source, True if source == 'moe_use_upcycling' else '/extra/checkpoint')
    with pytest.raises(ValueError, match='can replace the verified initial model weights'):
        weights.validate_initial_weight_sources(args)


@pytest.mark.parametrize(
    'strict,external,expected_modes',
    [(False, False, ['ordinary', 'ordinary']), (True, False, ['save', 'load']), (True, True, ['load', 'load'])],
)
def test_driver_assigns_weight_mode_by_role_through_moe_launcher(tmp_path, monkeypatch, strict, external, expected_modes):
    monkeypatch.chdir(tmp_path)
    for key in ('INITIAL_WEIGHTS_DIR', 'FPG_MOE_WEIGHTS_MODE', 'FPG_MOE_WEIGHTS_DIR'):
        monkeypatch.delenv(key, raising=False)
    if external:
        monkeypatch.setenv('FPG_MOE_WEIGHTS_DIR', str(tmp_path / 'provided weights'))
    torchrun = tmp_path / 'torchrun'
    torchrun.write_text(
        '#!/bin/bash\n'
        'echo "${FPG_MOE_WEIGHTS_MODE:-ordinary}|${FPG_MOE_WEIGHTS_DIR:-}|$*" >> "$PWD/calls"\n'
        'echo "world_size ........ 1"\necho "virtual_pipeline_model_parallel_size .... None"\n'
        f'echo "FPG_INITIAL_WEIGHTS rank=0 vp=0 sha256={"a" * 64}"\n'
        f'echo "{VALID_STEP}"\n'
    )
    torchrun.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    usecase = tmp_path / 'case.yaml'
    usecase.write_text(
        f'run_baseline: true\ncompare_initial_weights: {strict}\nspec: {{}}\n'
        'baseline:\n  run:\n    - {script_file: pretrain_fpg_moe.sh, param: {}}\n'
        'features:\n  - extra_only:\n      run:\n        - script_file: pretrain_fpg_moe.sh\n'
        '          param: {extra_args: --moe-allgather-overlap-comm}\n'
    )
    driver.xtest_pretrain_fpg(str(usecase))
    calls = [line.split('|', 2) for line in (tmp_path / 'calls').read_text().splitlines()]
    assert [mode for mode, _, _ in calls] == expected_modes
    assert calls[0][1] == calls[1][1]
    if external:
        assert calls[0][1] == str(tmp_path / 'provided weights')
    entry = 'pretrain_moe_same_weights.py' if strict else 'pretrain_gpt.py'
    assert all(entry in args for _, _, args in calls)
    assert '--moe-allgather-overlap-comm' in calls[1][2]


def test_strict_driver_fails_without_precision_criterion_when_a_shard_is_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / 'incomplete.sh'
    script.write_text(
        'echo "world_size .... 2"\necho "virtual_pipeline_model_parallel_size .... None"\n'
        f'echo "FPG_INITIAL_WEIGHTS rank=0 vp=0 sha256={"a" * 64}"\n'
        f'echo "{VALID_STEP}"\n'
    )
    usecase = tmp_path / 'case.yaml'
    run = f'run: [{{script_file: "{script}", param: {{}}}}]'
    usecase.write_text(
        f'run_baseline: true\ncompare_initial_weights: true\nspec: {{}}\nbaseline:\n  {run}\n'
        f'features:\n  - incomplete:\n      {run}\n'
    )
    with pytest.raises(AssertionError, match=r'initial weight fingerprints: missing \[\(1, 0\)\]'):
        driver.xtest_pretrain_fpg(str(usecase))


def _comparison_log(flag, losses):
    lines = [
        'world_size .... 1', 'virtual_pipeline_model_parallel_size .... None',
        f'FPG_INITIAL_WEIGHTS rank=0 vp=0 sha256={"a" * 64}',
        *[f'  moe_allgather_overlap_comm .... {value}' for value in flag],
    ]
    for step, loss in enumerate(losses, start=1):
        lines.append(f'iteration {step}/{len(losses)} | lm loss: {loss} | '
                     'number of skipped iterations: 0 | number of nan iterations: 0 |')
    return '\n'.join(lines) + '\n'


@pytest.mark.parametrize('baseline,feature,expected_error', [
    (['False'], ['True'], None),
    (['True'], ['True'], 'expected moe_allgather_overlap_comm=False, got True'),
    (['False'], ['False'], 'expected moe_allgather_overlap_comm=True, got False'),
    ([], ['True'], 'missing resolved argument moe_allgather_overlap_comm'),
    (['False'], ['True', 'False'], 'expected moe_allgather_overlap_comm=True, got False'),
])
def test_allgather_case_verifies_resolved_switch_in_reused_and_new_logs(
    tmp_path, baseline, feature, expected_error
):
    (tmp_path / 'baseline-run-00.log').write_text(_comparison_log(baseline, [1]))
    script = tmp_path / 'feature.sh'
    script.write_text("cat <<'LOG'\n" + _comparison_log(feature, [1]) + 'LOG\n')
    source = driver.load_config(Path(driver.__file__).with_name('fpg_moe_usecase.yaml'))
    feature_name, feature_config = next(iter(source['features'][0].items()))
    feature_config['run'][0]['script_file'] = str(script)
    report = tmp_path / 'report.jsonl'
    args = (feature_name, feature_config, {}, str(tmp_path), str(report))
    if expected_error:
        with pytest.raises(AssertionError, match=expected_error):
            driver.run_feature_instance(*args, compare_initial_weights=True)
    else:
        driver.run_feature_instance(*args, compare_initial_weights=True)
        assert driver.load_comparison(report.read_text())['MRE'] == 0


def test_strict_comparison_reads_exact_log_even_with_backups(tmp_path):
    (tmp_path / 'baseline.log').write_text(_comparison_log(['False'], [1]))
    (tmp_path / 'feature.log.bak').write_text(_comparison_log(['True'], [1]))
    missing = driver.compare_loss_with_baseline('feature', 'baseline', tmp_path, compare_initial_weights=True)
    assert 'feature.log: no log file found' in missing['err_msg']
    (tmp_path / 'feature.log').write_text(_comparison_log(['True'], [2]))
    actual = driver.compare_loss_with_baseline('feature', 'baseline', tmp_path, compare_initial_weights=True)
    assert actual['MRE'] == pytest.approx(1.0)


def test_strict_comparison_includes_all_common_iterations(tmp_path):
    (tmp_path / 'baseline.log').write_text(_comparison_log(['False'], [1] * 12000))
    (tmp_path / 'feature.log').write_text(_comparison_log(['True'], [1] * 10000 + [2] * 2000))
    actual = driver.compare_loss_with_baseline('feature', 'baseline', tmp_path, compare_initial_weights=True)
    assert actual['compare_step_num'] == 12000
    assert actual['MRE'] == pytest.approx(1 / 6)
    assert driver.check_precision_criterion(actual, 0.02, 12000)
