# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Unit tests for the feature-precision-guarding acceptance checks.

CPU fixtures exercise the 2,000-step comparison window, the 2% acceptance
threshold and the 1% challenge threshold. Synthetic logs and reports cover
zero and non-finite losses, skipped updates, incomplete comparisons and failed
training. A stub launcher checks argument handling and exit status propagation.
"""

import importlib.util
import os
from pathlib import Path
import subprocess

import pytest


def _load_fpg_driver():
    repo_root = Path(__file__).resolve().parents[4]
    driver_path = repo_root / 'tests_extend/system_tests/feature_precision_guarding/pretrain_gpt_fpg.py'
    spec = importlib.util.spec_from_file_location('pretrain_gpt_fpg', driver_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fpg = _load_fpg_driver()

RECORDED_REPORT = (
    '{"time": "2026_09_22 12:21:17", '
    '"allgather_overlap-run-00 vs baseline-run-00": '
    '{"compare_step_num": 2000, "MRE": 0.002532689767221398, '
    '"MaxRE": 0.09827844392872821, "MAE": 0.01803218409204601, '
    '"MaxAE": 0.6019480000000001}}'
)

SMOKE_REPORT = (
    '{"time": "2026_09_22 10:48:00", '
    '"allgather_overlap-run-00 vs baseline-run-00": '
    '{"compare_step_num": 19, "MRE": 0.01145, "MaxRE": 0.0373, '
    '"MAE": 0.0201, "MaxAE": 0.412}}'
)

MEAN_TOLERANCE = 0.02
CHALLENGE_TOLERANCE = 0.01
MIN_COMPARED_STEPS = 2000


def _check(comparison, mean_tolerance=MEAN_TOLERANCE, min_steps=MIN_COMPARED_STEPS):
    return fpg.check_precision_criterion(comparison, mean_tolerance, min_steps)


def test_recorded_2000step_evidence_satisfies_the_criterion():
    comparison = fpg.load_comparison(RECORDED_REPORT)
    assert _check(comparison) == []
    assert comparison['compare_step_num'] == 2000


def test_recorded_evidence_also_meets_the_challenge_line():
    comparison = fpg.load_comparison(RECORDED_REPORT)
    assert _check(comparison, mean_tolerance=CHALLENGE_TOLERANCE) == []
    assert comparison['MRE'] <= CHALLENGE_TOLERANCE


def test_checker_rejects_a_regressed_mean_error():
    comparison = fpg.load_comparison(RECORDED_REPORT)
    comparison['MRE'] = 0.031
    assert _check(comparison) == ['MRE 3.1000% exceeds the 2.0% criterion']


def test_checker_rejects_a_short_window_masquerading_as_acceptance():
    comparison = fpg.load_comparison(SMOKE_REPORT)
    assert comparison['MRE'] <= MEAN_TOLERANCE
    assert _check(comparison) == ['only 19 comparable iterations (need >= 2000)']


def test_checker_reports_both_problems_at_once():
    problems = _check({'compare_step_num': 10, 'MRE': 0.5})
    assert len(problems) == 2


def test_checker_surfaces_the_reason_a_run_failed():
    assert _check({'err_msg': 'no log file found.'}) == ['no log file found.']


def test_checker_treats_a_missing_step_count_as_zero():
    assert _check({'MRE': 0.001}) == ['only 0 comparable iterations (need >= 2000)']


def test_checker_rejects_a_nan_mean_error():
    assert _check({'compare_step_num': 2000, 'MRE': float('nan')}) == ['MRE nan is not a finite number']


def test_checker_rejects_an_infinite_mean_error():
    assert _check({'compare_step_num': 2000, 'MRE': float('inf')}) == ['MRE inf is not a finite number']


def test_checker_rejects_a_non_finite_step_count():
    assert _check({'compare_step_num': float('nan'), 'MRE': 0.001}) == ['invalid comparable iteration count: nan']


def test_checker_rejects_a_non_finite_threshold():
    problems = _check({'compare_step_num': 2000, 'MRE': 0.001}, mean_tolerance=float('nan'))
    assert problems == ['criterion thresholds must be finite']


def test_report_validator_accepts_complete_evidence(tmp_path):
    report = tmp_path / 'report.csv'
    report.write_text(RECORDED_REPORT + '\n', encoding='utf-8')
    fpg.validate_precision_report(
        report,
        {'mean_relative_error': MEAN_TOLERANCE, 'min_compared_steps': MIN_COMPARED_STEPS},
    )


def test_report_validator_rejects_short_evidence(tmp_path):
    report = tmp_path / 'report.csv'
    report.write_text(SMOKE_REPORT + '\n', encoding='utf-8')
    with pytest.raises(AssertionError, match='only 19 comparable iterations'):
        fpg.validate_precision_report(
            report,
            {'mean_relative_error': MEAN_TOLERANCE, 'min_compared_steps': MIN_COMPARED_STEPS},
        )


def test_loader_reads_the_comparison_despite_the_dynamic_key():
    comparison = fpg.load_comparison(RECORDED_REPORT)
    assert set(comparison) == {'compare_step_num', 'MRE', 'MaxRE', 'MAE', 'MaxAE'}


def test_loader_rejects_a_payload_with_several_comparisons():
    two = '{"time": "t", "a vs b": {"MRE": 0.001}, "a vs c": {"MRE": 0.002}}'
    with pytest.raises(ValueError, match='exactly one comparison record'):
        fpg.load_comparison(two)


def test_loader_rejects_a_payload_with_no_comparison():
    with pytest.raises(ValueError, match='exactly one comparison record'):
        fpg.load_comparison('{"time": "t"}')


def _write_loss_log(path, losses):
    path.write_text(
        ''.join(f'iteration {step}/ {len(losses)} | lm loss: {loss} |\n' for step, loss in enumerate(losses, start=1)),
        encoding='utf-8',
    )


@pytest.mark.parametrize('baseline_loss,feature_loss', [(2.0, 0.0), (0.0, 2.0)])
def test_zero_loss_difference_is_not_counted_as_perfect_accuracy(tmp_path, baseline_loss, feature_loss):
    _write_loss_log(tmp_path / 'baseline.log', [baseline_loss] * MIN_COMPARED_STEPS)
    _write_loss_log(tmp_path / 'feature.log', [feature_loss] * MIN_COMPARED_STEPS)

    comparison = fpg.compare_loss_with_baseline('feature', 'baseline', tmp_path)

    assert comparison['compare_step_num'] == MIN_COMPARED_STEPS
    assert comparison['MAE'] == pytest.approx(2.0)
    assert comparison['MRE'] > MEAN_TOLERANCE
    assert any('exceeds' in problem for problem in _check(comparison))


def test_matching_zero_losses_are_valid(tmp_path):
    for name in ('baseline', 'feature'):
        _write_loss_log(tmp_path / f'{name}.log', [0.0] * MIN_COMPARED_STEPS)

    comparison = fpg.compare_loss_with_baseline('feature', 'baseline', tmp_path)

    assert comparison['MRE'] == 0
    assert _check(comparison) == []


def test_explicitly_skipped_update_fails_even_without_weight_fingerprints(tmp_path):
    for name in ('baseline', 'feature'):
        _write_loss_log(tmp_path / f'{name}.log', [0.0])
    with (tmp_path / 'feature.log').open('a') as log:
        log.write('iteration 2/2 | number of skipped iterations: 1 | number of nan iterations: 0 |\n')
    result = fpg.compare_loss_with_baseline('feature', 'baseline', tmp_path)
    assert 'iteration 2: expected zero skipped iterations, got 1' in result['err_msg']


@pytest.mark.parametrize('invalid_loss', ['-1.0', 'nan', 'inf', '-inf', 'not-a-number'])
@pytest.mark.parametrize('invalid_run', ['baseline', 'feature'])
def test_invalid_loss_cannot_be_skipped_after_enough_valid_steps(tmp_path, invalid_loss, invalid_run):
    # Even with 2000 comparable good iterations, an invalid later loss must fail
    # the run rather than disappearing from the parser's comparison window.
    for name in ('baseline', 'feature'):
        losses = [2.0] * MIN_COMPARED_STEPS + [invalid_loss if name == invalid_run else 2.0]
        _write_loss_log(tmp_path / f'{name}.log', losses)

    comparison = fpg.compare_loss_with_baseline('feature', 'baseline', tmp_path)

    assert f'{invalid_run}.log' in comparison['err_msg']
    assert 'invalid lm loss' in comparison['err_msg']
    assert 'iteration 2001' in comparison['err_msg']
    assert _check(comparison)


def test_failed_training_does_not_create_a_passing_report(tmp_path, capsys):
    script = tmp_path / 'failed training.sh'
    script.write_text(
        'for step in {1..2000}; do\n'
        '  printf "iteration %s/ 2000 | lm loss: 2.0 |\\n" "$step"\n'
        'done\n'
        'echo "training failed after the final iteration" >&2\n'
        'exit 7\n',
        encoding='utf-8',
    )
    _write_loss_log(tmp_path / 'baseline-run-00.log', [2.0] * MIN_COMPARED_STEPS)
    report = tmp_path / 'report.jsonl'

    with pytest.raises(subprocess.CalledProcessError) as error:
        fpg.run_feature_instance(
            'feature', {'run': [{'script_file': str(script), 'param': {}}]}, {}, str(tmp_path), str(report)
        )

    assert error.value.returncode == 7
    assert not report.exists()
    log = (tmp_path / 'feature-run-00.log').read_text(encoding='utf-8')
    assert 'iteration 2000/' in log
    assert 'training failed after the final iteration' in log
    assert log in capsys.readouterr().out


def test_script_arguments_preserve_values_and_legacy_extra_args(tmp_path, capsys):
    script = tmp_path / 'show args.sh'
    script.write_text('printf "%s\\n" "$@"\necho "stderr is logged" >&2\n', encoding='utf-8')
    marker = tmp_path / 'unexpected-file'
    literal_path = f'data with spaces; $(touch {marker})'
    defaults = {'data_path': literal_path, 'tp_size': 1}
    params = {'tp_size': 2, 'extra_args': '"--overlap-grad-reduce --overlap-param-gather"'}

    fpg.run_script_instance({'script_file': str(script), 'param': params}, defaults, str(tmp_path), 'success')

    assert not marker.exists()
    assert defaults == {'data_path': literal_path, 'tp_size': 1}
    log = (tmp_path / 'success.log').read_text(encoding='utf-8')
    assert log.splitlines() == [
        f'DATA_PATH={literal_path}',
        'TP_SIZE=2',
        'EXTRA_ARGS=--overlap-grad-reduce --overlap-param-gather',
        'stderr is logged',
    ]
    assert log in capsys.readouterr().out


def test_moe_use_case_passes_literal_paths_to_torchrun(tmp_path, monkeypatch):
    case = fpg.load_config(Path(fpg.__file__).with_name('fpg_moe_usecase.yaml'))
    paths = {key: str(tmp_path / f'data set/{key}[0]') for key in ('data_path', 'vocab_file', 'merge_file')}
    spec = {**case['spec'], **paths}
    torchrun = tmp_path / 'torchrun'
    torchrun.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$ARGV_FILE"\n', encoding='utf-8')
    torchrun.chmod(0o755)
    monkeypatch.setenv('PATH', f'{tmp_path}{os.pathsep}{os.environ["PATH"]}')
    argv_file = tmp_path / 'argv'
    monkeypatch.setenv('ARGV_FILE', str(argv_file))

    def launch(config, label):
        fpg.run_script_instance(config['run'][0], spec, str(tmp_path), label)
        return argv_file.read_text(encoding='utf-8').splitlines()

    baseline = launch(case['baseline'], 'baseline')
    overlap = launch(case['features'][0]['allgather_overlap_comm'], 'overlap')
    for key, path in paths.items():
        assert baseline[baseline.index('--' + key.replace('_', '-')) + 1] == path
    flag = '--moe-allgather-overlap-comm'
    assert overlap.count(flag) == 1
    overlap.remove(flag)
    assert overlap == baseline


@pytest.mark.parametrize('training_exit', [0, 7])
def test_moe_system_script_preserves_training_status_from_launcher_directory(tmp_path, monkeypatch, training_exit):
    repo_root = Path(__file__).resolve().parents[4]
    script = repo_root / 'tests_extend/system_tests/feature_tests/megatron_moe.sh'
    fake_torchrun = tmp_path / 'torchrun'
    fake_torchrun.write_text(
        '#!/bin/bash\n'
        'printf "%s\\n" "$PWD" "${TASK_QUEUE_ENABLE:-missing}" "$@"\n'
        f'exit {training_exit}\n',
        encoding='utf-8',
    )
    fake_torchrun.chmod(0o755)
    monkeypatch.setenv('PATH', f'{tmp_path}{os.pathsep}{os.environ["PATH"]}')
    monkeypatch.delenv('TASK_QUEUE_ENABLE', raising=False)

    result = subprocess.run(['bash', str(script)], cwd=tmp_path, text=True, capture_output=True)

    assert result.returncode == training_exit
    assert result.stderr == ''
    output = result.stdout.splitlines()
    assert output[:2] == [str(tmp_path), '1']
    assert 'pretrain_gpt.py' in output[2:]


@pytest.mark.parametrize('failure,returncode', [('exit 7', 7), ('kill -TERM "$$"', -15), ('missing script', 127)])
def test_failed_baseline_rerun_cannot_be_reused(tmp_path, monkeypatch, failure, returncode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('FPG_MOE_WEIGHTS_DIR', str(tmp_path / 'weights'))
    baseline = tmp_path / 'baseline.sh'
    feature = tmp_path / 'feature.sh'
    output = (
        'echo "world_size .... 1"\necho "virtual_pipeline_model_parallel_size .... None"\n'
        f'echo "FPG_INITIAL_WEIGHTS rank=0 vp=0 sha256={"a" * 64}"\n'
        'echo "iteration 1/1 | lm loss: 2.0 | number of skipped iterations: 0 | number of nan iterations: 0 |"\n'
    )
    baseline.write_text(output)
    feature.write_text(output)
    case = tmp_path / 'case.yaml'
    settings = (
        'compare_initial_weights: true\nspec: {}\n'
        f'baseline:\n  run: [{{script_file: "{baseline}", param: {{}}}}]\n'
        f'features:\n  - feature:\n      run: [{{script_file: "{feature}", param: {{}}}}]\n'
        'precision_criterion: {mean_relative_error: 0.02, min_compared_steps: 1}\n'
    )
    case.write_text('run_baseline: true\n' + settings)
    fpg.xtest_pretrain_fpg(str(case))
    published_log = next(tmp_path.rglob('baseline-run-00.log'))
    assert 'iteration 1/1' in published_log.read_text()

    if failure == 'missing script':
        baseline.unlink()
    else:
        baseline.write_text(output + failure + '\n')
    with pytest.raises(subprocess.CalledProcessError) as error:
        fpg.xtest_pretrain_fpg(str(case))
    assert error.value.returncode == returncode
    assert not published_log.exists()
    diagnostic, = published_log.parent.glob('incomplete-baseline-run-00-*.log')
    assert ('No such file' if failure == 'missing script' else 'iteration 1/1') in diagnostic.read_text()

    case.write_text('run_baseline: false\n' + settings)
    with pytest.raises(ValueError, match='no reusable baseline'):
        fpg.xtest_pretrain_fpg(str(case))
    assert not (published_log.parent / 'report-case.jsonl').exists()
