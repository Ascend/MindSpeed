from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import stat
import numpy as np
import yaml


def load_comparison(raw):
    """Return the single comparison record from one fpg report line.

    The comparison key embeds the two run names, so it cannot be looked up by a
    fixed name -- everything except ``time`` is a comparison.
    """
    payload = json.loads(raw)
    comparisons = [value for key, value in payload.items() if key != 'time']
    if len(comparisons) != 1:
        raise ValueError(f'expected exactly one comparison record, got {len(comparisons)}')
    return comparisons[0]


def check_precision_criterion(comparison, mean_tolerance, min_steps):
    """Return the list of precision-criterion violations."""
    if 'err_msg' in comparison:
        # The run itself failed (missing log, unparsable losses); say so instead of
        # reporting "0 steps / infinite MRE", which hides the real cause.
        return [comparison['err_msg']]
    problems = []
    raw_steps = comparison.get('compare_step_num', 0)
    try:
        steps = int(raw_steps)
    except (TypeError, ValueError):
        steps = None
    try:
        mre = float(comparison.get('MRE', float('nan')))
    except (TypeError, ValueError):
        mre = float('nan')

    if steps is None:
        problems.append(f'invalid comparable iteration count: {raw_steps!r}')
    elif steps < min_steps:
        problems.append(f'only {steps} comparable iterations (need >= {min_steps})')
    if not math.isfinite(mre):
        # NaN/Inf MRE compares False against the threshold and would otherwise pass.
        problems.append(f'MRE {mre!r} is not a finite number')
    elif mre > mean_tolerance:
        problems.append(f'MRE {mre * 100.0:.4f}% exceeds the {mean_tolerance * 100.0:.1f}% criterion')
    if not math.isfinite(float(mean_tolerance)) or not math.isfinite(float(min_steps)):
        problems.append('criterion thresholds must be finite')
    return problems


def validate_precision_report(report_file, criterion):
    """Validate every comparison in an fpg report against the configured criterion."""
    with open(report_file, mode='r', encoding='utf-8') as report:
        lines = [line for line in report if line.strip()]
    if not lines:
        raise AssertionError(f'precision report is empty: {report_file}')

    try:
        mean_tolerance = criterion['mean_relative_error']
        min_steps = criterion['min_compared_steps']
    except KeyError as error:
        raise AssertionError(
            f'precision criterion is missing {error.args[0]!r}: set both `mean_relative_error` and '
            '`min_compared_steps` in the use case yaml.'
        ) from error
    for line_number, line in enumerate(lines, start=1):
        problems = check_precision_criterion(load_comparison(line), mean_tolerance, min_steps)
        if problems:
            raise AssertionError(f'{report_file}:{line_number}: ' + '; '.join(problems))


def load_config(conf_yaml):
    """
    Read the case YAML file.
    @param file_path: file path
    @return:
    """
    with open(file=conf_yaml, mode='r', encoding='utf-8') as f:
        crf = f.read()
        yaml_data = yaml.safe_load(stream=crf)
        return yaml_data


def write_file(file_path, write_content: str):
    flags = os.O_RDWR | os.O_CREAT
    modes = stat.S_IWUSR | stat.S_IRUSR | stat.S_IWGRP | stat.S_IRGRP
    with os.fdopen(os.open(file_path, flags, modes), 'a') as fout:
        fout.write(write_content)
        fout.write("\n")


def run_script_instance(script_conf: dict, spec_param: dict, logs_dir: str, log_name: str):
    script_file = script_conf['script_file']
    param = dict(script_conf['param'])

    script_path = os.path.join(os.path.dirname(__file__), script_file)
    print("=================== STARTING ======================")

    # Per-run values override the defaults without changing later runs' defaults.
    params = {**spec_param, **param}
    script_args = []
    for key, value in params.items():
        value = str(value)
        # Older LLaMA use cases wrap EXTRA_ARGS in shell quotes to keep its flags
        # together. Remove that one quoting layer now that each assignment is an
        # argv entry; unquoted values and shell metacharacters remain literal.
        if str(key).lower() == 'extra_args' and len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            quoted_value = shlex.split(value)
            if len(quoted_value) == 1:
                value = quoted_value[0]
        script_args.append(f"{str(key).upper()}={value}")
    print(f"params : {script_args}")

    # Create a log directory.
    os.makedirs(logs_dir, exist_ok=True)
    log_save_path = os.path.join(logs_dir, f"{log_name}.log")

    # Stream merged output to both destinations, and inspect the script's own
    # status. A shell pipe to tee would otherwise hide training failures.
    cmd = ['bash', script_path, *script_args]
    with open(log_save_path, 'w', encoding='utf-8', buffering=1) as log:
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            bufsize=1,
        ) as process:
            for line in process.stdout:
                log.write(line)
                print(line, end='', flush=True)
            returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, cmd)
    print("==================== ENDING =======================")


def compare_loss_with_baseline(
    feat_log_name_prefix: str,
    baseline_log_name_prefix: str,
    logs_dir: str,
    compare_initial_weights=False,
    compare_flag=None,
) -> dict:
    def _get_target_log_path(_name_prefix: str, _logs_dir: str):
        if compare_initial_weights or compare_flag:
            path = os.path.join(_logs_dir, f'{_name_prefix}.log')
            if not os.path.isfile(path):
                return {'err_msg': f'{path}: no log file found.'}
            return path
        log_files = sorted([log_file for log_file in os.listdir(_logs_dir) if log_file.startswith(_name_prefix)])

        if len(log_files) < 1:
            return {"err_msg": f"{_name_prefix} : no log file found."}

        log_file = log_files[-1]  # take the latest one
        log_path = os.path.join(logs_dir, log_file)
        return log_path

    def _get_log_data_list(_log_file, expected_flag):
        """
        parse megatron log file
        """
        loss_dict = {}
        weights = {}
        topology = {}
        flag_found = False
        flag_record = re.compile(rf'\b{re.escape(compare_flag)}\s+\.+\s+(\S+)') if compare_flag else None
        with open(_log_file, encoding='utf-8') as f:
            for line_number, line in enumerate(f, start=1):
                if flag_record and compare_flag in line:
                    for actual in flag_record.findall(line):
                        if actual != str(expected_flag):
                            return {'err_msg': f'{_log_file}:{line_number}: expected {compare_flag}={expected_flag}, '
                                               f'got {actual}'}
                        flag_found = True
                if compare_initial_weights and 'size' in line:
                    # Megatron prints its resolved arguments once per job.
                    for key, value in re.findall(
                        r'\b(world_size|virtual_pipeline_model_parallel_size)\s+\.+\s+(None|\d+)\b', line
                    ):
                        if key in topology and topology[key] != value:
                            return {'err_msg': f'{_log_file}: conflicting {key} for initial weight fingerprints'}
                        topology[key] = value
                if compare_initial_weights and 'FPG_INITIAL_WEIGHTS' in line:
                    for rank, vp, digest in re.findall(
                        r'FPG_INITIAL_WEIGHTS rank=(\d+) vp=(\d+) sha256=([a-f0-9]{64})', line
                    ):
                        shard = (int(rank), int(vp))
                        if shard in weights and weights[shard] != digest:
                            return {'err_msg': f'{_log_file}: conflicting initial weight fingerprints for {shard}'}
                        weights[shard] = digest
                iteration_match = re.search(r'iteration\s+(\d+)\s*/', line)
                if iteration_match is None:
                    continue
                iteration = int(iteration_match.group(1))
                has_loss = 'lm loss:' in line
                for counter in ('skipped', 'nan'):
                    label = f'number of {counter} iterations:'
                    if label not in line and not (compare_initial_weights and has_loss):
                        continue
                    # Megatron can emit a finite zero loss for a skipped update.
                    status = re.search(rf'\b{label}\s*(\d+)\s*(?:\||$)', line)
                    if status is None or int(status[1]) != 0:
                        value = status[1] if status else 'missing or invalid'
                        return {'err_msg': f'{_log_file}:{line_number}: iteration {iteration}: '
                                           f'expected zero {counter} iterations, got {value}'}
                if not has_loss:
                    continue
                loss_match = re.search(r'lm loss:\s*(\S+)', line)
                try:
                    loss = float(loss_match.group(1)) if loss_match else float('nan')
                except ValueError:
                    return {'err_msg': f'{_log_file}:{line_number}: invalid lm loss at iteration {iteration}'}
                if not math.isfinite(loss) or loss < 0:
                    return {
                        'err_msg': f'{_log_file}:{line_number}: invalid lm loss {loss!r} at iteration {iteration}; '
                        'expected a finite, non-negative value'
                    }
                loss_dict[iteration] = loss
        if flag_record and not flag_found:
            return {'err_msg': f'{_log_file}: missing resolved argument {compare_flag} (expected {expected_flag})'}
        if compare_initial_weights:
            world = topology.get('world_size')
            vp = topology.get('virtual_pipeline_model_parallel_size')
            if world in (None, 'None', '0') or vp in (None, '0'):
                return {'err_msg': f'{_log_file}: missing or invalid parallel sizes for initial weight fingerprints'}
            chunks = 1 if vp == 'None' else int(vp)
            expected = {(rank, stage) for rank in range(int(world)) for stage in range(chunks)}
            if weights.keys() != expected:
                missing = sorted(expected - weights.keys())
                unexpected = sorted(weights.keys() - expected)
                return {'err_msg': f'{_log_file}: incomplete initial weight fingerprints: '
                                   f'missing {missing}, unexpected {unexpected}'}
        return {"loss_dict": loss_dict, "weights": weights}

    # step 1:  get log path
    feat_logpath = _get_target_log_path(_name_prefix=feat_log_name_prefix, _logs_dir=logs_dir)
    base_logpath = _get_target_log_path(_name_prefix=baseline_log_name_prefix, _logs_dir=logs_dir)
    if isinstance(feat_logpath, dict):  # missing base log file
        return feat_logpath
    if isinstance(base_logpath, dict):  # missing base log file
        return base_logpath

    # step 2: get loss data
    feat_data = _get_log_data_list(feat_logpath, expected_flag=True)
    base_data = _get_log_data_list(base_logpath, expected_flag=False)
    if 'err_msg' in feat_data:
        return feat_data
    if 'err_msg' in base_data:
        return base_data
    if compare_initial_weights and (not base_data['weights'] or feat_data['weights'] != base_data['weights']):
        return {'err_msg': 'initial model weight fingerprints missing or different between the compared runs'}
    feat_loss_dict = feat_data['loss_dict']
    base_loss_dict = base_data['loss_dict']

    if len(feat_loss_dict) < 1 or len(base_loss_dict) < 1:
        return {
            "err_msg": f"The number of loss steps is empty. "
            f"{feat_log_name_prefix}:{len(feat_loss_dict)}, {baseline_log_name_prefix}:{len(base_loss_dict)}"
        }

    # step 3: compare loss
    steps = sorted(step for step in base_loss_dict.keys() & feat_loss_dict.keys() if step > 0)
    if not steps:
        return {"err_msg": "comparable data is empty."}
    baseline_losses = np.array([base_loss_dict[step] for step in steps])
    feature_losses = np.array([feat_loss_dict[step] for step in steps])
    abs_metrics = np.abs(feature_losses - baseline_losses)
    rel_metrics = abs_metrics / (np.abs(baseline_losses) + 1e-9)

    return {
        "compare_step_num": len(abs_metrics),
        "MRE": np.mean(rel_metrics),
        "MaxRE": np.max(rel_metrics),
        "MAE": np.mean(abs_metrics),
        "MaxAE": np.max(abs_metrics),
    }


def run_feature_instance(
    feat_name: str, feat_conf: dict, spec_param: dict, logs_dir: str, report_file: str, compare_initial_weights=False
):
    baseline_log_name_prefix = "baseline-run-00"
    pending_baseline_name = None
    if compare_initial_weights and feat_name == "baseline":
        # Invalidate a previous run before preprocessing or launching the new one.
        baseline_log = Path(logs_dir) / f"{baseline_log_name_prefix}.log"
        baseline_log.unlink(missing_ok=True)
        pending_baseline_name = f"incomplete-{baseline_log_name_prefix}-{uuid4().hex}"

    process_flow = ['pre_process', 'run']
    for stage in process_flow:
        print(f"==================== {stage} -start =======================")
        if stage in feat_conf.keys() and feat_conf[stage] is not None:
            for i, script_conf in enumerate(feat_conf[stage]):
                log_name_prefix = f"{feat_name}-{stage}-{str(i).zfill(2)}"
                if pending_baseline_name and log_name_prefix == baseline_log_name_prefix:
                    log_name_prefix = pending_baseline_name
                if 'script_file' not in script_conf:
                    continue
                if compare_initial_weights and stage == 'run':
                    create_baseline = feat_name == 'baseline' and i == 0 and not os.environ.get('FPG_MOE_WEIGHTS_DIR')
                    params = {**script_conf['param'], 'fpg_moe_weights_mode': 'save' if create_baseline else 'load'}
                    script_conf = {**script_conf, 'param': params}
                run_script_instance(
                    script_conf=script_conf, spec_param=spec_param, logs_dir=logs_dir, log_name=log_name_prefix
                )

                if stage == 'run' and feat_name != "baseline":
                    compare_flag = feat_conf.get('compare_flag')
                    # Existing AllGather use cases predate the optional per-feature flag.
                    if compare_initial_weights and feat_name == 'allgather_overlap_comm':
                        compare_flag = 'moe_allgather_overlap_comm'
                    msg = compare_loss_with_baseline(
                        feat_log_name_prefix=log_name_prefix,
                        baseline_log_name_prefix=baseline_log_name_prefix,
                        logs_dir=logs_dir,
                        compare_initial_weights=compare_initial_weights,
                        compare_flag=compare_flag,
                    )
                    report_info = {
                        "time": f"{time.strftime('%Y_%m_%d %H:%M:%S', time.localtime(int(time.time())))}",
                        f"{log_name_prefix} vs {baseline_log_name_prefix}": msg,
                    }
                    write_file(report_file, json.dumps(report_info))
                    if (compare_initial_weights or compare_flag) and 'err_msg' in msg:
                        raise AssertionError(msg['err_msg'])

        print(f"==================== {stage} -end =======================")

    if pending_baseline_name:
        # Only a fully successful baseline can be reused by a later invocation.
        (Path(logs_dir) / f"{pending_baseline_name}.log").replace(baseline_log)


def xtest_pretrain_fpg(usecase_yaml):
    # step1 : Loading configuration parameters
    conf_yaml = os.path.join(os.path.dirname(__file__), usecase_yaml)
    conf_data = load_config(conf_yaml=conf_yaml)

    # step2 : Run the baseline script to obtain the baseline training logs.
    logs_dir = f"./{time.strftime('%Y_%m_%d', time.localtime(int(time.time())))}logs"
    compare_weights = conf_data.get('compare_initial_weights', False)
    if compare_weights:
        # Each use case has its own baseline. Keep legacy LLaMA paths intact.
        logs_dir = os.path.join(logs_dir, os.path.splitext(os.path.basename(usecase_yaml))[0])
    os.makedirs(logs_dir, exist_ok=True)

    # One report per use case: the report is append-only and validated as a whole, so
    # sharing a single file across use cases would let one case's history fail another's
    # criterion (a 1000-step LLaMA run produces 1000 comparable iterations, while the
    # MoE use case requires the 2000 iterations mandated by its acceptance criteria).
    report_name = f"report-{os.path.splitext(os.path.basename(usecase_yaml))[0]}.jsonl"
    report_file = os.path.join(logs_dir, report_name)
    # The report is append-only and validated as a whole. Without this, a same-day rerun
    # would also re-validate rows left by an earlier (failed or short-window) attempt whose
    # log has already been overwritten, so a passing rerun could never succeed.
    if os.path.exists(report_file):
        os.remove(report_file)

    create_weights = compare_weights and not os.environ.get('FPG_MOE_WEIGHTS_DIR')
    if create_weights and not conf_data['run_baseline']:
        raise ValueError('set FPG_MOE_WEIGHTS_DIR to reuse the baseline initial weights with run_baseline=False')
    if compare_weights and not conf_data['run_baseline'] and not (Path(logs_dir) / 'baseline-run-00.log').is_file():
        raise ValueError(f'no reusable baseline at {logs_dir}/baseline-run-00.log')
    # Shards may occupy tens of GB. Place temporary files on the log volume and
    # release them after this run, including when a training process fails.
    with TemporaryDirectory(dir=logs_dir) if create_weights else nullcontext() as directory:
        spec_param_dict = dict(conf_data['spec'])
        if directory is not None:
            spec_param_dict['initial_weights_dir'] = os.path.abspath(directory)
        _run_comparisons(conf_data, spec_param_dict, logs_dir, report_file, compare_weights)


def _run_comparisons(conf_data, spec_param_dict, logs_dir, report_file, compare_weights):
    print(conf_data['run_baseline'])
    if bool(conf_data['run_baseline']):
        run_feature_instance(
            feat_name="baseline",
            feat_conf=dict(conf_data['baseline']),
            spec_param=spec_param_dict,
            logs_dir=logs_dir,
            report_file=report_file,
            compare_initial_weights=compare_weights,
        )

    # step3 : Run All Features
    feat_conf_list = conf_data['features']
    for feat_info in feat_conf_list:
        for feat_name, feat_conf in dict(feat_info).items():
            run_feature_instance(
                feat_name=feat_name,
                feat_conf=dict(feat_conf),
                spec_param=spec_param_dict,
                logs_dir=logs_dir,
                report_file=report_file,
                compare_initial_weights=compare_weights,
            )

    criterion = conf_data.get('precision_criterion')
    if criterion is not None:
        if not os.path.exists(report_file):
            raise AssertionError(f'precision report is empty: {report_file}')
        validate_precision_report(report_file, criterion)


if __name__ == "__main__":
    usecase_yaml = sys.argv[1] if len(sys.argv) > 1 else "fpg_llama_usecase.yaml"
    xtest_pretrain_fpg(usecase_yaml)
