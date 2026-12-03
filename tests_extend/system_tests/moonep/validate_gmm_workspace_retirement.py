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
# SPDX-License-Identifier: Apache-2.0

r"""Test real standard GMM workspace retirement on one Ascend NPU.

From the MindSpeed root after setting MINDSPEED_MOONEP_OPAPI and
MINDSPEED_MOONEP_OPAPI_DEPENDENCIES to the standard CANN libraries:
    PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}" TASK_QUEUE_ENABLE=2 ASCEND_LAUNCH_BLOCKING=0 \
        python tests_extend/system_tests/moonep/validate_gmm_workspace_retirement.py
"""

import argparse
import os
import weakref
from types import SimpleNamespace

import torch


def submit_and_retire(name, submit, runtime, device):
    stream = runtime.caller_stream(flush=True)
    submit()
    runtime.caller_stream(flush=True)
    runtime.record_completion()
    # Drain the TorchNPU host queue so query observes a submitted device event.
    runtime.caller_stream(flush=True)
    event, workspaces = runtime._PENDING_COMPLETIONS[-1]
    assert workspaces and all(tensor.numel() for tensor in workspaces), (
        f"{name} returned no positive workspace for this shape; try --tokens-per-expert"
    )
    workspace_bytes = sum(tensor.numel() * tensor.element_size() for tensor in workspaces)
    references = tuple(weakref.ref(tensor) for tensor in workspaces)
    del workspaces

    allocated_with_workspace = torch.npu.memory_allocated(device)
    runtime._reap_completions()
    pending = not event.query()
    if pending:
        assert all(ref() is not None for ref in references), f"{name} released workspace before completion"

    stream.synchronize()
    assert event.query(), f"{name} completion event is pending after the device drain"
    runtime._reap_completions(drained=True)
    assert not runtime._PENDING_COMPLETIONS, f"{name} completion was not retired"
    assert all(ref() is None for ref in references), f"{name} still holds workspace after completion"
    runtime.caller_stream(flush=True)
    allocated = torch.npu.memory_allocated(device)
    assert allocated_with_workspace - allocated >= workspace_bytes, f"{name} workspace storage is still allocated"
    return pending, workspace_bytes, allocated


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tokens-per-expert", type=int, default=128)
    args = parser.parse_args()
    if args.tokens_per_expert <= 0:
        parser.error("--tokens-per-expert must be positive")
    if os.environ.get("TASK_QUEUE_ENABLE") != "2" or os.environ.get("ASCEND_LAUNCH_BLOCKING", "0") != "0":
        parser.error("set TASK_QUEUE_ENABLE=2 and ASCEND_LAUNCH_BLOCKING=0 before launch")

    import torch_npu  # noqa: F401

    from mindspeed.core.transformer.moe.moonep import moonep_runtime as runtime
    from mindspeed.ops.moonep_gmm import npu_gmm_v5_out, npu_grouped_matmul_add_fp32_out

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    runtime._prepare_gmm_backend()
    # Only the stream identity is needed to exercise the real completion path.
    stream_handle = int(runtime._GMM_BACKEND.moonep_standard_stream_handle(True))
    runtime._BUFFER = SimpleNamespace(_ctx={"device": args.device, "_mindspeed_stream": stream_handle})

    rows, hidden, output_width = args.tokens_per_expert, 256, 512
    options = {"device": device, "dtype": torch.bfloat16}
    x = torch.ones((2 * rows, hidden), **options)
    weights = [torch.ones((hidden, output_width), **options) for _ in range(2)]
    out = torch.empty((2 * rows, output_width), **options)
    dy = torch.ones_like(out)
    scratch = torch.empty((2, output_width, hidden), device=device, dtype=torch.float32)
    counts = torch.tensor([rows, rows], device=device, dtype=torch.int64)
    prefix = torch.tensor([rows, 2 * rows], device=device, dtype=torch.int64)
    load = torch.ones((4096, 4096), **options)
    load_out = torch.empty_like(load)

    def submit_add():
        scratch.zero_()
        npu_grouped_matmul_add_fp32_out(dy, x, scratch, prefix)

    torch.mm(load, load, out=load_out)
    torch.npu.current_stream().synchronize()
    for name, submit in (
        ("GroupedMatmulV5", lambda: npu_gmm_v5_out(x, weights, out, counts)),
        ("GroupedMatmulAddV2", submit_add),
    ):
        submit_and_retire(name, submit, runtime, device)
        # Put real device work before the GMM to make the pending window observable.
        for queued_matmuls in (8, 32, 128):
            for _ in range(queued_matmuls):
                torch.mm(load, load, out=load_out)
            pending, workspace_bytes, _ = submit_and_retire(name, submit, runtime, device)
            if pending:
                break
        assert pending, f"{name} never exposed a pending device event"

        _, _, baseline = submit_and_retire(name, submit, runtime, device)
        for _ in range(8):
            _, _, allocated = submit_and_retire(name, submit, runtime, device)
            assert allocated <= baseline, f"{name} live NPU allocation grew from {baseline} to {allocated} bytes"
        print(f"{name}: retired {workspace_bytes} workspace bytes and kept live allocations stable", flush=True)


if __name__ == "__main__":
    main()
