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

"""Caller-owned outputs for MoonEP standard grouped matmul."""

import os
from pathlib import Path
from threading import Lock

import torch

__all__ = ["npu_gmm_v5_out", "npu_grouped_matmul_add_fp32_out"]


def _require_contiguous(tensor, name):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor)}.")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous; MoonEP does not permit a copy fallback.")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} cannot be a lazy negative/conjugate view.")


def npu_gmm_v5_out(x, weight_refs, out, group_counts_2l):
    """Run the fixed MoonEP V5 single-x/multi-weight/single-out contract."""
    _require_contiguous(x, "x")
    _require_contiguous(out, "out")
    _require_contiguous(group_counts_2l, "group_counts_2l")
    if x.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise TypeError("npu_gmm_v5_out requires BF16 x and out.")
    if group_counts_2l.dtype != torch.int64 or group_counts_2l.dim() != 1:
        raise TypeError("group_counts_2l must be a one-dimensional INT64 tensor.")
    if not isinstance(weight_refs, (list, tuple)) or len(weight_refs) != group_counts_2l.numel():
        raise ValueError("weight_refs length must equal group_counts_2l length.")
    for index, weight in enumerate(weight_refs):
        if not isinstance(weight, torch.Tensor):
            raise TypeError(f"weight_refs[{index}] must be a Tensor.")
        transpose_view = weight.dim() == 2 and weight.stride(0) == 1 and weight.stride(1) == weight.shape[0]
        if not weight.is_contiguous() and not transpose_view:
            raise ValueError(f"weight_refs[{index}] must be contiguous or a zero-copy 2-D transpose view.")
        if weight.is_neg() or weight.is_conj():
            raise ValueError("Weight refs cannot use lazy negative/conjugate views.")
        if weight.dtype != torch.bfloat16 or weight.device != x.device:
            raise TypeError(f"weight_refs[{index}] must be BF16 on {x.device}.")
    if out.device != x.device or group_counts_2l.device != x.device:
        raise RuntimeError("x, out, group_counts_2l and all weight refs must be on one device.")

    if x.dim() != 2 or out.dim() != 2 or x.shape[0] != out.shape[0] or not weight_refs:
        raise ValueError("V5 requires matching token matrices and nonempty refs.")
    if any(value.requires_grad for value in (x, out, group_counts_2l, *weight_refs)):
        raise RuntimeError("MoonEP native inputs must be detached aliases.")
    if any(tuple(weight.shape) != (x.shape[1], out.shape[1]) for weight in weight_refs):
        raise ValueError("V5 weight refs must match [input width, output width].")
    result = _standard_binding().npu_gmm_v5_out(x, list(weight_refs), out, group_counts_2l)
    _same_out(result, out)
    torch.autograd.graph.increment_version(out)
    return result


def npu_grouped_matmul_add_fp32_out(dy, x, scratch, prefix):
    """Standard AddV2 producer; the caller zeroes independent full-G scratch."""
    for value, name in ((dy, "dy"), (x, "x"), (scratch, "scratch"), (prefix, "prefix")):
        _require_contiguous(value, name)
        if value.requires_grad:
            raise RuntimeError("MoonEP native inputs must be detached aliases.")
    if x.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16:
        raise TypeError("AddV2 requires two BF16 token tensors.")
    if x.dim() != 2 or dy.dim() != 2 or x.shape[0] != dy.shape[0]:
        raise ValueError("AddV2 requires token matrices with matching row counts.")
    if prefix.dtype != torch.int64 or prefix.dim() != 1 or not prefix.numel():
        raise TypeError("AddV2 requires a nonempty INT64 prefix vector.")
    if scratch.dtype != torch.float32 or tuple(scratch.shape) != (prefix.numel(), dy.shape[1], x.shape[1]):
        raise ValueError("AddV2 requires independent FP32 scratch[G,O,I].")
    if any(value.device != x.device for value in (dy, scratch, prefix)):
        raise ValueError("AddV2 tensors must share one device.")
    result = _standard_binding().npu_grouped_matmul_add_fp32_out(dy, x, scratch, prefix)
    _same_out(result, scratch)
    torch.autograd.graph.increment_version(scratch)
    return result


_standard_selection = None
_standard_module = None
_standard_lock = Lock()


def _standard_binding():
    global _standard_selection, _standard_module
    selection = (
        os.environ.get("MINDSPEED_MOONEP_OPAPI", ""),
        os.environ.get("MINDSPEED_MOONEP_OPAPI_DEPENDENCIES", ""),
    )
    if _standard_selection is not None:
        if _standard_selection != selection:
            raise RuntimeError("MoonEP standard library selection changed.")
        return _standard_module
    with _standard_lock:
        if _standard_selection is not None:
            if _standard_selection != selection:
                raise RuntimeError("MoonEP standard library selection changed.")
            return _standard_module
        main, dependencies = selection
        entries = [main] + (dependencies.split(":") if dependencies else [])
        paths = []
        for entry in entries:
            path = Path(entry)
            if not path.is_absolute() or not path.is_file():
                raise RuntimeError("MoonEP requires absolute regular standard library files.")
            path = path.resolve(strict=True)
            if "cust" in str(path).lower():
                raise RuntimeError("Custom opapi providers are forbidden.")
            paths.append(str(path))
        if Path(paths[0]).name != "libopapi.so" or len(set(paths)) != len(paths):
            raise RuntimeError("Select one standard libopapi.so and unique explicit dependencies.")
        from mindspeed.op_builder.moonep_gmm_builder import MoonEPGMMOpBuilder

        module = MoonEPGMMOpBuilder().load()
        if selection != (
            os.environ.get("MINDSPEED_MOONEP_OPAPI", ""),
            os.environ.get("MINDSPEED_MOONEP_OPAPI_DEPENDENCIES", ""),
        ):
            raise RuntimeError("MoonEP standard library selection changed during loading.")
        # These libraries must remain immutable for this process. Provenance is
        # audited at admission; warm calls still reject any selection change.
        _standard_module = module
        _standard_selection = selection
        return module


def _same_out(result, out):
    same_storage = (
        isinstance(result, torch.Tensor)
        and result.data_ptr() == out.data_ptr()
        and result.storage_offset() == out.storage_offset()
    )
    if (
        not same_storage
        or result.shape != out.shape
        or result.stride() != out.stride()
        or result.dtype != out.dtype
        or result.device != out.device
    ):
        raise RuntimeError("Standard grouped matmul violated caller-owned output identity.")
