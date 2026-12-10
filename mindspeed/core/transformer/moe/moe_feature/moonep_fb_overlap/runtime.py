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

"""FB helpers reusing PR utilities; Buffer lifecycle belongs to the FB session."""

from ...moonep import moonep_runtime as process

fail_stop = process.fail_stop


def get_buffer_or_none():
    from . import session

    current = session._SESSION
    return None if current is None else current['buffer']


_validate_manifest_across_group = process._validate_manifest_across_group


def _build_resource_manifest(*args, **kwargs):
    """Share the configuration-only manifest while keeping FB's AIV barrier."""
    return process._manifest(*args, **kwargs, barrier_mode='aiv')


def _load_npu_provider():
    """Load the NPU provider and its prepared-pointer Python interface."""
    import npu_patch
    from moonep import Buffer  # pylint: disable=no-name-in-module

    if Buffer is not npu_patch.Buffer:
        raise RuntimeError("MindSpeed MoonEP requires MOONEP_BACKEND=npu")
    for name in (
        'set_comm_buffers',
        'prepare_comm_buffers',
        'prepare_expert_binding',
        'prefetch_weight_from_ptrs',
        'reduce_grad_to_ptrs',
    ):
        if not callable(getattr(Buffer, name, None)):
            raise RuntimeError(f"update MoonEP Python provider: missing {name}")
    return npu_patch, Buffer


_activation_tensor_from_pointer = process._activation_tensor_from_pointer


def activation_alias(tensor, shape=None, dtype=None):
    """Use the fixed bank with call-local metadata, without copying payload."""
    shape = tuple(tensor.shape) if shape is None else shape
    dtype = tensor.dtype if dtype is None else dtype
    view = tensor.view(dtype).view(shape)
    if tensor.requires_grad or tensor.grad_fn is not None:
        raise RuntimeError('persistent activation bank acquired Autograd history')
    alias = _activation_tensor_from_pointer(view)
    if (
        alias is view  # pylint: disable=too-many-boolean-expressions
        or alias._base is not None
        or alias.requires_grad
        or alias.grad_fn is not None
        or alias.data_ptr() != view.data_ptr()
        or alias.dtype != view.dtype
        or alias.device != view.device
        or tuple(alias.shape) != tuple(view.shape)
        or tuple(alias.stride()) != tuple(view.stride())
        or alias.storage_offset() != view.storage_offset()
    ):
        raise RuntimeError('MoonEP activation alias must have independent metadata at the same address')
    alias._mindspeed_moonep_carrier_owner = tensor
    return alias
