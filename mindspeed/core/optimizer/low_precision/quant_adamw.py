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

from typing import Iterable, List, Optional, Tuple, Union
from collections import defaultdict
from copy import deepcopy
from itertools import chain
import math

import torch
import torch_npu
from torch import Tensor
from torch.optim.optimizer import Optimizer
from torch.optim.adamw import AdamW as TorchAdamW


class ScaleMeta:
    """Quantization metadata for one tensor: format, scale/scale_inv, and mxfp8 helpers."""

    def __init__(self, qtype, state, block_size=None):
        if qtype == "e4m3":
            self.fp8_max = 448
            self.qtype = 1
        elif qtype == "e5m2":
            self.fp8_max = 57344
            self.qtype = 2
        elif qtype == "hif8_15":
            self.fp8_max = 15
            self.qtype = 3
        elif qtype == "hif8_224":
            self.fp8_max = 224
            self.qtype = 3
        elif qtype == "mxfp8_e4m3":
            self.fp8_max = None
            self.qtype = 4
            self.momentum_type = 1
        elif qtype == "mxfp8_e5m2":
            self.fp8_max = None
            self.qtype = 4
            self.momentum_type = 2
        elif qtype == "fp16":
            self.fp8_max = 65503
            self.qtype = 5
        elif qtype == "bf16":
            self.fp8_max = torch.finfo(torch.bfloat16).max
            self.qtype = 6
        else:
            raise ValueError(f"Unsupported quantization type: {qtype}")
        if block_size is not None:
            if block_size < 16:
                block_size = None
                scale_len = 1
            else:
                scale_len = math.ceil(state.numel() / block_size)
        else:
            scale_len = 1
        if self.qtype != 4:
            self.scale = torch.ones(scale_len, device=state.device)
            self.scale_inv = 1 / self.scale
        else:
            self.scale = None
            self.scale_inv = None
        self.block_size = 32 if qtype.startswith("mxfp8") and block_size is None else block_size
        self._mxfp8_converted = False

    def quantization(self, fp32_tensor: torch.Tensor):
        """Quantize an fp32 tensor with this metadata's format, updating its scale and scale_inv."""
        if self.qtype == 4:
            if self.momentum_type == 1:
                quant_tensor, sf = torch_npu.npu_dynamic_mx_quant(
                    fp32_tensor.to(torch.bfloat16),
                    block_size=self.block_size,
                    dst_type=torch.float8_e4m3fn,
                    scale_alg=0,
                )
            elif self.momentum_type == 2:
                quant_tensor, sf = torch_npu.npu_dynamic_mx_quant(
                    fp32_tensor.to(torch.bfloat16), block_size=self.block_size, dst_type=torch.float8_e5m2, scale_alg=0
                )
            else:
                raise AssertionError('mxfp8 quantization only supports 2 momentum types.')

            sf_fp32 = sf.to(torch.float32)

            scale_from_codes = torch.pow(2.0, sf_fp32 - 127.0)
            best_scale = 1.0 / scale_from_codes
            best_scale_inv = scale_from_codes

            self.scale = best_scale.view(-1)
            self.scale_inv = best_scale_inv.view(-1)
            self._mxfp8_converted = True  # already decoded/selected
        else:
            amax_value = self.compute_amax(fp32_tensor)
            self.update_scale(amax=amax_value)
            if self.qtype == 3:
                if isinstance(self.scale, torch.Tensor):
                    self.scale.div_(self.fp8_max)
                else:
                    self.scale = self.scale / self.fp8_max
                if isinstance(self.scale_inv, torch.Tensor):
                    self.scale_inv.mul_(self.fp8_max)
                else:
                    self.scale_inv = self.scale_inv * self.fp8_max
            scaled_tensor = self.block_scaling(fp32_tensor, self.scale)
            self._refresh_scale_inverse()
            if self.qtype == 1:
                quant_tensor = scaled_tensor.to(torch.float8_e4m3fn)
            elif self.qtype == 2:
                quant_tensor = scaled_tensor.to(torch.float8_e5m2)
            elif self.qtype == 3:
                quant_tensor = torch_npu.HiFloat8Tensor.to_hifloat8(scaled_tensor.contiguous())
            elif self.qtype == 5:
                quant_tensor = scaled_tensor.to(torch.float16)
            elif self.qtype == 6:
                quant_tensor = scaled_tensor.to(torch.bfloat16)
            else:
                raise ValueError(f"Unsupported quantization type: {self.qtype}")
        return quant_tensor

    def dequantization(self, quant_tensor: torch.Tensor):
        """Dequantize a quantized tensor back to fp32 using the stored scale."""
        if self.qtype == 4:
            self.mxfp8_scale_convert()
        dequant_tensor = quant_tensor.float()
        dequant_tensor = self.block_scaling(dequant_tensor, self.scale_inv)
        return dequant_tensor

    def mxfp8_scale_convert(self):
        if self.qtype != 4 or self.scale_inv is None:
            return
        if getattr(self, "_mxfp8_converted", False):
            return
        self._mxfp8_converted = True  # scale already finalized

    def block_scaling(self, inputs: torch.Tensor, scale: torch.Tensor):
        # Ensure scale is 1D even if upstream ops (e.g., dynamic mx quant)
        # produced a multi-dimensional tensor of per-block scales.
        if isinstance(scale, torch.Tensor) and scale.dim() > 1:
            scale = scale.view(-1)

        if self.block_size is not None:
            if inputs.numel() % self.block_size != 0:
                num_blocks = inputs.numel() // self.block_size
                large_num = num_blocks * self.block_size
                inputs_flatten = inputs.view(-1)
                l_tensor, s_tensor = torch.split(inputs_flatten, [large_num, inputs_flatten.numel() - large_num], dim=0)
                l_tensor = (l_tensor.view(-1, self.block_size) * scale[:-1].unsqueeze(1)).view(-1)
                s_tensor = s_tensor * scale[-1]
                inputs_flatten = torch.cat([l_tensor, s_tensor])
            else:
                inputs_flatten = inputs.view(-1, self.block_size) * scale.unsqueeze(1)
            inputs = inputs_flatten.view(inputs.shape)
        else:
            inputs = inputs * scale
        return inputs

    def update_scale(self, amax=None):
        sf = self.fp8_max / amax
        sf = torch.where(amax > 0.0, sf, self.scale)
        sf = torch.where(torch.isfinite(amax), sf, self.scale)
        sf = torch.where(torch.isinf(sf), torch.full_like(sf, torch.finfo(amax.dtype).max), sf)
        self.scale.copy_(sf)
        self._refresh_scale_inverse()

    def _refresh_scale_inverse(self):
        if self.scale is None:
            return
        safe = torch.where(self.scale == 0, torch.ones_like(self.scale), self.scale)
        self.scale_inv = 1.0 / safe

    def compute_amax(self, fp32_tensor: torch.Tensor):
        if self.block_size is not None:
            amax_value = fp32_tensor.view(-1, self.block_size).abs().max(dim=1).values
        else:
            amax_value = fp32_tensor.abs().max()
        return amax_value

    def to_device(self, device):
        if self.scale is not None:
            self.scale = self.scale.to(device)
        if self.scale_inv is not None:
            self.scale_inv = self.scale_inv.to(device)


def f_signed_power(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Calculate the signed power of the input tensor"""
    if alpha == 1.0:
        return x.clone()

    abs_pow = x.abs().pow_(alpha)

    return torch.where(x >= 0, abs_pow, -abs_pow)


def cal_hcf(x, y):
    """calculate the highest common factor"""
    return math.gcd(x, y)


def _dequantize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if hasattr(tensor, "meta") and tensor.meta is not None:
        dequant_tensor = tensor.meta.dequantization(tensor.data)
        if tensor.meta.qtype == 4:
            dequant_tensor = f_signed_power(dequant_tensor.data, alpha=0.5)  # apply k-scaling
        return dequant_tensor
    if tensor.dtype != torch.float32:
        return tensor.to(torch.float32)
    return tensor


def _requantize_tensor(storage_tensor: torch.Tensor, tensor_fp32: torch.Tensor):
    if hasattr(storage_tensor, "meta") and storage_tensor.meta is not None:
        if storage_tensor.meta.qtype == 4:
            tensor_fp32 = f_signed_power(tensor_fp32.data, alpha=2.0)  # apply inverse k-scaling
        storage_tensor.data.copy_(storage_tensor.meta.quantization(tensor_fp32.data))
    else:
        if storage_tensor.dtype != tensor_fp32.dtype:
            storage_tensor.copy_(tensor_fp32.to(dtype=storage_tensor.dtype))
        else:
            storage_tensor.copy_(tensor_fp32)


def adamw(
    params: List[Tensor],
    grads: List[Tensor],
    exp_avgs: List[Tensor],
    exp_avg_sqs: List[Tensor],
    max_exp_avg_sqs: List[Tensor],
    step_tensor: Tensor,
    *,
    amsgrad: bool,
    beta1: float,
    beta2: float,
    lr: float,
    weight_decay: float,
    eps: float,
    maximize: bool,
):
    for i, param in enumerate(params):
        grad_tensor = grads[i]
        exp_avg_tensor = exp_avgs[i]
        exp_avg_sq_tensor = exp_avg_sqs[i]
        max_exp_avg_sq_tensor = max_exp_avg_sqs[i] if amsgrad else None

        grad_fp32 = _dequantize_tensor(grad_tensor)
        exp_avg_fp32 = _dequantize_tensor(exp_avg_tensor)
        exp_avg_sq_fp32 = _dequantize_tensor(exp_avg_sq_tensor)
        max_exp_avg_sq_fp32 = None
        if amsgrad and max_exp_avg_sq_tensor is not None:
            max_exp_avg_sq_fp32 = _dequantize_tensor(max_exp_avg_sq_tensor)

        torch._fused_adamw_(
            [param],
            [grad_fp32],
            [exp_avg_fp32],
            [exp_avg_sq_fp32],
            [max_exp_avg_sq_fp32] if amsgrad and max_exp_avg_sq_fp32 is not None else [],
            [step_tensor],
            amsgrad=amsgrad,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            eps=eps,
            maximize=maximize,
        )

        _requantize_tensor(exp_avg_tensor, exp_avg_fp32)
        _requantize_tensor(exp_avg_sq_tensor, exp_avg_sq_fp32)
        if amsgrad and max_exp_avg_sq_tensor is not None:
            _requantize_tensor(max_exp_avg_sq_tensor, max_exp_avg_sq_fp32)


class FusedTorchAdamW(TorchAdamW):
    def __init__(
        self,
        params,
        lr: Union[float, Tensor] = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
        foreach: Optional[bool] = None,
        capturable: bool = False,
        differentiable: bool = False,
        fused: Optional[bool] = None,
        **kwargs,
    ):
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            foreach=False,
            maximize=maximize,
            capturable=False,
            differentiable=False,
            fused=True,
        )


class AdamW(Optimizer):
    """AdamW whose optimizer states are stored in a quantized format chosen by ``--quant-states``.

    States of parameters marked ``keep_fp32`` stay in fp32.
    """

    _DTYPE_ALIAS = {
        'fp32': torch.float32,
        'fp16': torch.float16,
        'bf16': torch.bfloat16,
    }

    def __init__(
        self,
        params,
        lr: Union[float, Tensor] = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
        **kwargs,
    ):
        if 0.0 > lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if 0.0 > eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if 0.0 > weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            maximize=maximize,
        )
        super().__init__(params, defaults)
        from mindspeed.args_utils import get_full_args

        self.args = get_full_args()

    def _resolve_dtype(self, dtype_value):
        if isinstance(dtype_value, torch.dtype):
            return dtype_value
        if isinstance(dtype_value, str):
            return self._DTYPE_ALIAS.get(dtype_value, torch.float32)
        return torch.float32

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault('amsgrad', False)
            group.setdefault('maximize', False)

    def _get_state_tensor(self, state: torch.Tensor, qtype: str):
        if qtype != "fp32":
            if qtype.startswith("mxfp8"):
                block_size = 32
            else:
                block_size = cal_hcf(state.numel(), 128)
            scale_meta = ScaleMeta(qtype, state, block_size)
            state = scale_meta.quantization(state.data)
            state.meta = scale_meta
        return state

    def _get_state_qtype(self, param: torch.nn.Parameter):
        if hasattr(param, "keep_fp32"):
            return "fp32", "fp32"
        if self.args.quant_states == "fp8":
            return "e4m3", "e5m2"
        if self.args.quant_states == "hif8":
            return "hif8_15", "hif8_224"
        if self.args.quant_states == "mxfp8":
            return "mxfp8_e4m3", "mxfp8_e5m2"
        if self.args.quant_states == "fp16":
            return "fp16", "fp16"
        return "fp32", "fp32"

    def load_state_dict(self, state_dict):
        """Restore param groups and (re-quantized) optimizer states from a checkpoint dict."""
        state_dict = state_dict.copy()
        for pre_hook in self._optimizer_load_state_dict_pre_hooks.values():
            hook_result = pre_hook(self, state_dict)
            if hook_result is not None:
                state_dict = hook_result

        groups = self.param_groups
        saved_groups = deepcopy(state_dict['param_groups'])

        if len(groups) != len(saved_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        param_lens = (len(g['params']) for g in groups)
        saved_lens = (len(g['params']) for g in saved_groups)
        if any(p_len != s_len for p_len, s_len in zip(param_lens, saved_lens)):
            raise ValueError("loaded state dict contains a parameter group that doesn't match optimizer")

        id_map = dict(
            zip(
                chain.from_iterable(g['params'] for g in saved_groups), chain.from_iterable(g['params'] for g in groups)
            )
        )

        def _cast(param, value, param_id=None, param_groups=None, key=None):
            if isinstance(value, torch.Tensor):
                if hasattr(value, "meta") and value.meta is not None:
                    if not self.args.quant_states:
                        value = value.meta.dequantization(value.data)
                    value_device = value.to(device=param.device)
                    if self.args.quant_states:
                        value_device.meta = value.meta
                        value_device.meta.to_device(param.device)
                else:
                    value_device = value.to(device=param.device)
                    exp_avg_qtype, exp_avg_sq_qtype = self._get_state_qtype(param)
                    if key == "exp_avg":
                        value_device = self._get_state_tensor(value_device, exp_avg_qtype)
                    if key == "exp_avg_sq":
                        value_device = self._get_state_tensor(value_device, exp_avg_sq_qtype)
                return value_device
            if isinstance(value, dict):
                return {
                    k: _cast(param, v, param_id=param_id, param_groups=param_groups, key=k) for k, v in value.items()
                }
            if isinstance(value, Iterable):
                return type(value)(_cast(param, v, param_id=param_id, param_groups=param_groups) for v in value)
            return value

        state = defaultdict(dict)
        for k, v in state_dict['state'].items():
            if k in id_map:
                param = id_map[k]
                state[param] = _cast(param, v, param_id=k, param_groups=state_dict['param_groups'])
            else:
                state[k] = v

        def update_group(group, new_group):
            new_group['params'] = group['params']
            return new_group

        param_groups = [update_group(g, ng) for g, ng in zip(groups, saved_groups)]
        self.__setstate__({'state': state, 'param_groups': param_groups})

        for post_hook in self._optimizer_load_state_dict_post_hooks.values():
            post_hook(self)

    @torch.no_grad()
    def step(self, closure=None):
        """Run one quantized-state AdamW step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            model_params = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            max_exp_avg_sqs = []
            amsgrad = group['amsgrad']
            beta1, beta2 = group['betas']

            if 'step' in group:
                group['step'] += 1
                if hasattr(group['step'], "is_cpu") and group['step'].is_cpu:
                    group['step'] = group['step'].cuda()
            else:
                group['step'] = torch.tensor(1, dtype=torch.int64, device=torch.cuda.current_device())

            for p in group['params']:
                grad_tensor = None
                if p.grad is not None:
                    if p.grad.is_sparse:
                        raise RuntimeError('AdamW does not support sparse gradients')
                    grad_tensor = p.grad
                elif hasattr(p, "quant_grad") and p.quant_grad is not None:
                    if p.quant_grad.is_sparse:
                        raise RuntimeError('AdamW does not support sparse gradients')
                    grad_tensor = p.quant_grad
                elif hasattr(p, "decoupled_grad") and p.decoupled_grad is not None:
                    if p.decoupled_grad.is_sparse:
                        raise RuntimeError('AdamW does not support sparse gradients')
                    grad_tensor = p.decoupled_grad
                if grad_tensor is None:
                    continue

                model_params.append(p)
                grads.append(grad_tensor)

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    exp_avg_qtype, exp_avg_sq_qtype = self._get_state_qtype(p)
                    # Exponential moving average of gradient values
                    state['exp_avg'] = self._get_state_tensor(
                        torch.zeros_like(p, memory_format=torch.preserve_format), exp_avg_qtype
                    )
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = self._get_state_tensor(
                        torch.zeros_like(p, memory_format=torch.preserve_format), exp_avg_sq_qtype
                    )
                    if amsgrad:
                        # Maintains max of all exp. moving avg. of sq. grad. values
                        state['max_exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avgs.append(state['exp_avg'])
                exp_avg_sqs.append(state['exp_avg_sq'])

                if amsgrad:
                    max_exp_avg_sqs.append(state['max_exp_avg_sq'])

            adamw(
                model_params,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                group['step'],
                amsgrad=amsgrad,
                beta1=beta1,
                beta2=beta2,
                lr=group['lr'],
                weight_decay=group['weight_decay'],
                eps=group['eps'],
                maximize=group['maximize'],
            )

        return loss
