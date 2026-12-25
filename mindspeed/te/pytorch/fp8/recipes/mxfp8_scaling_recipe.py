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

import dataclasses

import torch

import torch_npu
from mindspeed.te.pytorch.fp8.tensor import MXFP8Tensor
from mindspeed.te.pytorch.fp8.constants import TensorKey
from mindspeed.te.pytorch.fp8.recipes.recipe import Recipe, RecipeScaling
from mindspeed.te.pytorch.fp8.reuse import reuse_or_quantize
from mindspeed.te.pytorch.utils import view_as_n_dim, get_quant_dtype
from mindspeed.args_utils import get_full_args as get_args


class MXFP8ScalingRecipe(Recipe):
    need_transpose_key = (TensorKey.weight, TensorKey.grads)

    def quantization(self, tensor: torch.Tensor, key, colwise, rowwise):
        if tensor is None:
            return tensor
        coly, col_scale, rowy, row_scale = None, None, None, None
        tensor_2d = view_as_n_dim(tensor)
        fp8_dtype = self.quant_dtype
        mxfp8_tensor = MXFP8Tensor(fp8_dtype, tensor.shape, tensor.device, tensor.dtype, key=key)

        if rowwise and colwise:
            coly, col_scale, rowy, row_scale = self.run_quantizer(
                tensor_2d,
                key,
                torch_npu.npu_dynamic_mx_quant_with_dual_axis,
                op_name="npu_dynamic_mx_quant_with_dual_axis",
                reuse_identity=tensor,
                dst_type=fp8_dtype,
            )
        elif colwise:
            coly, col_scale = self.run_quantizer(
                tensor_2d,
                key,
                torch_npu.npu_dynamic_mx_quant,
                op_name="npu_dynamic_mx_quant",
                reuse_identity=tensor,
                axis=-1,
                dst_type=fp8_dtype,
            )
        elif rowwise:
            rowy, row_scale = self.run_quantizer(
                tensor_2d,
                key,
                torch_npu.npu_dynamic_mx_quant,
                op_name="npu_dynamic_mx_quant",
                reuse_identity=tensor,
                axis=-2,
                dst_type=fp8_dtype,
            )

        # forward: x.col   @ w.col.T
        # dx     : g.col   @ w.row
        # dw     : g.row.T @ x.row
        mxfp8_tensor.set_row_data(rowy, row_scale, key == TensorKey.grads)
        mxfp8_tensor.set_col_data(coly, col_scale, key == TensorKey.weight)

        return mxfp8_tensor


@dataclasses.dataclass
class MXFP8BlockScaling(RecipeScaling):
    """FP8 MXFP8 block-scaling recipe configuration."""

    recipe = MXFP8ScalingRecipe


class MXFP8MatMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, need_grad: bool = True):
        qdtype = get_quant_dtype()
        x_2d = view_as_n_dim(x)
        ctx.output_dtype = x.dtype
        if need_grad and not getattr(get_args(), 'mxfp8_defer_backward_quant', False):
            x_quant, x_scale, ctx.x, ctx.x_scale = torch_npu.npu_dynamic_mx_quant_with_dual_axis(
                x_2d, dst_type=qdtype.x
            )
            w_quant, w_scale, ctx.w, ctx.w_scale = reuse_or_quantize(
                weight,
                TensorKey.weight,
                torch_npu.npu_dynamic_mx_quant_with_dual_axis,
                dst_type=qdtype.w,
            )
        else:
            x_quant, x_scale = torch_npu.npu_dynamic_mx_quant(x_2d, axis=-1, dst_type=qdtype.x)
            w_quant, w_scale = reuse_or_quantize(
                weight,
                TensorKey.weight,
                torch_npu.npu_dynamic_mx_quant,
                axis=-1,
                dst_type=qdtype.w,
            )
            ctx.save_for_backward(x, weight)
        output = torch_npu.npu_quant_matmul(
            x_quant,
            w_quant.t(),
            w_scale.transpose(0, 1),
            pertoken_scale=x_scale,
            output_dtype=x.dtype,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
        )
        if len(x.shape) != 2:
            output = output.reshape(*x.shape[:-1], *output.shape[1:])
        if weight.requires_grad:
            output.requires_grad = True
        return output

    @staticmethod
    def backward(ctx, grads: torch.Tensor):
        qdtype = get_quant_dtype()
        grads_dx, grads_dx_scale, grads_dw, grads_dw_scale = torch_npu.npu_dynamic_mx_quant_with_dual_axis(
            view_as_n_dim(grads), dst_type=qdtype.grads
        )

        if hasattr(ctx, 'x'):
            x_quant, x_scale, w_quant, w_scale = ctx.x, ctx.x_scale, ctx.w, ctx.w_scale
        else:
            x, weight = ctx.saved_tensors
            w_quant, w_scale = reuse_or_quantize(
                weight,
                TensorKey.weight,
                torch_npu.npu_dynamic_mx_quant,
                axis=-2,
                dst_type=qdtype.w,
            )
            x_quant, x_scale = torch_npu.npu_dynamic_mx_quant(view_as_n_dim(x), axis=-2, dst_type=qdtype.x)

        dx = torch_npu.npu_quant_matmul(
            grads_dx,
            w_quant,
            w_scale,
            pertoken_scale=grads_dx_scale,
            output_dtype=ctx.output_dtype,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
        )
        if len(grads.shape) != 2:
            dx = dx.reshape(*grads.shape[:-1], *dx.shape[1:])

        dw = torch_npu.npu_quant_matmul(
            grads_dw.t(),
            x_quant,
            x_scale,
            pertoken_scale=grads_dw_scale.transpose(0, 1),
            output_dtype=ctx.output_dtype,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
        )
        return dx, dw, None, None, None
