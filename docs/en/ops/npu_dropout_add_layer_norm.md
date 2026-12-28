# npu_dropout_add_layer_norm

```python
# computation logic
# norm_result = LayerNorm(Dropout(x0 x rowscale x layerscale) + residual)
def npu_dropout_add_layer_norm(x0,
                               residual,
                               weight,
                               bias,
                               dropout_p,
                               epsilon,
                               rowscale=None,
                               layerscale=None,
                               prenorm=False,
                               residual_in_fp32=False,
                               return_dropout_mask=False):

# computation logic
# norm_result = RmsNorm(Dropout(x0 * rowscale * layerscale) + residual)
def npu_dropout_add_rms_norm(x0,
                             residual,
                             weight,
                             bias,
                             dropout_p,
                             epsilon,
                             rowscale=None,
                             layerscale=None,
                             prenorm=False,
                             residual_in_fp32=False,
                             return_dropout_mask=False):
```

Inputs:

- x0: Required input. Shape: (B,S,H).
- residual: Required input. Shape: (B,S,H). None is allowed. It represents the residual.
- weight: Required input. Shape: (H,). It represents the weight parameter for normalization.
- bias: Required input. Shape: (H,). The data type is consistent with that of input weight. None is allowed. It represents the bias parameter for normalization.
- dropout_p: Required attribute. Data type: float. It represents the dropout probability; p=0 in eval mode.
- epsilon: Required attribute. Data type: float. It is a value added to the denominator during normalization to improve numerical stability.
- rowscale: Optional input. Shape: (B,S). The data type is consistent with that of input x0. Default value: None. It represents the row-wise scaling factor of the matrix.
- layerscale: Optional input. Shape: (H,). The data type is consistent with that of input x0. Default value: None. It represents the column-wise scaling factor of the matrix.
- prenorm: Optional attribute. Data type: bool. Default value: False. It indicates whether to return the output pre_norm_result.
- residual_in_fp32: Optional attribute. Data type: bool. Default value: False. It is meaningful only when the input residual is not None.
- return_dropout_mask: Optional attribute. Data type: bool. Default value: False. It indicates whether to return the output drop_mask.

Supported input data type combinations:

| x0 | residual | weight | rowscale | layerscale |
| ----- | ----- |  ----- | ----- | ----- |
|fp32|fp32|fp32|fp32|fp32 |
|fp16|fp16|fp16|fp16|fp16 |
|bf16|bf16|bf16|bf16|bf16 |

Outputs:

- norm_result: Required output. The data type is consistent with that of input x0.
- pre_norm_result: Optional output. The data type is consistent with that of input residual.
- mask_result: Optional output. Data type: bool.

***

## Example Call 1: npu_dropout_add_layer_norm

- Input x0 and weight
- Only norm_result is returned

```python
import torch
import torch_npu

from mindspeed.ops.dropout_add_layer_norm import npu_dropout_add_layer_norm


batch, seq, hidden_size = 6, 60, 1024
x0 = torch.randn((batch, seq, hidden_size), requires_grad=True, dtype=torch.float, device='npu')
weight = torch.randn((hidden_size, ), requires_grad=True, dtype=torch.float, device='npu')
residual, bias, rowscale, layerscale = None, None, None, None
dropout_p = 0.0
epsilon = 1e-5
prenorm, residual_in_fp32, return_dropout_mask = False, True, False

# Forward interface example
norm_result = npu_dropout_add_layer_norm(x0, residual, weight, bias, dropout_p, epsilon,
                                         rowscale, layerscale, prenorm, residual_in_fp32, return_dropout_mask)

g = torch.randn_like(norm_result)
norm_result.backward(g)
x0_grad = x0.grad
weight_grad = weight.grad

```

## Example Call 2: npu_dropout_add_layer_norm

- Inputs x0, residual, weight, rowscale, layerscale
- Returns norm_result, pre_norm_result, mask_result

```python
import torch
import torch_npu

from mindspeed.ops.dropout_add_layer_norm import npu_dropout_add_layer_norm


batch, seq, hidden_size = 6, 60, 1024
x0 = torch.randn((batch, seq, hidden_size), requires_grad=True, dtype=torch.float, device='npu')
residual = torch.randn((batch, seq, hidden_size), requires_grad=True, dtype=torch.float, device='npu')
weight = torch.randn((hidden_size, ), requires_grad=True, dtype=torch.float, device='npu')
bias = torch.randn((hidden_size, ), requires_grad=True, dtype=torch.float, device='npu')
rowscale = torch.randn((batch, seq, ), requires_grad=True, dtype=torch.float, device='npu')
layerscale = torch.randn((hidden_size, ), requires_grad=True, dtype=torch.float, device='npu')
dropout_p = 0.0
epsilon = 1e-5
prenorm, residual_in_fp32, return_dropout_mask = True, True, True

# Forward interface example
norm_result, pre_norm_result, mask_result = npu_dropout_add_layer_norm(x0, residual, weight,
                                                                       bias, dropout_p, epsilon,
                                                                       rowscale, layerscale, prenorm,
                                                                       residual_in_fp32, return_dropout_mask)

g = torch.randn_like(norm_result)
norm_result.backward(g)
x0_grad = x0.grad
residual_grad = residual.grad
weight_grad = weight.grad
bias_grad = bias.grad
rowscale_grad = rowscale.grad
layerscale_grad = layerscale.grad
```
