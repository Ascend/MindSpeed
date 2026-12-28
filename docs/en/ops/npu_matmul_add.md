# npu_matmul_add_fp32 (Backward: grad += grad_output^T @ total_input)

Inputs:

- total_input: Required input. Data types: float16, bfloat16.
- grad_outpu: Required input. Data types: float16, bfloat16.
- grad: Required input. Data type: float32.

Output:

- No return. the result is accumulated in place into `grad` (`grad += grad_output^T @ total_input`).

## Example

```python
import torch
import torch_npu
from mindspeed.ops.npu_matmul_add import npu_matmul_add_fp32

total_input = torch.rand((4096, 8192), dtype=torch.float16).npu()
grad_output = torch.rand((4096, 8192), dtype=torch.float16).npu()
grad = torch.rand((8192, 8192), dtype=torch.float32).npu()
# Separate operator computation process
product = torch.mm(grad_output.t(), total_input)
result = product + grad
# Fused operator computation process：grad += grad_output^T @ total_input
npu_matmul_add_fp32(total_input, grad_output, grad)
```
