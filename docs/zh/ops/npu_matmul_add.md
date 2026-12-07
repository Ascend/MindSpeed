# npu_matmul_add_fp32对外接口（反向：grad += grad_output^T @ total_input）

输入：

- total_input：必选输入，数据类型float16, bf16
- grad_output：必选输入，数据类型float16, bf16
- grad：必选输入，数据类型float32

输出：

- 无返回值；结果原地累加到 `grad` 中（`grad += grad_output^T @ total_input`）。

## 案例

```python
import torch
import torch_npu
from mindspeed.ops.npu_matmul_add import npu_matmul_add_fp32

total_input = torch.rand((4096, 8192), dtype=torch.float16).npu()
grad_output = torch.rand((4096, 8192), dtype=torch.float16).npu()
grad = torch.rand((8192, 8192), dtype=torch.float32).npu()
# 分开算子计算过程
product = torch.mm(grad_output.t(), total_input)
result = product + grad
# 融合算子计算过程：grad += grad_output^T @ total_input
npu_matmul_add_fp32(total_input, grad_output, grad)
```
