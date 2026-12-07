# npu_matmul_add_fp32 (Forward Only)

Inputs:

- total_input: Required Input, Data Type float16, bf16
- grad_output: Required Input, Data Type float16, bf16
- grad: Required Input, Data Type float32

Output:

- No return value; the result is accumulated in place into `grad` (`grad += grad_output^T @ total_input`).

## Example

```python
total_input = torch.rand((4096, 8192), dtype=torch.float16).npu()
grad_output = torch.rand((4096, 8192), dtype=torch.float16).npu()
grad = torch.rand((8192, 8192), dtype=torch.float32).npu()
# Separate operator computation process
product = torch.mm(grad_output.t(), total_input)
result = product + grad
# Fused operator computation process: grad += grad_output^T @ total_input
npu_matmul_add_fp32(total_input, grad_output, grad)
```
