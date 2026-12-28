# npu_groupmatmul_add_fp32

This interface computes each group's weight gradient and adds it to `grad` in place. It directly calls the TorchNPU `npu_grouped_matmul_add_` interface.

```python
npu_groupmatmul_add_fp32(x, dy, grouplist, grad, *, group_list_type=0)
```

- `x`: shape `[m, k]`, float16 or bfloat16.
- `dy`: shape `[m, n]`, same dtype as `x`.
- `grouplist`: one-dimensional int64 Tensor or Python list, whose values are interpreted according to `group_list_type`.
- `grad`: contiguous float32 Tensor, shape `[groups, k, n]` or `[groups * k, n]`.
- `group_list_type=0`: `grouplist` stores cumulative boundaries. For example, `[16, 64]` describes two groups with 16 and 48 rows respectively.
- `group_list_type=1`: `grouplist` stores the row count of each group. For example, `[16, 48]`.

The interface returns `None`. It preserves the original storage of `grad`. The accumulation value of an empty group is zero.

The interface converts the row count of each group to cumulative boundaries before calling the in-place accumulation operator.

## Example

```python
import torch
import torch_npu
from mindspeed.ops.npu_groupmatmul_add import npu_groupmatmul_add_fp32

x = torch.randn(64, 32, dtype=torch.float16).npu()
dy = torch.randn(64, 16, dtype=torch.float16).npu()
groups = torch.tensor([16, 48], dtype=torch.int64).npu()
grad = torch.zeros(2, 32, 16, dtype=torch.float32).npu()
npu_groupmatmul_add_fp32(x, dy, groups, grad, group_list_type=1)
```
