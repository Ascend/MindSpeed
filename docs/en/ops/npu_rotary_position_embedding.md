# npu_rotary_position_embedding

npu_rotary_position_embedding(x, cos, sin, mode=0)

Equivalent calculation logic of the small operator:

```python
import torch
from einops import rearrange

# mode = 0
def rotate_half(x):
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

# mode = 1
def rotate_interleaved(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return rearrange(torch.stack((-x2, x1), dim=-1), "... d two -> ...(d two)", two=2)

def fused_rotary_position_embedding(x, cos, sin, interleaved=False):
    if not interleaved:
        return x * cos + rotate_half(x) * sin
    else:
        return x * cos + rotate_interleaved(x) * sin
```

## Forward API

Inputs:

- x: Required input. 4D tensor. Data types: float16, bfloat16, float32.
- cos: Required input. 4D tensor. Data types: float16, bfloat16, float32.
- sin: Required input. 4D tensor. Data types: float16, bfloat16, float32.

Outputs:

- y: Required output. Data types: float16, bfloat16, float32.

Attributes:

- mode: Optional attribute. Data type: int64_t. This attribute selects the computation mode: 0 for rotate_half (GPT-NeoX style), 1 for rotate_interleaved (GPT-J style). The default is 0.

## Backward API

Inputs:

- dy: Required input. 4D tensor. Data types: float16, bfloat16, float32.
- cos: Required input. 4D tensor. Data types: float16, bfloat16, float32.
- sin: Required input. 4D tensor. Data types: float16, bfloat16, float32.
- x: Optional input. 4D tensor. Data types: float16, bfloat16, float32.

Outputs:

- dx: Required output. 4D tensor. Data types: float16, bfloat16, float32.
- dcos: Optional output. 4D tensor. Data types: float16, bfloat16, float32.
- dsin: Optional output. 4D tensor. Data types: float16, bfloat16, float32.

Attributes:

- mode: Optional attribute. Data type: int64_t. This attribute selects the computation mode: 0 for rotate_half (GPT-NeoX style), 1 for rotate_interleaved (GPT-J style). The default is 0.

## Input Constraints

| Input | RotateHalf(mode: 0) | RotateInterleaved(mode: 1) |
| :-: | :- | :- |
| x | Layout support: BNSD, BSND, SBND; <br> D <= 896, and D must be a multiple of 2; <br> B, N < 1000; <br> When the backward gradient of cos/sin needs to be computed, B*N <= 1024 | Layout support: BNSD, BSND, SBND; <br> B * N < 1000; <br> D < 896, and D must be a multiple of 2. |
| cos | Data range: [-1, 1]; <br>Supported layouts relative to x: <br> If x is BNSD: 11SD, B1SD, BNSD; <br> If x is BSND: 1S1D, BS1D, BSND; <br> If x is SBND: S11D, SB1D, SBND. | Data range: [-1, 1]; <br>Supported layouts relative to x: <br> If x is BNSD: 11SD; <br> If x is BSND: 1S1D; <br> If x is SBND: S11D.|
| sin | Same as cos | Same as cos |

**Note**:

1. The inputs cannot be None;
2. To compute the backward gradients of cos and sin, set `requires_grad = True` for both; if only one is set, neither gradient is computed;
3. In `RotateHalf (mode=0)` mode, when the input layout is BNSD and D is not 32-byte aligned, it is recommended not to use this fused operator (do not enable the `--use-fused-rotary-pos-emb` option in the model launch script), as performance degradation may occur.
4. The `D < 896` and `B, N < 1000` in the table above are operator design constraints. The operator does not enforce validation for this range. When exceeding the constraint range, verify correctness yourself; performance and results are not guaranteed.

## Example

```python
import os
import torch
import torch_npu
import numpy as np
import math
from mindspeed.ops.npu_rotary_position_embedding import npu_rotary_position_embedding

x = np.random.uniform(-2, 2, (4, 8, 4, 128))
cos = np.random.uniform(-1, 1, (1, 8, 1, 128))
sin = np.random.uniform(-1, 1, (1, 8, 1, 128))

x_npu = torch.from_numpy(x).float().npu()
cos_npu = torch.from_numpy(cos).float().npu()
sin_npu = torch.from_numpy(sin).float().npu()

x_npu.requires_grad = True
cos_npu.requires_grad = True
sin_npu.requires_grad = True
# Forward call example
result = npu_rotary_position_embedding(x_npu, cos_npu, sin_npu, 0)

# Backward call example
result.backward(torch.ones_like(result).npu())
x_npu.grad
cos_npu.grad
sin_npu.grad
```
