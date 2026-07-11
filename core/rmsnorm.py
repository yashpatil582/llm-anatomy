"""RMSNorm, exactly as HF transformers implements it (LlamaRMSNorm / Qwen2RMSNorm).

Parity-critical details:
- the "variance" is the mean of squares over the last dim — no mean-centering
- eps sits INSIDE the rsqrt
- the input is normalized in float32, cast back to its original dtype, and only
  THEN multiplied by the weight (weight on the left, in the input dtype).

In an all-fp32 run the casts are no-ops, but in fp16/bf16 runs this exact
ordering is what HF does, so we do it too.
"""

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)

    def extra_repr(self) -> str:
        return f"dim={self.weight.shape[0]}, eps={self.eps}"
