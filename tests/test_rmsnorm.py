"""core.rmsnorm.RMSNorm vs independent references and vs torch.nn.RMSNorm."""

import torch
from torch.testing import assert_close

from core.rmsnorm import RMSNorm


def non_unit_weight(dim: int, seed: int) -> torch.Tensor:
    # A weight that is clearly not all-ones, so a forgotten weight multiply
    # (or a multiply in the wrong place) cannot slip through.
    gen = torch.Generator().manual_seed(seed)
    return 1.0 + 0.5 * torch.randn(dim, generator=gen)


def test_matches_fp64_reference():
    eps = 1e-6
    dim = 96
    torch.manual_seed(0)
    x = torch.randn(4, 33, dim)
    weight = non_unit_weight(dim, seed=0)

    norm = RMSNorm(dim, eps)
    with torch.no_grad():
        norm.weight.copy_(weight)

    x64 = x.double()
    w64 = weight.double()
    ref = (x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + eps)) * w64

    assert_close(norm(x).double(), ref, rtol=1e-6, atol=1e-6)


def test_matches_torch_nn_rmsnorm():
    eps = 1e-6
    dim = 96
    torch.manual_seed(1)
    x = torch.randn(4, 33, dim)
    weight = non_unit_weight(dim, seed=1)

    ours = RMSNorm(dim, eps)
    theirs = torch.nn.RMSNorm(dim, eps=eps)
    with torch.no_grad():
        ours.weight.copy_(weight)
        theirs.weight.copy_(weight)

    assert_close(ours(x), theirs(x))


def test_fp16_output_dtype_and_op_order():
    # HF semantics: normalize in fp32, cast back to the input dtype, and only
    # THEN multiply by the (fp16) weight. The reference below performs exactly
    # that op order, so the comparison is bitwise.
    eps = 1e-6
    dim = 96
    torch.manual_seed(2)
    x16 = torch.randn(2, 7, dim, dtype=torch.float16)

    norm = RMSNorm(dim, eps)
    with torch.no_grad():
        norm.weight.copy_(non_unit_weight(dim, seed=2))
    norm = norm.half()

    out = norm(x16)
    assert out.dtype == torch.float16

    x32 = x16.to(torch.float32)
    normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    ref = norm.weight * normed.to(torch.float16)
    assert_close(out, ref, rtol=0, atol=0)
