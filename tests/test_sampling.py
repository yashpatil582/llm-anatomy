"""core.sampling: greedy argmax and top-p (nucleus) sampling."""

import torch

from core.sampling import greedy, sample_top_p

# A fixed 5-token distribution whose sorted cumulative mass is
# 0.5, 0.8, 0.9, 0.97, 1.0 — chosen so top-p cut points are unambiguous.
P = torch.tensor([0.5, 0.3, 0.1, 0.07, 0.03])
LOGITS = P.log().unsqueeze(0)  # (1, 5)


def draw(top_p: float, n: int, seed: int = 0) -> list[int]:
    gen = torch.Generator().manual_seed(seed)
    return [
        sample_top_p(LOGITS, temperature=1.0, top_p=top_p, generator=gen).item()
        for _ in range(n)
    ]


def test_top_p_keeps_exactly_the_minimal_prefix():
    # Token 2 is the first whose preceding mass (0.8) already reaches 0.75,
    # so the nucleus is exactly {0, 1}.
    samples = set(draw(top_p=0.75, n=400))
    assert samples <= {0, 1}
    assert samples == {0, 1}


def test_top_p_top1_always_survives():
    # top_p far below the top token's own probability still keeps top-1.
    assert set(draw(top_p=0.05, n=100)) == {0}


def test_top_p_one_keeps_everything():
    assert set(draw(top_p=1.0, n=400)) == {0, 1, 2, 3, 4}


def test_temperature_zero_is_greedy():
    torch.manual_seed(0)
    logits = torch.randn(4, 11)
    for _ in range(5):
        assert torch.equal(sample_top_p(logits, temperature=0.0, top_p=0.3), greedy(logits))
    assert torch.equal(greedy(LOGITS), torch.tensor([0]))


def test_seeded_determinism():
    a = draw(top_p=0.9, n=20, seed=123)
    b = draw(top_p=0.9, n=20, seed=123)
    c = draw(top_p=0.9, n=20, seed=456)
    assert a == b
    assert a != c


def test_batch_shape():
    torch.manual_seed(0)
    logits = torch.randn(3, 7)
    out = sample_top_p(logits, temperature=0.8, top_p=0.9, generator=torch.Generator().manual_seed(0))
    assert out.shape == (3,)
    assert out.dtype == torch.int64
    assert greedy(logits).shape == (3,)
