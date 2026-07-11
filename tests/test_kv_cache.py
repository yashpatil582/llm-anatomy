"""core.kv_cache.KVCache and the prefill+decode contract of models.qwen25.

The headline test drives a tiny randomly-initialized Qwen25 through the full
cached-attention path — masking, absolute positions, GQA, cache indexing —
and demands that prefill + token-by-token decode reproduces the whole-sequence
forward. This catches the classic cache bugs without downloading any weights.
"""

import pytest
import torch
from torch.testing import assert_close

from config import ModelConfig
from core.kv_cache import KVCache
from models.qwen25 import Qwen25

TINY = ModelConfig(
    name="tiny",
    hf_repo="",
    vocab_size=97,
    hidden_size=16,
    intermediate_size=32,
    num_layers=2,
    num_heads=4,
    num_kv_heads=2,
    head_dim=4,
    max_seq_len=64,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    eos_token_id=0,
    attention_bias=True,
)


def make_model() -> Qwen25:
    torch.manual_seed(0)
    return Qwen25(TINY).eval()


def decode_with_cache(model: Qwen25, ids: torch.Tensor, prefill_len: int, cache: KVCache) -> torch.Tensor:
    """Prefill the first prefill_len tokens, decode the rest one at a time,
    and return the logits stacked back into (B, T, vocab)."""
    chunks = [model(ids[:, :prefill_len], cache)]
    for t in range(prefill_len, ids.shape[1]):
        chunks.append(model(ids[:, t : t + 1], cache))
    return torch.cat(chunks, dim=1)


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
def test_cached_decode_matches_full_forward(attn_impl):
    model = make_model()
    model.set_attn_impl(attn_impl)
    torch.manual_seed(1)
    ids = torch.randint(0, TINY.vocab_size, (1, 9))

    with torch.no_grad():
        full = model(ids)
        cached = decode_with_cache(model, ids, prefill_len=6, cache=model.new_cache(16))

    assert full.shape == cached.shape == (1, 9, TINY.vocab_size)
    assert_close(cached, full, rtol=1e-5, atol=1e-5)


def test_update_grows_and_layers_are_independent():
    torch.manual_seed(2)
    cache = KVCache(num_layers=2, batch_size=1, num_kv_heads=2, head_dim=4, max_seq_len=8)
    k1, v1 = torch.randn(1, 2, 5, 4), torch.randn(1, 2, 5, 4)

    k_full, v_full = cache.update(0, k1, v1)
    assert k_full.shape == v_full.shape == (1, 2, 5, 4)
    assert cache.seq_len == 5
    assert torch.equal(k_full, k1) and torch.equal(v_full, v1)

    k2, v2 = torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)
    k_full, v_full = cache.update(0, k2, v2)
    assert k_full.shape == v_full.shape == (1, 2, 6, 4)
    assert torch.equal(k_full[:, :, :5], k1) and torch.equal(k_full[:, :, 5:], k2)

    # Layer 1 has its own write counter; layer 0's updates did not advance it.
    k_full, _ = cache.update(1, k1, v1)
    assert k_full.shape == (1, 2, 5, 4)


def test_overflow_raises():
    cache = KVCache(num_layers=1, batch_size=1, num_kv_heads=2, head_dim=4, max_seq_len=8)
    cache.update(0, torch.randn(1, 2, 6, 4), torch.randn(1, 2, 6, 4))
    with pytest.raises(ValueError, match="overflow"):
        cache.update(0, torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))


def test_reset_then_reuse_matches_fresh_cache():
    model = make_model()
    torch.manual_seed(3)
    ids = torch.randint(0, TINY.vocab_size, (1, 8))

    with torch.no_grad():
        cache = model.new_cache(8)
        first = decode_with_cache(model, ids, prefill_len=5, cache=cache)
        cache.reset()
        assert cache.seq_len == 0
        reused = decode_with_cache(model, ids, prefill_len=5, cache=cache)
        fresh = decode_with_cache(model, ids, prefill_len=5, cache=model.new_cache(8))

    # Identical inputs through identical deterministic code paths: bitwise equal.
    assert_close(reused, first, rtol=0, atol=0)
    assert_close(fresh, first, rtol=0, atol=0)


def test_multi_token_continuation_raises():
    model = make_model()
    torch.manual_seed(4)
    ids = torch.randint(0, TINY.vocab_size, (1, 5))
    cache = model.new_cache(8)

    with torch.no_grad():
        model(ids[:, :3], cache)
        # A real ValueError (not an assert) so the guard survives python -O.
        with pytest.raises(ValueError):
            model(ids[:, 3:5], cache)
