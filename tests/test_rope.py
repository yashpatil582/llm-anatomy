"""core.rope: identity at position 0, a hand-computed case, llama3 scaling,
and exact cross-checks against the installed transformers implementation."""

import math

import pytest
import torch
from torch.testing import assert_close

from config import RopeScaling
from core.rope import apply_rope, compute_cos_sin, compute_inv_freq

LLAMA32_SCALING = RopeScaling(
    factor=32.0,
    low_freq_factor=1.0,
    high_freq_factor=4.0,
    original_max_position_embeddings=8192,
)


def test_position_zero_is_identity():
    inv_freq = compute_inv_freq(64, 10000.0)
    cos, sin = compute_cos_sin(inv_freq, torch.tensor([0]), torch.float32)
    assert torch.equal(cos, torch.ones_like(cos))
    assert torch.equal(sin, torch.zeros_like(sin))

    torch.manual_seed(0)
    q = torch.randn(1, 4, 1, 64)
    k = torch.randn(1, 2, 1, 64)
    q_rot, k_rot = apply_rope(q, k, cos, sin)
    assert_close(q_rot, q, rtol=0, atol=0)
    assert_close(k_rot, k, rtol=0, atol=0)


def test_hand_computed_head_dim_4():
    # head_dim=4, theta=10000: inv_freq = [1/10000^0, 1/10000^(2/4)] = [1.0, 0.01].
    inv_freq = compute_inv_freq(4, 10000.0)
    assert_close(inv_freq, torch.tensor([1.0, 0.01]), rtol=0, atol=0)

    positions = torch.tensor([0, 1, 2])
    cos, sin = compute_cos_sin(inv_freq, positions, torch.float32)

    q = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [0.5, -1.0, 2.0, 0.0],
            [-3.0, 1.0, 0.0, 2.0],
        ]
    ).view(1, 1, 3, 4)

    # Split-half rotation written out longhand. Dims 0 and 2 form the pair
    # rotated by angle p*1.0; dims 1 and 3 form the pair rotated by p*0.01
    # (each inv_freq entry serves one dim from each half, NOT adjacent dims).
    rows = []
    for p, (q0, q1, q2, q3) in zip((0.0, 1.0, 2.0), q[0, 0].tolist()):
        rows.append(
            [
                q0 * math.cos(p * 1.0) - q2 * math.sin(p * 1.0),
                q1 * math.cos(p * 0.01) - q3 * math.sin(p * 0.01),
                q2 * math.cos(p * 1.0) + q0 * math.sin(p * 1.0),
                q3 * math.cos(p * 0.01) + q1 * math.sin(p * 0.01),
            ]
        )
    expected = torch.tensor(rows).view(1, 1, 3, 4)

    q_rot, k_rot = apply_rope(q, q, cos, sin)
    assert_close(q_rot, expected, rtol=1e-6, atol=1e-6)
    assert_close(k_rot, expected, rtol=1e-6, atol=1e-6)


def test_matches_transformers_apply_rotary_pos_emb():
    pytest.importorskip("transformers")
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    torch.manual_seed(0)
    q = torch.randn(1, 4, 6, 64)
    k = torch.randn(1, 2, 6, 64)
    positions = torch.arange(6)

    cos, sin = compute_cos_sin(compute_inv_freq(64, 1_000_000.0), positions, torch.float32)
    ours_q, ours_k = apply_rope(q, k, cos, sin)

    # HF expects cos/sin with a batch dim: (1, T, head_dim).
    hf_q, hf_k = apply_rotary_pos_emb(q, k, cos.unsqueeze(0), sin.unsqueeze(0))
    assert_close(ours_q, hf_q, rtol=0, atol=0)
    assert_close(ours_k, hf_k, rtol=0, atol=0)


def test_matches_transformers_rotary_embedding_forward():
    transformers = pytest.importorskip("transformers")
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    hf_rope = LlamaRotaryEmbedding(
        config=transformers.LlamaConfig(
            hidden_size=512, num_attention_heads=8, rope_theta=1_000_000.0
        )
    )
    positions = torch.arange(6)
    # The first argument only supplies the output device/dtype.
    hf_cos, hf_sin = hf_rope(torch.empty(1, dtype=torch.float32), positions.unsqueeze(0))

    cos, sin = compute_cos_sin(compute_inv_freq(64, 1_000_000.0), positions, torch.float32)
    assert_close(cos, hf_cos[0], rtol=0, atol=0)
    assert_close(sin, hf_sin[0], rtol=0, atol=0)


def test_llama3_scaling_matches_hf_bitwise():
    transformers = pytest.importorskip("transformers")
    from transformers.modeling_rope_utils import _compute_llama3_parameters

    config = transformers.LlamaConfig(
        hidden_size=2048,
        num_attention_heads=32,
        rope_theta=500000.0,
        max_position_embeddings=131072,
        rope_scaling={
            "rope_type": "llama3",
            "factor": 32.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    )
    hf_inv_freq, attention_scaling = _compute_llama3_parameters(config, device="cpu")
    assert attention_scaling == 1.0

    ours = compute_inv_freq(64, 500000.0, LLAMA32_SCALING)
    assert_close(ours, hf_inv_freq, rtol=0, atol=0)


def test_llama3_scaling_band_structure():
    unscaled = compute_inv_freq(64, 500000.0)
    scaled = compute_inv_freq(64, 500000.0, LLAMA32_SCALING)
    wavelen = 2 * math.pi / unscaled

    high_freq = wavelen < 8192 / 4.0  # shorter than old_ctx/high_freq_factor: untouched
    low_freq = wavelen > 8192.0       # longer than old_ctx/low_freq_factor: divided by factor
    assert high_freq.any() and low_freq.any()
    assert torch.equal(scaled[high_freq], unscaled[high_freq])
    assert torch.equal(scaled[low_freq], unscaled[low_freq] / 32.0)
