"""Rotary position embeddings (RoPE), matching HF transformers' conventions exactly.

The convention that matters — split-half ("GPT-NeoX style"), NOT interleaved pairs:
the head dimension is split into two halves [x1 | x2], and the rotation is

    rotate_half(x) = cat(-x2, x1)
    x_rotated     = x * cos + rotate_half(x) * sin

with cos/sin laid out as cat(freqs, freqs) across the head dim. HF checkpoints
(Qwen2.5, Llama 3, ...) store q/k projections already permuted for this layout,
so weights are used as-is. Implementing interleaved-pair RoPE (the original
Meta/GPT-J style) with these checkpoints produces garbage.

Everything here is computed in float32 regardless of model dtype — HF forces
this in LlamaRotaryEmbedding.forward — and cast to the activation dtype at the end.
(HF also multiplies cos/sin by an "attention_scaling" factor; it is 1.0 for both
the default and llama3 rope types, so we omit it.)
"""

import math

import torch
from torch import Tensor

from config import RopeScaling


def compute_inv_freq(head_dim: int, theta: float, scaling: RopeScaling | None = None) -> Tensor:
    """Inverse frequencies, shape (head_dim/2,), float32.

    inv_freq[i] = 1 / theta^(2i / head_dim) — one frequency per rotated pair.
    """
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim)
    )
    if scaling is not None:
        inv_freq = _apply_llama3_scaling(inv_freq, scaling)
    return inv_freq


def _apply_llama3_scaling(inv_freq: Tensor, s: RopeScaling) -> Tensor:
    """Llama-3 banded frequency scaling — transformers' _compute_llama3_parameters,
    reproduced verbatim (modeling_rope_utils.py, applied once at init, in fp32).

    Frequencies are treated by wavelength band:
      - short wavelengths  (wavelen < old_ctx/high_freq_factor): kept as-is
      - long wavelengths   (wavelen > old_ctx/low_freq_factor):  divided by `factor`
      - the band in between: smooth linear interpolation between those two.

    Llama-3.2 parity FAILS without this — the /factor band affects long-range
    dims at every position, not just past the original context length.
    """
    low_freq_wavelen = s.original_max_position_embeddings / s.low_freq_factor
    high_freq_wavelen = s.original_max_position_embeddings / s.high_freq_factor

    wavelen = 2 * math.pi / inv_freq
    inv_freq_llama = torch.where(wavelen > low_freq_wavelen, inv_freq / s.factor, inv_freq)
    smooth_factor = (s.original_max_position_embeddings / wavelen - s.low_freq_factor) / (
        s.high_freq_factor - s.low_freq_factor
    )
    smoothed_inv_freq = (
        1 - smooth_factor
    ) * inv_freq_llama / s.factor + smooth_factor * inv_freq_llama
    is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)
    return inv_freq_llama


def compute_cos_sin(inv_freq: Tensor, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """cos/sin tables for the given absolute positions; each (len(positions), head_dim).

    positions must be ABSOLUTE (arange(past_len, past_len + T) during cached
    decode), because RoPE encodes absolute position into each key/query.
    Computed in fp32 (matching HF's autocast-disabled path), cast to `dtype` last.
    """
    freqs = torch.outer(positions.float(), inv_freq.float())  # (T, head_dim/2)
    emb = torch.cat((freqs, freqs), dim=-1)                   # (T, head_dim) — concat, NOT interleave
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: Tensor) -> Tensor:
    """Rotates the two halves of the last dim: [x1 | x2] -> [-x2 | x1]."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """Rotate q and k (NEVER v) by position.

    q: (B, num_heads, T, head_dim); k: (B, num_kv_heads, T, head_dim);
    cos/sin: (T, head_dim), broadcast over batch and heads.
    Must be applied BEFORE the KV-cache update and BEFORE GQA head repetition.
    """
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
