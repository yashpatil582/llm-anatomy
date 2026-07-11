"""Shared model-configuration dataclasses for llm-anatomy.

Every architecture in models/ is described by one frozen ModelConfig instance,
hardcoded at the top of its model file (models/qwen25.py, models/llama3.py, ...).
The hardcoded values ARE the documentation: verify.py implicitly validates them
against the official checkpoints by demanding logit-level parity.

New architectures should extend this dataclass with *defaulted* fields only when
they actually need them (e.g. sliding_window for Mistral, logit softcap for
Gemma), so existing model files never have to change.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RopeScaling:
    """Llama-3-style banded RoPE frequency scaling.

    Matches the parameters of transformers' rope_type="llama3"
    (see core/rope.py for the scaling math itself).
    """

    factor: float                            # e.g. 32.0
    low_freq_factor: float                   # e.g. 1.0
    high_freq_factor: float                  # e.g. 4.0
    original_max_position_embeddings: int    # e.g. 8192


@dataclass(frozen=True)
class ModelConfig:
    name: str                  # human-readable, e.g. "Qwen2.5-0.5B"
    hf_repo: str               # official HF repo id, e.g. "Qwen/Qwen2.5-0.5B"
    vocab_size: int
    hidden_size: int
    intermediate_size: int     # SwiGLU inner width
    num_layers: int
    num_heads: int             # query heads
    num_kv_heads: int          # key/value heads (GQA when < num_heads)
    head_dim: int              # explicit, never derived: some archs break hidden/heads
    max_seq_len: int
    rms_norm_eps: float
    rope_theta: float
    eos_token_id: int
    rope_scaling: RopeScaling | None = None
    attention_bias: bool = False   # True = bias on q/k/v projections ONLY (o_proj never has one)
    tie_word_embeddings: bool = True
