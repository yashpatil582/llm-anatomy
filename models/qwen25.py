"""Qwen2.5-0.5B, from scratch, in one readable file.

Verified logit-for-logit against HF transformers (see verify.py). No transformers
imports here — just PyTorch and the four shared building blocks in core/.

Architecture (a standard pre-norm decoder-only transformer):

    input_ids (B, T)
        │
    embed_tokens ──────────────────────────── 151936 × 896 (tied with the LM head)
        │
    ┌── 24 × DecoderBlock ─────────────────────────────────────────────┐
    │   x = x + Attention(RMSNorm(x))     ← "input_layernorm"          │
    │   x = x + SwiGLU-MLP(RMSNorm(x))    ← "post_attention_layernorm" │
    └───────────────────────────────────────────────────────────────────┘
        │
    RMSNorm ("model.norm")
        │
    logits = h @ embed_tokensᵀ            ← tied head: one tensor, used twice

What makes Qwen2.5-0.5B *itself*, vs. its Llama cousins (see models/llama3.py):
  - GQA 14 query heads : 2 KV heads (each KV head serves 7 query heads)
  - bias=True on the q/k/v projections ONLY (o_proj and the MLP are bias-free)
  - rope_theta = 1e6, no RoPE scaling
  - rms_norm_eps = 1e-6, vocab 151936, tied embeddings
  - config mentions a 32768 sliding window but use_sliding_window=false — it is
    plain causal attention; implementing a window here would *break* parity.

Parity notes (fp32, CPU, vs transformers 4.46.2):
  - Attention uses the byte-identical F.scaled_dot_product_attention call HF's
    sdpa path makes for unpadded batch-1 inputs: attn_mask=None, is_causal=True
    for prefill, is_causal=False for single-token cached decode. An explicit
    eager softmax path is available via attn_impl="eager" for study/debugging.
  - cos/sin are computed once per forward at the model level (fp32) and shared
    by all layers, exactly like HF's model-level rotary embedding.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from config import ModelConfig
from core.kv_cache import KVCache
from core.rmsnorm import RMSNorm
from core.rope import apply_rope, compute_cos_sin, compute_inv_freq

QWEN25_0_5B = ModelConfig(
    name="Qwen2.5-0.5B",
    hf_repo="Qwen/Qwen2.5-0.5B",
    vocab_size=151936,
    hidden_size=896,
    intermediate_size=4864,
    num_layers=24,
    num_heads=14,
    num_kv_heads=2,
    head_dim=64,
    max_seq_len=32768,
    rms_norm_eps=1e-6,
    rope_theta=1_000_000.0,
    eos_token_id=151643,          # <|endoftext|>
    rope_scaling=None,
    attention_bias=True,          # q/k/v only
    tie_word_embeddings=True,
)


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Grouped-query attention: give each KV head to its group of query heads.

    (B, num_kv_heads, S, D) -> (B, num_kv_heads * n_rep, S, D), repeat-INTERLEAVE
    semantics: query head i reads KV head i // n_rep. This matches HF's repeat_kv
    (expand + reshape); a tile-style repeat would scramble the head pairing.
    """
    if n_rep == 1:
        return x
    batch, num_kv_heads, slen, head_dim = x.shape
    x = x[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return x.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


class Attention(nn.Module):
    """Causal self-attention with GQA and rotary position embeddings."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.num_heads // cfg.num_kv_heads
        self.layer_idx = layer_idx
        self.attn_impl = "sdpa"  # "sdpa" (HF-identical) or "eager" (explicit math)

        # Qwen2.5 quirk: bias on q/k/v, never on o.
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None) -> Tensor:
        B, T, _ = x.shape

        # Project and split into heads: (B, T, H*D) -> (B, H, T, D)
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Rotate q/k by absolute position — before caching, before GQA repeat.
        q, k = apply_rope(q, k, cos, sin)

        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v)  # full history, post-RoPE keys

        # GQA: expand 2 KV heads to serve all 14 query heads.
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        if self.attn_impl == "sdpa":
            # The exact call HF's sdpa attention makes for unpadded batch-1 input:
            # no mask tensor at all; is_causal only when there is more than one
            # query (a single cached-decode query may attend to everything).
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=(T > 1)
            )
        else:
            out = self._eager_attention(q, k, v)

        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out)

    def _eager_attention(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """The same computation with the math written out (HF's eager recipe)."""
        T, S = q.shape[-2], k.shape[-2]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if T > 1:
            # Additive causal mask. With a cache, query t sits at absolute
            # position S - T + t, so the band of allowed keys ends there.
            mask = torch.full((T, S), torch.finfo(q.dtype).min, device=q.device, dtype=q.dtype)
            mask = torch.triu(mask, diagonal=S - T + 1)
            scores = scores + mask
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        return probs @ v


class MLP(nn.Module):
    """SwiGLU feed-forward: down(silu(gate(x)) * up(x)). All three bias-free."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderBlock(nn.Module):
    """Pre-norm residual block: norm → attend → add, then norm → MLP → add."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None) -> Tensor:
        x = x + self.attn(self.input_layernorm(x), cos, sin, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen25(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderBlock(cfg, i) for i in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        # Plain attribute, NOT a registered buffer: it must stay fp32 even if the
        # model is cast to fp16/bf16 (a half-precision inv_freq alone can push
        # logits past the 1e-3 parity budget). Moved lazily to the right device.
        self.inv_freq = compute_inv_freq(cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)

    def forward(self, input_ids: Tensor, cache: KVCache | None = None) -> Tensor:
        """input_ids (B, T) -> logits (B, T, vocab).

        With a cache: first call is the prefill (cache empty, T = prompt length),
        every later call decodes exactly one token (T = 1).
        """
        B, T = input_ids.shape
        past = cache.seq_len if cache is not None else 0
        if past > 0 and T > 1:
            # A real raise, not an assert: under `python -O` an assert vanishes and
            # sdpa's is_causal would align the mask top-left for q_len != kv_len,
            # silently producing garbage attention instead of an error.
            raise ValueError(
                "multi-token continuation of a non-empty cache is not supported — "
                "prefill once, then decode one token at a time"
            )

        h = self.embed_tokens(input_ids)

        if self.inv_freq.device != h.device:
            self.inv_freq = self.inv_freq.to(h.device)
        positions = torch.arange(past, past + T, device=h.device)
        # fp32 cos/sin computed once per forward, shared by all 24 layers —
        # exactly like HF's model-level rotary embedding.
        cos, sin = compute_cos_sin(self.inv_freq, positions, h.dtype)

        for layer in self.layers:
            h = layer(h, cos, sin, cache)
        h = self.norm(h)

        # Tied LM head: the embedding matrix, used a second time. Neither this
        # checkpoint nor Llama-3.2's contains a separate lm_head.weight.
        return F.linear(h, self.embed_tokens.weight)

    def new_cache(
        self,
        max_seq_len: int,
        batch_size: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> KVCache:
        return KVCache(
            num_layers=self.cfg.num_layers,
            batch_size=batch_size,
            num_kv_heads=self.cfg.num_kv_heads,
            head_dim=self.cfg.head_dim,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype,
        )

    def set_attn_impl(self, impl: str) -> None:
        if impl not in ("sdpa", "eager"):
            raise ValueError(f"attn_impl must be 'sdpa' or 'eager', got {impl!r}")
        for layer in self.layers:
            layer.attn.attn_impl = impl


def param_breakdown(model: nn.Module) -> str:
    """Markdown table of parameter counts by component (for the README)."""
    buckets = {"embeddings (tied w/ LM head)": 0, "attention": 0, "mlp": 0, "norms": 0}
    for name, p in model.named_parameters():
        if "embed_tokens" in name:
            buckets["embeddings (tied w/ LM head)"] += p.numel()
        elif ".attn." in name:
            buckets["attention"] += p.numel()
        elif ".mlp." in name:
            buckets["mlp"] += p.numel()
        else:
            buckets["norms"] += p.numel()
    total = sum(buckets.values())
    lines = [
        "| Component | Params | Share |",
        "|---|---:|---:|",
        *[f"| {k} | {v:,} | {v / total:.1%} |" for k, v in buckets.items()],
        f"| **total** | **{total:,}** | 100% |",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    with torch.device("meta"):  # shapes only — no memory, no init cost
        model = Qwen25(QWEN25_0_5B)
    print(f"{QWEN25_0_5B.name} parameter breakdown\n")
    print(param_breakdown(model))
