"""Gemma-2-2B, from scratch, in one readable file.

Verified logit-for-logit against HF transformers (see verify.py). No transformers
imports here — just PyTorch and the shared building blocks in core/.

Architecture (pre-norm decoder with Gemma-2's five signature quirks):

    input_ids (B, T)
        │
    embed_tokens ──────────────────────────── 256000 × 2304 (tied with the LM head)
        │
    × sqrt(2304)                          ← embedding scaling (quirk 1)
        │
    ┌── 26 × DecoderBlock ──────────────────────────────────────────────────┐
    │   x = x + post_attn_norm(Attention(input_norm(x)))    ← sandwich      │
    │   x = x + post_ffw_norm(GeGLU-MLP(pre_ffw_norm(x)))     norms (2)     │
    │   even layers: 4096-token sliding window; odd: global  (quirk 3)      │
    └─────────────────────────────────────────────────────────────────────────┘
        │
    RMSNorm ("model.norm")   — every norm is (1 + weight) style (quirk 4)
        │
    logits = h @ embed_tokensᵀ, then 30·tanh(logits/30)     ← soft-cap (quirk 5)

What makes Gemma-2-2B *itself*, vs. the Qwen/Llama/Mistral cousins:
  - EAGER-ONLY attention: scores are soft-capped (50·tanh(s/50)) BETWEEN the
    q@kᵀ matmul and the softmax — F.scaled_dot_product_attention cannot be
    intercepted there, so there is no sdpa path to be identical to. The HF
    reference itself refuses sdpa for the same reason (4.46.2 force-swaps
    Gemma2 sdpa → eager in _check_and_enable_sdpa).
  - attention scale = query_pre_attn_scalar**-0.5 (256 for 2B — happens to
    equal head_dim here, diverges on 27B; never derive it).
  - head_dim 256 with 8 query / 4 KV heads: q is 2304→2048, o is 2048→2304 —
    num_heads * head_dim ≠ hidden_size, another "never derive" trap.
  - RMSNorm multiplies by (1 + weight), weight initialized to zero, and the
    multiply happens in fp32 BEFORE the downcast (Llama does the opposite
    order) — see GemmaRMSNorm below.
  - GeGLU MLP: gelu(gate(x), approximate="tanh") * up(x), not SiLU.
  - rope_theta 10000, eps 1e-6, vocab 256000, BOS 2 prepended (the tokenizer's
    own post-processor does it — no code here), tied embeddings.

Parity notes (fp32, CPU, vs transformers 4.46.2, both sides eager):
  - The op order below (softcap BEFORE the mask add, softmax in fp32, the
    (1+w) fp32 norm multiply, the sqrt(hidden) embedding scale as a tensor)
    is copied from modeling_gemma2.py, not paraphrased.
  - The five standard parity prompts sit far below the 4096 window, so the
    sliding layers reduce to plain causal attention there — but the tiny-scale
    cross-parity test (tests/test_gemma2.py) drives sequences PAST a small
    window to prove the alternation logic against HF directly.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from config import ModelConfig
from core.kv_cache import KVCache
from core.rope import apply_rope, compute_cos_sin, compute_inv_freq

GEMMA2_2B = ModelConfig(
    name="Gemma-2-2B",
    hf_repo="google/gemma-2-2b",
    vocab_size=256000,
    hidden_size=2304,
    intermediate_size=9216,
    num_layers=26,
    num_heads=8,
    num_kv_heads=4,
    head_dim=256,
    max_seq_len=8192,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    eos_token_id=1,               # <eos>
    rope_scaling=None,
    attention_bias=False,
    tie_word_embeddings=True,
    sliding_window=4096,          # even-indexed layers only (see DecoderBlock)
    attn_logit_softcapping=50.0,
    final_logit_softcapping=30.0,
    query_pre_attn_scalar=256.0,
    scale_embeddings=True,
)


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Grouped-query attention: give each KV head to its group of query heads.

    (B, num_kv_heads, S, D) -> (B, num_kv_heads * n_rep, S, D), repeat-INTERLEAVE
    semantics: query head i reads KV head i // n_rep — HF's repeat_kv exactly.
    """
    if n_rep == 1:
        return x
    batch, num_kv_heads, slen, head_dim = x.shape
    x = x[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return x.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


class GemmaRMSNorm(nn.Module):
    """Gemma's RMSNorm: (1 + weight), multiplied in fp32 BEFORE the downcast.

    Two deliberate differences from core/rmsnorm.py (Llama/Qwen style):
      1. the learned scale is applied as (1 + weight), weight zero-initialized —
         loading a Gemma checkpoint into a plain `weight * x` norm "works" and
         is silently, catastrophically wrong;
      2. HF's comment in modeling_gemma2.py: "Llama does x.to(float16) * w
         whilst Gemma2 is (x * w).to(float16)" — the weight multiply happens in
         fp32, and only the result is cast back.
    """

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.type_as(x)


class Attention(nn.Module):
    """Eager-only causal self-attention with GQA, RoPE, and score soft-capping.

    Even-indexed layers additionally restrict keys to a sliding window; the
    model builds the appropriate additive mask per forward and hands it in.
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.num_heads // cfg.num_kv_heads
        self.layer_idx = layer_idx
        # NOT head_dim**-0.5: 2B has query_pre_attn_scalar == head_dim == 256,
        # but 27B does not — deriving from head_dim would pass here, fail there.
        self.scaling = cfg.query_pre_attn_scalar ** -0.5
        self.softcap = cfg.attn_logit_softcapping

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None, mask: Tensor | None
    ) -> Tensor:
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v)  # full history, post-RoPE keys

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        # HF's eager recipe, op for op (modeling_gemma2.py): scale, soft-cap the
        # scores BEFORE the mask add, mask, softmax in fp32, cast back, weigh.
        scores = q @ k.transpose(-2, -1) * self.scaling
        if self.softcap is not None:
            scores = torch.tanh(scores / self.softcap) * self.softcap
        if mask is not None:
            scores = scores + mask
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = probs @ v

        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    """GeGLU feed-forward: down(gelu_tanh(gate(x)) * up(x)). All three bias-free.

    The activation is HF's "gelu_pytorch_tanh" — exactly
    F.gelu(x, approximate="tanh"), NOT the erf-based default gelu.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class DecoderBlock(nn.Module):
    """Gemma-2 sandwich block: each sub-layer is norm-in AND norm-out.

        x = x + post_attention_layernorm(attn(input_layernorm(x)))
        x = x + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(x)))

    Note post_attention_layernorm normalizes the ATTENTION OUTPUT before the
    residual add — in Qwen/Llama the same tensor name sits pre-MLP instead.
    Even-indexed layers use the 4096 sliding window, odd are global (HF:
    `self.is_sliding = not bool(layer_idx % 2)`).
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.sliding = layer_idx % 2 == 0
        self.input_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.pre_feedforward_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_feedforward_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None, mask: Tensor | None
    ) -> Tensor:
        x = x + self.post_attention_layernorm(self.attn(self.input_layernorm(x), cos, sin, cache, mask))
        x = x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))
        return x


class Gemma2(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderBlock(cfg, i) for i in range(cfg.num_layers))
        self.norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        # Plain attribute, NOT a registered buffer — must stay fp32 (see qwen25).
        self.inv_freq = compute_inv_freq(cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)

    def _masks(self, T: int, S: int, dtype: torch.dtype, device) -> tuple[Tensor | None, Tensor | None]:
        """Additive (global, sliding) masks for queries at absolute positions
        S-T .. S-1 over keys 0 .. S-1. None means "nothing to mask" — a lone
        decode query may attend to all (global) / the last `window` (sliding)
        keys. Disallowed positions get finfo.min, like HF, whose fp32 softmax
        underflows them to exactly zero probability.
        """
        window = self.cfg.sliding_window
        if T == 1:
            if window is not None and S > window:
                j = torch.arange(S, device=device)
                sliding = torch.zeros(1, S, dtype=dtype, device=device)
                sliding = sliding.masked_fill(j <= (S - 1) - window, torch.finfo(dtype).min)
                return None, sliding
            return None, None

        i = torch.arange(S - T, S, device=device).unsqueeze(1)  # absolute query positions
        j = torch.arange(S, device=device).unsqueeze(0)
        min_val = torch.finfo(dtype).min
        causal = j > i
        global_mask = torch.zeros(T, S, dtype=dtype, device=device).masked_fill(causal, min_val)
        if window is None:
            return global_mask, global_mask
        sliding_mask = torch.zeros(T, S, dtype=dtype, device=device).masked_fill(
            causal | (j <= i - window), min_val
        )
        return global_mask, sliding_mask

    def forward(self, input_ids: Tensor, cache: KVCache | None = None) -> Tensor:
        """input_ids (B, T) -> logits (B, T, vocab).

        With a cache: first call is the prefill (cache empty, T = prompt length),
        every later call decodes exactly one token (T = 1).
        """
        B, T = input_ids.shape
        past = cache.seq_len if cache is not None else 0
        if past > 0 and T > 1:
            # A real raise, not an assert — mask construction assumes T == 1
            # continuations, and python -O would erase an assert (see qwen25).
            raise ValueError(
                "multi-token continuation of a non-empty cache is not supported — "
                "prefill once, then decode one token at a time"
            )

        h = self.embed_tokens(input_ids)
        if self.cfg.scale_embeddings:
            # HF materializes sqrt(hidden) as a tensor in the activations' dtype
            # (a fp16 rounding quirk upstream; exact in fp32 — copied verbatim).
            normalizer = torch.tensor(self.cfg.hidden_size ** 0.5, dtype=h.dtype)
            h = h * normalizer

        if self.inv_freq.device != h.device:
            self.inv_freq = self.inv_freq.to(h.device)
        positions = torch.arange(past, past + T, device=h.device)
        cos, sin = compute_cos_sin(self.inv_freq, positions, h.dtype)

        global_mask, sliding_mask = self._masks(T, past + T, h.dtype, h.device)
        for layer in self.layers:
            h = layer(h, cos, sin, cache, sliding_mask if layer.sliding else global_mask)
        h = self.norm(h)

        logits = F.linear(h, self.embed_tokens.weight)  # tied LM head
        if self.cfg.final_logit_softcapping is not None:
            cap = self.cfg.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        return logits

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
        # Deliberately eager-only: the attention soft-cap sits between q@kᵀ and
        # the softmax, which F.scaled_dot_product_attention cannot express.
        if impl != "eager":
            raise ValueError(
                f"Gemma-2 is eager-only (score soft-capping is SDPA-incompatible), got {impl!r}"
            )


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
        model = Gemma2(GEMMA2_2B)
    print(f"{GEMMA2_2B.name} parameter breakdown\n")
    print(param_breakdown(model))
