"""Mistral-7B-v0.1, from scratch, in one readable file.

Verified logit-for-logit against HF transformers (see verify.py — for this
model the run happens on a rented high-RAM box: 28 GB of fp32 weights, see
scripts/remote_verify.md). No transformers imports here.

Architecture (a Llama-shaped pre-norm decoder with two twists):

    input_ids (B, T)
        │
    embed_tokens ──────────────────────────── 32000 × 4096 (NOT tied — twist 1)
        │
    ┌── 32 × DecoderBlock ─────────────────────────────────────────────┐
    │   x = x + Attention(RMSNorm(x))     ← 4096-token sliding window  │
    │   x = x + SwiGLU-MLP(RMSNorm(x))      on EVERY layer (twist 2)   │
    └───────────────────────────────────────────────────────────────────┘
        │
    RMSNorm ("model.norm")
        │
    logits = lm_head(h)                   ← separate weight, ships in the ckpt

What makes Mistral-7B-v0.1 *itself*, vs. the Qwen/Llama cousins:
  - sliding-window attention, window 4096, on every layer: key j is visible to
    query i iff  i - 4096 < j <= i. (Gemma-2 alternates windowed/global layers;
    Mistral windows them all. v0.2+ dropped the window entirely.)
  - untied LM head: lm_head.weight is a real tensor in the checkpoint, and
    weights.map_hf_name maps it through instead of skipping it (tied=False).
  - GQA 32 query : 8 KV heads, head_dim 128, no attention bias anywhere,
    rms_norm_eps 1e-5 (not 1e-6!), rope_theta 10000, vocab 32000, BOS 1
    prepended by the tokenizer's own post-processor.

Parity notes (fp32, CPU, vs transformers 4.46.2):
  - Below the window (all five standard prompts) HF's sdpa path drops the mask
    entirely (`_ignore_causal_mask_sdpa`: key_value_length < sliding_window)
    and calls SDPA with attn_mask=None, is_causal=(T>1) — exactly the
    byte-identical fast path qwen25/llama3 use, so this file keeps it.
  - Past the window HF builds an additive fp32 mask filled with finfo.min for
    j > i (future) and j <= i - window (expired) and hands it to SDPA; the
    DynamicCache keeps every key and the MASK alone enforces the window. Our
    KVCache does the same: nothing is evicted, _mask() bands the scores.
  - The five standard prompts never reach 4096 tokens, so verify.py appends a
    sixth, Mistral-only probe (SWA_PROBE_PROMPT below, >5000 words) that drives
    prefill AND decode beyond the window; tests/test_mistral7b.py proves the
    same two regimes against HF at tiny scale with window 16.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from config import ModelConfig
from core.kv_cache import KVCache
from core.rmsnorm import RMSNorm
from core.rope import apply_rope, compute_cos_sin, compute_inv_freq

MISTRAL_7B = ModelConfig(
    name="Mistral-7B-v0.1",
    hf_repo="mistralai/Mistral-7B-v0.1",
    vocab_size=32000,
    hidden_size=4096,
    intermediate_size=14336,
    num_layers=32,
    num_heads=32,
    num_kv_heads=8,
    head_dim=128,
    max_seq_len=32768,
    rms_norm_eps=1e-5,
    rope_theta=10000.0,
    eos_token_id=2,               # </s>
    rope_scaling=None,
    attention_bias=False,
    tie_word_embeddings=False,    # lm_head.weight is its own tensor
    sliding_window=4096,          # every layer
)

# The sixth, Mistral-only parity prompt: deterministic filler long enough
# (>5000 words, each at least one BPE token) that prefill and the greedy
# continuation both run beyond the 4096-token window — without it the sliding
# window would never engage and its mask would be dead, unverified code.
SWA_PROBE_PROMPT = " ".join(
    f"Step {i}: the quick brown fox jumps over the lazy dog." for i in range(500)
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


class Attention(nn.Module):
    """Causal self-attention with GQA, RoPE, and a sliding window on every layer.

    The model builds one additive window mask per forward (None whenever the
    window cannot bite) and hands it to every layer — Mistral has no per-layer
    alternation to decide here.
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.num_heads // cfg.num_kv_heads
        self.layer_idx = layer_idx
        self.attn_impl = "sdpa"  # "sdpa" (HF-identical) or "eager" (explicit math)

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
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

        if self.attn_impl == "sdpa":
            if mask is None:
                # Below the window HF's sdpa path drops the mask too — this is
                # the byte-identical fast path shared with qwen25/llama3.
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=0.0, is_causal=(T > 1)
                )
            else:
                # Past the window: additive fp32 mask (causal + expired keys),
                # exactly what HF hands its SDPA call there.
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
                )
        else:
            out = self._eager_attention(q, k, v, mask)

        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out)

    def _eager_attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
        """The same computation with the math written out (HF's eager recipe)."""
        T, S = q.shape[-2], k.shape[-2]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask
        elif T > 1:
            causal = torch.full((T, S), torch.finfo(q.dtype).min, device=q.device, dtype=q.dtype)
            scores = scores + torch.triu(causal, diagonal=S - T + 1)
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

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None, mask: Tensor | None
    ) -> Tensor:
        x = x + self.attn(self.input_layernorm(x), cos, sin, cache, mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Mistral7B(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderBlock(cfg, i) for i in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)  # untied
        # Plain attribute, NOT a registered buffer — must stay fp32 (see qwen25).
        self.inv_freq = compute_inv_freq(cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)

    def _mask(self, T: int, S: int, dtype: torch.dtype, device) -> Tensor | None:
        """Additive sliding-window mask for queries at absolute positions
        S-T .. S-1 over keys 0 .. S-1, or None whenever the window cannot bite
        (then the fast SDPA path stays byte-identical to HF's). Disallowed
        positions get finfo.min, like HF — fp32 softmax underflows them to
        exactly zero probability.
        """
        window = self.cfg.sliding_window
        if window is None or S <= window:
            return None
        min_val = torch.finfo(dtype).min
        j = torch.arange(S, device=device)
        if T == 1:
            i = S - 1  # a lone decode query: only the last `window` keys visible
            return torch.zeros(1, S, dtype=dtype, device=device).masked_fill(
                j <= i - window, min_val
            )
        i = torch.arange(S - T, S, device=device).unsqueeze(1)
        return torch.zeros(T, S, dtype=dtype, device=device).masked_fill(
            (j > i) | (j <= i - window), min_val
        )

    def forward(self, input_ids: Tensor, cache: KVCache | None = None) -> Tensor:
        """input_ids (B, T) -> logits (B, T, vocab).

        With a cache: first call is the prefill (cache empty, T = prompt length),
        every later call decodes exactly one token (T = 1).
        """
        B, T = input_ids.shape
        past = cache.seq_len if cache is not None else 0
        if past > 0 and T > 1:
            # A real raise, not an assert (see qwen25 for why).
            raise ValueError(
                "multi-token continuation of a non-empty cache is not supported — "
                "prefill once, then decode one token at a time"
            )

        h = self.embed_tokens(input_ids)

        if self.inv_freq.device != h.device:
            self.inv_freq = self.inv_freq.to(h.device)
        positions = torch.arange(past, past + T, device=h.device)
        cos, sin = compute_cos_sin(self.inv_freq, positions, h.dtype)

        mask = self._mask(T, past + T, h.dtype, h.device)
        for layer in self.layers:
            h = layer(h, cos, sin, cache, mask)
        h = self.norm(h)

        return self.lm_head(h)  # untied: its own weight, straight from the checkpoint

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
    buckets = {"embeddings": 0, "lm_head (untied)": 0, "attention": 0, "mlp": 0, "norms": 0}
    for name, p in model.named_parameters():
        if "embed_tokens" in name:
            buckets["embeddings"] += p.numel()
        elif "lm_head" in name:
            buckets["lm_head (untied)"] += p.numel()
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
        model = Mistral7B(MISTRAL_7B)
    print(f"{MISTRAL_7B.name} parameter breakdown\n")
    print(param_breakdown(model))
