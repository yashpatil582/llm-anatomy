"""models/gemma2.py vs HF transformers, at tiny scale — no weights downloaded.

Gemma-2 is the first eager-path model in this repo (logit soft-capping sits
between attention scores and softmax, which SDPA cannot express), and it stacks
five parity traps: (1+weight) RMSNorm, sqrt(hidden) embedding scaling, sandwich
norms, alternating local/global attention, and a query_pre_attn_scalar
attention scale that is NOT 1/sqrt(head_dim). The cross-parity test transfers
random HF weights into our model THROUGH weights.map_hf_name and demands the
logits match on a sequence longer than the sliding window, so every one of
those traps is exercised before the multi-hour real-weight verification run.
"""

import pytest
import torch
from torch.testing import assert_close

from config import ModelConfig
from models.gemma2 import GEMMA2_2B, Gemma2, GemmaRMSNorm

# query_pre_attn_scalar deliberately != head_dim: deriving the attention scale
# from head_dim would pass on gemma-2-2b (where both are 256) and silently
# break on 9B/27B — this tiny config catches that class of bug now.
TINY = ModelConfig(
    name="tiny-gemma2",
    hf_repo="",
    vocab_size=97,
    hidden_size=32,
    intermediate_size=64,
    num_layers=4,          # two sliding (0, 2) and two global (1, 3) layers
    num_heads=4,
    num_kv_heads=2,
    head_dim=8,
    max_seq_len=64,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    eos_token_id=0,
    sliding_window=8,      # small enough that tests actually engage it
    attn_logit_softcapping=50.0,
    final_logit_softcapping=30.0,
    query_pre_attn_scalar=16.0,
    scale_embeddings=True,
)


def make_model() -> Gemma2:
    torch.manual_seed(0)
    return Gemma2(TINY).eval()


def test_config_matches_checkpoint_facts():
    """The hardcoded GEMMA2_2B numbers ARE the documentation — pin the
    checkpoint facts here (fetched from google/gemma-2-2b config.json)."""
    cfg = GEMMA2_2B
    assert cfg.vocab_size == 256000  # NOT 256128
    assert (cfg.hidden_size, cfg.num_layers) == (2304, 26)
    assert (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim) == (8, 4, 256)
    assert cfg.num_heads * cfg.head_dim != cfg.hidden_size  # 2048 != 2304
    assert cfg.intermediate_size == 9216
    assert (cfg.attn_logit_softcapping, cfg.final_logit_softcapping) == (50.0, 30.0)
    assert cfg.query_pre_attn_scalar == 256.0
    assert cfg.sliding_window == 4096
    assert cfg.tie_word_embeddings and cfg.scale_embeddings
    assert not cfg.attention_bias


def test_gemma_rmsnorm_matches_hf_bitwise():
    transformers = pytest.importorskip("transformers")
    from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm

    torch.manual_seed(5)
    ours, theirs = GemmaRMSNorm(32, eps=1e-6), Gemma2RMSNorm(32, eps=1e-6)
    weight = torch.randn(32)  # non-unit AND non-zero: catches a missing (1+w)
    with torch.no_grad():
        ours.weight.copy_(weight)
        theirs.weight.copy_(weight)
    x = torch.randn(2, 7, 32)

    assert_close(ours(x), theirs(x), rtol=0, atol=0)


def test_cached_decode_matches_full_forward():
    """Prefill + one-token decode == whole-sequence forward, on a sequence long
    enough (12 > window 8) that the sliding layers actually mask history."""
    model = make_model()
    torch.manual_seed(1)
    ids = torch.randint(0, TINY.vocab_size, (1, 12))

    with torch.no_grad():
        full = model(ids)
        chunks = [model(ids[:, :6], cache := model.new_cache(16))]
        for t in range(6, ids.shape[1]):
            chunks.append(model(ids[:, t : t + 1], cache))
        cached = torch.cat(chunks, dim=1)

    assert full.shape == cached.shape == (1, 12, TINY.vocab_size)
    assert_close(cached, full, rtol=1e-5, atol=1e-5)


def test_sdpa_is_refused():
    with pytest.raises(ValueError):
        make_model().set_attn_impl("sdpa")


def _tiny_hf_model():
    transformers = pytest.importorskip("transformers")
    hf_cfg = transformers.Gemma2Config(
        vocab_size=TINY.vocab_size,
        hidden_size=TINY.hidden_size,
        intermediate_size=TINY.intermediate_size,
        num_hidden_layers=TINY.num_layers,
        num_attention_heads=TINY.num_heads,
        num_key_value_heads=TINY.num_kv_heads,
        head_dim=TINY.head_dim,
        max_position_embeddings=TINY.max_seq_len,
        rms_norm_eps=TINY.rms_norm_eps,
        rope_theta=TINY.rope_theta,
        sliding_window=TINY.sliding_window,
        attn_logit_softcapping=TINY.attn_logit_softcapping,
        final_logit_softcapping=TINY.final_logit_softcapping,
        query_pre_attn_scalar=TINY.query_pre_attn_scalar,
        hidden_activation="gelu_pytorch_tanh",
        attention_bias=False,
        attention_dropout=0.0,
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    torch.manual_seed(7)
    return transformers.Gemma2ForCausalLM(hf_cfg).eval()


def test_cross_parity_vs_hf_beyond_sliding_window():
    """Random HF Gemma2 weights, transferred through weights.map_hf_name, must
    reproduce HF's eager logits on a 21-token sequence (rows past the window
    exercise the sliding/global alternation; softcaps and scaling are live)."""
    import weights

    hf = _tiny_hf_model()
    mapped = {}
    for hf_name, tensor in hf.state_dict().items():
        ours = weights.map_hf_name(hf_name)
        if ours is not None:
            mapped[ours] = tensor
    model = Gemma2(TINY).eval()
    model.load_state_dict(mapped, strict=True)

    torch.manual_seed(11)
    ids = torch.randint(0, TINY.vocab_size, (1, 21))
    with torch.no_grad():
        ref = hf(ids, use_cache=False).logits
        ours_logits = model(ids)

    assert_close(ours_logits, ref, rtol=1e-5, atol=1e-5)


def test_cross_parity_short_prompt():
    """Same transfer, sequence shorter than the window — the everyday regime of
    the real parity prompts, where the sliding mask must be a perfect no-op."""
    import weights

    hf = _tiny_hf_model()
    mapped = {
        ours: t for name, t in hf.state_dict().items()
        if (ours := weights.map_hf_name(name)) is not None
    }
    model = Gemma2(TINY).eval()
    model.load_state_dict(mapped, strict=True)

    torch.manual_seed(13)
    ids = torch.randint(0, TINY.vocab_size, (1, 5))
    with torch.no_grad():
        ref = hf(ids, use_cache=False).logits
        ours_logits = model(ids)

    assert_close(ours_logits, ref, rtol=1e-5, atol=1e-5)
