"""models/mistral7b.py vs HF transformers, at tiny scale — no weights downloaded.

Mistral-7B is deliberately NOT verified on this machine (28 GB of fp32 does not
fit in 8 GB of RAM or on this disk — see scripts/remote_verify.md), so these
tests carry the local burden of proof: a tiny config with a sliding window
small enough to actually engage lets us prove the banded mask, the untied LM
head, and the cache path against HF directly before renting a remote box.
The real 7B run only adds real weights to already-proven code.
"""

import pytest
import torch
from torch.testing import assert_close

from config import ModelConfig
from models.mistral7b import MISTRAL_7B, SWA_PROBE_PROMPT, Mistral7B

# ~1/8 scale, but with the REAL head_dim and GQA ratio (4 query : 1 KV), and a
# window of 16 so that a 28-token sequence exercises banded prefill AND
# beyond-window decode — the two regimes the real 4096 window never reaches
# with the five standard parity prompts.
TINY = ModelConfig(
    name="tiny-mistral",
    hf_repo="",
    vocab_size=199,
    hidden_size=512,
    intermediate_size=1792,
    num_layers=4,
    num_heads=4,
    num_kv_heads=1,
    head_dim=128,
    max_seq_len=128,
    rms_norm_eps=1e-5,
    rope_theta=10000.0,
    eos_token_id=0,
    tie_word_embeddings=False,
    sliding_window=16,
)


def make_model() -> Mistral7B:
    torch.manual_seed(0)
    return Mistral7B(TINY).eval()


def test_config_matches_checkpoint_facts():
    """Pin the mistralai/Mistral-7B-v0.1 config.json facts."""
    cfg = MISTRAL_7B
    assert (cfg.hidden_size, cfg.num_layers) == (4096, 32)
    assert (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim) == (32, 8, 128)
    assert cfg.intermediate_size == 14336
    assert cfg.vocab_size == 32000
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.rope_theta == 10000.0
    assert cfg.sliding_window == 4096
    assert cfg.max_seq_len == 32768
    assert not cfg.tie_word_embeddings      # separate lm_head.weight ships
    assert not cfg.attention_bias
    assert cfg.attn_logit_softcapping is None and cfg.query_pre_attn_scalar is None


def test_swa_probe_prompt_is_long_and_deterministic():
    """The 6th verify prompt exists to push past the 4096 window: every word is
    at least one token, so >5000 words guarantees >4500 tokens for any BPE."""
    assert SWA_PROBE_PROMPT == SWA_PROBE_PROMPT  # same object each import
    assert len(SWA_PROBE_PROMPT.split()) > 5000
    from weights import REGISTRY

    assert REGISTRY["mistral7b"].extra_prompts == (SWA_PROBE_PROMPT,)
    assert REGISTRY["mistral7b"].min_ram_gb >= 40.0  # structurally never local


def test_untied_lm_head_mapping():
    from weights import map_hf_name

    assert map_hf_name("lm_head.weight", tied=False) == "lm_head.weight"
    assert map_hf_name("lm_head.weight", tied=True) is None
    assert map_hf_name("lm_head.weight") is None  # default stays tied


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
def test_cached_decode_matches_full_forward_beyond_window(attn_impl):
    """Prefill 20 (> window 16) + decode to 28: the banded prefill mask and the
    beyond-window decode mask must reproduce the whole-sequence forward."""
    model = make_model()
    model.set_attn_impl(attn_impl)
    torch.manual_seed(1)
    ids = torch.randint(0, TINY.vocab_size, (1, 28))

    with torch.no_grad():
        full = model(ids)
        chunks = [model(ids[:, :20], cache := model.new_cache(32))]
        for t in range(20, ids.shape[1]):
            chunks.append(model(ids[:, t : t + 1], cache))
        cached = torch.cat(chunks, dim=1)

    assert full.shape == cached.shape == (1, 28, TINY.vocab_size)
    assert_close(cached, full, rtol=1e-5, atol=1e-5)


def _tiny_hf_model():
    transformers = pytest.importorskip("transformers")
    hf_cfg = transformers.MistralConfig(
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
        tie_word_embeddings=False,
        attention_dropout=0.0,
    )
    torch.manual_seed(7)
    return transformers.MistralForCausalLM(hf_cfg).eval()


def _our_model_from(hf) -> Mistral7B:
    import weights

    mapped = {
        ours: t for name, t in hf.state_dict().items()
        if (ours := weights.map_hf_name(name, tied=False)) is not None
    }
    model = Mistral7B(TINY).eval()
    model.load_state_dict(mapped, strict=True)  # strict: lm_head.weight must land
    return model


def test_cross_parity_vs_hf_beyond_sliding_window():
    """28 tokens > window 16: HF builds its real banded min-fill mask; ours must
    match through the same random weights (untied head included)."""
    hf = _tiny_hf_model()
    model = _our_model_from(hf)

    torch.manual_seed(11)
    ids = torch.randint(0, TINY.vocab_size, (1, 28))
    with torch.no_grad():
        ref = hf(ids, use_cache=False).logits
        ours = model(ids)

    assert_close(ours, ref, rtol=1e-5, atol=1e-5)


def test_cross_parity_short_prompt():
    """8 tokens < window 16: HF's sdpa drops the mask entirely (is_causal=True)
    — the regime of the five standard prompts, where our fast path must be
    the byte-identical SDPA call."""
    hf = _tiny_hf_model()
    model = _our_model_from(hf)

    torch.manual_seed(13)
    ids = torch.randint(0, TINY.vocab_size, (1, 8))
    with torch.no_grad():
        ref = hf(ids, use_cache=False).logits
        ours = model(ids)

    assert_close(ours, ref, rtol=1e-5, atol=1e-5)


def test_pending_row_renders_in_published_table():
    """A model awaiting remote verification appears honestly in docs/parity.md
    — no numbers, clearly marked, never silently dropped."""
    import verify

    row = verify.Row(
        name="Mistral-7B-v0.1",
        official_repo="mistralai/Mistral-7B-v0.1",
        source_repo=None,
        official=False,
        status="PENDING",
    )
    text = verify.published_table([row], "4.46.2")
    assert "| Mistral-7B-v0.1 | mistralai/Mistral-7B-v0.1 | — | — | — | PENDING (remote verification) |" in text
    assert "SKIPPED" not in text
    assert "PENDING (remote verification)" in verify.console_table([row])
