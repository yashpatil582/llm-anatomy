# llm-anatomy

From-scratch PyTorch reimplementations of LLM architectures — each model one readable
file — that load the **official HF safetensors** and match **HF transformers' logits
token-for-token**. No `transformers` code anywhere in the model path; the library is
used only as the reference implementation inside the parity harness.

## Parity

<!-- PARITY_TABLE -->

Regenerate with:

```bash
python verify.py --model all --out docs/parity.md
```

fp32, CPU, 5 fixed prompts (factual / code / CJK / numeric / long paragraph): full
prompt-prefill logits compared position-by-position, then 50 teacher-forced greedy
steps per prompt through **our KV-cache decode path**. Pass = max abs logit diff
< 1e-3 **and** 250/250 top-1 agreement. The Qwen result is not "close" — it is
**bit-identical** to transformers, because our attention makes the byte-identical
`F.scaled_dot_product_attention` call HF's sdpa path makes.

## Quickstart (zero tokens needed)

Qwen2.5-0.5B is ungated — this works immediately:

```bash
pip install -e .                 # torch, safetensors, huggingface_hub, tokenizers
python generate.py --model qwen25 --prompt "The capital of France is" --max-new-tokens 40
python generate.py --model qwen25 --prompt "Once upon a time" --temperature 0.8 --top-p 0.9 --seed 42

pip install -e ".[verify]"       # + transformers (reference for the parity harness)
python verify.py --model qwen25
```

`generate.py` runs greedy (default) or top-p sampling with a preallocated KV cache,
on CPU (fp32) or Apple Silicon MPS (fp16), streaming tokens as they decode.

## Enabling Llama-3.2-1B

The official repo is gated:

1. Accept the license at <https://huggingface.co/meta-llama/Llama-3.2-1B>
2. Create a READ token at <https://huggingface.co/settings/tokens>
3. `export HF_TOKEN=hf_...`

Then `python verify.py --model llama3` / `python generate.py --model llama3 --prompt ...`.
Without a token, verify prints these instructions and skips Llama gracefully (Qwen
still verifies; exit code stays 0). For development only, `--allow-mirror` verifies
against a tensor-identical community re-upload — those results are console-only and
are never written to the published parity table.

## Anatomy: Qwen2.5-0.5B vs Llama-3.2-1B

The two model files are deliberately ~85% identical — the diff **is** the lesson:

| | Qwen2.5-0.5B | Llama-3.2-1B |
|---|---|---|
| layers / hidden / SwiGLU intermediate | 24 / 896 / 4864 | 16 / 2048 / 8192 |
| GQA (query : KV heads, head_dim) | 14 : 2 (×7 sharing), 64 | 32 : 8 (×4 sharing), 64 |
| attention bias | **yes** — on q/k/v only, never o | none |
| rope_theta | 1,000,000 | 500,000 |
| RoPE scaling | none | **llama3 banded scaling** (factor 32, low 1.0, high 4.0, original ctx 8192) — parity fails without it |
| rms_norm_eps | 1e-6 | 1e-5 |
| vocab | 151,936 | 128,256 |
| BOS on encode | none | prepends 128000 |
| tied embeddings | yes | yes |
| max context | 32,768 | 131,072 |
| gating | none | license-gated |

## Where the parameters live

`python -m models.qwen25` / `python -m models.llama3` print these:

**Qwen2.5-0.5B — 494,032,768 params**

| Component | Params | Share |
|---|---:|---:|
| embeddings (tied w/ LM head) | 136,134,656 | 27.6% |
| attention | 44,067,840 | 8.9% |
| mlp | 313,786,368 | 63.5% |
| norms | 43,904 | 0.0% |

**Llama-3.2-1B — 1,235,814,400 params**

| Component | Params | Share |
|---|---:|---:|
| embeddings (tied w/ LM head) | 262,668,288 | 21.3% |
| attention | 167,772,160 | 13.6% |
| mlp | 805,306,368 | 65.2% |
| norms | 67,584 | 0.0% |

Over a quarter of the 0.5B model is its embedding table (151936 × 896, spent twice —
input lookup and tied LM head); at 1B the MLPs dominate. Attention proper is the
smallest compute-bearing slice in both — GQA (2 and 8 KV heads) keeps it that way.

## Repo map

```
config.py            frozen ModelConfig / RopeScaling dataclasses
core/rmsnorm.py      RMSNorm with HF's exact op order (fp32 inside, downcast before weight)
core/rope.py         rotate_half RoPE + the llama3 banded frequency scaling
core/kv_cache.py     preallocated whole-model KV cache (prefill + one-token decode)
core/sampling.py     greedy and top-p, pure functions
models/qwen25.py     Qwen2.5-0.5B — the whole model, one file
models/llama3.py     Llama-3.2-1B — same skeleton, different anatomy
tokenizer.py         tokenizers-lib wrapper (tokenizer.json post-processor = BOS parity)
weights.py           registry · snapshot download · HF→ours name map · strict loading
verify.py            the parity harness (this table's source of truth)
generate.py          CLI generation, CPU/MPS, streaming
tests/               rope/rmsnorm/kv-cache/sampling unit tests (no downloads, <10 s)
```

## How verification works

Two passes per model, never both models in RAM at once (the harness was built to
run on an 8 GB machine — a 1B fp32 model is ~5 GB):

1. **Reference pass** — HF `AutoModelForCausalLM` (fp32, CPU, stock config): record
   full prefill logits plus 50 greedy steps per prompt (each step's logits + argmax),
   teacher-forcing HF's own tokens. Free the model.
2. **Our pass** — same token ids through our model's prefill + KV-cache decode,
   teacher-forced with the recorded reference tokens so a single divergence can't
   cascade. Accumulate max/mean abs diff over every compared logit row and count
   top-1 agreement.

Tokenization can't confound the comparison: both sides consume identical ids from
our tokenizer wrapper, which is asserted equal to `AutoTokenizer` per prompt.

## Roadmap

One new architecture = one new file in `models/` + one `REGISTRY` entry + (only when
actually needed) a defaulted `ModelConfig` field. Planned: Mistral (sliding window),
Gemma (logit softcap, head_dim ≠ hidden/heads), Phi (partial rotary), GPT-2 (learned
positions, LayerNorm), Mixtral (MoE), and friends.
