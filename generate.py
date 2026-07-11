"""Generate text with the from-scratch models, streaming token by token.

    python generate.py --model qwen25 --prompt "The capital of France is"

Runs the same KV-cache decode path that verify.py checks for parity, on CPU
(fp32 by default) or Apple-silicon MPS (fp16 by default), using only the
runtime dependencies — transformers is never imported. temperature 0 (the
default) is greedy decoding; anything above it samples with nucleus (top-p)
filtering, reproducibly across devices because the sampling math runs on a
seeded CPU generator (see core/sampling.py).

Streaming subtlety: BPE tokens are byte sequences, so a token boundary can land
in the middle of a multi-byte UTF-8 character (any CJK output triggers this).
Decoding each new token in isolation would print replacement characters, so we
re-decode the WHOLE generated id list every step and print only the newly
stable suffix, holding back a trailing U+FFFD run until later bytes resolve it.

stdout carries exactly the prompt echo plus the generated text; everything else
(the tok/s footer, load messages) goes to stderr, so output can be piped clean.
"""

import argparse
import sys
import time


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate text with an llm-anatomy model.")
    parser.add_argument("--model", required=True, help="model key in weights.REGISTRY, e.g. qwen25")
    parser.add_argument("--prompt", required=True, help="prompt text; the model continues it")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy decoding (default)")
    parser.add_argument("--top-p", type=float, default=1.0,
                        help="nucleus sampling mass, used when temperature > 0")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto",
                        help="auto = mps if available, else cpu")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto",
                        help="auto = float32 on cpu, float16 on mps")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed (ignored when greedy)")
    return parser


def stable_len(text: str) -> int:
    """Length of the printable prefix of a streamed decode: everything up to a
    trailing run of U+FFFD, which marks an incomplete UTF-8 sequence that is
    still waiting for the next token's bytes.
    """
    n = len(text)
    while n > 0 and text[n - 1] == "�":
        n -= 1
    return n


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")

    # The heavy imports sit below argument parsing so that `--help` and
    # argument errors never wait on torch.
    import torch

    import weights
    from core.sampling import greedy, sample_top_p

    if args.model not in weights.REGISTRY:
        parser.error(f"unknown model {args.model!r} — available: {', '.join(sorted(weights.REGISTRY))}")

    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.dtype == "auto":
        dtype = torch.float16 if device == "mps" else torch.float32
    else:
        dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    dtype_name = str(dtype).removeprefix("torch.")

    try:
        model, tokenizer, source_repo = weights.load_model(args.model, device=device, dtype=dtype)
    except weights.GatedModelUnavailable:
        # The loader already printed instructions for getting access.
        return 2

    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        print("error: the prompt encoded to zero tokens; nothing to prefill", file=sys.stderr)
        return 1
    eos_token_id = weights.REGISTRY[args.model].config.eos_token_id
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    cache = model.new_cache(
        max_seq_len=len(prompt_ids) + args.max_new_tokens, device=device, dtype=dtype
    )
    generator = torch.Generator().manual_seed(args.seed)  # CPU generator, per core/sampling.py

    # Echo the prompt once so the streamed continuation reads as one piece of text.
    print(args.prompt, end="", flush=True)

    generated: list[int] = []
    full_text = ""
    printed = 0
    start = time.perf_counter()
    with torch.inference_mode():
        # Prefill the whole prompt in one forward; afterwards every forward
        # decodes exactly one token (the contract the KV cache is built around).
        logits = model(input_ids, cache)
        for remaining in range(args.max_new_tokens, 0, -1):
            last = logits[:, -1, :]
            if args.temperature > 0.0:
                next_id = sample_top_p(last, temperature=args.temperature, top_p=args.top_p,
                                       generator=generator)
            else:
                next_id = greedy(last)
            token = int(next_id[0])
            if token == eos_token_id:
                break
            generated.append(token)

            full_text = tokenizer.decode(generated)
            stable = stable_len(full_text)
            if stable > printed:
                print(full_text[printed:stable], end="", flush=True)
                printed = stable

            # The final sampled token needs no forward pass of its own.
            if remaining > 1:
                logits = model(next_id.view(1, 1), cache)
    elapsed = time.perf_counter() - start

    # Anything still held back is final now — no more bytes are coming.
    if printed < len(full_text):
        print(full_text[printed:], end="", flush=True)

    rate = len(generated) / elapsed if elapsed > 0 else 0.0
    print(file=sys.stderr)  # ends the streamed line without touching stdout
    print(
        f"{len(generated)} tokens · {elapsed:.2f}s · {rate:.1f} tok/s · "
        f"{source_repo} · device={device} · dtype={dtype_name}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
