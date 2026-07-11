"""Two-pass logit-parity harness: proof that our reimplementations match HF transformers.

This is the repo's central claim, made falsifiable. For every model we demand,
in fp32 on CPU (these are the official numbers, so there is no device flag):

  1. max |ours - reference| < 1e-3 over the full prompt prefill logits AND every
     step of a greedy continuation (default 50 steps), on 5 fixed prompts;
  2. greedy top-1 agreement on every continuation step (5 x steps in total).

Why two passes? This machine has 8 GB of RAM and Llama-3.2-1B in fp32 is ~5 GB
per copy, so the HF reference and our model are never resident at the same time:

  pass A: load transformers' AutoModelForCausalLM (default sdpa attention — the
          exact code path our models replicate), record the prefill logits plus
          each greedy step's logits and argmax token, then free it.
  pass B: load our model and replay the same prompts through OUR KV-cache decode
          path — the same code generate.py runs, so parity doubles as an
          end-to-end cache test. Continuation steps are teacher-forced with the
          RECORDED reference tokens, so a single argmax divergence cannot
          cascade into unfair failures downstream.

Both sides consume ids from our tokenizer wrapper, sanity-asserted against
AutoTokenizer first — a tokenization discrepancy can therefore never masquerade
as a model bug.

Gated weights (meta-llama): with no credentials the row is SKIPPED and the exit
code stays 0. --allow-mirror retries against the tensor-identical community
mirror for development only; mirror numbers appear on the console clearly
labeled, but are NEVER written to --out. The published table (docs/parity.md)
only ever shows results from official weights — enforced in code via each row's
`official` flag, not by convention.

Usage:
    python verify.py                                  # all models, 50 steps
    python verify.py --model qwen25 --out docs/parity.md
"""

from __future__ import annotations

import argparse
import gc
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

# The five fixed parity prompts — short factual, code, CJK/multilingual, numeric
# sequence, and long prose. Frozen: the README table is only comparable across
# commits because these never change.
PROMPTS = [
    "The capital of France is",
    "def is_prime(n: int) -> bool:\n",
    "中文和English混合的句子可以很好地测试分词器。请继续写：",
    "1, 1, 2, 3, 5, 8, 13, 21,",
    "The history of computing began long before electronics. Charles Babbage "
    "designed the Analytical Engine in the 1830s, and Ada Lovelace wrote what "
    "is often considered the first program. A century later, wartime "
    "codebreaking at Bletchley Park accelerated electronic computation, and",
]

# fp32-on-CPU budget: honest sdpa reduction-order noise sits orders of magnitude
# below this, while any real architecture bug blows straight past it.
PASS_MAX_ABS = 1e-3


@dataclass
class PromptRecord:
    """Everything pass A records for one prompt, consumed by pass B."""

    input_ids: list[int]     # from OUR tokenizer, asserted == AutoTokenizer's
    prefill_logits: Tensor   # (T, vocab) — reference logits at every prompt position
    step_logits: Tensor      # (steps, vocab) — reference logits at each greedy step
    tokens: Tensor           # (steps,) int64 — the reference's own argmax tokens


@dataclass
class Row:
    """One result row; `official` gates what may reach the published table."""

    name: str
    official_repo: str
    source_repo: str | None  # None when the run was skipped entirely
    official: bool           # True iff the weights actually came from official_repo
    status: str              # "PASS" | "FAIL" | "SKIPPED"
    max_abs: float = float("nan")
    mean_abs: float = float("nan")
    agree: int = 0
    agree_total: int = 0


def progress(msg: str) -> None:
    """Liveness for the long fp32 CPU run — stderr, so stdout stays a clean table."""
    print(msg, file=sys.stderr, flush=True)


def _import_transformers():
    """transformers is a [verify]-only extra: the model code itself never needs it."""
    try:
        import transformers
    except ImportError:
        raise SystemExit(
            "verify.py compares against HF transformers, which is not installed.\n"
            'Install the verify extra:  pip install -e ".[verify]"'
        ) from None
    return transformers


def reference_pass(source_repo: str, prompt_ids: list[list[int]], steps: int) -> list[PromptRecord]:
    """Pass A: run HF transformers and record everything pass B will compare against."""
    transformers = _import_transformers()

    # Tokenizer gate first: our ids must equal AutoTokenizer's (default
    # add_special_tokens, which covers Llama's prepended BOS). The same ids then
    # drive both models, so tokenization can never masquerade as a model bug.
    hf_tokenizer = transformers.AutoTokenizer.from_pretrained(source_repo)
    for prompt, ids in zip(PROMPTS, prompt_ids):
        hf_ids = hf_tokenizer.encode(prompt)
        if ids != hf_ids:  # a real raise, not an assert: the gate must survive python -O
            raise RuntimeError(
                f"tokenizer mismatch on {prompt!r}:\n"
                f"  ours:          {ids}\n"
                f"  AutoTokenizer: {hf_ids}"
            )

    progress(f"pass A: loading HF reference {source_repo} (fp32, CPU, default sdpa attention)")
    ref = transformers.AutoModelForCausalLM.from_pretrained(source_repo, torch_dtype=torch.float32)
    ref.eval()

    records: list[PromptRecord] = []
    with torch.inference_mode():
        for i, ids in enumerate(prompt_ids, start=1):
            progress(f"pass A · prompt {i}/{len(prompt_ids)}: prefill {len(ids)} tokens + {steps} greedy steps")
            out = ref(torch.tensor([ids], dtype=torch.long), use_cache=True)
            # .clone() detaches our recording from the model's output buffer.
            prefill_logits = out.logits[0].clone()

            step_logits = torch.empty(steps, prefill_logits.shape[-1])
            tokens = torch.empty(steps, dtype=torch.long)
            # Manual greedy continuation, teacher-forced with the reference's
            # OWN argmax, threading its cache through — never HF generate()
            # (Llama's generation_config would silently turn sampling on).
            last = prefill_logits[-1]
            for s in range(steps):
                step_logits[s] = last  # copies the logits out of the live output tensor
                tokens[s] = last.argmax()
                if (s + 1) % 10 == 0:
                    progress(f"pass A · prompt {i} · step {s + 1}/{steps}")
                if s + 1 < steps:
                    out = ref(tokens[s].view(1, 1), past_key_values=out.past_key_values, use_cache=True)
                    last = out.logits[0, -1]
            records.append(PromptRecord(ids, prefill_logits, step_logits, tokens))

    # Free the reference's gigabytes before pass B loads our model — the two
    # must never be resident at once on this 8 GB machine.
    del ref, out, last
    gc.collect()
    return records


def our_pass(
    model_key: str, source_repo: str, records: list[PromptRecord], steps: int
) -> tuple[float, float, int]:
    """Pass B: replay the recorded prompts through OUR model's KV-cache decode
    path (the same code generate.py runs, so parity doubles as a cache test).

    Returns (max_abs_diff, mean_abs_diff, top1_agreements) over the prefill
    logits plus every continuation step's logits.
    """
    import weights

    progress(f"pass B: loading our {model_key} from {source_repo} (fp32, CPU)")
    model, _, _ = weights.load_model(model_key, device="cpu", dtype=torch.float32, repo_override=source_repo)

    max_abs = 0.0
    abs_sum = 0.0  # accumulated in float64: fp32 would lose digits summing ~40M tiny diffs
    n_elems = 0
    agree = 0

    def accumulate(ours: Tensor, reference: Tensor) -> None:
        nonlocal max_abs, abs_sum, n_elems
        diff = (ours - reference).abs()
        max_abs = max(max_abs, diff.max().item())
        abs_sum += diff.double().sum().item()
        n_elems += diff.numel()

    with torch.inference_mode():
        for i, rec in enumerate(records, start=1):
            progress(f"pass B · prompt {i}/{len(records)}: prefill {len(rec.input_ids)} tokens + {steps} steps")
            cache = model.new_cache(max_seq_len=len(rec.input_ids) + steps + 1)
            logits = model(torch.tensor([rec.input_ids], dtype=torch.long), cache)
            accumulate(logits[0], rec.prefill_logits)

            last = logits[0, -1]
            for s in range(steps):
                if s > 0:
                    # Teacher-force the RECORDED reference token: one argmax
                    # divergence then cannot cascade into unfair failures later.
                    last = model(rec.tokens[s - 1].view(1, 1), cache)[0, -1]
                accumulate(last, rec.step_logits[s])
                agree += int(last.argmax() == rec.tokens[s])
                if (s + 1) % 10 == 0:
                    progress(f"pass B · prompt {i} · step {s + 1}/{steps}")

    del model
    gc.collect()
    return max_abs, abs_sum / n_elems, agree


def verify_model(model_key: str, spec: "weights.ArchSpec", steps: int, allow_mirror: bool) -> Row:
    """Run the full two-pass parity check for one model; returns its table row."""
    import weights

    cfg = spec.config
    progress(f"\n=== {cfg.name} · parity vs {cfg.hf_repo} · {len(PROMPTS)} prompts x {steps} steps ===")

    # Resolve the weight source and get our tokenizer WITHOUT building the model:
    # our model must not be materialized while the HF reference runs (8 GB RAM —
    # one ~5 GB fp32 model at a time), and building it here just to throw it away
    # would double the checkpoint I/O.
    try:
        snapshot_path, source_repo = weights.download(model_key)
    except weights.GatedModelUnavailable as err:
        progress(str(err))
        if not (allow_mirror and spec.mirror_repo):
            if spec.mirror_repo:
                progress(
                    f"hint: --allow-mirror verifies against {spec.mirror_repo} during development "
                    "(console only — never written to the published table)"
                )
            return Row(
                name=cfg.name, official_repo=cfg.hf_repo,
                source_repo=None, official=False, status="SKIPPED",
            )
        progress(f"--allow-mirror: retrying with {spec.mirror_repo} (dev only, NOT publishable)")
        snapshot_path, source_repo = weights.download(model_key, repo_override=spec.mirror_repo)
    tokenizer = weights.Tokenizer(snapshot_path)

    official = source_repo == cfg.hf_repo
    prompt_ids = [tokenizer.encode(p) for p in PROMPTS]

    records = reference_pass(source_repo, prompt_ids, steps)
    max_abs, mean_abs, agree = our_pass(model_key, source_repo, records, steps)

    agree_total = len(PROMPTS) * steps
    status = "PASS" if (max_abs < PASS_MAX_ABS and agree == agree_total) else "FAIL"
    progress(f"{cfg.name}: max {max_abs:.2e} · mean {mean_abs:.2e} · top-1 {agree}/{agree_total} → {status}")
    return Row(
        name=cfg.name,
        official_repo=cfg.hf_repo,
        source_repo=source_repo,
        official=official,
        status=status,
        max_abs=max_abs,
        mean_abs=mean_abs,
        agree=agree,
        agree_total=agree_total,
    )


_TABLE_HEADER = [
    "| Model | Weights | Max abs logit diff | Mean abs logit diff | Greedy top-1 | Status |",
    "|---|---|---:|---:|---:|---|",
]


def _format_row(row: Row) -> str:
    if row.status == "SKIPPED":
        return f"| {row.name} | {row.official_repo} | — | — | — | SKIPPED (gated) |"
    weights_cell = (
        row.source_repo
        if row.official
        else f"{row.source_repo} (mirror — dev only, NOT publishable)"
    )
    return (
        f"| {row.name} | {weights_cell} | {row.max_abs:.2e} | {row.mean_abs:.2e} "
        f"| {row.agree}/{row.agree_total} | {row.status} |"
    )


def console_table(rows: list[Row]) -> str:
    return "\n".join([*_TABLE_HEADER, *(_format_row(row) for row in rows)])


def published_table(rows: list[Row], transformers_version: str) -> str:
    """The publishable table: results appear ONLY for rows whose weights came
    from the official repo. A mirror-sourced run is written as SKIPPED (with a
    footnote if it passed) — enforced here through row.official, in code, so no
    calling convention can leak mirror numbers into docs/parity.md.
    """
    lines = [
        f"<!-- generated by `python verify.py` — torch {torch.__version__}, "
        f"transformers {transformers_version}, fp32 CPU -->",
        "",
        *_TABLE_HEADER,
    ]
    footnotes = []
    for row in rows:
        if row.official and row.status != "SKIPPED":
            lines.append(_format_row(row))
            continue
        lines.append(f"| {row.name} | {row.official_repo} | — | — | — | SKIPPED (gated) |")
        if not row.official and row.source_repo is not None and row.status == "PASS":
            footnotes.append(
                f"*{row.name} parity was additionally confirmed against the tensor-identical "
                f"{row.source_repo} mirror during development; the row above will be populated "
                f"only from official {row.official_repo.split('/')[0]} weights.*"
            )
    if footnotes:
        lines += ["", *footnotes]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify.py",
        description="Two-pass logit-parity harness: our models vs HF transformers "
        "(fp32, CPU — the official numbers).",
    )
    parser.add_argument(
        "--model",
        default="all",
        help="model key from weights.REGISTRY (e.g. qwen25, llama3), or 'all' (default)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="greedy continuation steps per prompt (default 50)",
    )
    parser.add_argument(
        "--out",
        metavar="FILE",
        default=None,
        help="also write the publishable table to FILE (e.g. docs/parity.md); "
        "mirror-sourced results are masked there",
    )
    parser.add_argument(
        "--allow-mirror",
        action="store_true",
        help="if official weights are gated and unavailable, verify against the "
        "community mirror (dev only — never written to --out)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be >= 1")

    import weights  # deferred so `--help` stays instant

    if args.model == "all":
        keys = list(weights.REGISTRY)
    elif args.model in weights.REGISTRY:
        keys = [args.model]
    else:
        parser.error(f"unknown model {args.model!r}; choose from: {', '.join(weights.REGISTRY)}, all")

    # Fail fast on the missing extra before any multi-gigabyte download starts.
    transformers = _import_transformers()

    rows = [verify_model(key, weights.REGISTRY[key], args.steps, args.allow_mirror) for key in keys]

    progress("")  # separates the progress stream from the table when both hit a terminal
    print(console_table(rows))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(published_table(rows, transformers.__version__), encoding="utf-8")
        progress(f"published table written to {out_path}")

    return 1 if any(row.status == "FAIL" for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
