# Verifying Mistral-7B-v0.1 on a rented box

Mistral-7B is implemented and unit-proven in this repo (`models/mistral7b.py`,
`tests/test_mistral7b.py` — tiny-scale cross-parity against HF including the
sliding-window regimes), but the real-weight parity run needs ~28 GB of fp32
weights per pass. The 8 GB development machine structurally refuses it
(`ArchSpec.min_ram_gb` → the row reads `PENDING (remote verification)` and
nothing is downloaded). This runbook finishes the job on a rented machine.

## What you need

| Requirement | Why |
|---|---|
| Linux, ≥ 48 GB RAM | pass A holds the ~28 GB fp32 HF reference (or mmaps it; low-mem mode auto-engages when fp32 > 40 % of RAM) |
| ≥ 60 GB free disk (80 recommended) | 14 GB bf16 download + ~28 GB fp32 on-disk shards if low-mem engages |
| ≥ 16 vCPU (32 nicer) | fp32 CPU matmuls are the whole runtime |
| **No GPU** | the harness is fp32-CPU by design — the official numbers are CPU numbers, and a GPU would idle |

Cheapest good fit: a high-memory **CPU** instance (e.g. RunPod CPU 32 vCPU /
64 GB, Hetzner/EC2 equivalents) at ~$0.30–0.60/h. An A100 box also works —
you would be paying for an idle GPU, but its 64–128 GB of host RAM qualifies.
Colab Pro high-RAM (~51 GB) works too via the terminal; expect the slow end of
the estimates on its ~8 vCPU.

**Expected runtime:** ~1–2 h on 32 vCPU (download ~10 min on a datacenter
pipe, fp32 conversion ~10 min, then two passes over 6 prompts × 50 steps —
the >4500-token sliding-window probe dominates). Colab-class: ~3–5 h.
**Expected cost: $1–3.**

## Steps

1. Get the repo somewhere the box can reach — either push to a git host, or
   ship a bundle (the repo is small; weights are never in git):

   ```bash
   git bundle create llm-anatomy.bundle HEAD main
   scp llm-anatomy.bundle scripts/remote_verify.sh user@box:
   ```

   (Include `HEAD` — a branch-only bundle clones to an empty worktree. The
   script also pins `-b main` on its side.)

2. On the box:

   ```bash
   bash remote_verify.sh https://github.com/<you>/llm-anatomy.git
   # or: bash remote_verify.sh ~/llm-anatomy.bundle
   ```

   The script checks RAM/disk, builds a pinned venv (torch 2.5.1 CPU,
   transformers 4.46.2 — the exact versions in docs/parity.md's provenance
   line), runs the tiny-scale Mistral test suite as a preflight, then runs

   ```bash
   python verify.py --model mistral7b --out remote_parity_mistral.md
   ```

   Mistral-7B-v0.1 is ungated (Apache-2.0) — no HF token needed.

3. **Pass gate** (same as every model here): max abs logit diff < 1e-3 AND
   greedy top-1 300/300 (6 prompts × 50 steps — five standard + the
   sliding-window probe, whose prefill and continuation both run past the
   4096-token window, so the banded mask is genuinely exercised).

4. Bring the numbers home:

   ```bash
   scp user@box:llm-anatomy/remote_parity_mistral.md docs/remote_parity_mistral.md
   ```

   Commit that file as the artifact of record and update the Mistral rows in
   README.md and docs/parity.md by hand, citing it. (Local `--out` runs keep
   writing `PENDING (remote verification)` for Mistral — the generated table
   only ever contains numbers produced on the machine that ran it.)

5. Tear the box down. The HF cache (`~/.cache/huggingface`) and the fp32 shard
   cache (`~/.cache/llm-anatomy`) hold ~45 GB you are paying disk for.

## Why remote instead of squeezing it locally

The mmap low-mem mode (README: "How verification works") happily runs a model
somewhat bigger than RAM — Gemma-2-2B's 10.5 GB fp32 verifies fine against
8 GB. Mistral is 3.6× RAM, and worse, the fp32 shards (~28 GB) plus the bf16
download (~14 GB) exceed the machine's free disk before the first token — the
right tool is an hour of rented RAM, not a week of thrash.
