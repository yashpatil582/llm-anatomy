#!/usr/bin/env bash
# Remote parity verification for Mistral-7B-v0.1 (28 GB fp32 — too big for the
# development machine; see scripts/remote_verify.md for the full runbook).
#
# Usage, on a fresh Linux box with >=48 GB RAM and >=80 GB free disk:
#   bash remote_verify.sh https://github.com/<you>/llm-anatomy.git
#   bash remote_verify.sh /path/to/llm-anatomy.bundle       # scp'd git bundle
#   REPO_URL=... bash remote_verify.sh                      # env var form
#
# Produces:
#   llm-anatomy/remote_parity_mistral.md   — the publishable parity table
#   stdout                                 — the console table + progress
set -euo pipefail

REPO_URL="${1:-${REPO_URL:-}}"
if [[ -z "$REPO_URL" ]]; then
    echo "usage: bash remote_verify.sh <repo-url-or-git-bundle-path>" >&2
    echo "       (push llm-anatomy to a git host first, or scp a 'git bundle' file)" >&2
    exit 64
fi

# ---- sanity: this box must actually be big enough -------------------------
ram_gb=$(awk '/MemTotal/ {printf "%d", $2 / 1024 / 1024}' /proc/meminfo)
echo "machine: ${ram_gb} GB RAM, $(nproc) vCPU"
if (( ram_gb < 40 )); then
    echo "ERROR: ${ram_gb} GB RAM < 40 GB — verify.py would refuse (PENDING guard)." >&2
    echo "Rent a bigger box: the fp32 reference pass needs ~30 GB resident or mmap'd." >&2
    exit 1
fi
# The heavy writes do NOT land in the cwd: the ~14 GB bf16 snapshot goes to the
# HF cache and the ~28 GB fp32 shards to ~/.cache/llm-anatomy. On split-volume
# boxes (small root disk + big /workspace) checking `.` would pass and the run
# would ENOSPC an hour in — so check the filesystems the caches actually use.
for cache_dir in "${HF_HOME:-$HOME/.cache/huggingface}" "$HOME/.cache/llm-anatomy"; do
    mkdir -p "$cache_dir"
    free_gb=$(df -Pk "$cache_dir" | awk 'NR==2 {printf "%d", $4 / 1024 / 1024}')
    echo "cache $cache_dir: ${free_gb} GB free"
    if (( free_gb < 60 )); then
        echo "ERROR: ${free_gb} GB free at $cache_dir < 60 GB (14 GB bf16 download + ~28 GB fp32 shards)." >&2
        echo "Point the caches at a bigger volume, e.g.: export HF_HOME=/workspace/hf HOME=/workspace" >&2
        exit 1
    fi
done

# ---- fetch the repo --------------------------------------------------------
# -b main: a `git bundle create ... main` bundle carries no HEAD ref, and a
# plain clone of it exits 0 with an EMPTY worktree — pin the branch instead.
if [[ ! -e llm-anatomy/verify.py ]]; then
    rm -rf llm-anatomy   # a previous empty/failed clone must not wedge reruns
    git clone -b main "$REPO_URL" llm-anatomy   # works for URLs and git-bundle files
fi
cd llm-anatomy

# ---- pinned environment (matches docs/parity.md provenance) ----------------
if [[ ! -d .venv-verify ]]; then
    python3 -m venv .venv-verify
fi
# shellcheck disable=SC1091
source .venv-verify/bin/activate
python -m pip install --quiet --upgrade pip
# CPU wheels: the harness is fp32-CPU by design — a GPU would sit idle.
python -m pip install --quiet torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --quiet "transformers==4.46.2" "safetensors>=0.4" \
    "tokenizers>=0.19" "huggingface_hub>=0.23" "pytest>=8"
python - <<'EOF'
import torch, transformers
print(f"torch {torch.__version__} · transformers {transformers.__version__} (must be 2.5.1 / 4.46.2)")
EOF

# ---- preflight: the tiny-scale proofs must pass before any 14 GB download --
python -m pytest tests/test_mistral7b.py -q

# ---- the real run -----------------------------------------------------------
# Mistral-7B-v0.1 is ungated (Apache-2.0); HF_TOKEN is only needed if you also
# verify the gated models here (llama3, gemma2): export HF_TOKEN=hf_... first.
echo "verifying Mistral-7B-v0.1: 6 prompts (incl. the >4500-token sliding-window probe) x 50 steps"
echo "expect ~1-2 h on 32 vCPU (most of it the two fp32 passes; progress streams below)"
python verify.py --model mistral7b --out remote_parity_mistral.md
echo
echo "done — publishable table written to $(pwd)/remote_parity_mistral.md"
echo "copy it home, e.g.: scp $(hostname):$(pwd)/remote_parity_mistral.md ."
