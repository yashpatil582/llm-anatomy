"""Checkpoint loading: model registry, snapshot download, HF-name mapping, strict load.

The name mapping is short because our module trees deliberately mirror HF's:
strip the "model." prefix, rename "self_attn" to "attn", and skip lm_head
(these checkpoints tie it to embed_tokens and do not even ship the tensor; our
models reuse the embedding matrix for the head — see models/qwen25.py).

Everything else here is strictness. A loader that silently drops a checkpoint
tensor, or lets copy_ broadcast a mismatched shape, produces a model that runs
fine and is subtly wrong — so every checkpoint tensor must land in exactly one
parameter, every parameter must be written exactly once, and shapes must match
exactly, or we raise with the offenders listed.
"""

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from config import ModelConfig
from core.rope import compute_inv_freq
from models.gemma2 import GEMMA2_2B, Gemma2
from models.llama3 import LLAMA32_1B, Llama3
from models.mistral7b import MISTRAL_7B, SWA_PROBE_PROMPT, Mistral7B
from models.qwen25 import QWEN25_0_5B, Qwen25
from tokenizer import Tokenizer


class GatedModelUnavailable(Exception):
    """Raised after the gating instructions have been printed; callers mark SKIPPED."""


@dataclass(frozen=True)
class ArchSpec:
    config: ModelConfig
    model_cls: type
    gated: bool
    mirror_repo: str | None  # dev-only fallback for gated repos; None for ungated models
    # How verify.py must load the HF reference. Gemma-2 needs both: eager
    # attention (soft-capping is SDPA-incompatible) and a pre-sized HybridCache
    # (4.46.2 auto-creates one sized to the PROMPT, which crashes step 1 of the
    # decode loop).
    ref_attn_impl: str | None = None
    ref_hybrid_cache: bool = False
    # Model-specific parity prompts appended to verify.PROMPTS (e.g. Mistral's
    # >4500-token probe, without which its sliding window would never engage).
    extra_prompts: tuple[str, ...] = ()
    # Machines below this cannot verify the model (fp32 weights would drown RAM
    # and disk); verify.py reports PENDING (remote verification) and never even
    # downloads — see scripts/remote_verify.md. 0 = verifiable anywhere mmap works.
    min_ram_gb: float = 0.0


REGISTRY: dict[str, ArchSpec] = {
    "qwen25": ArchSpec(QWEN25_0_5B, Qwen25, gated=False, mirror_repo=None),
    # The mirror is a dev-only fallback (tensor-identical re-upload); verify.py
    # structurally refuses to publish mirror-sourced results to the parity table.
    "llama3": ArchSpec(LLAMA32_1B, Llama3, gated=True, mirror_repo="unsloth/Llama-3.2-1B"),
    "gemma2": ArchSpec(
        GEMMA2_2B, Gemma2, gated=True, mirror_repo=None,
        ref_attn_impl="eager", ref_hybrid_cache=True,
    ),
    # 28 GB of fp32 weights: structurally remote-only (min_ram_gb) — verify.py
    # reports PENDING on small machines without downloading a byte. The extra
    # prompt pushes prefill+decode past the 4096 window (see models/mistral7b.py).
    "mistral7b": ArchSpec(
        MISTRAL_7B, Mistral7B, gated=False, mirror_repo=None,
        extra_prompts=(SWA_PROBE_PROMPT,), min_ram_gb=40.0,
    ),
}

# Weights, configs, and tokenizer files only — never .bin duplicates or READMEs.
_SNAPSHOT_PATTERNS = [
    "*.safetensors",
    "*.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def _print_gating_instructions(cfg: ModelConfig, repo: str) -> None:
    print(
        "\n".join(
            [
                "=" * 60,
                f"{cfg.name} lives in a gated repo ({repo}) — access denied.",
                "To enable it:",
                f"  1. Accept the license at https://huggingface.co/{repo}",
                "  2. Create a READ token at https://huggingface.co/settings/tokens",
                "  3. export HF_TOKEN=hf_...  (or `huggingface-cli login` once — the",
                "     cached token is picked up automatically when HF_TOKEN is unset)",
                "Qwen2.5-0.5B needs no token:  python verify.py --model qwen25",
                "=" * 60,
            ]
        ),
        file=sys.stderr,
    )


def download(model_key: str, repo_override: str | None = None) -> tuple[Path, str]:
    """Fetch (or reuse from the local HF cache) a model snapshot.

    Returns (snapshot_path, repo_actually_used). The repo is returned so
    verify.py can enforce its official-weights-only rule for the published
    parity table; repo_override exists for its dev-only mirror fallback.
    """
    spec = REGISTRY[model_key]
    repo = repo_override or spec.config.hf_repo
    try:
        path = snapshot_download(
            repo,
            token=os.environ.get("HF_TOKEN"),
            allow_patterns=_SNAPSHOT_PATTERNS,
        )
    except GatedRepoError:  # subclass of HfHubHTTPError, so it must be caught first
        _print_gating_instructions(spec.config, repo)
        raise GatedModelUnavailable(repo) from None
    except HfHubHTTPError as err:
        if err.response is not None and err.response.status_code in (401, 403):
            _print_gating_instructions(spec.config, repo)
            raise GatedModelUnavailable(repo) from None
        raise
    return Path(path), repo


def map_hf_name(hf_name: str, tied: bool = True) -> str | None:
    """Translate a checkpoint tensor name to ours; None means intentionally skipped.

    Unknown names raise KeyError rather than being dropped: a silently ignored
    tensor would leave some layer randomly initialized, and the model would
    still "work" — the worst kind of bug.

    `tied` mirrors the model's tie_word_embeddings: tied checkpoints do not
    even ship lm_head.weight (and our tied models reuse the embedding matrix),
    while Mistral's untied head is a real tensor that must land in lm_head.
    """
    if hf_name == "lm_head.weight":
        return None if tied else "lm_head.weight"
    if hf_name in ("model.embed_tokens.weight", "model.norm.weight"):
        return hf_name.removeprefix("model.")

    parts = hf_name.split(".")
    if len(parts) >= 4 and parts[:2] == ["model", "layers"] and parts[2].isdigit():
        prefix, rest = f"layers.{parts[2]}", parts[3:]
        if (
            len(rest) == 3
            and rest[0] == "self_attn"
            and rest[1] in ("q_proj", "k_proj", "v_proj", "o_proj")
            and rest[2] in ("weight", "bias")
        ):
            return f"{prefix}.attn.{rest[1]}.{rest[2]}"
        if (
            len(rest) == 3
            and rest[0] == "mlp"
            and rest[1] in ("gate_proj", "up_proj", "down_proj")
            and rest[2] == "weight"
        ):
            return f"{prefix}.mlp.{rest[1]}.weight"
        if len(rest) == 2 and rest[1] == "weight" and rest[0] in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",    # Gemma-2 sandwich norms — strict
            "post_feedforward_layernorm",   # accounting rejects them elsewhere
        ):
            return f"{prefix}.{rest[0]}.weight"

    raise KeyError(f"unrecognized checkpoint tensor name: {hf_name!r}")


# One fp32 shard should stay comfortably under RAM even while another is in flight.
_FP32_SHARD_BYTES = 1_500_000_000


def ensure_fp32_shards(snapshot_path: Path, repo: str) -> Path:
    """Convert a bf16 checkpoint to fp32 safetensors shards on disk, once.

    Why this exists: fp32 weights held in ordinary (anonymous) memory must round-
    trip through swap when the OS evicts them — on a small-RAM machine a ~5 GB
    model thrashes to a standstill. safetensors loads CPU tensors ZERO-COPY from
    an mmap, so weights read from an fp32 file on disk are file-backed, clean
    pages: the OS can drop and re-read them freely, no swap involved. The
    bf16 -> fp32 cast is exact, so the logits are bit-identical either way.
    """
    out = Path.home() / ".cache" / "llm-anatomy" / "fp32" / repo.replace("/", "__")
    manifest = out / "MANIFEST.json"
    if manifest.exists():
        return out
    out.mkdir(parents=True, exist_ok=True)

    shards = sorted(snapshot_path.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"no *.safetensors files in snapshot {snapshot_path}")

    written: list[str] = []
    buf: dict[str, torch.Tensor] = {}
    buf_bytes = 0
    n_keys = 0

    def flush() -> None:
        nonlocal buf, buf_bytes
        if not buf:
            return
        name = f"fp32-{len(written):02d}.safetensors"
        save_file(buf, str(out / name))
        written.append(name)
        buf, buf_bytes = {}, 0

    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                buf[key] = f.get_tensor(key).to(torch.float32)
                buf_bytes += buf[key].numel() * 4
                n_keys += 1
                if buf_bytes >= _FP32_SHARD_BYTES:
                    flush()
    flush()

    # The manifest is written last: its presence means the conversion completed.
    manifest.write_text(json.dumps({"source_repo": repo, "files": written, "n_keys": n_keys}))
    return out


def load_fp32_state(fp32_dir: Path) -> dict[str, torch.Tensor]:
    """mmap every fp32 shard; returns HF-named, file-backed fp32 tensors."""
    manifest = json.loads((fp32_dir / "MANIFEST.json").read_text())
    state: dict[str, torch.Tensor] = {}
    for name in manifest["files"]:
        state.update(load_file(str(fp32_dir / name)))
    if len(state) != manifest["n_keys"]:
        raise RuntimeError(f"fp32 cache at {fp32_dir} is incomplete — delete it and retry")
    return state


def load_model(
    model_key: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    repo_override: str | None = None,
    low_mem: bool = False,
) -> tuple[torch.nn.Module, Tokenizer, str]:
    """Build the model, strictly load official weights, return (model, tokenizer, source_repo).

    Default loading is memory-conscious: checkpoint tensors are copied into the
    live parameters one at a time (peak memory ≈ model + one tensor), never
    materializing a second full state dict. copy_ also performs the
    bf16 -> target-dtype cast in place.

    low_mem=True (cpu + fp32 only) goes further for models that do not fit in
    RAM: parameters are ASSIGNED from an mmap'd fp32 copy of the checkpoint
    (see ensure_fp32_shards) instead of copied, so the weights stay file-backed
    and the OS pages them in on demand rather than thrashing swap.
    """
    spec = REGISTRY[model_key]
    snapshot_path, repo = download(model_key, repo_override)

    if low_mem:
        if device not in ("cpu", torch.device("cpu")) or dtype != torch.float32:
            raise ValueError("low_mem loading supports only device='cpu', dtype=float32")
        fp32_dir = ensure_fp32_shards(snapshot_path, repo)
        hf_state = load_fp32_state(fp32_dir)

        mapped: dict[str, torch.Tensor] = {}
        assigned: dict[str, str] = {}
        for hf_name, tensor in hf_state.items():
            ours = map_hf_name(hf_name, tied=spec.config.tie_word_embeddings)  # raises KeyError on unknown names
            if ours is None:
                continue
            if ours in assigned:
                raise RuntimeError(f"{hf_name} maps to {ours}, already filled by {assigned[ours]}")
            mapped[ours] = tensor
            assigned[ours] = hf_name

        # meta construction allocates nothing; assign=True then swaps the meta
        # parameters for the mmap-backed tensors (strict=True still validates
        # missing/unexpected keys and shape mismatches).
        with torch.device("meta"):
            model = spec.model_cls(spec.config)
        model.load_state_dict(mapped, assign=True, strict=True)
        # inv_freq was created under the meta context — rebuild it for real.
        model.inv_freq = compute_inv_freq(
            spec.config.head_dim, spec.config.rope_theta, spec.config.rope_scaling
        )
        model.eval()
        model.requires_grad_(False)
        return model, Tokenizer(snapshot_path), repo

    model = spec.model_cls(spec.config)
    if dtype != torch.float32:
        # inv_freq is a plain fp32 attribute, so .to() leaves it fp32 — by design.
        model.to(dtype)

    # state_dict() returns references to the live parameter tensors, so copying
    # into dst[name] writes straight into the model.
    dst = model.state_dict()
    assigned: dict[str, str] = {}  # our name -> checkpoint name that filled it
    skipped: list[str] = []        # checkpoint names map_hf_name intentionally drops

    shards = sorted(snapshot_path.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"no *.safetensors files in snapshot {snapshot_path}")
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for hf_name in f.keys():
                ours = map_hf_name(hf_name, tied=spec.config.tie_word_embeddings)  # raises KeyError on unknown names
                if ours is None:
                    skipped.append(hf_name)
                    continue
                if ours in assigned:
                    raise RuntimeError(
                        f"{hf_name} maps to {ours}, already filled by {assigned[ours]}"
                    )
                if ours not in dst:
                    raise RuntimeError(f"{hf_name} maps to {ours}, not a model parameter")
                tensor = f.get_tensor(hf_name)
                # copy_ would silently broadcast a mismatched shape — check first
                # (a real raise, not an assert: strictness must survive python -O).
                if dst[ours].shape != tensor.shape:
                    raise RuntimeError(
                        f"{hf_name}: checkpoint shape {tuple(tensor.shape)} != "
                        f"model shape {tuple(dst[ours].shape)}"
                    )
                with torch.no_grad():
                    dst[ours].copy_(tensor)
                assigned[ours] = hf_name

    # Strict accounting: with `assigned` covering all of dst, `skipped` holding
    # the intentional drops, and unknown names having raised above, every
    # checkpoint tensor and every parameter is now accounted for exactly once.
    missing = [name for name in dst if name not in assigned]
    if missing:
        raise RuntimeError(f"parameters never written by the checkpoint: {missing}")

    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model, Tokenizer(snapshot_path), repo
