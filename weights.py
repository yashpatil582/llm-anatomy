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

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from safetensors import safe_open

from config import ModelConfig
from models.llama3 import LLAMA32_1B, Llama3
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


REGISTRY: dict[str, ArchSpec] = {
    "qwen25": ArchSpec(QWEN25_0_5B, Qwen25, gated=False, mirror_repo=None),
    # The mirror is a dev-only fallback (tensor-identical re-upload); verify.py
    # structurally refuses to publish mirror-sourced results to the parity table.
    "llama3": ArchSpec(LLAMA32_1B, Llama3, gated=True, mirror_repo="unsloth/Llama-3.2-1B"),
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
                "  3. export HF_TOKEN=hf_...",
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


def map_hf_name(hf_name: str) -> str | None:
    """Translate a checkpoint tensor name to ours; None means intentionally skipped.

    Unknown names raise KeyError rather than being dropped: a silently ignored
    tensor would leave some layer randomly initialized, and the model would
    still "work" — the worst kind of bug.
    """
    if hf_name == "lm_head.weight":
        return None  # tied with embed_tokens; not even present in these checkpoints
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
        ):
            return f"{prefix}.{rest[0]}.weight"

    raise KeyError(f"unrecognized checkpoint tensor name: {hf_name!r}")


def load_model(
    model_key: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    repo_override: str | None = None,
) -> tuple[torch.nn.Module, Tokenizer, str]:
    """Build the model, strictly load official weights, return (model, tokenizer, source_repo).

    Loading is memory-conscious: checkpoint tensors are copied into the live
    parameters one at a time (peak memory ≈ model + one tensor), never
    materializing a second full state dict. copy_ also performs the
    bf16 -> target-dtype cast in place.
    """
    spec = REGISTRY[model_key]
    snapshot_path, repo = download(model_key, repo_override)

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
                ours = map_hf_name(hf_name)  # raises KeyError on unknown names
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
