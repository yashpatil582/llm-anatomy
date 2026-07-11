"""Token selection: greedy argmax and top-p (nucleus) sampling.

Pure functions over last-position logits of shape (batch, vocab).
Sampling math runs on CPU in fp32 regardless of where the model lives —
the tensors are tiny, it keeps seeded runs reproducible across devices,
and it sidesteps historical MPS multinomial quirks.
"""

import torch
from torch import Tensor


def greedy(logits: Tensor) -> Tensor:
    """(batch, vocab) -> (batch,) int64 argmax token ids."""
    return logits.argmax(dim=-1)


def sample_top_p(
    logits: Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Nucleus sampling: sample from the smallest set of tokens whose cumulative
    probability reaches top_p. temperature <= 0 degrades to greedy; top-1 always
    survives the cut. Returns (batch,) int64 token ids on logits' device.
    """
    if temperature <= 0.0:
        return greedy(logits)

    device = logits.device
    probs = torch.softmax(logits.detach().float().cpu() / temperature, dim=-1)

    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # Drop a token once the mass BEFORE it already reaches top_p. The first
    # column is cleared structurally so the top-1 token survives even top_p=0
    # (where "mass before" 0 >= 0 would otherwise zero the whole distribution).
    drop = (cumulative - sorted_probs) >= top_p
    drop[..., 0] = False
    sorted_probs[drop] = 0.0
    sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)

    choice = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
    return sorted_idx.gather(-1, choice).squeeze(-1).to(device)
