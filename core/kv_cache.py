"""A deliberately simple KV cache: one preallocated tensor pair for the whole model.

During generation, each decoder layer's keys/values for past tokens never change,
so we compute them once and store them. Keys are cached POST-RoPE (rotation
encodes absolute position, so cached keys are final); values are never rotated.

Layout: (num_layers, batch, num_kv_heads, max_seq_len, head_dim), preallocated
up-front — no per-step reallocation (HF's DynamicCache concat-grows instead;
the numerics are identical, this is just simpler to reason about and kinder to MPS).

Per-layer write counters make the class hard to misuse: each layer's `update`
advances only that layer's counter, so there is no "advance once after the block
loop" footgun. The invariant that all counters are equal *between* model forwards
is what `seq_len` relies on.
"""

import torch
from torch import Tensor


class KVCache:
    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        shape = (num_layers, batch_size, num_kv_heads, max_seq_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_seq_len = max_seq_len
        self._lens = [0] * num_layers

    @property
    def seq_len(self) -> int:
        """Number of tokens cached so far (all layers agree between forwards)."""
        return self._lens[0]

    def update(self, layer_idx: int, k_new: Tensor, v_new: Tensor) -> tuple[Tensor, Tensor]:
        """Append this layer's new keys/values; return the full valid slice.

        k_new/v_new: (batch, num_kv_heads, T_new, head_dim) — post-RoPE keys.
        Returns (batch, num_kv_heads, seq_len_after, head_dim) views.
        """
        expected = (self.k.shape[1], self.k.shape[2], k_new.shape[-2], self.k.shape[-1])
        if k_new.shape != expected or v_new.shape != expected:
            # Slice assignment would silently BROADCAST a (1, ...) tensor across
            # batch rows or kv heads — reject anything but the exact shape.
            raise ValueError(
                f"KVCache.update expects shape {expected}, "
                f"got k {tuple(k_new.shape)} / v {tuple(v_new.shape)}"
            )
        start = self._lens[layer_idx]
        end = start + k_new.shape[-2]
        if end > self.max_seq_len:
            raise ValueError(
                f"KVCache overflow: layer {layer_idx} needs {end} positions, "
                f"cache holds {self.max_seq_len}"
            )
        self.k[layer_idx, :, :, start:end, :] = k_new
        self.v[layer_idx, :, :, start:end, :] = v_new
        self._lens[layer_idx] = end
        return self.k[layer_idx, :, :, :end, :], self.v[layer_idx, :, :, :end, :]

    def reset(self) -> None:
        self._lens = [0] * len(self._lens)
