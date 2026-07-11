"""Runtime tokenizer: a thin wrapper over the `tokenizers` library.

generate.py must run without transformers installed (transformers is a
[verify]-only extra), so this wraps the raw tokenizer.json shipped in every HF
snapshot instead of AutoTokenizer.

The one subtlety: tokenizer.json embeds a post-processor, and letting it run
(the library's default) is exactly what mirrors AutoTokenizer's
add_special_tokens=True for these base models. Llama-3.2's post-processor
prepends BOS (128000) to every encode; Qwen2.5's adds nothing. Bypassing it
would shift every Llama token's position by one, so RoPE would rotate every
query/key differently and logit parity would fail before the first layer.
"""

from pathlib import Path

from tokenizers import Tokenizer as _RustTokenizer


class Tokenizer:
    def __init__(self, snapshot_dir: str | Path) -> None:
        self._tok = _RustTokenizer.from_file(str(Path(snapshot_dir) / "tokenizer.json"))

    def encode(self, text: str) -> list[int]:
        # Default encode runs the post-processor (see module docstring).
        return self._tok.encode(text).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)
