from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

_CHARS_PER_TOKEN_CEILING = 16


class SnippetBounder:
    """Truncates text to its first N tokens of the T-Search tokenizer, cutting on token offsets."""

    def __init__(self, tokenizer_path: Path, max_tokens: int) -> None:
        self._tok = Tokenizer.from_file(str(tokenizer_path))
        self.max_tokens = max_tokens
        self.tokenizer_path = tokenizer_path

    def bound(self, text: str, max_tokens: int | None = None) -> str:
        n = max_tokens or self.max_tokens
        prefix = text[: n * _CHARS_PER_TOKEN_CEILING]
        enc = self._tok.encode(prefix, add_special_tokens=False)
        if len(enc.ids) <= n:
            if len(prefix) == len(text):
                return text
            enc = self._tok.encode(text, add_special_tokens=False)
            if len(enc.ids) <= n:
                return text
        return text[: enc.offsets[n - 1][1]]

    def count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False).ids)
