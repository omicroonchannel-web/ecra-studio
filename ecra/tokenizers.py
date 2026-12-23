"""Dependency-free tokenizers used by the examples/CLI.

Byte-level and character-level tokenizers live here; the custom BPE
implementation lives in :mod:`ecra.bpe` and is re-exported below for
convenience.  Custom tokenizers only need matching ``encode``/``decode`` and
``vocab_size``; the ECRA model itself works with any integer token ids.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from .bpe import BPETokenizer


class ByteTokenizer:
    """UTF-8 byte tokenizer with vocabulary size 256."""

    type = "byte"
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Iterable[int]) -> str:
        data = bytes(int(i) for i in ids)
        return data.decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        return {"type": "byte", "vocab_size": self.vocab_size}


class CharTokenizer:
    """Character-level tokenizer built from a fixed sorted vocabulary."""

    type = "char"

    def __init__(self, vocab: Sequence[str]) -> None:
        self.vocab = list(vocab)
        if not self.vocab:
            raise ValueError("vocabulary must be non-empty")
        if any(not isinstance(ch, str) or len(ch) != 1 for ch in self.vocab):
            raise ValueError("each vocabulary entry must be a single character")
        if len(set(self.vocab)) != len(self.vocab):
            raise ValueError("vocabulary contains duplicate characters")
        self._stoi = {ch: i for i, ch in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        if not chars:
            raise ValueError("cannot build a tokenizer from empty text")
        return cls(chars)

    def encode(self, text: str) -> list[int]:
        result: list[int] = []
        for ch in text:
            token = self._stoi.get(ch)
            if token is None:
                raise ValueError(f"character {ch!r} is not in the vocabulary")
            result.append(token)
        return result

    def decode(self, ids: Iterable[int]) -> str:
        chars: list[str] = []
        for raw in ids:
            index = int(raw)
            if not 0 <= index < len(self.vocab):
                raise ValueError(f"token id {index} is out of range [0, {len(self.vocab)})")
            chars.append(self.vocab[index])
        return "".join(chars)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "char", "vocab": self.vocab}


def tokenizer_from_dict(
    data: dict[str, Any],
) -> ByteTokenizer | CharTokenizer | BPETokenizer:
    kind = data.get("type")
    if kind == "byte":
        return ByteTokenizer()
    if kind == "char":
        return CharTokenizer(data["vocab"])
    if kind == "bpe":
        return BPETokenizer.from_dict(data)
    raise ValueError(f"unknown tokenizer type: {kind!r}")
