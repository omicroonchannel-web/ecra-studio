"""A small, dependency-free, reversible byte-pair-encoding tokenizer.

The tokenizer is built for small text corpora used by ECRA:

1. the text starts as a sequence of characters (the initial vocabulary is the
   sorted set of characters found in the corpus);
2. the corpus is split into whitespace / non-whitespace chunks (``\\S+|\\s+``)
   for BPE training and encoding; merges never cross a chunk boundary;
3. merges are learned in sequential passes.  The default schedule is:

   * stage 1: ``min_freq=60, min_len=2``;
   * stage 2: ``min_freq=35, min_len=3``.

``min_freq`` is the minimum weighted frequency of the adjacent pair.
``min_len`` is the minimum character length of the *merged* token.  A
candidate is eligible only when both conditions hold.  Merges are repeated
inside a stage until no candidate is eligible.

The implementation is intentionally self-contained (standard library only),
deterministic, and serialisable to/from JSON-compatible dictionaries.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

__all__ = [
    "BPEMerge",
    "BPEStage",
    "BPETokenizer",
    "DEFAULT_BPE_STAGES",
    "PRETOKENIZER_PATTERN",
]

PRETOKENIZER_PATTERN = r"\S+|\s+"
_CHUNK_RE = re.compile(PRETOKENIZER_PATTERN)


@dataclass(frozen=True)
class BPEStage:
    """One BPE merge pass."""

    min_freq: int = 60
    min_len: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.min_freq, int) or self.min_freq < 1:
            raise ValueError("min_freq must be a positive integer")
        if not isinstance(self.min_len, int) or self.min_len < 1:
            raise ValueError("min_len must be a positive integer")


DEFAULT_BPE_STAGES: tuple[BPEStage, ...] = (BPEStage(60, 2), BPEStage(35, 3))


@dataclass(frozen=True)
class BPEMerge:
    """One learned (or reused) merge rule, useful for inspection/logging."""

    stage: int
    left: int
    right: int
    new_id: int
    count: int
    new_token: str
    added_token: bool


class BPETokenizer:
    """Reversible character-initialised BPE tokenizer.

    ``vocab`` is a list of token strings (initial single characters first, then
    merged tokens).  ``merges`` is an ordered list of triples
    ``(left_id, right_id, new_id)``.  Encoding applies the merges in order.
    """

    type = "bpe"

    def __init__(
        self,
        vocab: Sequence[str],
        merges: Sequence[tuple[int, int, int]] = (),
        *,
        stages: Sequence[BPEStage] = DEFAULT_BPE_STAGES,
        stage_stats: Optional[Sequence[dict[str, Any]]] = None,
        initial_vocab_size: Optional[int] = None,
        merge_log: Sequence[BPEMerge] = (),
    ) -> None:
        self.vocab: list[str] = [str(token) for token in vocab]
        if not self.vocab:
            raise ValueError("BPE vocabulary must be non-empty")
        if any(len(token) == 0 for token in self.vocab):
            raise ValueError("BPE tokens must be non-empty strings")
        if len(set(self.vocab)) != len(self.vocab):
            raise ValueError("BPE vocabulary contains duplicate tokens")
        self.token_to_id: dict[str, int] = {token: i for i, token in enumerate(self.vocab)}

        self.merges: list[tuple[int, int, int]] = []
        for item in merges:
            if len(item) != 3:
                raise ValueError("each merge must be a triple (left, right, new)")
            left, right, new_id = (int(v) for v in item)
            size = len(self.vocab)
            if not (0 <= left < size and 0 <= right < size and 0 <= new_id < size):
                raise ValueError(f"merge ids out of range: {(left, right, new_id)}")
            if self.vocab[new_id] != self.vocab[left] + self.vocab[right]:
                raise ValueError(f"merge {(left, right, new_id)} does not match token strings")
            self.merges.append((left, right, new_id))

        self.stages: tuple[BPEStage, ...] = tuple(stages)
        self.stage_stats: list[dict[str, Any]] = [dict(item) for item in (stage_stats or [])]
        self.initial_vocab_size = (
            int(initial_vocab_size)
            if initial_vocab_size is not None
            else sum(1 for token in self.vocab if len(token) == 1)
        )
        self.merge_log: list[BPEMerge] = list(merge_log)
        self._encode_cache: dict[str, tuple[int, ...]] = {}

    # ------------------------------------------------------------------ train
    @staticmethod
    def _coerce_stages(
        stages: Sequence[BPEStage | tuple[int, int]],
    ) -> tuple[BPEStage, ...]:
        result: list[BPEStage] = []
        for item in stages:
            if isinstance(item, BPEStage):
                result.append(item)
            else:
                if len(item) != 2:
                    raise ValueError("a stage must be BPEStage or (min_freq, min_len)")
                result.append(BPEStage(int(item[0]), int(item[1])))
        if not result:
            raise ValueError("at least one BPE stage is required")
        return tuple(result)

    @classmethod
    def train(
        cls,
        text: str,
        stages: Sequence[BPEStage | tuple[int, int]] = DEFAULT_BPE_STAGES,
        on_event: Optional[Callable[[str, dict[str, Any]], None]] = None,
    ) -> "BPETokenizer":
        """Learn a BPE vocabulary and merge list from raw text.

        ``on_event(event, payload)`` is optional and receives ``stage_start``
        and ``stage_end`` notifications (used by the CLI for progress).
        """

        if not isinstance(text, str):
            raise TypeError("text must be a str")
        if not text:
            raise ValueError("cannot train a BPE tokenizer on empty text")
        stage_list = cls._coerce_stages(stages)

        # Character-level starting point.
        vocab: list[str] = sorted(set(text))
        token_to_id: dict[str, int] = {token: i for i, token in enumerate(vocab)}
        initial_vocab_size = len(vocab)

        # Weighted unique chunks: pair counts are summed with chunk frequency.
        chunk_frequencies = Counter(match.group(0) for match in _CHUNK_RE.finditer(text))
        sequences: list[list[int]] = []
        weights: list[int] = []
        for chunk, frequency in chunk_frequencies.items():
            sequences.append([token_to_id[ch] for ch in chunk])
            weights.append(int(frequency))

        merges: list[tuple[int, int, int]] = []
        merge_log: list[BPEMerge] = []
        stage_stats: list[dict[str, Any]] = []

        for stage_index, stage in enumerate(stage_list, start=1):
            stage_merges = 0
            stage_added = 0
            vocab_before = len(vocab)
            if on_event is not None:
                on_event(
                    "stage_start",
                    {
                        "stage": stage_index,
                        "min_freq": stage.min_freq,
                        "min_len": stage.min_len,
                        "vocab": len(vocab),
                    },
                )

            while True:
                pair_counts: dict[tuple[int, int], int] = {}
                for sequence, weight in zip(sequences, weights):
                    if len(sequence) < 2:
                        continue
                    previous = sequence[0]
                    for current in sequence[1:]:
                        pair = (previous, current)
                        pair_counts[pair] = pair_counts.get(pair, 0) + weight
                        previous = current

                # Deterministic candidate selection: highest frequency first;
                # ties are resolved by lexicographic order of token strings.
                best_key: Optional[tuple[Any, ...]] = None
                best_pair: Optional[tuple[int, int]] = None
                best_count = 0
                best_text = ""
                for (left, right), count in pair_counts.items():
                    if count < stage.min_freq:
                        continue
                    merged_text = vocab[left] + vocab[right]
                    if len(merged_text) < stage.min_len:
                        continue
                    key = (-count, merged_text, vocab[left], vocab[right], left, right)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_pair = (left, right)
                        best_count = count
                        best_text = merged_text

                if best_pair is None:
                    break

                left, right = best_pair
                added = False
                new_id = token_to_id.get(best_text)
                if new_id is None:
                    new_id = len(vocab)
                    vocab.append(best_text)
                    token_to_id[best_text] = new_id
                    added = True

                merges.append((left, right, new_id))
                merge_log.append(
                    BPEMerge(
                        stage=stage_index,
                        left=left,
                        right=right,
                        new_id=new_id,
                        count=best_count,
                        new_token=best_text,
                        added_token=added,
                    )
                )
                stage_merges += 1
                stage_added += int(added)
                if on_event is not None:
                    on_event(
                        "merge",
                        {
                            "stage": stage_index,
                            "min_freq": stage.min_freq,
                            "min_len": stage.min_len,
                            "stage_merges": stage_merges,
                            "stage_added": stage_added,
                            "vocab": len(vocab),
                            "new_id": new_id,
                            "token": best_text,
                            "left": vocab[left],
                            "right": vocab[right],
                            "count": best_count,
                        },
                    )

                # Merge the chosen adjacent pair everywhere in the corpus
                # representation (weighted unique chunks).
                replaced_sequences: list[list[int]] = []
                for sequence in sequences:
                    merged_sequence: list[int] = []
                    i = 0
                    while i < len(sequence):
                        if (
                            i + 1 < len(sequence)
                            and sequence[i] == left
                            and sequence[i + 1] == right
                        ):
                            merged_sequence.append(new_id)
                            i += 2
                        else:
                            merged_sequence.append(sequence[i])
                            i += 1
                    replaced_sequences.append(merged_sequence)
                sequences = replaced_sequences

            stats: dict[str, Any] = {
                "stage": stage_index,
                "min_freq": stage.min_freq,
                "min_len": stage.min_len,
                "vocab_before": vocab_before,
                "vocab_after": len(vocab),
                "merges": stage_merges,
                "added_tokens": stage_added,
            }
            stage_stats.append(stats)
            if on_event is not None:
                on_event("stage_end", stats)

        return cls(
            vocab,
            merges,
            stages=stage_list,
            stage_stats=stage_stats,
            initial_vocab_size=initial_vocab_size,
            merge_log=merge_log,
        )

    # ------------------------------------------------------------- properties
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ----------------------------------------------------------------- encode
    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._encode_cache.get(chunk)
        if cached is not None:
            return cached

        pieces: list[int] = []
        for ch in chunk:
            token_id = self.token_to_id.get(ch)
            if token_id is None:
                raise ValueError(
                    f"character {ch!r} is not in the BPE initial alphabet; "
                    "train the tokenizer on text containing this character"
                )
            pieces.append(token_id)

        for left, right, new_id in self.merges:
            if len(pieces) < 2:
                break
            merged_pieces: list[int] = []
            i = 0
            while i < len(pieces):
                if (
                    i + 1 < len(pieces)
                    and pieces[i] == left
                    and pieces[i + 1] == right
                ):
                    merged_pieces.append(new_id)
                    i += 2
                else:
                    merged_pieces.append(pieces[i])
                    i += 1
            pieces = merged_pieces

        result = tuple(pieces)
        self._encode_cache[chunk] = result
        return result

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        if not text:
            return []
        result: list[int] = []
        for match in _CHUNK_RE.finditer(text):
            result.extend(self._encode_chunk(match.group(0)))
        return result

    # ----------------------------------------------------------------- decode
    def decode(self, ids: Iterable[int]) -> str:
        pieces: list[str] = []
        for raw in ids:
            index = int(raw)
            if not 0 <= index < len(self.vocab):
                raise ValueError(f"token id {index} is out of range [0, {len(self.vocab)})")
            pieces.append(self.vocab[index])
        return "".join(pieces)

    # ----------------------------------------------------------- (de)serialise
    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "version": 1,
            "vocab": list(self.vocab),
            "merges": [list(merge) for merge in self.merges],
            "stages": [
                {"min_freq": stage.min_freq, "min_len": stage.min_len}
                for stage in self.stages
            ],
            "stage_stats": [dict(item) for item in self.stage_stats],
            "initial_vocab_size": self.initial_vocab_size,
            "pretokenizer": PRETOKENIZER_PATTERN,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BPETokenizer":
        if not isinstance(data, dict) or data.get("type") != cls.type:
            raise ValueError("not a serialised BPE tokenizer")
        pattern = data.get("pretokenizer", PRETOKENIZER_PATTERN)
        if pattern != PRETOKENIZER_PATTERN:
            raise ValueError(f"unsupported BPE pretokenizer pattern: {pattern!r}")
        vocab = data.get("vocab")
        if not isinstance(vocab, (list, tuple)) or not vocab:
            raise ValueError("BPE serialisation has no vocabulary")
        merges_raw = data.get("merges", [])
        if not isinstance(merges_raw, (list, tuple)):
            raise ValueError("BPE merges must be a list")
        stages = tuple(
            BPEStage(int(item["min_freq"]), int(item["min_len"]))
            for item in data.get("stages", [])
        )
        return cls(
            list(vocab),
            [tuple(int(v) for v in merge) for merge in merges_raw],
            stages=stages,
            stage_stats=data.get("stage_stats", []),
            initial_vocab_size=int(data.get("initial_vocab_size", 0)) or None,
            merge_log=(),
        )
