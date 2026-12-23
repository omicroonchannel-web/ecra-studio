"""Corpus preparation utilities: contiguous splits, windows and padding."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor


def split_contiguous(
    ids: Sequence[int], fractions: Sequence[float] = (0.8, 0.1, 0.1)
) -> list[list[int]]:
    """Split a token sequence into contiguous train/validation/test blocks.

    The order of tokens is preserved and no window is allowed to cross a split
    boundary (call :func:`make_windows` separately on each returned block).
    Integer floors are used for the first two parts; any rounding remainder
    goes to the last part.
    """

    if len(fractions) != 3:
        raise ValueError("fractions must contain train, validation and test shares")
    if any(f < 0.0 for f in fractions):
        raise ValueError("fractions must be non-negative")
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")

    data = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    total = len(data)
    n_train = int(total * fractions[0])
    n_val = int(total * fractions[1])
    n_train = max(0, min(n_train, total))
    n_val = max(0, min(n_val, total - n_train))
    return [
        data[:n_train],
        data[n_train : n_train + n_val],
        data[n_train + n_val :],
    ]


def make_windows(
    ids: Sequence[int], seq_len: int, stride: int | None = None
) -> list[list[int]]:
    """Cut a token sequence into fixed-length windows (no shuffling).

    The final *complete* window is included: for ``len(ids) == 2*seq_len``
    there are two windows.  A shorter trailing remainder is dropped.  Use
    ``stride < seq_len`` for overlapping windows.
    """

    if not isinstance(seq_len, int) or seq_len < 2:
        raise ValueError("seq_len must be an integer >= 2")
    if stride is None:
        stride = seq_len
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")

    data = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    if len(data) < seq_len:
        return []
    return [
        data[i : i + seq_len]
        for i in range(0, len(data) - seq_len + 1, stride)
    ]


def pad_batch(
    sequences: Sequence[Sequence[int]], pad_id: int = 0
) -> tuple[Tensor, Tensor]:
    """Pad a batch of token sequences on the right.

    Returns ``(tokens, lengths)`` where ``tokens`` has shape ``[B, max_len]``
    and ``lengths`` has shape ``[B]``.  Right padding does not affect the
    causal predictions of valid positions; :func:`ecra.losses.sequence_loss`
    additionally masks padded targets out of the loss.
    """

    if not sequences:
        raise ValueError("cannot pad an empty batch")
    if pad_id < 0:
        raise ValueError("pad_id must be non-negative")

    converted = [torch.as_tensor(seq, dtype=torch.long) for seq in sequences]
    for seq in converted:
        if seq.dim() != 1:
            raise ValueError("each sequence must be one-dimensional")
        if seq.numel() == 0:
            raise ValueError("empty sequences are not supported")
        if seq.numel() < 2:
            raise ValueError("each sequence needs at least two tokens")

    lengths = torch.tensor([int(seq.numel()) for seq in converted], dtype=torch.long)
    max_len = int(lengths.max().item())
    tokens = torch.full((len(converted), max_len), pad_id, dtype=torch.long)
    for row, seq in enumerate(converted):
        tokens[row, : seq.numel()] = seq
    return tokens, lengths
