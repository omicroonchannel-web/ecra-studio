"""Language-modelling objective with right-padding masking."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

IGNORE_INDEX = -100


def sequence_loss(
    logits: Tensor,
    targets: Tensor,
    lengths: Optional[Tensor] = None,
    *,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
) -> Tensor:
    """Next-token cross-entropy over a batch of token windows.

    ``logits`` has shape ``[B, T, V]``; ``targets`` is the token window itself
    with shape ``[B, T]``.  Logit at position ``t`` predicts ``targets[:, t+1]``.

    When ``lengths`` is given, tokens beyond each sequence length (right
    padding) are excluded from the loss.  With ``reduction="sum"`` the result
    is the total negative log-likelihood over valid tokens, so dividing by
    the number of valid targets gives a token-weighted mean (this is what
    :func:`ecra.training.evaluate` does).
    """

    if logits.dim() != 3:
        raise ValueError("logits must have shape [B, T, V]")
    if targets.dim() != 2:
        raise ValueError("targets must have shape [B, T]")
    if logits.shape[:2] != targets.shape:
        raise ValueError(
            f"logits batch/time shape {tuple(logits.shape[:2])} does not match "
            f"targets {tuple(targets.shape)}"
        )
    if targets.size(1) < 2:
        raise ValueError("at least two tokens per sequence are required")
    if not 0.0 <= label_smoothing <= 1.0:
        raise ValueError("label_smoothing must be in [0, 1]")
    if reduction not in {"mean", "sum"}:
        raise ValueError("reduction must be 'mean' or 'sum'")

    target = targets[:, 1:].contiguous()
    if lengths is not None:
        lengths_t = torch.as_tensor(lengths, device=targets.device, dtype=torch.long)
        if lengths_t.dim() != 1 or lengths_t.numel() != targets.size(0):
            raise ValueError("lengths must have one entry per batch element")
        positions = torch.arange(1, targets.size(1), device=targets.device).unsqueeze(0)
        valid = positions < lengths_t.unsqueeze(1)
        target = target.masked_fill(~valid, IGNORE_INDEX)

    flat_targets = target.reshape(-1)
    valid_tokens = int((flat_targets != IGNORE_INDEX).sum().item())
    if valid_tokens == 0:
        raise ValueError("no valid next-token targets in this batch")

    flat_logits = logits[:, :-1].reshape(-1, logits.size(-1))
    return F.cross_entropy(
        flat_logits,
        flat_targets,
        ignore_index=IGNORE_INDEX,
        label_smoothing=label_smoothing,
        reduction=reduction,
    )
