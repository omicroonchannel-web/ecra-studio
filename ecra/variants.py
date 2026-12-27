"""Experimental ECRA architecture variants.

These models keep the ECRA backbone (gated causal convolution + GRU residuals)
and add optional features.  They are loadable by ``load_model_from_checkpoint``
when a checkpoint carries ``arch_variant = "mtp_rmsnorm"``.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import torch
from torch import nn

from .model import ECRA


class RMSNorm(nn.Module):
    """Root-mean-square normalisation with a learnable per-channel scale."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * scale).to(x.dtype) * self.weight


class ECRA_MTP_RMSNorm(ECRA):
    """ECRA with RMSNorm in every norm and ``mtp_heads`` multi-token heads.

    Head 1 is the original tied next-token head.  Extra heads are independent
    bias-free ``Linear(d, V)`` layers predicting tokens at offsets +2, +3, ...
    """

    def __init__(
        self,
        vocab_size: int,
        d: int = 64,
        n_layers: int = 2,
        dropout: float = 0.15,
        seq_len: int = 128,
        kernel_sizes: Sequence[int] = (3, 5, 9),
        dilations: Sequence[int] = (1, 2, 4),
        pw_hidden_mult: int = 2,
        swiglu: bool = False,
        mtp_heads: int = 3,
        rmsnorm_eps: float = 1e-6,
    ) -> None:
        if mtp_heads < 1:
            raise ValueError("mtp_heads must be >= 1")
        super().__init__(
            vocab_size=vocab_size,
            d=d,
            n_layers=n_layers,
            dropout=dropout,
            seq_len=seq_len,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            pw_hidden_mult=pw_hidden_mult,
            swiglu=swiglu,
        )
        self.n_heads = int(mtp_heads)
        for block in self.blocks:
            block.ln = RMSNorm(d, eps=rmsnorm_eps)
        self.ln = RMSNorm(d, eps=rmsnorm_eps)
        self.extra_heads = nn.ModuleList(
            [nn.Linear(d, vocab_size, bias=False) for _ in range(self.n_heads - 1)]
        )
        # Start auxiliary heads from the same embedding matrix as the tied head.
        with torch.no_grad():
            for head in self.extra_heads:
                head.weight.copy_(self.emb.weight)

    def forward_all_heads(
        self, idx: torch.Tensor, states: Optional[Sequence[Any]] = None
    ) -> tuple[list[torch.Tensor], list[Any]]:
        """Return logits for targets +1, +2, ..., +mtp_heads from one backbone pass."""
        if idx.dim() != 2:
            raise ValueError(f"idx must have shape [B, T], got {tuple(idx.shape)}")
        batch = idx.size(0)
        if batch == 0:
            raise ValueError("batch size must be positive")
        if idx.size(1) == 0:
            raise ValueError("idx must contain at least one token")
        if states is None:
            previous = [None] * len(self.blocks)
        else:
            previous = list(states)
            if len(previous) != len(self.blocks):
                raise ValueError(f"expected {len(self.blocks)} states, got {len(previous)}")
        x = self.emb(idx)
        new_states = []
        for block, state in zip(self.blocks, previous):
            x, block_state = block(x, state)
            new_states.append(block_state)
        z = self.ln(x)
        logits = [self.head(z)]
        logits.extend(head(z) for head in self.extra_heads)
        return logits, new_states


class ECRA_MTP_RMSNormLayerScale(ECRA_MTP_RMSNorm):
    """ECRA-MTP-RMSNorm with learnable per-channel residual scales.

    Each block gets two diagonal scale vectors (conv branch and GRU branch),
    initialized to one.  This is the LayerScale/ReZero-style residual
    stabilization: existing checkpoint weights can be loaded unchanged into
    this variant, then the scales can adapt during training.  It adds only
    ``2 * d * n_layers`` trainable parameters.
    """

    def __init__(
        self,
        vocab_size: int,
        d: int = 64,
        n_layers: int = 2,
        dropout: float = 0.15,
        seq_len: int = 128,
        kernel_sizes: Sequence[int] = (3, 5, 9),
        dilations: Sequence[int] = (1, 2, 4),
        pw_hidden_mult: int = 2,
        swiglu: bool = False,
        mtp_heads: int = 3,
        rmsnorm_eps: float = 1e-6,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            d=d,
            n_layers=n_layers,
            dropout=dropout,
            seq_len=seq_len,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            pw_hidden_mult=pw_hidden_mult,
            swiglu=swiglu,
            mtp_heads=mtp_heads,
            rmsnorm_eps=rmsnorm_eps,
        )
        for block in self.blocks:
            block.conv_scale = nn.Parameter(torch.ones(d))
            block.gru_scale = nn.Parameter(torch.ones(d))
