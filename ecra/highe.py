"""HighE — a deliberately maximal, pure-convolution ECRA variant.

HighE replaces every GRU residual with a second multi-scale convolutional
stage.  Each block therefore has two residual conv stages:

* stage A — local / dilated bank: kernels (3, 5, 9, 17, 33), dilations (1, 2, 4, 8, 16);
* stage B — global bank: kernels (65, 129, 193), dilation 1.  The 193-wide
  kernel covers the whole 192-token window, giving literal full-context causal
  convolution.

Both stages use RMSNorm, a learned softmax mixture of the depthwise kernels,
SwiGLU pointwise MLP and per-channel LayerScale.  There is no GRU anywhere.
The model keeps the ECRA MTP interface for the existing QA training pipeline.
The huge full-context kernels make this a deliberately expensive “extreme”
experiment, not a drop-in efficiency variant.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .model import CausalDWConv1d, ECRAConfig, ECRAState, ECRA
from .variants import ECRA_MTP_RMSNorm, RMSNorm

LOCAL_KERNELS = (3, 5, 9, 17, 33)
LOCAL_DILATIONS = (1, 2, 4, 8, 16)
GLOBAL_KERNELS = (65, 129, 193)
GLOBAL_DILATIONS = (1, 1, 1)


class HighEConvStage(nn.Module):
    """One RMSNorm → multi-scale depthwise bank → SwiGLU → LayerScale residual."""

    def __init__(
        self,
        d: int,
        dropout: float = 0.15,
        kernel_sizes: Sequence[int] = LOCAL_KERNELS,
        dilations: Sequence[int] = LOCAL_DILATIONS,
        pw_hidden_mult: int = 2,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.dropout = float(dropout)
        self.kernel_sizes = tuple(int(x) for x in kernel_sizes)
        self.dilations = tuple(int(x) for x in dilations)
        if len(self.kernel_sizes) != len(self.dilations) or not self.kernel_sizes:
            raise ValueError("kernel_sizes and dilations must have equal non-zero length")
        self.ln = RMSNorm(self.d)
        self.dw = nn.ModuleList(
            [CausalDWConv1d(self.d, k, dilation=dl) for k, dl in zip(self.kernel_sizes, self.dilations)]
        )
        self.gate = nn.Linear(self.d, len(self.kernel_sizes))
        hidden = int(pw_hidden_mult) * self.d
        self.pw1 = nn.Conv1d(self.d, 2 * hidden, kernel_size=1)
        self.pw2 = nn.Conv1d(hidden, self.d, kernel_size=1)
        self.conv_scale = nn.Parameter(torch.ones(self.d))
        self.drop = nn.Dropout(self.dropout)

    def forward(self, x: Tensor) -> Tensor:
        z = self.ln(x)
        mixed = torch.zeros_like(z)
        gates = torch.softmax(self.gate(z), dim=-1)
        for index, dw in enumerate(self.dw):
            conv_out, _ = dw(z)
            mixed = mixed + gates[..., index : index + 1] * conv_out
        mixed = mixed.transpose(1, 2)
        left, gate = self.pw1(mixed).chunk(2, dim=1)
        mixed = self.pw2(F.silu(left) * gate).transpose(1, 2)
        return x + self.drop(mixed * self.conv_scale)


class HighEBlock(nn.Module):
    """Two pure convolutional stages with no recurrent state."""

    def __init__(self, d: int, dropout: float = 0.15, pw_hidden_mult: int = 2) -> None:
        super().__init__()
        self.stages = nn.ModuleList(
            [
                HighEConvStage(d, dropout, LOCAL_KERNELS, LOCAL_DILATIONS, pw_hidden_mult),
                HighEConvStage(d, dropout, GLOBAL_KERNELS, GLOBAL_DILATIONS, pw_hidden_mult),
            ]
        )

    def forward(self, x: Tensor, state: Optional[ECRAState] = None) -> tuple[Tensor, ECRAState]:
        # Full-window generation never needs the old per-layer conv tails.
        # The deliberately large full-context kernels (up to pad 192) would
        # otherwise keep hundreds of MB alive in returned caches.  HighE is a
        # stateless full-receptive-field model; `state` is accepted for the
        # ECRA block calling convention.
        for stage in self.stages:
            x = stage(x)
        return x, ECRAState(h=None, conv_caches=())


class ECRA_HighE(ECRA_MTP_RMSNorm):
    """ECRA MTP heads + HighE two-stage pure-conv blocks.

    MTP heads / vocab / RMSNorm conventions match ECRA_MTP_RMSNorm, so all QA
    scripts can train HighE unchanged.  Kernel banks are fixed to the extreme
    configuration described in the module docstring.
    """

    def __init__(
        self,
        vocab_size: int,
        d: int = 384,
        n_layers: int = 4,
        dropout: float = 0.15,
        seq_len: int = 192,
        kernel_sizes: Sequence[int] | None = None,
        dilations: Sequence[int] | None = None,
        pw_hidden_mult: int = 2,
        swiglu: bool = True,
        mtp_heads: int = 4,
        rmsnorm_eps: float = 1e-6,
    ) -> None:
        if not swiglu:
            raise ValueError("HighE is defined with SwiGLU")
        all_kernels = tuple(LOCAL_KERNELS + GLOBAL_KERNELS)
        all_dilations = tuple(LOCAL_DILATIONS + GLOBAL_DILATIONS)
        super().__init__(
            vocab_size=vocab_size,
            d=d,
            n_layers=n_layers,
            dropout=dropout,
            seq_len=seq_len,
            kernel_sizes=all_kernels,
            dilations=all_dilations,
            pw_hidden_mult=pw_hidden_mult,
            swiglu=True,
            mtp_heads=mtp_heads,
            rmsnorm_eps=rmsnorm_eps,
        )
        # Replace the ordinary ECRA conv+GRU blocks by two-stage pure-conv blocks.
        self.blocks = nn.ModuleList(
            [HighEBlock(int(d), dropout=float(dropout), pw_hidden_mult=int(pw_hidden_mult)) for _ in range(int(n_layers))]
        )
        # Keep the combined banks in config for discoverability/documentation.
        self.config = ECRAConfig(
            vocab_size=int(vocab_size),
            d=int(d),
            n_layers=int(n_layers),
            dropout=float(dropout),
            seq_len=int(seq_len),
            kernel_sizes=all_kernels,
            dilations=all_dilations,
            pw_hidden_mult=int(pw_hidden_mult),
            swiglu=True,
        )
        self.highe = {
            "local_kernels": list(LOCAL_KERNELS),
            "local_dilations": list(LOCAL_DILATIONS),
            "global_kernels": list(GLOBAL_KERNELS),
            "global_dilations": list(GLOBAL_DILATIONS),
            "stages_per_block": 2,
            "recurrent_branch": None,
            "full_context_kernel": 193,
        }
