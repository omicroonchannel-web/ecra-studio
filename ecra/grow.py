"""Progressive Graft: grow an already-trained ECRA 2.5 with blocks from 3.9.

This is deliberately *growth*, not compression.  The frozen-in-function base is
RetirBas 2.5.  New capacity is added one full RetirBas 3.9 block at a time.
Each added block keeps its native 384-d weights and receives trainable
``96 -> 384`` / ``384 -> 96``
linear bridges.  A learnable scalar gate starts at zero, so at initialisation
the grown model is mathematically identical to 2.5; training can then open each
inserted block gradually.

One model, no router, no teacher at inference.  The wrapped model exposes the
same ``forward`` contract as ECRA and can be loaded by
``load_model_from_checkpoint`` (arch_variant="progressive_graft").
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn

from .model import ECRA, ECRAState, ECRABlock
from .variants import RMSNorm


class GraftedTeacherBlock(nn.Module):
    """One full d=384 RetirBas-3.9 block, bridged into the 96-d stream.

    ``up`` maps the student hidden state to teacher space, the original 3.9
    block runs in its native basis, and ``down`` maps back.  A scalar gate
    multiplies the correction; ``gate=0`` makes the adapter an exact identity.
    """

    def __init__(self, d_student: int = 96, d_teacher: int = 384, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_student = int(d_student)
        self.d_teacher = int(d_teacher)
        self.up = nn.Linear(d_student, d_teacher, bias=False)
        self.block = ECRABlock(
            d_teacher,
            dropout=dropout,
            kernel_sizes=(3, 5, 9, 15),
            dilations=(1, 2, 4, 8),
            pw_hidden_mult=2,
            swiglu=True,
        )
        self.block.ln = RMSNorm(d_teacher)
        self.block.conv_scale = nn.Parameter(torch.ones(d_teacher))
        self.block.gru_scale = nn.Parameter(torch.ones(d_teacher))
        self.down = nn.Linear(d_teacher, d_student, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, state: ECRAState | None = None) -> tuple[torch.Tensor, ECRAState]:
        teacher_input = self.up(x)
        teacher_hidden, new_state = self.block(teacher_input, state)
        delta = self.down(teacher_hidden)
        return x + torch.tanh(self.gate) * delta, new_state


class ECRA_GrowGraft(ECRA):
    """ECRA 2.5 (or a grown stage of it) plus progressive 3.9 block adapters."""

    def __init__(
        self,
        vocab_size: int,
        d: int = 96,
        n_layers: int = 1,
        dropout: float = 0.15,
        seq_len: int = 192,
        kernel_sizes=(3, 5, 9),
        dilations=(1, 2, 4),
        pw_hidden_mult: int = 2,
        swiglu: bool = False,
        graft_source_layers=(),
        teacher_d: int = 384,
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
        )
        self.graft_source_layers = [int(x) for x in graft_source_layers]
        self.grafts = nn.ModuleList(
            [GraftedTeacherBlock(d_student=int(d), d_teacher=int(teacher_d), dropout=float(dropout))
             for _ in self.graft_source_layers]
        )

    def forward(self, idx: torch.Tensor, states=None) -> tuple[torch.Tensor, list[ECRAState]]:
        if idx.dim() != 2:
            raise ValueError(f"idx must have shape [B, T], got {tuple(idx.shape)}")
        if idx.dtype not in (torch.int32, torch.int64):
            raise TypeError("idx must have an integer dtype (torch.long expected)")
        if idx.size(1) == 0:
            raise ValueError("idx must contain at least one token")
        if idx.size(0) == 0:
            raise ValueError("batch size must be positive")

        total_layers = len(self.blocks) + len(self.grafts)
        if states is None:
            previous = [None] * total_layers
        else:
            previous = list(states)
            if len(previous) != total_layers:
                raise ValueError(f"expected {total_layers} states, got {len(previous)}")

        x = self.emb(idx)
        new_states: list[ECRAState] = []
        for i, block in enumerate(self.blocks):
            x, block_state = block(x, previous[i])
            new_states.append(block_state)
        for j, graft in enumerate(self.grafts):
            x, graft_state = graft(x, previous[len(self.blocks) + j])
            new_states.append(graft_state)
        z = self.ln(x)
        logits = self.head(z)
        return logits, new_states


def teacher_block_state(state: dict[str, torch.Tensor], layer: int) -> OrderedDict[str, torch.Tensor]:
    """Extract block ``layer`` from a RetirBas 3.9 state dict under local keys."""
    prefix = f"blocks.{int(layer)}."
    return OrderedDict((key[len(prefix):], value) for key, value in state.items() if key.startswith(prefix))
