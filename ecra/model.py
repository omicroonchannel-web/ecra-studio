"""ECRA: Extreme Conv-RNN Architecture.

A compact causal language model that mixes multi-scale depthwise convolutions,
a learned softmax gate and a GRU residual branch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class ECRAState:
    """State of one ECRA block, sufficient to continue from any position.

    Attributes
    ----------
    h:
        GRU hidden state of shape ``[1, B, d]``.
    conv_caches:
        One cache per depthwise kernel. Each cache has shape
        ``[B, d, (kernel_size - 1) * dilation]`` and holds the last inputs
        needed by the causal convolution. Caches are taken from the
        LayerNorm-ed input ``z`` of the block, exactly what the convolution
        sees during a regular full-window forward pass.

    The original specification mentioned only the GRU hidden state in
    ``states``.  That is not sufficient for exact streaming: without the
    convolutional tail the convolution would see zeros at every new step.
    ECRA therefore returns the richer state below.  The base sliding-window
    generation does not need it at all.
    """

    h: Optional[Tensor]
    conv_caches: tuple[Tensor, ...] = ()


@dataclass(frozen=True)
class ECRAConfig:
    """Model hyper-parameters."""

    vocab_size: int
    d: int = 64
    n_layers: int = 2
    dropout: float = 0.15
    seq_len: int = 128
    kernel_sizes: tuple[int, ...] = (3, 5, 9)
    dilations: tuple[int, ...] = (1, 2, 4)
    pw_hidden_mult: int = 2
    swiglu: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.vocab_size, int) or self.vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer")
        if not isinstance(self.d, int) or self.d < 1:
            raise ValueError("d must be a positive integer")
        if not isinstance(self.n_layers, int) or self.n_layers < 1:
            raise ValueError("n_layers must be a positive integer")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not isinstance(self.seq_len, int) or self.seq_len < 2:
            raise ValueError("seq_len must be an integer >= 2")
        if not isinstance(self.pw_hidden_mult, int) or self.pw_hidden_mult < 1:
            raise ValueError("pw_hidden_mult must be a positive integer")
        if not isinstance(self.swiglu, bool):
            raise ValueError("swiglu must be a boolean")

        kernels = tuple(int(k) for k in self.kernel_sizes)
        dilations = tuple(int(x) for x in self.dilations)
        if not kernels:
            raise ValueError("at least one kernel is required")
        if len(kernels) != len(dilations):
            raise ValueError("kernel_sizes and dilations must have the same length")
        if any(k < 1 for k in kernels) or any(x < 1 for x in dilations):
            raise ValueError("kernel sizes and dilations must be positive")
        object.__setattr__(self, "kernel_sizes", kernels)
        object.__setattr__(self, "dilations", dilations)


def expected_parameter_count(config: ECRAConfig) -> int:
    """Exact trainable-parameter count for an ECRA with ``config``.

    Tied parameters (``emb.weight`` and ``head.weight``) are counted once.
    With the default 3 kernels the per-block formula is
    ``10*d^2 + 31*d + 3`` (for pw_hidden_mult=2); see README for the
    general form and for the correction to the original approximation.
    """

    d = config.d
    hidden = config.pw_hidden_mult * d
    n_kernels = len(config.kernel_sizes)
    kernel_sum = sum(config.kernel_sizes)

    pw1_output = 2 * hidden if config.swiglu else hidden
    per_block = (
        6 * d * d                       # GRU: weight_ih + weight_hh
        + (pw1_output + hidden) * d     # two 1x1 projections
        + (kernel_sum + n_kernels + 9) * d
        + pw1_output                    # pw1 bias
        + n_kernels                     # gate bias
    )
    # bias terms above: LN (2d), gate (M*d + M), pw1 (h*d + h),
    # pw2 (h*d + d), GRU (6d^2 + 6d), DW convs (sum(k) * d).
    return config.vocab_size * d + 2 * d + config.n_layers * per_block


class CausalDWConv1d(nn.Module):
    """Depthwise causal convolution on ``[B, T, D]`` with left padding only.

    ``cache`` is the previous ``(kernel_size - 1) * dilation`` inputs with
    shape ``[B, D, pad]``.  Passing it back makes chunked / single-token
    inference exactly equivalent to a full-sequence forward pass.
    """

    def __init__(self, d: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        if d < 1 or kernel_size < 1 or dilation < 1:
            raise ValueError("d, kernel_size and dilation must be positive")
        self.d = d
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            d,
            d,
            kernel_size,
            dilation=dilation,
            groups=d,
            bias=False,
        )

    def forward(
        self, x: Tensor, cache: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor]:
        if x.dim() != 3:
            raise ValueError("CausalDWConv1d expects x of shape [B, T, D]")
        batch, _, channels = x.shape
        if channels != self.d:
            raise ValueError(f"expected {self.d} channels, got {channels}")

        x_t = x.transpose(1, 2)  # [B, D, T]
        if self.pad == 0:
            return self.conv(x_t).transpose(1, 2), x_t[..., :0]

        if cache is None:
            cache = x.new_zeros((batch, self.d, self.pad))
        else:
            expected = (batch, self.d, self.pad)
            if tuple(cache.shape) != expected:
                raise ValueError(
                    f"conv cache must have shape {expected}, got {tuple(cache.shape)}"
                )
            cache = cache.to(device=x.device, dtype=x.dtype)

        sequence = torch.cat((cache, x_t), dim=-1)  # [B, D, pad + T]
        y = self.conv(sequence)  # causal: pad zeros are already in `cache`
        new_cache = sequence[..., -self.pad :]
        return y.transpose(1, 2), new_cache


class ECRABlock(nn.Module):
    """One ECRA block: gated multi-scale causal conv residual + GRU residual."""

    def __init__(
        self,
        d: int,
        dropout: float = 0.15,
        kernel_sizes: Sequence[int] = (3, 5, 9),
        dilations: Sequence[int] = (1, 2, 4),
        pw_hidden_mult: int = 2,
        swiglu: bool = False,
    ) -> None:
        super().__init__()
        kernels = tuple(kernel_sizes)
        dil = tuple(dilations)
        if len(kernels) != len(dil) or not kernels:
            raise ValueError("kernel_sizes and dilations must be non-empty and equal length")
        if pw_hidden_mult < 1 or d < 1:
            raise ValueError("d and pw_hidden_mult must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not isinstance(swiglu, bool):
            raise ValueError("swiglu must be a boolean")

        self.d = d
        self.swiglu = swiglu
        self.ln = nn.LayerNorm(d)
        self.dw = nn.ModuleList(
            [CausalDWConv1d(d, k, dilation=dl) for k, dl in zip(kernels, dil)]
        )
        self.gate = nn.Linear(d, len(kernels))
        hidden = pw_hidden_mult * d
        self.pw1 = nn.Conv1d(d, 2 * hidden if swiglu else hidden, kernel_size=1)
        self.pw2 = nn.Conv1d(hidden, d, kernel_size=1)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: Tensor, state: Optional[ECRAState] = None
    ) -> tuple[Tensor, ECRAState]:
        if state is None:
            h: Optional[Tensor] = None
            caches: tuple[Optional[Tensor], ...] = (None,) * len(self.dw)
        else:
            if not isinstance(state, ECRAState):
                raise TypeError(
                    "state must be an ECRAState returned by a previous forward pass"
                )
            h = state.h
            if len(state.conv_caches) != len(self.dw):
                raise ValueError(
                    "ECRAState.conv_caches must contain one cache per convolution; "
                    "obtain states from ECRA.forward(...)"
                )
            caches = state.conv_caches

        z = self.ln(x)

        convs = []
        new_caches = []
        for dw, cache in zip(self.dw, caches):
            conv_out, new_cache = dw(z, cache)
            convs.append(conv_out)
            new_caches.append(new_cache)

        g = torch.softmax(self.gate(z), dim=-1)  # [B, T, K]
        conv = torch.zeros_like(z)
        for i, conv_out in enumerate(convs):
            conv = conv + g[..., i : i + 1] * conv_out

        conv = conv.transpose(1, 2)
        if self.swiglu:
            left, gate = self.pw1(conv).chunk(2, dim=1)
            conv = self.pw2(F.silu(left) * gate)
        else:
            conv = self.pw2(F.silu(self.pw1(conv)))
        conv = conv.transpose(1, 2)

        if hasattr(self, "conv_scale"):
            conv = conv * self.conv_scale
        x = x + self.drop(conv)  # residual #1

        rnn_out, new_h = self.gru(x, h)
        if hasattr(self, "gru_scale"):
            rnn_out = rnn_out * self.gru_scale
        x = x + self.drop(rnn_out)  # residual #2

        return x, ECRAState(h=new_h, conv_caches=tuple(new_caches))


class ECRA(nn.Module):
    """Extreme Conv-RNN Architecture language model.

    Parameters follow the specification.  All arguments after ``dropout`` are
    optional extensions: ``seq_len`` is the intended training/inference
    window, ``kernel_sizes``/``dilations`` control the convolutional scales,
    and ``pw_hidden_mult`` the width of the pointwise (1x1) MLP.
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
    ) -> None:
        super().__init__()
        config = ECRAConfig(
            vocab_size=vocab_size,
            d=d,
            n_layers=n_layers,
            dropout=dropout,
            seq_len=seq_len,
            kernel_sizes=tuple(kernel_sizes),
            dilations=tuple(dilations),
            pw_hidden_mult=pw_hidden_mult,
            swiglu=swiglu,
        )
        self.config = config
        self.vocab_size = config.vocab_size

        self.emb = nn.Embedding(config.vocab_size, config.d)
        self.blocks = nn.ModuleList(
            [
                ECRABlock(
                    config.d,
                    dropout=config.dropout,
                    kernel_sizes=config.kernel_sizes,
                    dilations=config.dilations,
                    pw_hidden_mult=config.pw_hidden_mult,
                    swiglu=config.swiglu,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.ln = nn.LayerNorm(config.d)
        self.head = nn.Linear(config.d, config.vocab_size, bias=False)

        # Weight tying: the very same Parameter object is used by head and emb.
        self.head.weight = self.emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                if module is self.head:  # tied: never re-initialise it
                    continue
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # nn.GRU keeps its PyTorch default initialisation (orthogonal recurrent
        # weights and uniform input weights).

    def num_parameters(self) -> int:
        """Number of trainable parameters, counting tied weights once."""

        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self, idx: Tensor, states: Optional[Sequence[Optional[ECRAState]]] = None
    ) -> tuple[Tensor, list[ECRAState]]:
        """Compute next-token logits.

        Parameters
        ----------
        idx:
            ``[B, T]`` integer token ids.
        states:
            Optional list of one :class:`ECRAState` per layer (as returned by
            a previous call).  ``None`` starts a fresh sequence.

        Returns
        -------
        logits:
            ``[B, T, V]`` float32 scores for the next token at every position.
        states:
            New list of ``N`` :class:`ECRAState` objects.  Pass them back
            together with the next chunk of tokens to continue exactly.
        """

        if idx.dim() != 2:
            raise ValueError(f"idx must have shape [B, T], got {tuple(idx.shape)}")
        if idx.dtype not in (torch.int32, torch.int64):
            raise TypeError("idx must have an integer dtype (torch.long expected)")
        if idx.size(1) == 0:
            raise ValueError("idx must contain at least one token")
        batch = idx.size(0)
        if batch == 0:
            raise ValueError("batch size must be positive")

        if states is None:
            previous: list[Optional[ECRAState]] = [None] * len(self.blocks)
        else:
            previous = list(states)
            if len(previous) != len(self.blocks):
                raise ValueError(
                    f"expected {len(self.blocks)} states, got {len(previous)}"
                )

        x = self.emb(idx)  # [B, T, d]
        new_states: list[ECRAState] = []
        for block, state in zip(self.blocks, previous):
            x, block_state = block(x, state)
            new_states.append(block_state)

        x = self.ln(x)
        logits = self.head(x)  # [B, T, V]
        return logits, new_states
