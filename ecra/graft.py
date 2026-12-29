"""Spectral Graft: embed a wider/deeper teacher checkpoint into ECRA 2.5.

The mechanism works in weight space only (no teacher at inference):

1. **Token bridge** — find tokens shared by the teacher and student BPE
   vocabularies and fit a ridge latent map ``R`` from the teacher's 384-d
   embedding space into the student's 96-d space.
2. **Spectral block projection** — project every teacher conv/GRU/MLP tensor
   through ``R`` / its pseudoinverse ``R⁺``.  The SwiGLU MLP is compressed to
   the smaller SiLU MLP via an SVD of the effective output map and projection
   of the left SwiGLU branch; this is an approximation, not an exact function-
   preserving transform.
3. **Depth folding** — average the four projected residual blocks into the
   single block of 2.5.
4. **Blend** — insert the compressed teacher block into the 2.5 weights with a
   small strength ``alpha``: ``W = (1-alpha) * W25 + alpha * G39``.

It is deliberately an *initialisation / weight-embedding* mechanism, not a
router: the result has exactly the 2.5 architecture, 188355 parameters and one
state dict.  A raw-text validation check is included in the companion script;
the current direct graft is a starting point for later calibration/fine-tuning,
not an immediate metric win.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from ecra.model import ECRA
from ecra.training import load_model_from_checkpoint


@dataclass
class GraftReport:
    """Shape/tokenizer diagnostics and the chosen blending coefficient."""

    source_vocab_size: int
    target_vocab_size: int
    shared_tokens: int
    source_blocks: int
    target_blocks: int
    target_parameter_count: int
    alpha: float
    ridge: float
    embedding_alignment_error: float
    grafted_tensors: list[str]
    bridge_shape: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def shared_token_pairs(source_vocab: Sequence[str], target_vocab: Sequence[str]) -> list[tuple[int, int]]:
    """Return ``(target_id, source_id)`` pairs for identical token strings."""
    source_index = {token: index for index, token in enumerate(source_vocab)}
    return [(target_id, source_index[token]) for target_id, token in enumerate(target_vocab) if token in source_index]


def fit_latent_bridge(
    source_embeddings: torch.Tensor,
    target_embeddings: torch.Tensor,
    pairs: Sequence[tuple[int, int]],
    ridge: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fit a ridge map ``R``: source 384-d -> target 96-d using shared tokens.

    Embeddings live in linearly corresponding token spaces before any blocks
    are touched, which makes them a natural calibration set for the two latent
    coordinate systems.  Returns ``(R, pinv(R), relative_fit_error)``.
    """
    if not pairs:
        raise ValueError("no shared tokens between source and target vocabularies")
    ti = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    si = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    source = source_embeddings[si].double()
    target = target_embeddings[ti].double()
    gram = source.T @ source
    matrix = gram + float(ridge) * torch.eye(source.shape[1], dtype=torch.float64)
    # target ≈ source @ R^T
    r = torch.linalg.solve(matrix, source.T @ target).T.float()
    r_pinv = torch.linalg.pinv(r)
    residual = torch.linalg.norm(source @ r.double().T - target) / torch.linalg.norm(target)
    return r, r_pinv, float(residual)


def _block_ids(state: dict[str, torch.Tensor]) -> list[int]:
    ids = set()
    prefix = "blocks."
    for key in state:
        if key.startswith(prefix):
            ids.add(int(key.split(".")[1]))
    return sorted(ids)


def _project_one_block(
    source_state: dict[str, torch.Tensor],
    source_layer: int,
    target_state: dict[str, torch.Tensor],
    r: torch.Tensor,
    r_pinv: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compress one source block to the tensor shapes of target block 0."""
    sd = source_state
    td = target_state
    d_s = int(sd[f"blocks.{source_layer}.gate.weight"].shape[1])
    d_t = int(td["blocks.0.gate.weight"].shape[1])
    r64 = r.double()
    rp64 = r_pinv.double()
    diag = r64 * rp64.T  # diag(R diag(w) R⁺) = (R ⊙ R⁺ᵀ) @ w
    out: dict[str, torch.Tensor] = {}

    # Depthwise causal conv taps: diagonal approximation of R diag(w) R⁺.
    target_dw_keys = sorted(
        [k for k in td if k.startswith("blocks.0.dw.")], key=lambda k: int(k.split(".")[3])
    )
    for key in target_dw_keys:
        suffix = key[len("blocks.0.") :]
        source_weight = sd[f"blocks.{source_layer}.{suffix}"][:, 0, :].double()
        mapped = torch.stack([diag @ source_weight[:, tap] for tap in range(source_weight.shape[1])], dim=-1)
        out[suffix] = mapped.float()[:, None, :]

    # Gate: teacher has 4 kernels, student 3.  Keep the first 3 gates and
    # discard the conv15 gate together with the conv15 kernel.
    target_gate_rows = td["blocks.0.gate.weight"].shape[0]
    out["gate.weight"] = (sd[f"blocks.{source_layer}.gate.weight"][:target_gate_rows].double() @ rp64).float()
    out["gate.bias"] = sd[f"blocks.{source_layer}.gate.bias"][:target_gate_rows].float()

    # MLP: source SwiGLU(768) -> target SiLU(192) via a rank-192 SVD of the
    # effective output map and projection of the left SwiGLU branch.
    source_hidden = sd[f"blocks.{source_layer}.pw1.weight"].shape[0] // 2
    target_hidden = td["blocks.0.pw1.weight"].shape[0]  # non-SwiGLU target
    w2 = sd[f"blocks.{source_layer}.pw2.weight"].reshape(d_s, source_hidden).double()
    b2 = sd[f"blocks.{source_layer}.pw2.bias"].double()
    conv_scale = sd[f"blocks.{source_layer}.conv_scale"].double()
    w2 = conv_scale[:, None] * w2
    b2 = conv_scale * b2
    w1 = sd[f"blocks.{source_layer}.pw1.weight"].double()
    b1 = sd[f"blocks.{source_layer}.pw1.bias"].double()
    w1_left = w1[:source_hidden, :, 0]
    w1_gate = w1[source_hidden:, :, 0]
    b1_left = b1[:source_hidden]
    u, singular, vh = torch.linalg.svd(w2, full_matrices=False)
    rank = target_hidden
    out["pw1.weight"] = (vh[:rank] @ w1_left @ rp64).float()[:, :, None]
    out["pw1.bias"] = (vh[:rank] @ b1_left).float()
    out["pw2.weight"] = (r64 @ u[:, :rank] @ torch.diag(singular[:rank])).float()[:, :, None]
    out["pw2.bias"] = (r64 @ b2).float()

    # GRU: transform input/output gates with R and R⁺.
    for suffix in ("weight_ih_l0", "weight_hh_l0"):
        source_weight = sd[f"blocks.{source_layer}.gru.{suffix}"].reshape(3, d_s, d_s).double()
        mapped = torch.stack([r64 @ source_weight[g] @ rp64 for g in range(3)], dim=0)
        out[f"gru.{suffix}"] = mapped.float().reshape(3 * d_t, d_t)
    for suffix in ("bias_ih_l0", "bias_hh_l0"):
        source_bias = sd[f"blocks.{source_layer}.gru.{suffix}"].reshape(3, d_s).double()
        out[f"gru.{suffix}"] = torch.stack([r64 @ source_bias[g] for g in range(3)], dim=0).float().reshape(3 * d_t)

    return out


def graft_state_dicts(
    source_state: dict[str, torch.Tensor],
    target_state: dict[str, torch.Tensor],
    source_vocab: Sequence[str],
    target_vocab: Sequence[str],
    *,
    alpha: float = 0.002,
    ridge: float = 1e-3,
) -> tuple[dict[str, torch.Tensor], GraftReport]:
    """Embed 3.9's block weights into 2.5's single block, one state dict out.

    Only the block parameters of the teacher are transferred.  The target's
    embeddings, LayerNorm weights, final norm and tied head remain the base 2.5
    parameters so the tokenizer/input-output interfaces stay intact.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    source_blocks = _block_ids(source_state)
    target_blocks = _block_ids(target_state)
    if len(source_blocks) != 4 or target_blocks != [0]:
        raise ValueError("this graft is specialized for 4-layer source -> 1-layer target")
    if "blocks.0.pw1.weight" not in target_state or "blocks.0.conv_scale" in target_state:
        raise ValueError("target must be the standard ECRA 2.5 block (SiLU MLP, no LayerScale)")

    pairs = shared_token_pairs(source_vocab, target_vocab)
    r, r_pinv, fit_error = fit_latent_bridge(
        source_state["emb.weight"], target_state["emb.weight"], pairs, ridge=ridge
    )
    projected = [
        _project_one_block(source_state, layer, target_state, r, r_pinv) for layer in source_blocks
    ]
    folded = {
        key: torch.stack([projected_layer[key] for projected_layer in projected], dim=0).mean(dim=0)
        for key in projected[0]
    }

    grafted: dict[str, torch.Tensor] = {key: value.detach().clone() for key, value in target_state.items()}
    grafted_names: list[str] = []
    for suffix, teacher_tensor in folded.items():
        key = f"blocks.0.{suffix}"
        if key not in target_state:
            raise KeyError(f"target has no parameter {key}")
        if tuple(teacher_tensor.shape) != tuple(target_state[key].shape):
            raise ValueError(f"shape mismatch for {key}: {tuple(teacher_tensor.shape)} vs {tuple(target_state[key].shape)}")
        grafted[key] = (1.0 - float(alpha)) * target_state[key] + float(alpha) * teacher_tensor.to(target_state[key].dtype)
        grafted_names.append(key)

    report = GraftReport(
        source_vocab_size=len(source_vocab),
        target_vocab_size=len(target_vocab),
        shared_tokens=len(pairs),
        source_blocks=len(source_blocks),
        target_blocks=len(target_blocks),
        target_parameter_count=int(sum(p.numel() for p in _make_target(target_state).parameters())),
        alpha=float(alpha),
        ridge=float(ridge),
        embedding_alignment_error=float(fit_error),
        grafted_tensors=grafted_names,
        bridge_shape=[int(r.shape[0]), int(r.shape[1])],
    )
    return grafted, report


def _make_target(target_state: dict[str, torch.Tensor]) -> ECRA:
    """Recreate a 2.5-shaped ECRA just to count parameters (no forward call)."""
    n_layers = max(_block_ids(target_state)) + 1
    # Infer the small standard-ECRA config from the tensors themselves.
    vocab_size, d = target_state["emb.weight"].shape
    hidden_mult = int(target_state["blocks.0.pw1.weight"].shape[0] // d)
    # Kernel sizes from each depthwise tensor's last dimension.
    dw = [k for k in target_state if k.startswith("blocks.0.dw.")]
    kernels = tuple(int(target_state[k].shape[-1]) for k in sorted(dw, key=lambda x: int(x.split(".")[3])))
    return ECRA(vocab_size=vocab_size, d=d, n_layers=n_layers, seq_len=128, kernel_sizes=kernels,
                dilations=(1, 2, 4)[: len(kernels)], pw_hidden_mult=hidden_mult, swiglu=False)


def graft_checkpoints(
    source_checkpoint: str | Path,
    target_checkpoint: str | Path,
    source_tokenizer: str | Path,
    target_tokenizer: str | Path,
    output_checkpoint: str | Path,
    *,
    alpha: float = 0.002,
    ridge: float = 1e-3,
) -> GraftReport:
    """Load checkpoints, graft in weight space, and save one 2.5 checkpoint."""
    source_checkpoint = Path(source_checkpoint)
    target_checkpoint = Path(target_checkpoint)
    source_ckpt = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
    target_ckpt = torch.load(target_checkpoint, map_location="cpu", weights_only=True)
    source_vocab = json.loads(Path(source_tokenizer).read_text(encoding="utf-8"))["vocab"]
    target_vocab = json.loads(Path(target_tokenizer).read_text(encoding="utf-8"))["vocab"]
    state, report = graft_state_dicts(
        source_ckpt["model_state"], target_ckpt["model_state"], source_vocab, target_vocab,
        alpha=alpha, ridge=ridge,
    )
    output = dict(target_ckpt)
    output["model_state"] = state
    output["model_name"] = "RetirBas 2.5 Graft39"
    output["model_version"] = "2.5-graft39"
    output["graft"] = report.to_dict()
    output["source_checkpoint"] = str(source_checkpoint).replace("\\", "/")
    output["base_checkpoint"] = str(target_checkpoint).replace("\\", "/")
    out_path = Path(output_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, out_path)
    return report
