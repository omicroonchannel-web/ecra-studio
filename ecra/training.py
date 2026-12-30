"""Training, evaluation and checkpoint utilities for ECRA."""

from __future__ import annotations

import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch
from torch import Tensor

from .data import pad_batch
from .losses import sequence_loss
from .model import ECRA


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation defaults from the ECRA specification."""

    epochs: int = 200
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    warmup_steps: int = 100
    min_lr_ratio: float = 0.05
    label_smoothing: float = 0.0
    # Evaluate every `eval_every` optimizer steps in addition to the end of
    # every epoch.  None means only at epoch boundaries.
    eval_every: Optional[int] = 100
    # Patience is counted in evaluation events, not raw epochs.
    patience: int = 15
    min_delta: float = 1e-4
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.lr < 0:
            raise ValueError("lr must be non-negative")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        betas = tuple(float(b) for b in self.betas)
        if len(betas) != 2 or any(not 0.0 <= b < 1.0 for b in betas):
            raise ValueError("betas must be two values in [0, 1)")
        object.__setattr__(self, "betas", betas)
        if self.grad_clip < 0:
            raise ValueError("grad_clip must be non-negative")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if not 0.0 <= self.label_smoothing <= 1.0:
            raise ValueError("label_smoothing must be in [0, 1]")
        if self.eval_every is not None and self.eval_every < 1:
            raise ValueError("eval_every must be a positive integer or None")
        if self.patience < 1:
            raise ValueError("patience must be >= 1")
        if self.min_delta < 0:
            raise ValueError("min_delta must be non-negative")


@dataclass(frozen=True)
class EvalMetrics:
    loss: float
    perplexity: float
    bits_per_token: float
    tokens: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass
class TrainHistory:
    best_val_loss: float
    best_step: int
    steps: int
    epochs_run: int
    stopped_early: bool
    history: list[dict[str, Any]]


def learning_rate_at_step(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.05,
) -> float:
    """Linear warmup followed by cosine decay to ``base_lr * min_lr_ratio``.

    ``step`` is zero-based.  The last optimizer step (``total_steps - 1``)
    receives exactly the minimum learning rate.
    """

    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")
    if not 0 <= step < total_steps:
        raise ValueError("step must be in [0, total_steps)")
    if base_lr < 0 or warmup_steps < 0 or not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("invalid learning-rate schedule arguments")

    warmup = min(warmup_steps, total_steps)
    min_lr = base_lr * min_lr_ratio
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    if total_steps == warmup:
        return base_lr

    progress = (step + 1 - warmup) / (total_steps - warmup)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def evaluate(
    model: ECRA,
    windows: Sequence[Sequence[int]],
    batch_size: int = 32,
    device: str | torch.device | None = None,
) -> EvalMetrics:
    """Token-weighted evaluation on contiguous windows.

    Every window contributes exactly ``len(window) - 1`` next-token targets.
    The mean negative log-likelihood is accumulated as a sum divided by the
    total number of valid target tokens (never as an average of batch means).
    """

    data = [w.tolist() if hasattr(w, "tolist") else list(w) for w in windows]
    if not data:
        raise ValueError("validation windows are empty")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    total_nll = 0.0
    total_tokens = 0

    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(data), batch_size):
                batch = data[start : start + batch_size]
                tokens, lengths = pad_batch(batch)
                tokens = tokens.to(device)
                lengths = lengths.to(device)
                logits, _ = model(tokens)
                nll = sequence_loss(logits, tokens, lengths, reduction="sum")
                total_nll += float(nll.item())
                total_tokens += int((lengths - 1).sum().item())
    finally:
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("no valid next-token targets for evaluation")
    mean = total_nll / total_tokens
    try:
        perplexity = math.exp(mean)
    except OverflowError:
        perplexity = float("inf")
    return EvalMetrics(
        loss=mean,
        perplexity=perplexity,
        bits_per_token=mean / math.log(2.0),
        tokens=total_tokens,
    )


def _validate_windows(windows: Sequence[Sequence[int]], seq_len: int, name: str) -> list[list[int]]:
    data = [w.tolist() if hasattr(w, "tolist") else list(w) for w in windows]
    if not data:
        raise ValueError(f"{name} windows are empty")
    for i, window in enumerate(data):
        if len(window) < 2:
            raise ValueError(f"{name} window {i} has fewer than two tokens")
        if len(window) > seq_len:
            raise ValueError(
                f"{name} window {i} has length {len(window)} > model seq_len={seq_len}"
            )
    return data


def _atomic_torch_save(payload: dict[str, Any], path: str | os.PathLike[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def train_ecra(
    model: ECRA,
    train_windows: Sequence[Sequence[int]],
    val_windows: Sequence[Sequence[int]],
    config: Optional[TrainConfig] = None,
    *,
    checkpoint_path: str | os.PathLike[str] | None = None,
    checkpoint_extra: Optional[dict[str, Any]] = None,
    on_eval: Optional[Callable[[dict[str, Any]], None]] = None,
    on_step: Optional[Callable[[dict[str, Any]], None]] = None,
    device: str | torch.device | None = None,
) -> TrainHistory:
    """Train ECRA with AdamW, warmup + cosine LR, clipping and early stopping.

    The best validation checkpoint (by mean token loss) is saved whenever it
    improves.  At the end its weights are loaded back into ``model``.

    Optional callbacks:

    * ``on_step(record)`` fires after every optimizer step with ``epoch``
      (zero-based), ``step`` (completed steps, one-based), batch ``loss``,
      ``lr`` and ``grad_norm`` (pre-clipping; ``None`` if clipping is off).
      Exceptions raised by the callback propagate and stop training (used by
      the web studio for cancellation).
    * ``on_eval(record)`` fires at every validation event (same dictionaries
      that are stored in ``history.history``).
    """

    cfg = config or TrainConfig()
    seq_len = model.config.seq_len
    train = _validate_windows(train_windows, seq_len, "train")
    val = _validate_windows(val_windows, seq_len, "validation")

    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    model.to(device)

    if cfg.seed is not None:
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)
    rng = random.Random(cfg.seed)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=tuple(cfg.betas),
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train) / cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch

    best_loss = float("inf")
    best_step = 0
    best_state: Optional[dict[str, Tensor]] = None
    bad_evaluations = 0
    history: list[dict[str, Any]] = []
    step = 0
    last_eval_step = -1
    train_nll = 0.0
    train_tokens = 0
    stopped_early = False
    epochs_run = 0

    def save_best(metrics: EvalMetrics, epoch: int) -> None:
        nonlocal best_state
        best_state = {
            key: value.detach().to("cpu").clone()
            for key, value in model.state_dict().items()
        }
        payload: dict[str, Any] = dict(checkpoint_extra or {})
        payload.update(
            {
                "format_version": 1,
                "model_config": asdict(model.config),
                "model_state": best_state,
                "val_loss": metrics.loss,
                "val_perplexity": metrics.perplexity,
                "epoch": epoch,
                "step": step,
            }
        )
        if checkpoint_path is not None:
            _atomic_torch_save(payload, checkpoint_path)

    def run_evaluation(epoch: int) -> bool:
        """Evaluate, update early stopping, return True if training should stop."""

        nonlocal best_loss, best_step, bad_evaluations, last_eval_step, train_nll, train_tokens
        metrics = evaluate(model, val, batch_size=cfg.batch_size, device=device)
        improved = metrics.loss < best_loss - cfg.min_delta
        if improved:
            best_loss = metrics.loss
            best_step = step
            bad_evaluations = 0
            save_best(metrics, epoch)
        else:
            bad_evaluations += 1

        record: dict[str, Any] = {
            "epoch": epoch,
            "step": step,
            "train_loss": (train_nll / train_tokens) if train_tokens else None,
            "val_loss": metrics.loss,
            "val_perplexity": metrics.perplexity,
            "val_bits_per_token": metrics.bits_per_token,
            "val_tokens": metrics.tokens,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "improved": improved,
        }
        history.append(record)
        train_nll = 0.0
        train_tokens = 0
        last_eval_step = step
        if on_eval is not None:
            on_eval(record)
        return bad_evaluations >= cfg.patience

    for epoch in range(cfg.epochs):
        epochs_run = epoch + 1
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)

        for start in range(0, len(train), cfg.batch_size):
            batch = [train[i] for i in order[start : start + cfg.batch_size]]
            tokens, lengths = pad_batch(batch)
            tokens = tokens.to(device)
            lengths = lengths.to(device)

            logits, _ = model(tokens)
            loss = sequence_loss(
                logits, tokens, lengths, label_smoothing=cfg.label_smoothing
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"training loss became non-finite at step {step}; try a lower learning rate"
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm: Optional[float] = None
            if cfg.grad_clip > 0:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                grad_norm = float(norm.item()) if torch.is_tensor(norm) else float(norm)
            lr = learning_rate_at_step(
                step,
                total_steps,
                cfg.lr,
                warmup_steps=cfg.warmup_steps,
                min_lr_ratio=cfg.min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()

            n_tokens = int((lengths - 1).sum().item())
            train_nll += float(loss.detach().item()) * n_tokens
            train_tokens += n_tokens
            step += 1
            if on_step is not None:
                on_step(
                    {
                        "epoch": epoch,
                        "step": step,
                        "loss": float(loss.detach().item()),
                        "lr": float(lr),
                        "grad_norm": grad_norm,
                    }
                )

            if cfg.eval_every is not None and step % cfg.eval_every == 0:
                if run_evaluation(epoch):
                    stopped_early = True
                    break

        if stopped_early:
            break

        if step != last_eval_step:
            if run_evaluation(epoch):
                stopped_early = True
                break

    if best_state is None:
        raise RuntimeError("training produced no validation evaluations")
    model.load_state_dict(best_state)
    model.to(device)

    return TrainHistory(
        best_val_loss=best_loss,
        best_step=best_step,
        steps=step,
        epochs_run=epochs_run,
        stopped_early=stopped_early,
        history=history,
    )


def load_model_from_checkpoint(
    path: str | os.PathLike[str], map_location: str | torch.device = "cpu"
) -> tuple[ECRA, dict[str, Any]]:
    """Build an :class:`ECRA` from a checkpoint saved by :func:`train_ecra`."""

    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_config" not in checkpoint:
        raise ValueError("not an ECRA checkpoint (missing model_config)")
    if "model_state" not in checkpoint:
        raise ValueError("not an ECRA checkpoint (missing model_state)")

    config = dict(checkpoint["model_config"])
    variant = checkpoint.get("arch_variant")
    if variant in {"mtp_rmsnorm", "mtp_rmsnorm_layerscale"}:
        from .variants import ECRA_MTP_RMSNorm, ECRA_MTP_RMSNormLayerScale

        model_class = ECRA_MTP_RMSNormLayerScale if variant == "mtp_rmsnorm_layerscale" else ECRA_MTP_RMSNorm
        model = model_class(
            vocab_size=int(config["vocab_size"]),
            d=int(config["d"]),
            n_layers=int(config["n_layers"]),
            dropout=float(config["dropout"]),
            seq_len=int(config["seq_len"]),
            kernel_sizes=tuple(config.get("kernel_sizes", (3, 5, 9))),
            dilations=tuple(config.get("dilations", (1, 2, 4))),
            pw_hidden_mult=int(config.get("pw_hidden_mult", 2)),
            swiglu=bool(config.get("swiglu", False)),
            mtp_heads=int(checkpoint.get("mtp_n_heads", 3)),
        )
    elif variant == "progressive_graft":
        from .grow import ECRA_GrowGraft

        model = ECRA_GrowGraft(
            vocab_size=int(config["vocab_size"]),
            d=int(config["d"]),
            n_layers=int(config["n_layers"]),
            dropout=float(config["dropout"]),
            seq_len=int(config["seq_len"]),
            kernel_sizes=tuple(config.get("kernel_sizes", (3, 5, 9))),
            dilations=tuple(config.get("dilations", (1, 2, 4))),
            pw_hidden_mult=int(config.get("pw_hidden_mult", 2)),
            swiglu=bool(config.get("swiglu", False)),
            graft_source_layers=checkpoint.get("graft_source_layers", []),
        )
    elif variant == "highe":
        from .highe import ECRA_HighE

        model = ECRA_HighE(
            vocab_size=int(config["vocab_size"]),
            d=int(config["d"]),
            n_layers=int(config["n_layers"]),
            dropout=float(config["dropout"]),
            seq_len=int(config["seq_len"]),
            pw_hidden_mult=int(config.get("pw_hidden_mult", 2)),
            swiglu=bool(config.get("swiglu", True)),
            mtp_heads=int(checkpoint.get("mtp_n_heads", 4)),
        )
    else:
        model = ECRA(**config)
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint
