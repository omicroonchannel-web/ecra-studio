"""Experiment: ECRA of the RetirBas 1.1.5 size with RMSNorm and 3 MTP heads.

The centre ECRA block (gated causal conv + GRU residuals) is unchanged.
Changes:
  * every LayerNorm is replaced by RMSNorm (pre-norm and final);
  * besides the tied next-token head, two extra untied linear heads predict
    the tokens at offsets +2 and +3 from the same hidden state.
  * training loss averages the 3 next-token cross-entropies (masked);
    validation/test and generation still use the main (+1) head only.

Run from project root:
    python experiments/arch_mtp_rmsnorm.py
Outputs:
    runs/arch_mtp_rmsnorm/seed42/best.pt
    runs/arch_mtp_rmsnorm/seed42/results.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ecra import (
    ECRA,
    EvalMetrics,
    TrainConfig,
    evaluate,
    learning_rate_at_step,
    make_windows,
    pad_batch,
    split_contiguous,
)
from ecra.training import TrainHistory

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "saved_models" / "RetirBas-1.1.5"
OUT_DIR = ROOT / "runs" / "arch_mtp_rmsnorm" / "seed42"
OUT_JSON = OUT_DIR / "results.json"
BASE_VAL = 3.1829640374543025
BASE_TEST = 3.0318920706200787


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
    """ECRA with RMSNorm in every norm and `n_heads` multi-token heads.

    Head 1 is the original tied next-token head.  Extra heads are independent
    bias-free Linear(d, V) layers predicting tokens at offsets +2, +3, ...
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


def mtp_loss(
    logits_list: Sequence[torch.Tensor],
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    loss_weights: Sequence[float],
) -> tuple[torch.Tensor, list[float]]:
    """Masked mean next-token CE for every horizon; returns (total, per-head)."""
    batch, time_steps = tokens.shape
    vocab = logits_list[0].size(-1)
    head_losses: list[torch.Tensor] = []
    for horizon, logits in enumerate(logits_list, start=1):
        if time_steps <= horizon:
            continue
        prediction = logits[:, : time_steps - horizon, :].float().reshape(-1, vocab)
        target = tokens[:, horizon:].reshape(-1)
        positions = torch.arange(horizon, time_steps, device=tokens.device).unsqueeze(0)
        valid = (positions < lengths.unsqueeze(1)).reshape(-1)
        if not bool(valid.any()):
            continue
        ce = F.cross_entropy(prediction, target, reduction="none")
        head_losses.append(ce[valid].sum() / valid.sum())
    if not head_losses:
        raise ValueError("sequence is too short for multi-token targets")
    weights = list(loss_weights)[: len(head_losses)]
    if len(weights) != len(head_losses):
        raise ValueError("loss_weights must cover all active heads")
    weight_sum = float(sum(weights))
    if weight_sum <= 0:
        raise ValueError("loss_weights must sum to a positive number")
    total = sum(weight * loss for weight, loss in zip(weights, head_losses)) / weight_sum
    return total, [float(loss.item()) for loss in head_losses]


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_variant_checkpoint(path: str | Path) -> tuple[ECRA_MTP_RMSNorm, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(checkpoint["model_config"])
    model = ECRA_MTP_RMSNorm(
        vocab_size=int(config["vocab_size"]),
        d=int(config["d"]),
        n_layers=int(config["n_layers"]),
        dropout=float(config["dropout"]),
        seq_len=int(config["seq_len"]),
        kernel_sizes=tuple(config.get("kernel_sizes", (3, 5, 9))),
        dilations=tuple(config.get("dilations", (1, 2, 4))),
        pw_hidden_mult=int(config.get("pw_hidden_mult", 2)),
        mtp_heads=int(checkpoint.get("mtp_n_heads", 3)),
    )
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint


def train_variant(
    model: ECRA_MTP_RMSNorm,
    train_windows: Sequence[Sequence[int]],
    val_windows: Sequence[Sequence[int]],
    cfg: TrainConfig,
    *,
    checkpoint_path: Path,
    checkpoint_extra: dict[str, Any],
    loss_weights: Sequence[float],
    on_eval=None,
) -> TrainHistory:
    """Training loop analogous to train_ecra, using MTP loss and main-head validation."""

    rng = random.Random(cfg.seed)
    if cfg.seed is not None:
        random.seed(cfg.seed)
        torch.manual_seed(int(cfg.seed))

    device = torch.device("cpu")
    model.to(device)
    train = [list(w) for w in train_windows]
    val = [list(w) for w in val_windows]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas), weight_decay=cfg.weight_decay
    )
    steps_per_epoch = math.ceil(len(train) / cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch
    best_loss = float("inf")
    best_step = 0
    best_state: Optional[dict[str, torch.Tensor]] = None
    bad_evaluations = 0
    history: list[dict[str, Any]] = []
    step = 0
    last_eval_step = -1
    train_total = 0.0
    train_tokens = 0
    stopped_early = False
    epochs_run = 0

    def save_best(metrics: EvalMetrics, epoch: int) -> None:
        nonlocal best_state
        best_state = {
            key: value.detach().to("cpu").clone() for key, value in model.state_dict().items()
        }
        payload: dict[str, Any] = dict(checkpoint_extra or {})
        payload.update(
            {
                "format_version": 1,
                "arch_variant": "mtp_rmsnorm",
                "model_config": asdict(model.config),
                "model_state": best_state,
                "mtp_n_heads": model.n_heads,
                "mtp_loss_weights": list(loss_weights),
                "val_loss": metrics.loss,
                "val_perplexity": metrics.perplexity,
                "epoch": epoch,
                "step": step,
            }
        )
        _atomic_save(payload, checkpoint_path)

    def run_evaluation(epoch: int) -> bool:
        nonlocal best_loss, best_step, bad_evaluations, train_total, train_tokens, last_eval_step
        metrics = evaluate(model, val, batch_size=cfg.batch_size, device=device)
        improved = metrics.loss < best_loss - cfg.min_delta
        if improved:
            best_loss = metrics.loss
            best_step = step
            bad_evaluations = 0
            save_best(metrics, epoch)
        else:
            bad_evaluations += 1
        record = {
            "epoch": epoch,
            "step": step,
            "train_loss": (train_total / train_tokens) if train_tokens else None,
            "val_loss": metrics.loss,
            "val_perplexity": metrics.perplexity,
            "val_bits_per_token": metrics.bits_per_token,
            "val_tokens": metrics.tokens,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "improved": improved,
        }
        history.append(record)
        train_total = 0.0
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
            logits_list, _ = model.forward_all_heads(tokens)
            loss, head_losses = mtp_loss(logits_list, tokens, lengths, loss_weights)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"training loss became non-finite at step {step}; try a lower learning rate"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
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
            train_total += float(loss.detach().item()) * n_tokens
            train_tokens += n_tokens
            step += 1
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else OUT_DIR
    out_json = out_dir / "results.json"
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenized_ids = json.loads((SOURCE / "tokenized_ids.json").read_text(encoding="utf-8"))
    tokenizer_data = json.loads((SOURCE / "tokenizer.json").read_text(encoding="utf-8"))
    train_ids, val_ids, test_ids = split_contiguous(tokenized_ids, (0.8, 0.1, 0.1))
    train_windows = make_windows(train_ids, 128)
    val_windows = make_windows(val_ids, 128)
    test_windows = make_windows(test_ids, 128)
    print(f"data: ids={len(tokenized_ids)} windows={len(train_windows)}/{len(val_windows)}/{len(test_windows)}", flush=True)

    seed = int(args.seed)
    torch.manual_seed(seed)
    model = ECRA_MTP_RMSNorm(
        vocab_size=265,
        d=256,
        n_layers=1,
        dropout=0.10,
        seq_len=128,
        mtp_heads=3,
    )
    print(
        f"variant: ECRA d=256, 1 layer, dropout=0.10, RMSNorm, 3 MTP heads; "
        f"params={model.num_parameters()} (baseline RetirBas 1.1.5: 731651)",
        flush=True,
    )
    # The baseline metrics were measured on the same tokenizer/split.
    print(f"baseline RetirBas 1.1.5 val={BASE_VAL:.6f} test={BASE_TEST:.6f}", flush=True)

    cfg = TrainConfig(
        epochs=240,
        batch_size=28,
        lr=3e-4,
        weight_decay=0.01,
        grad_clip=1.0,
        warmup_steps=100,
        min_lr_ratio=0.05,
        label_smoothing=0.0,
        eval_every=100,
        patience=15,
        min_delta=1e-4,
        seed=seed,
    )
    loss_weights = (1.0, 0.5, 0.25)
    checkpoint_path = out_dir / "best.pt"

    def on_eval(record: dict) -> None:
        ep = record["epoch"] + 1
        if record["improved"] or ep <= 2 or ep % 10 == 0:
            print(
                f"ep={ep:3d} step={record['step']:4d} train_loss={record['train_loss']:.5f} "
                f"val={record['val_loss']:.5f} lr={record['lr']:.3e} improved={record['improved']}",
                flush=True,
            )

    history = train_variant(
        model,
        train_windows,
        val_windows,
        cfg,
        checkpoint_path=checkpoint_path,
        checkpoint_extra={
            "tokenizer": tokenizer_data,
            "train_config": asdict(cfg),
            "model_name": "RetirBas MTP3 RMSNorm (experiment)",
        },
        loss_weights=loss_weights,
        on_eval=on_eval,
    )
    val = evaluate(model, val_windows, batch_size=cfg.batch_size, device="cpu").to_dict()
    test = evaluate(model, test_windows, batch_size=cfg.batch_size, device="cpu").to_dict()
    elapsed = time.time() - started
    print(
        f"DONE best_val={history.best_val_loss:.6f} test_loss={test['loss']:.6f} "
        f"test_ppl={test['perplexity']:.4f} best_step={history.best_step} "
        f"epochs={history.epochs_run} stopped_early={history.stopped_early} elapsed={elapsed:.1f}s",
        flush=True,
    )
    result = {
        "experiment": "retirbas115_rmsnorm_mtp3",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "description": "d=256, 1 layer, dropout 0.10; RMSNorm replaces all LayerNorm; 3 multi-token heads (+1,+2,+3)",
        "model_config": asdict(model.config),
        "mtp_n_heads": model.n_heads,
        "mtp_loss_weights": list(loss_weights),
        "parameter_count": model.num_parameters(),
        "baseline": {
            "name": "RetirBas 1.1.5",
            "val": BASE_VAL,
            "test": BASE_TEST,
            "parameter_count": 731651,
        },
        "training": {
            **asdict(cfg),
            "loss": "weighted mean of masked next-token CE for +1,+2,+3 heads",
            "loss_weights": list(loss_weights),
            "optimization": f"same recipe as RetirBas 1.1.5 (seed {seed}, from scratch)",
        },
        "data": {
            "tokenizer": "RetirBas 1.1.5 (vocab 265)",
            "ids": len(tokenized_ids),
            "train_windows": len(train_windows),
            "val_windows": len(val_windows),
            "test_windows": len(test_windows),
        },
        "best_val_loss": history.best_val_loss,
        "best_step": history.best_step,
        "epochs_run": history.epochs_run,
        "steps": history.steps,
        "stopped_early": history.stopped_early,
        "val": val,
        "test": test,
        "elapsed_seconds": elapsed,
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "history": history.history,
    }
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
