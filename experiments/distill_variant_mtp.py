"""Fine-tune the RMSNorm + 3-MTP variant on ensemble probabilities.

Two teachers are supported, each with its own tokenizer:
  * 1.5  : RetirBas 1.5, vocab 265, data from RetirBas 1.1.5;
  * 0.8  : RetirBas 0.8, vocab 266, data from RetirBas 0.6.

The student main (+1) head gets a blend of ensemble soft CE and hard CE
(alpha=0.8); extra MTP heads keep hard next-token losses with weights
0.5/0.25.  Only the main head is evaluated / used for generation.

The 0.8 run requires an already vocabulary-converted student checkpoint.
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
from typing import Any, Optional

import torch
from torch.nn import functional as F

from ecra import EvalMetrics, evaluate, learning_rate_at_step, make_windows, pad_batch, split_contiguous
from ecra.yttrium import LoadedModel
from experiments.arch_mtp_rmsnorm import ECRA_MTP_RMSNorm, load_variant_checkpoint

ROOT = Path(__file__).resolve().parent.parent
DATA = {
    "1.5": {
        "teacher_name": "RetirBas 1.5",
        "data_dir": ROOT / "saved_models" / "RetirBas-1.1.5",
    },
    "0.8": {
        "teacher_name": "RetirBas 0.8",
        "data_dir": ROOT / "saved_models" / "RetirBas-0.6",
    },
}
SEQ_LEN = 128
HORIZONS = 3


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def ensemble_probs(models, train_windows, batch_size: int = 28) -> torch.Tensor:
    """Mean next-token softmax probabilities: [N, T-1, V], float32."""
    tokens = torch.tensor(train_windows, dtype=torch.long)
    out = []
    started = time.perf_counter()
    with torch.no_grad():
        for model in models:
            model.eval()
        for start in range(0, tokens.size(0), batch_size):
            chunk = tokens[start : start + batch_size]
            average = None
            for model in models:
                logits, _ = model(chunk)
                probs = F.softmax(logits[:, :-1].float(), dim=-1)
                average = probs if average is None else average + probs
            assert average is not None
            out.append(average / len(models))
    result = torch.cat(out, dim=0).contiguous()
    print(f"teacher probs ready: {tuple(result.shape)} in {time.perf_counter() - started:.1f}s", flush=True)
    return result


def kd_loss(
    logits_list,
    teacher_probs: torch.Tensor,
    tokens: torch.Tensor,
    alpha: float,
    weights,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Blend soft/hard main-head CE, plus hard auxiliary MTP CE."""
    vocab = logits_list[0].size(-1)
    main_logits = logits_list[0][:, :-1].float()
    log_probs = F.log_softmax(main_logits, dim=-1)
    soft_ce = -(teacher_probs * log_probs).sum(dim=-1).mean()
    head_losses = []
    for horizon, logits in enumerate(logits_list[1:], start=2):
        prediction = logits[:, :-horizon].float().reshape(-1, vocab)
        target = tokens[:, horizon:].reshape(-1)
        head_losses.append(F.cross_entropy(prediction, target))
    # Head losses currently hold horizons 2..3; compute the main +1 hard loss.
    pred_main = logits_list[0][:, :-1].float().reshape(-1, vocab)
    target_main = tokens[:, 1:].reshape(-1)
    hard_main = F.cross_entropy(pred_main, target_main)
    main_mix = alpha * soft_ce + (1.0 - alpha) * hard_main
    total = main_mix + sum(float(w) * loss for w, loss in zip(weights[1:], head_losses))
    total = total / float(sum(weights))
    details = {
        "loss": float(total.detach()),
        "soft_ce": float(soft_ce.detach()),
        "hard_main": float(hard_main.detach()),
        "hard_h2": float(head_losses[0].detach()),
        "hard_h3": float(head_losses[1].detach()),
    }
    return total, details


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", choices=["1.5", "0.8"], required=True)
    parser.add_argument("--init", required=True, help="variant checkpoint compatible with teacher vocab")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--weights", default="1.0,0.5,0.25")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=49)
    args = parser.parse_args()

    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("alpha must be in [0,1]")
    loss_weights = tuple(float(x) for x in args.weights.split(","))
    if len(loss_weights) != HORIZONS:
        raise ValueError("weights must have 3 values")
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = DATA[args.teacher]["data_dir"]
    teacher_name = DATA[args.teacher]["teacher_name"]
    teacher = LoadedModel.load(teacher_name)
    teachers = teacher.models
    tokenized_ids = json.loads((data_dir / "tokenized_ids.json").read_text(encoding="utf-8"))
    tokenizer_data = json.loads((data_dir / "tokenizer.json").read_text(encoding="utf-8"))
    train_ids, val_ids, test_ids = split_contiguous(tokenized_ids, (0.8, 0.1, 0.1))
    train_windows = make_windows(train_ids, SEQ_LEN)
    val_windows = make_windows(val_ids, SEQ_LEN)
    test_windows = make_windows(test_ids, SEQ_LEN)
    tokens_all = torch.tensor(train_windows, dtype=torch.long)
    n_windows = tokens_all.size(0)
    print(
        f"teacher={teacher_name}; student init={args.init}; windows={len(train_windows)}/{len(val_windows)}/{len(test_windows)} "
        f"vocab={teacher.tokenizer.vocab_size}",
        flush=True,
    )

    torch.manual_seed(args.seed)
    model, init_ckpt = load_variant_checkpoint(args.init)
    if model.config.vocab_size != teacher.tokenizer.vocab_size:
        raise ValueError(
            f"vocab mismatch: student={model.config.vocab_size}, teacher={teacher.tokenizer.vocab_size}; "
            "use a converted checkpoint for teacher 0.8"
        )
    init_val = evaluate(model, val_windows, batch_size=28, device="cpu").to_dict()
    init_test = evaluate(model, test_windows, batch_size=28, device="cpu").to_dict()
    print(
        f"init val={init_val['loss']:.6f} test={init_test['loss']:.6f} ppl={init_test['perplexity']:.4f}",
        flush=True,
    )

    teacher_probs = ensemble_probs(teachers, train_windows, batch_size=28)
    if tuple(teacher_probs.shape) != (n_windows, SEQ_LEN - 1, teacher.tokenizer.vocab_size):
        raise RuntimeError("unexpected teacher probability shape")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01
    )
    steps_per_epoch = math.ceil(n_windows / 28)
    total_steps = args.epochs * steps_per_epoch
    rng = random.Random(args.seed)
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
    best_loss = init_val["loss"]
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    history = []
    step = 0
    started = time.time()

    def save_best(val_metrics: EvalMetrics, epoch: int) -> None:
        payload = {
            "format_version": 1,
            "arch_variant": "mtp_rmsnorm",
            "model_config": asdict(model.config),
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "mtp_n_heads": model.n_heads,
            "mtp_loss_weights": list(loss_weights),
            "tokenizer": tokenizer_data,
            "model_name": f"RetirBas MTP3 RMSNorm distilled from {teacher_name}",
            "train_config": {
                "epochs": args.epochs, "lr": args.lr, "alpha": args.alpha,
                "teacher": teacher_name, "seed": args.seed,
            },
            "val_loss": val_metrics.loss,
            "val_perplexity": val_metrics.perplexity,
            "epoch": epoch,
            "step": step,
            "distillation": {
                "teacher": teacher_name,
                "alpha": args.alpha,
                "loss_weights": list(loss_weights),
                "init": str(Path(args.init).resolve().relative_to(ROOT)) if Path(args.init).resolve().is_relative_to(ROOT) else args.init,
            },
        }
        _atomic_save(payload, out_dir / "best.pt")

    for epoch in range(args.epochs):
        model.train()
        order = list(range(n_windows))
        rng.shuffle(order)
        sums = {"loss": 0.0, "soft_ce": 0.0, "hard_main": 0.0, "hard_h2": 0.0, "hard_h3": 0.0}
        batches = 0
        for start in range(0, n_windows, 28):
            idx = order[start : start + 28]
            tokens = tokens_all[idx]
            probs = teacher_probs[idx]
            logits_list, _ = model.forward_all_heads(tokens)
            loss, details = kd_loss(logits_list, probs, tokens, args.alpha, loss_weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = learning_rate_at_step(
                step, total_steps, args.lr, warmup_steps=0, min_lr_ratio=args.min_lr_ratio
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            for key in sums:
                sums[key] += details[key]
            batches += 1
            step += 1
        val_metrics = evaluate(model, val_windows, batch_size=28, device="cpu")
        improved = val_metrics.loss < best_loss - 1e-4
        if improved:
            best_loss = val_metrics.loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            save_best(val_metrics, epoch)
            stale = 0
        else:
            stale += 1
        record = {
            "epoch": epoch + 1,
            "step": step,
            "lr": lr,
            **{k: v / max(1, batches) for k, v in sums.items()},
            "val_loss": val_metrics.loss,
            "val_perplexity": val_metrics.perplexity,
            "improved": improved,
            "best_val": best_loss,
        }
        history.append(record)
        if improved or epoch == 0 or (epoch + 1) % 5 == 0:
            print(
                f"ep={epoch + 1:03d}/{args.epochs} step={step:04d}/{total_steps} lr={lr:.3e} "
                f"loss={record['loss']:.5f} soft={record['soft_ce']:.5f} hard={record['hard_main']:.5f} "
                f"val={val_metrics.loss:.6f} best={best_loss:.6f} improved={improved} stale={stale}",
                flush=True,
            )
        if stale >= args.patience:
            print(f"early stop: {stale} epochs without improvement", flush=True)
            break

    model.load_state_dict(best_state)
    model.eval()
    final_val = evaluate(model, val_windows, batch_size=28, device="cpu").to_dict()
    final_test = evaluate(model, test_windows, batch_size=28, device="cpu").to_dict()
    elapsed = time.time() - started
    print(
        f"DONE teacher={teacher_name} best_epoch={best_epoch} best_val={final_val['loss']:.6f} "
        f"test={final_test['loss']:.6f} ppl={final_test['perplexity']:.4f} elapsed={elapsed:.1f}s",
        flush=True,
    )
    result = {
        "experiment": "distill_arch_mtp_rmsnorm",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "teacher": teacher_name,
        "teacher_vocab": teacher.tokenizer.vocab_size,
        "args": vars(args),
        "init": args.init,
        "init_val": init_val,
        "init_test": init_test,
        "loss_weights": list(loss_weights),
        "best_epoch": best_epoch,
        "best_val": final_val,
        "final_test": final_test,
        "student_parameters": model.num_parameters(),
        "elapsed_seconds": elapsed,
        "checkpoint": str((out_dir / "best.pt").relative_to(ROOT)),
        "history": history,
    }
    (out_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
