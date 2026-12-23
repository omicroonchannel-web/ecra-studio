"""Distil the RetirBas 0.8 five-model ensemble into one 1-layer ECRA.

The student has the original RetirBas 0.6 architecture (d=64, one layer,
60,099 parameters).  It is initialized from a chosen single member (default:
RetirBas 0.8 C = seed 45, the best single by validation loss) and trained to
match the mean ensemble softmax probabilities on the training split only.
Validation selects the best epoch; test is evaluated only once after training.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from torch.nn import functional as F

from ecra import ECRA, evaluate, make_windows, split_contiguous
from ecra.losses import sequence_loss
from ecra.training import learning_rate_at_step, load_model_from_checkpoint
from ecra.yttrium import LoadedModel

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "saved_models" / "RetirBas-0.6"
ENSEMBLE_MANIFEST = ROOT / "saved_models" / "RetirBas-0.8" / "ensemble.json"
DEFAULT_INIT = ROOT / "saved_models" / "RetirBas-0.8" / "C" / "best.pt"
OUT_ROOT = ROOT / "runs" / "distill"
SEQ_LEN = 128
VOCAB_SIZE = 266


def load_data():
    ids = json.loads((SOURCE / "tokenized_ids.json").read_text(encoding="utf-8"))
    train_ids, val_ids, test_ids = split_contiguous(ids, (0.8, 0.1, 0.1))
    train_windows = make_windows(train_ids, SEQ_LEN)
    val_windows = make_windows(val_ids, SEQ_LEN)
    test_windows = make_windows(test_ids, SEQ_LEN)
    return train_windows, val_windows, test_windows


def teacher_ensemble_probs(train_windows, temperature: float = 1.0) -> tuple[torch.Tensor, float]:
    """Return [N, T-1, V] mean teacher softmax probabilities for train windows."""
    teachers_model = LoadedModel.load("RetirBas 0.8", ROOT / "saved_models")
    teachers = teachers_model.models
    tokens = torch.tensor(train_windows, dtype=torch.long)
    out: list[torch.Tensor] = []
    started = time.perf_counter()
    with torch.no_grad():
        for teacher in teachers:
            teacher.eval()
        for start in range(0, tokens.size(0), 38):
            chunk = tokens[start : start + 38]
            average = None
            for teacher in teachers:
                logits, _ = teacher(chunk)
                scaled = logits[:, :-1].float() / temperature
                probs = F.softmax(scaled, dim=-1)
                average = probs if average is None else average + probs
            assert average is not None
            out.append(average / len(teachers))
    result = torch.cat(out, dim=0).contiguous()
    return result, time.perf_counter() - started


def checkpoint_payload(student: ECRA, source_checkpoint: dict, name: str, extra: dict) -> dict:
    payload = {
        "model_name": name,
        "model_config": asdict(student.config),
        "model_state": student.state_dict(),
        "tokenizer": copy.deepcopy(source_checkpoint.get("tokenizer")),
        "distillation": extra,
    }
    return payload


def main(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    train_windows, val_windows, test_windows = load_data()
    tokens_all = torch.tensor(train_windows, dtype=torch.long)
    n_windows = tokens_all.size(0)

    student, init_checkpoint = load_model_from_checkpoint(args.init, map_location="cpu")
    init_val = evaluate(student, val_windows, batch_size=38, device="cpu").to_dict()
    init_test = evaluate(student, test_windows, batch_size=38, device="cpu").to_dict()
    print(
        f"init {args.init} seed={init_checkpoint.get('ensemble_seed', 42)} "
        f"params={student.num_parameters()} val={init_val['loss']:.6f} test={init_test['loss']:.6f} "
        f"ppl={init_test['perplexity']:.4f}",
        flush=True,
    )

    manifest = json.loads(ENSEMBLE_MANIFEST.read_text(encoding="utf-8"))
    em = manifest["ensemble_metrics"]
    print(
        f"teacher ensemble (5 models): val={em['val_loss']:.6f} test={em['test_loss']:.6f} "
        f"ppl={em['test_perplexity']:.4f}",
        flush=True,
    )

    teacher_probs, teacher_seconds = teacher_ensemble_probs(train_windows, temperature=args.temperature)
    print(
        f"teacher probs {tuple(teacher_probs.shape)} ready in {teacher_seconds:.1f}s "
        f"(temperature={args.temperature})",
        flush=True,
    )
    if args.temperature != 1.0:
        # teacher_ensemble_probs already applied temperature before averaging.
        pass

    steps_per_epoch = math.ceil(n_windows / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    torch.manual_seed(args.seed)
    shuffle = torch.Generator().manual_seed(args.seed)

    best_val = init_val["loss"]
    best_epoch = -1
    best_state = copy.deepcopy(student.state_dict())
    stale = 0
    history = []
    started = time.perf_counter()
    step = 0

    for epoch in range(args.epochs):
        student.train()
        perm = torch.randperm(n_windows, generator=shuffle)
        soft_sum = 0.0
        hard_sum = 0.0
        batches = 0
        epoch_started = time.perf_counter()
        for start in range(0, n_windows, args.batch_size):
            idx = perm[start : start + args.batch_size]
            tokens = tokens_all[idx]
            target_probs = teacher_probs[idx]
            lr = learning_rate_at_step(
                step,
                total_steps,
                base_lr=args.lr,
                warmup_steps=args.warmup,
                min_lr_ratio=args.min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            logits, _ = student(tokens)
            log_probs = F.log_softmax(logits[:, :-1].float(), dim=-1)
            soft_loss = -(target_probs * log_probs).sum(dim=-1).mean()
            if args.alpha >= 1.0:
                loss = soft_loss
                hard_loss_value = float("nan")
            else:
                hard_loss = sequence_loss(logits, tokens, reduction="mean")
                loss = args.alpha * soft_loss + (1.0 - args.alpha) * hard_loss
                hard_loss_value = float(hard_loss.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            soft_sum += float(soft_loss.item())
            if math.isfinite(hard_loss_value):
                hard_sum += hard_loss_value
            batches += 1
            step += 1

        val_metrics = evaluate(student, val_windows, batch_size=38, device="cpu").to_dict()
        improved = val_metrics["loss"] < best_val - args.min_delta
        if improved:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(student.state_dict())
            stale = 0
        else:
            stale += 1
        row = {
            "epoch": epoch + 1,
            "step": step,
            "lr": round(lr, 10),
            "train_soft": soft_sum / max(1, batches),
            "train_hard": (hard_sum / batches) if batches and math.isfinite(hard_sum) else None,
            "val_loss": val_metrics["loss"],
            "val_perplexity": val_metrics["perplexity"],
            "best_val": best_val,
            "improved": improved,
            "epoch_seconds": round(time.perf_counter() - epoch_started, 3),
        }
        history.append(row)
        if improved or epoch == 0 or (epoch + 1) % 5 == 0:
            print(
                f"ep {epoch + 1:03d}/{args.epochs} step {step:04d}/{total_steps} lr={lr:.3e} "
                f"soft={row['train_soft']:.5f} hard={row['train_hard']} val={val_metrics['loss']:.6f} "
                f"best={best_val:.6f} improved={improved} stale={stale}",
                flush=True,
            )
        if args.patience > 0 and stale >= args.patience:
            print(f"early stop: no improvement for {stale} epochs", flush=True)
            break

    student.load_state_dict(best_state)
    student.eval()
    final_val = evaluate(student, val_windows, batch_size=38, device="cpu").to_dict()
    final_test = evaluate(student, test_windows, batch_size=38, device="cpu").to_dict()
    elapsed = time.perf_counter() - started
    print(
        f"DONE best_epoch={best_epoch + 1 if best_epoch >= 0 else 0} best_val={best_val:.6f} "
        f"test={final_test['loss']:.6f} ppl={final_test['perplexity']:.4f} elapsed={elapsed:.1f}s",
        flush=True,
    )

    out_ckpt = out_dir / "best.pt"
    extra = {
        "method": "ensemble probability distillation",
        "teacher": "RetirBas 0.8 (5-model seed ensemble)",
        "teacher_ensemble_metrics": em,
        "init": str(args.init),
        "init_val_loss": init_val["loss"],
        "init_test": init_test,
        "distillation_args": vars(args),
        "best_epoch": best_epoch + 1 if best_epoch >= 0 else 0,
        "best_val_loss": best_val,
        "test": final_test,
        "val": final_val,
    }
    torch.save(
        checkpoint_payload(student, init_checkpoint, args.name, extra),
        out_ckpt,
    )
    result = {
        "name": args.name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "init": str(args.init),
        "init_val": init_val,
        "init_test": init_test,
        "teacher_ensemble": em,
        "args": vars(args),
        "best_epoch": best_epoch + 1 if best_epoch >= 0 else 0,
        "best_val": final_val,
        "final_test": final_test,
        "student_parameters": student.num_parameters(),
        "train_windows": len(train_windows),
        "val_windows": len(val_windows),
        "test_windows": len(test_windows),
        "teacher_precompute_seconds": teacher_seconds,
        "elapsed_seconds": elapsed,
        "checkpoint": str(out_ckpt.relative_to(ROOT)),
        "history": history,
    }
    (out_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out_ckpt}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", default=str(DEFAULT_INIT), help="checkpoint for student initialization")
    p.add_argument("--out", required=True, help="directory for best.pt and results.json")
    p.add_argument("--name", default="RetirBas 0.8 distilled")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=38)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=1.0, help="soft-target weight; 1.0 = pure distillation")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--min-delta", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
