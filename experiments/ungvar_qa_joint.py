"""Joint QA + non-QA fine-tuning for Ungvar.

The previous QA-only SFT (`RetirBas 3.0`) lost a lot of general language
modelling quality on the raw Ungvar corpus.  This experiment starts from
RetirBas 2.0 and every optimizer step combines:

  * answer-only cross-entropy on one QA batch (Ungvar QA v1 train split);
  * standard next-token cross-entropy on a replay batch of raw Ungvar tokens
    (the original RetirBas 2.0 train split).

Validation monitors both losses and selects the checkpoint by
``qa_loss + lm_weight * raw_loss``.  The QA test split and the raw held-out
windows are both evaluated at the end.

Example:
    python experiments/ungvar_qa_joint.py --out runs/ungvar_qa/joint_v1 --epochs 80
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from ecra import evaluate, load_model_from_checkpoint, make_windows, split_contiguous
from ecra.data import pad_batch
from ecra.losses import sequence_loss
from ecra.training import TrainConfig, learning_rate_at_step
from experiments.ungvar_qa_sft import (
    DEFAULT_BASE,
    DEFAULT_DATA,
    DEFAULT_TOKENIZER,
    build_items,
    collate,
    evaluate_answer_loss,
    evaluate_generation,
    load_records,
    load_tokenizer,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_IDS = ROOT / "saved_models" / "RetirBas-2.0" / "tokenized_ids.json"


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def evaluate_joint(
    model: Any,
    qa_items: Sequence[dict[str, Any]],
    raw_windows: Sequence[Sequence[int]],
    batch_size: int,
    lm_weight: float,
    device: torch.device,
) -> dict[str, Any]:
    qa = evaluate_answer_loss(model, qa_items, batch_size, device)
    lm_metrics = evaluate(model, raw_windows, batch_size=batch_size, device=device).to_dict()
    return {
        "qa": qa,
        "lm": lm_metrics,
        "combined_loss": qa["loss"] + lm_weight * lm_metrics["loss"],
    }


def train_joint(
    model: Any,
    qa_train: Sequence[dict[str, Any]],
    qa_val: Sequence[dict[str, Any]],
    raw_train: Sequence[Sequence[int]],
    raw_val: Sequence[Sequence[int]],
    config: TrainConfig,
    lm_weight: float,
    lm_batch_size: int,
    tokenizer: Any,
    checkpoint_path: Path,
    base_checkpoint: Path,
    data_path: Path,
    raw_ids_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.time()
    device = torch.device("cpu")
    model.to(device)
    if config.seed is not None:
        random.seed(config.seed)
        torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, betas=config.betas, weight_decay=config.weight_decay)
    steps_per_epoch = math.ceil(len(qa_train) / config.batch_size)
    total_steps = config.epochs * steps_per_epoch
    best_loss = float("inf")
    best_step = 0
    best_qa_metrics: dict[str, Any] | None = None
    best_lm_metrics: dict[str, Any] | None = None
    best_state = None
    bad_evaluations = 0
    history: list[dict[str, Any]] = []
    step = 0
    last_eval_step = -1
    train_qa_nll = 0.0
    train_qa_tokens = 0
    train_lm_nll = 0.0
    train_lm_batches = 0
    stopped_early = False
    epochs_run = 0
    initial = evaluate_joint(model, qa_val, raw_val, config.batch_size, lm_weight, device)
    print(
        f"initial: qa_val={initial['qa']['loss']:.4f} raw_val={initial['lm']['loss']:.4f} "
        f"combined={initial['combined_loss']:.4f}",
        flush=True,
    )

    def save_best(qa_metrics: dict[str, Any], lm_metrics: dict[str, Any], epoch: int) -> None:
        nonlocal best_state
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        payload = {
            "format_version": 1,
            "model_config": asdict(model.config),
            "model_state": best_state,
            "model_name": "Ungvar QA joint (RetirBas 2.0 base)",
            "model_version": "joint-v1",
            "arch_variant": "standard_ecra",
            "val_loss": qa_metrics["loss"],
            "val_qa_loss": qa_metrics["loss"],
            "val_raw_loss": lm_metrics["loss"],
            "val_combined_loss": qa_metrics["loss"] + lm_weight * lm_metrics["loss"],
            "epoch": epoch,
            "step": step,
            "qa": {
                "format": "K: <context>\\nQ: <question>\\nA: <answer>\\n",
                "answer_only_loss": True,
                "raw_replay": True,
                "lm_weight": lm_weight,
                "data": str(data_path),
                "raw_tokenized_ids": str(raw_ids_path),
                "base_checkpoint": str(base_checkpoint),
            },
            "tokenizer": tokenizer.to_dict(),
            "train_config": asdict(config),
        }
        atomic_torch_save(payload, checkpoint_path)

    def run_eval(epoch: int) -> bool:
        nonlocal best_loss, best_step, best_state, best_qa_metrics, best_lm_metrics
        nonlocal bad_evaluations, last_eval_step, train_qa_nll, train_qa_tokens, train_lm_nll, train_lm_batches
        metrics = evaluate_joint(model, qa_val, raw_val, config.batch_size, lm_weight, device)
        combined = metrics["combined_loss"]
        improved = combined < best_loss - config.min_delta
        if improved:
            best_loss = combined
            best_step = step
            best_qa_metrics = metrics["qa"]
            best_lm_metrics = metrics["lm"]
            save_best(metrics["qa"], metrics["lm"], epoch)
            bad_evaluations = 0
        else:
            bad_evaluations += 1
        record = {
            "epoch": epoch,
            "step": step,
            "train_qa_loss": (train_qa_nll / train_qa_tokens) if train_qa_tokens else None,
            "train_lm_loss": (train_lm_nll / train_lm_batches) if train_lm_batches else None,
            "qa_val_loss": metrics["qa"]["loss"],
            "raw_val_loss": metrics["lm"]["loss"],
            "combined_val_loss": combined,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "improved": improved,
        }
        history.append(record)
        print(
            f"epoch={epoch + 1:3d} step={step:4d} qa_train={record['train_qa_loss']:.4f} "
            f"raw_train={record['train_lm_loss']:.4f} qa_val={metrics['qa']['loss']:.4f} "
            f"raw_val={metrics['lm']['loss']:.4f} combined={combined:.4f} "
            f"lr={record['lr']:.3e} improved={improved}",
            flush=True,
        )
        train_qa_nll = 0.0
        train_qa_tokens = 0
        train_lm_nll = 0.0
        train_lm_batches = 0
        last_eval_step = step
        return bad_evaluations >= config.patience

    for epoch in range(config.epochs):
        epochs_run = epoch + 1
        model.train()
        order = list(range(len(qa_train)))
        rng.shuffle(order)
        for start in range(0, len(qa_train), config.batch_size):
            qa_batch = [qa_train[i] for i in order[start : start + config.batch_size]]
            input_ids, targets = collate(qa_batch, device)
            logits, _ = model(input_ids)
            qa_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum")
            qa_tokens = int((targets != -100).sum().item())
            qa_loss = qa_sum / max(qa_tokens, 1)

            lm_batch = rng.sample(list(raw_train), k=min(lm_batch_size, len(raw_train)))
            lm_tokens, lm_lengths = pad_batch(lm_batch)
            lm_tokens = lm_tokens.to(device)
            lm_lengths = lm_lengths.to(device)
            lm_logits, _ = model(lm_tokens)
            lm_loss = sequence_loss(lm_logits, lm_tokens, lm_lengths)

            loss = qa_loss + lm_weight * lm_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite joint loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            lr = learning_rate_at_step(step, total_steps, config.lr, warmup_steps=config.warmup_steps, min_lr_ratio=config.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()

            train_qa_nll += float(qa_loss.detach().item()) * qa_tokens
            train_qa_tokens += qa_tokens
            train_lm_nll += float(lm_loss.detach().item())
            train_lm_batches += 1
            step += 1
            if config.eval_every is not None and step % config.eval_every == 0:
                if run_eval(epoch):
                    stopped_early = True
                    break
        if stopped_early:
            break
        if step != last_eval_step:
            if run_eval(epoch):
                stopped_early = True
                break

    if best_state is None:
        raise RuntimeError("joint training produced no validation evaluations")
    model.load_state_dict(best_state)
    model.eval()
    elapsed = time.time() - started
    print("evaluating greedy QA answers after joint fine-tuning...", flush=True)
    val_generation = evaluate_generation(model, qa_val, tokenizer, 24)
    # The test QA split is filled by main through TEST_QA_ITEMS.
    test_generation = evaluate_generation(model, TEST_QA_ITEMS, tokenizer, 24)
    result = {
        "best_combined_loss": best_loss,
        "best_qa_val_loss": best_qa_metrics["loss"],
        "best_raw_val_loss": best_lm_metrics["loss"],
        "best_step": best_step,
        "best_epoch": next((row["epoch"] + 1 for row in history if row["step"] == best_step), None),
        "steps": step,
        "epochs_run": epochs_run,
        "stopped_early": stopped_early,
        "elapsed_seconds": elapsed,
        "initial": initial,
        "history": history,
        "val_generation": val_generation,
        "test_generation": test_generation,
        "config": asdict(config),
        "lm_weight": lm_weight,
        "lm_batch_size": lm_batch_size,
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
    }
    return result, initial


TEST_QA_ITEMS: list[dict[str, Any]] = []


def main() -> int:
    global TEST_QA_ITEMS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--raw-ids", type=Path, default=DEFAULT_RAW_IDS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lm-batch-size", type=int, default=16)
    parser.add_argument("--lm-weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(args.tokenizer)
    records = load_records(args.data)
    all_items = build_items(records, tokenizer)
    splits = {name: [item for item in all_items if item["split"] == name] for name in ("train", "validation", "test")}
    TEST_QA_ITEMS = splits["test"]
    max_len = max(len(item["input_ids"]) for item in all_items)
    max_prompt_len = max(len(item["prompt_ids"]) for item in all_items)

    raw_ids = json.loads(args.raw_ids.read_text(encoding="utf-8"))
    _, raw_val_ids, raw_test_ids = split_contiguous(raw_ids, (0.8, 0.1, 0.1))
    # Train replay windows are exactly the non-QA windows used for RetirBas 2.0.
    raw_train_ids, _, _ = split_contiguous(raw_ids, (0.8, 0.1, 0.1))
    seq_len = 128
    raw_train = make_windows(raw_train_ids, seq_len)
    raw_val = make_windows(raw_val_ids, seq_len)
    raw_test = make_windows(raw_test_ids, seq_len)
    model, checkpoint = load_model_from_checkpoint(args.base, map_location="cpu")
    if max_prompt_len > model.config.seq_len:
        raise ValueError(f"longest QA prompt {max_prompt_len} > model seq_len={model.config.seq_len}")
    print(
        f"QA train/val/test={len(splits['train'])}/{len(splits['validation'])}/{len(splits['test'])}; "
        f"raw windows train/val/test={len(raw_train)}/{len(raw_val)}/{len(raw_test)}; "
        f"max QA len={max_len}; lm_weight={args.lm_weight}; raw batch={args.lm_batch_size}; "
        f"params={model.num_parameters()}",
        flush=True,
    )
    save_json(
        out / "data_summary.json",
        {
            "qa_data": str(args.data),
            "qa_splits": {k: len(v) for k, v in splits.items()},
            "raw_ids": str(args.raw_ids),
            "raw_windows": {"train": len(raw_train), "val": len(raw_val), "test": len(raw_test)},
            "raw_seq_len": seq_len,
            "lm_weight": args.lm_weight,
            "lm_batch_size": args.lm_batch_size,
            "qa_max_input_tokens": max_len,
            "base_model": str(args.base),
        },
    )

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        eval_every=args.eval_every,
        patience=args.patience,
        min_delta=args.min_delta,
        seed=args.seed,
    )
    checkpoint_path = out / "best.pt"
    result, initial = train_joint(
        model,
        splits["train"],
        splits["validation"],
        raw_train,
        raw_val,
        config,
        args.lm_weight,
        args.lm_batch_size,
        tokenizer,
        checkpoint_path,
        args.base,
        args.data,
        args.raw_ids,
    )
    # Final metrics on both held-out tasks.
    qa_test_loss = evaluate_answer_loss(model, splits["test"], args.batch_size, torch.device("cpu"))
    raw_test_metrics = evaluate(model, raw_test, batch_size=args.batch_size, device="cpu").to_dict()
    raw_val_metrics = evaluate(model, raw_val, batch_size=args.batch_size, device="cpu").to_dict()
    qa_val_metrics = evaluate_answer_loss(model, splits["validation"], args.batch_size, torch.device("cpu"))
    # Persist de-identified predictions (prompts are part of the QA data).
    predictions = []
    for gen in (result["val_generation"], result["test_generation"]):
        predictions.extend(gen.pop("_predictions"))
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "tokenizer.json").write_text(json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    results = {
        "experiment": "ungvar_qa_joint_qa_plus_raw",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_model": str(args.base),
        "qa_data": str(args.data),
        "raw_tokenized_ids": str(args.raw_ids),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "lm_weight": args.lm_weight,
        "lm_batch_size": args.lm_batch_size,
        "train_config": asdict(config),
        "initial": initial,
        "train_result": result,
        "final_metrics": {
            "qa_val": qa_val_metrics,
            "qa_test": qa_test_loss,
            "raw_val": raw_val_metrics,
            "raw_test": raw_test_metrics,
        },
    }
    save_json(out / "results.json", results)
    print(
        f"JOINT DONE: best_combined={result['best_combined_loss']:.4f} "
        f"qa_val={result['best_qa_val_loss']:.4f} raw_val={result['best_raw_val_loss']:.4f} "
        f"best_step={result['best_step']} best_epoch={result['best_epoch']} "
        f"qa_val_F1={result['val_generation']['token_f1']:.4f} qa_val_EM={result['val_generation']['exact_match']:.4f}",
        flush=True,
    )
    print(
        f"final QA test loss={qa_test_loss['loss']:.4f} QA test F1={result['test_generation']['token_f1']:.4f} "
        f"QA test EM={result['test_generation']['exact_match']:.4f} raw_val={raw_val_metrics['loss']:.4f} raw_test={raw_test_metrics['loss']:.4f}",
        flush=True,
    )
    print(f"saved {out / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
