"""Supervised fine-tuning for Ungvar QA v1 with RetirBas 2.0.

The task is generative QA: the model sees a question (and context when present)
and must produce the answer.  Loss is computed only on answer tokens; prompt
tokens are masked with -100.  Evaluation reports answer NLL plus exact match
and token-level F1 from greedy generation.

Examples:
    python experiments/ungvar_qa_sft.py --out runs/ungvar_qa/baseline --eval-only
    python experiments/ungvar_qa_sft.py --out runs/ungvar_qa/sft_v1 --epochs 80
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
import unicodedata
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from ecra import generate, load_model_from_checkpoint
from ecra.bpe import BPETokenizer
from ecra.training import TrainConfig, learning_rate_at_step

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "ungvar_qa" / "ungvar_qa_v1.jsonl"
DEFAULT_BASE = ROOT / "saved_models" / "RetirBas-2.0" / "best.pt"
DEFAULT_TOKENIZER = ROOT / "saved_models" / "RetirBas-2.0" / "tokenizer.json"


def load_tokenizer(path: Path = DEFAULT_TOKENIZER) -> BPETokenizer:
    return BPETokenizer.from_dict(json.loads(path.read_text(encoding="utf-8")))


def format_prompt(record: dict[str, Any]) -> str:
    context = record.get("context")
    prefix = f"K: {context}\n" if context else ""
    return prefix + f"Q: {record['question']}\nA: "


def load_records(path: Path = DEFAULT_DATA) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: set[str] = set()
    for row in rows:
        if row["id"] in seen:
            raise ValueError(f"duplicate QA id: {row['id']}")
        seen.add(row["id"])
    return rows


def build_items(records: Sequence[dict[str, Any]], tokenizer: BPETokenizer) -> list[dict[str, Any]]:
    """Tokenize QA records and build next-token inputs with prompt-masked targets."""
    items: list[dict[str, Any]] = []
    for record in records:
        prompt = format_prompt(record)
        answer_text = record["answer"] + "\n"
        prompt_ids = tokenizer.encode(prompt)
        answer_ids = tokenizer.encode(answer_text)
        ids = prompt_ids + answer_ids
        targets = [-100] * (len(ids) - 1)
        # Target at position t predicts ids[t+1].  The first answer token is
        # ids[len(prompt_ids)], so answer supervision starts at index p-1.
        for position in range(len(prompt_ids) - 1, len(targets)):
            targets[position] = ids[position + 1]
        n_answer_tokens = sum(1 for target in targets if target != -100)
        if n_answer_tokens != len(answer_ids):
            raise AssertionError("answer-token mask is misaligned")
        items.append(
            {
                **record,
                "prompt": prompt,
                "answer_text": answer_text,
                "prompt_ids": prompt_ids,
                "answer_ids": answer_ids,
                "input_ids": ids[:-1],
                "targets": targets,
                "n_answer_tokens": n_answer_tokens,
            }
        )
    return items


def collate(items: Sequence[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(item["input_ids"]) for item in items)
    input_ids = torch.zeros((len(items), max_len), dtype=torch.long)
    targets = torch.full((len(items), max_len), -100, dtype=torch.long)
    for row, item in enumerate(items):
        length = len(item["input_ids"])
        input_ids[row, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
        targets[row, :length] = torch.tensor(item["targets"], dtype=torch.long)
    return input_ids.to(device), targets.to(device)


def evaluate_answer_loss(model: Any, items: Sequence[dict[str, Any]], batch_size: int, device: torch.device) -> dict[str, float | int]:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            input_ids, targets = collate(batch, device)
            logits, _ = model(input_ids)
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum")
            total_nll += float(nll.item())
            total_tokens += sum(int(item["n_answer_tokens"]) for item in batch)
    if total_tokens == 0:
        raise ValueError("no answer tokens to evaluate")
    mean = total_nll / total_tokens
    return {"loss": mean, "perplexity": math.exp(mean), "bits_per_token": mean / math.log(2.0), "tokens": total_tokens}


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).strip().split())


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize(prediction).casefold().split()
    gold_tokens = normalize(gold).casefold().split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def generate_answer(model: Any, item: dict[str, Any], tokenizer: BPETokenizer, max_new_tokens: int) -> str:
    ids = generate(
        item["prompt_ids"],
        model,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_k=None,
        top_p=None,
        repetition_penalty=1.0,
        device="cpu",
    )
    return str(tokenizer.decode(ids)).split("\n", 1)[0].strip()


def evaluate_generation(model: Any, items: Sequence[dict[str, Any]], tokenizer: BPETokenizer, max_new_tokens: int, include_predictions: bool = True) -> dict[str, Any]:
    predictions = []
    for index, item in enumerate(items):
        prediction = generate_answer(model, item, tokenizer, max_new_tokens)
        pred_norm = normalize(prediction)
        gold_norm = normalize(item["answer"])
        predictions.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "split": item["split"],
                "prompt": item["prompt"],
                "expected": item["answer"],
                "predicted": prediction,
                "exact_match": pred_norm == gold_norm,
                "exact_match_casefold": pred_norm.casefold() == gold_norm.casefold(),
                "f1": token_f1(pred_norm, gold_norm),
            }
        )
    exact = sum(row["exact_match"] for row in predictions) / len(predictions)
    folded = sum(row["exact_match_casefold"] for row in predictions) / len(predictions)
    f1 = sum(row["f1"] for row in predictions) / len(predictions)
    by_kind: dict[str, dict[str, float]] = {}
    for kind in sorted({row["kind"] for row in predictions}):
        group = [row for row in predictions if row["kind"] == kind]
        by_kind[kind] = {
            "n": len(group),
            "exact_match": sum(row["exact_match"] for row in group) / len(group),
            "exact_match_casefold": sum(row["exact_match_casefold"] for row in group) / len(group),
            "f1": sum(row["f1"] for row in group) / len(group),
        }
    return {
        "n": len(predictions),
        "exact_match": exact,
        "exact_match_casefold": folded,
        "token_f1": f1,
        "by_kind": by_kind,
        "_predictions": predictions if include_predictions else [],
    }


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_results(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def train(
    model: Any,
    train_items: Sequence[dict[str, Any]],
    val_items: Sequence[dict[str, Any]],
    config: TrainConfig,
    checkpoint_path: Path,
    tokenizer: BPETokenizer,
    base_checkpoint: Path,
    data_path: Path,
    max_new_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fine-tune with answer-only cross-entropy; return history + best metrics."""
    started = time.time()
    device = torch.device("cpu")
    model.to(device)
    if config.seed is not None:
        random.seed(config.seed)
        torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, betas=config.betas, weight_decay=config.weight_decay)
    steps_per_epoch = math.ceil(len(train_items) / config.batch_size)
    total_steps = config.epochs * steps_per_epoch
    best_loss = float("inf")
    best_step = 0
    best_state = None
    best_loss_metrics: dict[str, Any] | None = None
    bad_evaluations = 0
    history: list[dict[str, Any]] = []
    step = 0
    last_eval_step = -1
    train_nll = 0.0
    train_tokens = 0
    stopped_early = False
    epochs_run = 0
    initial_val = evaluate_answer_loss(model, val_items, config.batch_size, device)

    def save_best(metrics: dict[str, Any], epoch: int) -> None:
        nonlocal best_state
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        payload = {
            "format_version": 1,
            "model_config": asdict(model.config),
            "model_state": best_state,
            "val_loss": metrics["loss"],
            "val_perplexity": metrics["perplexity"],
            "epoch": epoch,
            "step": step,
            "model_name": "Ungvar QA SFT (RetirBas 2.0 base)",
            "arch_variant": "standard_ecra",
            "qa": {
                "format": "K: <context>\\nQ: <question>\\nA: <answer>\\n",
                "prompt_masked_loss": True,
                "data": str(data_path),
                "base_checkpoint": str(base_checkpoint),
            },
            "tokenizer": tokenizer.to_dict(),
            "train_config": asdict(config),
        }
        atomic_torch_save(payload, checkpoint_path)

    def run_eval(epoch: int) -> bool:
        nonlocal best_loss, best_step, best_state, best_loss_metrics, bad_evaluations, last_eval_step, train_nll, train_tokens
        metrics = evaluate_answer_loss(model, val_items, config.batch_size, device)
        improved = metrics["loss"] < best_loss - config.min_delta
        if improved:
            best_loss = metrics["loss"]
            best_step = step
            best_loss_metrics = metrics
            bad_evaluations = 0
            save_best(metrics, epoch)
        else:
            bad_evaluations += 1
        record = {
            "epoch": epoch,
            "step": step,
            "train_loss": (train_nll / train_tokens) if train_tokens else None,
            "val_loss": metrics["loss"],
            "val_perplexity": metrics["perplexity"],
            "lr": float(optimizer.param_groups[0]["lr"]),
            "improved": improved,
        }
        history.append(record)
        print(
            f"epoch={epoch + 1:3d} step={step:4d} train={record['train_loss']:.4f} "
            f"val_answer_loss={metrics['loss']:.4f} val_ppl={metrics['perplexity']:.3f} "
            f"lr={record['lr']:.3e} improved={improved}",
            flush=True,
        )
        train_nll = 0.0
        train_tokens = 0
        last_eval_step = step
        return bad_evaluations >= config.patience

    for epoch in range(config.epochs):
        epochs_run = epoch + 1
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        for start in range(0, len(train_items), config.batch_size):
            batch = [train_items[i] for i in order[start : start + config.batch_size]]
            input_ids, targets = collate(batch, device)
            logits, _ = model(input_ids)
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum")
            n_tokens = int((targets != -100).sum().item())
            loss = loss_sum / max(n_tokens, 1)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            lr = learning_rate_at_step(step, total_steps, config.lr, warmup_steps=config.warmup_steps, min_lr_ratio=config.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            train_nll += float(loss.detach().item()) * n_tokens
            train_tokens += n_tokens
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
        raise RuntimeError("QA training produced no validation evaluations")
    model.load_state_dict(best_state)
    model.eval()
    print("evaluating greedy answers after fine-tuning...", flush=True)
    val_generation = evaluate_generation(model, val_items, tokenizer, max_new_tokens)
    test_items = [item for item in ALL_ITEMS if item["split"] == "test"] if "ALL_ITEMS" in globals() else []
    test_generation = evaluate_generation(model, test_items, tokenizer, max_new_tokens) if test_items else None
    elapsed = time.time() - started
    train_result = {
        "best_val_loss": best_loss,
        "best_step": best_step,
        "best_epoch": next((row["epoch"] + 1 for row in history if row["step"] == best_step), None),
        "steps": step,
        "epochs_run": epochs_run,
        "stopped_early": stopped_early,
        "initial_val_loss": initial_val,
        "elapsed_seconds": elapsed,
        "history": history,
        "val_generation": val_generation,
        "test_generation": test_generation,
        "config": asdict(config),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
    }
    return train_result, initial_val


# Filled in main after loading data.  Keeping it as a module-level reference lets
# train() evaluate the untouched test split after selecting the best checkpoint.
ALL_ITEMS: list[dict[str, Any]] = []


def main() -> int:
    global ALL_ITEMS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--eval-only", action="store_true", help="evaluate the base model without SFT")
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(args.tokenizer)
    records = load_records(args.data)
    all_items = build_items(records, tokenizer)
    max_len = max(len(item["input_ids"]) for item in all_items)
    max_prompt_len = max(len(item["prompt_ids"]) for item in all_items)
    model, checkpoint = load_model_from_checkpoint(args.base, map_location="cpu")
    # ECRA has no learned absolute position table: the only hard limit here is
    # that the prompt must fit into the inference window.  One or two training
    # targets may run slightly past seq_len (only one item with the 1.7
    # tokenizer), which is harmless for truncated-BPTT-style full sequences.
    if max_prompt_len > model.config.seq_len:
        raise ValueError(f"longest QA prompt is {max_prompt_len} tokens > model seq_len={model.config.seq_len}")
    if max_len > model.config.seq_len:
        print(
            f"note: longest QA training sequence is {max_len} tokens, slightly above model.config.seq_len={model.config.seq_len}; "
            f"all prompts fit ({max_prompt_len} <= {model.config.seq_len})",
            flush=True,
        )
    ALL_ITEMS = all_items
    splits = {name: [item for item in all_items if item["split"] == name] for name in ("train", "validation", "test")}
    print(
        f"QA records={len(records)} splits train/val/test={len(splits['train'])}/{len(splits['validation'])}/{len(splits['test'])} "
        f"max_input_tokens={max_len} model_params={model.num_parameters()}",
        flush=True,
    )
    save_results(
        out / "data_summary.json",
        {
            "data": str(args.data),
            "records": len(records),
            "splits": {name: len(items) for name, items in splits.items()},
            "max_input_tokens": max_len,
            "max_prompt_tokens": max_prompt_len,
            "prompt_format": "K: <context>\\nQ: <question>\\nA: <answer>\\n",
            "tokenizer": str(args.tokenizer),
            "base_model": str(args.base),
            "base_parameters": model.num_parameters(),
        },
    )

    if args.eval_only:
        started = time.time()
        print("evaluating base model (no fine-tuning)...", flush=True)
        val_loss = evaluate_answer_loss(model, splits["validation"], args.batch_size, torch.device("cpu"))
        test_loss = evaluate_answer_loss(model, splits["test"], args.batch_size, torch.device("cpu"))
        val_gen = evaluate_generation(model, splits["validation"], tokenizer, args.max_new_tokens)
        test_gen = evaluate_generation(model, splits["test"], tokenizer, args.max_new_tokens)
        results = {
            "experiment": "ungvar_qa_baseline",
            "base_model": str(args.base),
            "base_val_loss": val_loss,
            "base_test_loss": test_loss,
            "val_generation": val_gen,
            "test_generation": test_gen,
            "elapsed_seconds": time.time() - started,
        }
        save_results(out / "results.json", results)
        for split, data in (("validation", val_gen), ("test", test_gen)):
            print(f"{split}: EM={data['exact_match']:.4f} F1={data['token_f1']:.4f}", flush=True)
        print(f"saved {out / 'results.json'}", flush=True)
        return 0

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
    train_result, initial_val = train(
        model, splits["train"], splits["validation"], config, checkpoint_path, tokenizer, args.base, args.data, args.max_new_tokens
    )
    test_loss = evaluate_answer_loss(model, splits["test"], args.batch_size, torch.device("cpu"))
    (out / "tokenizer.json").write_text(json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    predictions = []
    for split_name, gen in (("validation", train_result["val_generation"]), ("test", train_result["test_generation"])):
        for row in gen["_predictions"]:
            predictions.append(row)
    for gen in (train_result["val_generation"], train_result["test_generation"]):
        gen.pop("_predictions", None)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    results = {
        "experiment": "ungvar_qa_sft",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "base_model": str(args.base),
        "data": str(args.data),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "train_config": asdict(config),
        "initial_val_loss": initial_val,
        "train_result": train_result,
        "final_test_answer_loss": test_loss,
    }
    save_results(out / "results.json", results)
    print(
        f"SFT DONE: best_val_answer_loss={train_result['best_val_loss']:.4f} best_step={train_result['best_step']} "
        f"val_EM={train_result['val_generation']['exact_match']:.4f} val_F1={train_result['val_generation']['token_f1']:.4f} "
        f"test_EM={train_result['test_generation']['exact_match']:.4f} test_F1={train_result['test_generation']['token_f1']:.4f} "
        f"test_answer_loss={test_loss['loss']:.4f}",
        flush=True,
    )
    print(f"saved {out / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
