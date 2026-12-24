"""Train a large 4-head MTP variant on ALL available Ungvar datasets.

From scratch (RetirBas 2.0 tokenizer, vocab 798):

* ECRA-MTP with RMSNorm, d=384, 4 layers, 4 MTP heads (+1,+2,+3,+4);
* QA v1 + QA v2 train splits with prompt-masked multi-token answer loss;
* raw non-QA text replay (the original RetirBas 2.0 token train windows), where
  all four heads are supervised by next-token CE at their respective horizons;
* every optimizer step sees a QA batch and a raw batch, selected jointly by
  `qa_val_loss + raw_val_loss`.

The QA evaluation (answer NLL, exact match, token F1) still uses the main +1
head only.  Raw evaluation uses the same standard main-head loss as RetirBas 2.0.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from ecra import evaluate, learning_rate_at_step, load_model_from_checkpoint, make_windows, split_contiguous
from ecra.data import pad_batch
from ecra.variants import ECRA_MTP_RMSNorm
from experiments.arch_mtp_rmsnorm import mtp_loss
from experiments.ungvar_qa_sft import (
    build_items,
    collate,
    evaluate_answer_loss,
    evaluate_generation,
    load_records,
    load_tokenizer,
)

ROOT = Path(__file__).resolve().parent.parent
QA1 = ROOT / "ungvar_qa" / "ungvar_qa_v1.jsonl"
QA2 = ROOT / "ungvar_qa_v2" / "ungvar_qa_v2.jsonl"
TOKENIZER = ROOT / "saved_models" / "RetirBas-2.0" / "tokenizer.json"
RAW_IDS = ROOT / "saved_models" / "RetirBas-2.0" / "tokenized_ids.json"
MTP_WEIGHTS = (1.0, 0.5, 0.25, 0.125)


def save_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def masked_mtp_loss(logits_list: Sequence[torch.Tensor], targets: torch.Tensor, weights: Sequence[float]) -> tuple[torch.Tensor, list[float]]:
    """Multi-horizon CE where target positions equal -100 are ignored.

    ``targets`` is the next-token target matrix (already shifted by one) with
    prompt positions masked to -100.  Head h predicts targets[t+h].
    """
    head_losses: list[torch.Tensor] = []
    steps = targets.size(1)
    vocab = logits_list[0].size(-1)
    for horizon, logits in enumerate(logits_list, start=1):
        if steps <= horizon:
            continue
        # targets[t] is the main-head target ids[t+1].  Head h must therefore
        # read targets[t+h-1] (ids[t+h]), not targets[t+h].
        count = steps - horizon + 1
        prediction = logits[:, :count, :].float().reshape(-1, vocab)
        target = targets[:, horizon - 1 : horizon - 1 + count].reshape(-1)
        valid = target != -100
        if not bool(valid.any()):
            continue
        ce = F.cross_entropy(prediction, target, ignore_index=-100, reduction="none")
        head_losses.append(ce[valid].sum() / valid.sum())
    if not head_losses:
        raise ValueError("sequence is too short for multi-token targets")
    used_weights = list(weights)[: len(head_losses)]
    weight_sum = float(sum(used_weights))
    total = sum(weight * loss for weight, loss in zip(used_weights, head_losses)) / weight_sum
    return total, [float(loss.item()) for loss in head_losses]


def qa_split_loss(model: Any, items: Sequence[dict[str, Any]], batch_size: int) -> dict[str, Any]:
    return evaluate_answer_loss(model, items, batch_size, torch.device("cpu"))


def evaluate_tasks(
    model: Any,
    qa_val_by_set: dict[str, Sequence[dict[str, Any]]],
    raw_val: Sequence[Sequence[int]],
    batch_size: int,
    raw_batch_size: int,
) -> dict[str, Any]:
    qa: dict[str, Any] = {}
    weighted = 0.0
    count = 0
    for name, items in qa_val_by_set.items():
        metrics = qa_split_loss(model, items, batch_size)
        qa[name] = metrics
        weighted += metrics["loss"] * metrics["tokens"]
        count += metrics["tokens"]
    raw = evaluate(model, raw_val, batch_size=raw_batch_size, device="cpu").to_dict()
    return {"qa": qa, "qa_mean_loss": weighted / max(count, 1), "raw": raw, "selection_loss": weighted / max(count, 1) + raw["loss"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path, default=None, help="optional checkpoint for a continuation run")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--qa-batch-size", type=int, default=32)
    parser.add_argument("--raw-batch-size", type=int, default=8)
    parser.add_argument("--d", type=int, default=384)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--qa2-weight", type=float, default=1.0)
    parser.add_argument("--raw-loss-weight", type=float, default=1.0)
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()
    config_dict = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(TOKENIZER)
    v1_items = build_items(load_records(QA1), tokenizer)
    v2_items = build_items(load_records(QA2), tokenizer)
    splits_by_set = {
        "qa_v1": {s: [x for x in v1_items if x["split"] == s] for s in ("train", "validation", "test")},
        "qa_v2": {s: [x for x in v2_items if x["split"] == s] for s in ("train", "validation", "test")},
    }
    qa_train = splits_by_set["qa_v1"]["train"] + splits_by_set["qa_v2"]["train"]
    qa_val_by_set = {name: splits_by_set[name]["validation"] for name in ("qa_v1", "qa_v2")}
    qa_test_by_set = {name: splits_by_set[name]["test"] for name in ("qa_v1", "qa_v2")}
    raw_ids = json.loads(RAW_IDS.read_text(encoding="utf-8"))
    raw_train_ids, raw_val_ids, raw_test_ids = split_contiguous(raw_ids, (0.8, 0.1, 0.1))
    raw_train = [list(x) for x in make_windows(raw_train_ids, 128)]
    raw_val = make_windows(raw_val_ids, 128)
    raw_test = make_windows(raw_test_ids, 128)
    qa_max_len = max(len(x["input_ids"]) for x in qa_train + v1_items + v2_items)
    qa_max_prompt = max(len(x["prompt_ids"]) for x in v1_items + v2_items)

    if args.init is not None:
        model, init_checkpoint = load_model_from_checkpoint(args.init, map_location="cpu")
        if (model.config.d != args.d or model.config.n_layers != args.layers
                or model.config.vocab_size != len(tokenizer.vocab) or getattr(model, "n_heads", None) != args.heads):
            raise ValueError("--init checkpoint architecture does not match requested d/layers/vocab/heads")
        print(f"initialized for continuation from {args.init}", flush=True)
    else:
        model = ECRA_MTP_RMSNorm(
            vocab_size=len(tokenizer.vocab),
            d=args.d,
            n_layers=args.layers,
            dropout=args.dropout,
            seq_len=128,
            mtp_heads=args.heads,
        )
    print(
        f"model d={args.d} layers={args.layers} heads={args.heads} dropout={args.dropout} params={model.num_parameters()}; "
        f"QA train={len(qa_train)} (v1={len(splits_by_set['qa_v1']['train'])}, v2={len(splits_by_set['qa_v2']['train'])}); "
        f"raw windows={len(raw_train)}/{len(raw_val)}/{len(raw_test)}; maxQA={qa_max_len}; promptMax={qa_max_prompt}",
        flush=True,
    )
    assert qa_max_len <= model.config.seq_len
    save_json(
        out / "data_summary.json",
        {
            "datasets": ["ungvar_qa v1", "ungvar_qa v2", "raw non-QA RetirBas 2.0 replay"],
            "qa_v1_train/val/test": [len(splits_by_set["qa_v1"][s]) for s in ("train", "validation", "test")],
            "qa_v2_train/val/test": [len(splits_by_set["qa_v2"][s]) for s in ("train", "validation", "test")],
            "raw_windows_train/val/test": [len(raw_train), len(raw_val), len(raw_test)],
            "tokenizer": str(TOKENIZER.relative_to(ROOT)),
            "raw_tokenized_ids": str(RAW_IDS.relative_to(ROOT)),
            "mtp_weights": list(MTP_WEIGHTS),
            "model_config": {
                "vocab_size": len(tokenizer.vocab),
                "d": args.d,
                "n_layers": args.layers,
                "dropout": args.dropout,
                "seq_len": 128,
                "mtp_heads": args.heads,
            },
            "parameters": model.num_parameters(),
            "training_config": config_dict,
            "init_checkpoint": (str(args.init) if args.init is not None else None),
        },
    )

    device = torch.device("cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(qa_train) / args.qa_batch_size)
    total_steps = args.epochs * steps_per_epoch
    best_selection = float("inf")
    best_step = 0
    best_epoch = None
    best_state = None
    best_eval = None
    bad = 0
    step = 0
    stopped_early = False
    epochs_run = 0
    history: list[dict[str, Any]] = []
    train_total_lm = 0.0
    train_qa_nll = 0.0
    train_qa_tokens = 0
    train_lm_nll = 0.0
    train_lm_tokens = 0

    def run_eval(epoch: int) -> bool:
        nonlocal best_selection, best_step, best_epoch, best_state, best_eval, bad, train_total_lm, train_qa_nll, train_qa_tokens, train_lm_nll, train_lm_tokens
        metrics = evaluate_tasks(model, qa_val_by_set, raw_val, args.qa_batch_size, args.raw_batch_size)
        improved = metrics["selection_loss"] < best_selection - args.min_delta
        if improved:
            best_selection = metrics["selection_loss"]
            best_step = step
            best_epoch = epoch + 1
            best_eval = metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            payload = {
                "format_version": 1,
                "arch_variant": "mtp_rmsnorm",
                "model_name": "Ungvar large MTP4 (d=384, 4 layers, 4 heads)",
                "model_version": "all-data-preview",
                "model_config": {k: v for k, v in model.config.__dict__.items()},
                "model_state": best_state,
                "mtp_n_heads": model.n_heads,
                "mtp_loss_weights": list(MTP_WEIGHTS),
                "val_loss": metrics["qa_mean_loss"],
                "val_qa_v1_loss": metrics["qa"]["qa_v1"]["loss"],
                "val_qa_v2_loss": metrics["qa"]["qa_v2"]["loss"],
                "val_raw_loss": metrics["raw"]["loss"],
                "val_selection_loss": metrics["selection_loss"],
                "epoch": epoch,
                "step": step,
                "tokenizer": tokenizer.to_dict(),
                "train_config": config_dict,
                "description": "joint QA v1+v2 and raw replay; 4 MTP heads; d=384, 4 layers",
            }
            atomic_torch_save(payload, out / "best.pt")
        else:
            bad += 1
        record = {
            "epoch": epoch,
            "step": step,
            "train_lm_weighted": train_total_lm / max(train_qa_tokens + train_lm_tokens, 1),
            "train_qa_loss": train_qa_nll / max(train_qa_tokens, 1),
            "train_raw_loss": train_lm_nll / max(train_lm_tokens, 1),
            "qa_v1_val_loss": metrics["qa"]["qa_v1"]["loss"],
            "qa_v2_val_loss": metrics["qa"]["qa_v2"]["loss"],
            "qa_val_mean_loss": metrics["qa_mean_loss"],
            "raw_val_loss": metrics["raw"]["loss"],
            "selection_loss": metrics["selection_loss"],
            "lr": optimizer.param_groups[0]["lr"],
            "improved": improved,
        }
        history.append(record)
        print(
            f"epoch={epoch + 1:3d} step={step:4d} qa_train={record['train_qa_loss']:.3f} "
            f"raw_train={record['train_raw_loss']:.3f} qa_v1={record['qa_v1_val_loss']:.4f} "
            f"qa_v2={record['qa_v2_val_loss']:.4f} raw_val={record['raw_val_loss']:.4f} "
            f"selection={record['selection_loss']:.4f} lr={record['lr']:.2e} improved={improved}",
            flush=True,
        )
        train_total_lm = 0.0
        train_qa_nll = 0.0
        train_qa_tokens = 0
        train_lm_nll = 0.0
        train_lm_tokens = 0
        return bad >= args.patience

    started = time.time()
    initial_eval = evaluate_tasks(model, qa_val_by_set, raw_val, args.qa_batch_size, args.raw_batch_size)
    print(
        f"initial: qa_v1={initial_eval['qa']['qa_v1']['loss']:.4f} "
        f"qa_v2={initial_eval['qa']['qa_v2']['loss']:.4f} raw={initial_eval['raw']['loss']:.4f} "
        f"selection={initial_eval['selection_loss']:.4f}",
        flush=True,
    )
    if args.init is not None:
        # A continuation starts with the already trained checkpoint as the
        # fallback best.  If no later epoch improves, it stays selected.
        best_selection = initial_eval["selection_loss"]
        best_step = 0
        best_epoch = 0
        best_eval = initial_eval
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        import shutil
        shutil.copyfile(args.init, out / "best.pt")
    lr = 0.0
    for epoch in range(args.epochs):
        epochs_run = epoch + 1
        model.train()
        order = list(range(len(qa_train)))
        rng.shuffle(order)
        for start in range(0, len(qa_train), args.qa_batch_size):
            qa_batch = [qa_train[i] for i in order[start : start + args.qa_batch_size]]
            qa_inputs, qa_targets = collate(qa_batch, device)
            qa_logits, _ = model.forward_all_heads(qa_inputs)
            qa_loss, qa_heads = masked_mtp_loss(qa_logits, qa_targets, MTP_WEIGHTS)
            qa_valid_tokens = int((qa_targets != -100).sum().item())

            raw_batch = rng.sample(raw_train, k=min(args.raw_batch_size, len(raw_train)))
            raw_tokens, raw_lengths = pad_batch(raw_batch)
            raw_tokens = raw_tokens.to(device)
            raw_lengths = raw_lengths.to(device)
            raw_logits, _ = model.forward_all_heads(raw_tokens)
            raw_loss, raw_heads = mtp_loss(raw_logits, raw_tokens, raw_lengths, MTP_WEIGHTS)
            loss = qa_loss + args.raw_loss_weight * raw_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            lr = learning_rate_at_step(step, total_steps, args.lr, warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            train_qa_nll += qa_loss.item() * qa_valid_tokens
            train_qa_tokens += qa_valid_tokens
            raw_valid = int((raw_lengths - 1).sum().item())
            train_lm_nll += raw_loss.item() * raw_valid
            train_lm_tokens += raw_valid
            train_total_lm += loss.item() * (qa_valid_tokens + raw_valid)
            step += 1
            if args.eval_every is not None and step % args.eval_every == 0:
                if run_eval(epoch):
                    stopped_early = True
                    break
                model.train()
            if step == 10 or step == 100 or step == 500:
                print(f"progress step={step}/{total_steps} elapsed={time.time()-started:.1f}s", flush=True)
        if stopped_early:
            break
        # every epoch ends with an evaluation
        if run_eval(epoch):
            stopped_early = True
            break

    if best_state is None:
        raise RuntimeError("no checkpoint was saved")
    model.load_state_dict(best_state)
    model.eval()
    print("training done; evaluating final checkpoints...", flush=True)
    final_metrics = {
        "qa_val": {name: qa_split_loss(model, items, args.qa_batch_size) for name, items in qa_val_by_set.items()},
        "qa_test": {name: qa_split_loss(model, items, args.qa_batch_size) for name, items in qa_test_by_set.items()},
        "raw_val": evaluate(model, raw_val, batch_size=args.raw_batch_size, device="cpu").to_dict(),
        "raw_test": evaluate(model, raw_test, batch_size=args.raw_batch_size, device="cpu").to_dict(),
    }
    generation: dict[str, Any] = {}
    if not args.skip_generation:
        for split_name, groups in (("val", qa_val_by_set), ("test", qa_test_by_set)):
            for name, items in groups.items():
                print(f"generation {name} {split_name} ({len(items)})...", flush=True)
                gen = evaluate_generation(model, items, tokenizer, 24)
                generation[f"{name}_{split_name}"] = gen
    results = {
        "experiment": "ungvar_qa_mtp4_all_datasets",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_config": model.config.__dict__,
        "mtp_n_heads": model.n_heads,
        "mtp_loss_weights": list(MTP_WEIGHTS),
        "parameter_count": model.num_parameters(),
        "checkpoint": str((out / "best.pt").relative_to(ROOT)),
        "training": {
            "config": config_dict,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "step": step,
            "epochs_run": epochs_run,
            "best_step": best_step,
            "best_epoch": best_epoch,
            "stopped_early": stopped_early,
            "elapsed_seconds": time.time() - started,
            "initial_eval": initial_eval,
            "best_eval": best_eval,
            "history": history,
        },
        "final_metrics": final_metrics,
        "generation": generation,
    }
    # Keep per-question predictions in a separate JSONL and out of the summary.
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for key, gen in generation.items():
            for row in gen.get("_predictions", []):
                handle.write(json.dumps({**row, "set": key}, ensure_ascii=False) + "\n")
            gen.pop("_predictions", None)
    save_json(out / "results.json", results)
    (out / "tokenizer.json").write_text(json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("MTP4 DONE", flush=True)
    print(
        f"best_epoch={best_epoch} best_step={best_step} selection={best_selection:.4f} "
        f"qa_v1_test_loss={final_metrics['qa_test']['qa_v1']['loss']:.4f} "
        f"qa_v2_test_loss={final_metrics['qa_test']['qa_v2']['loss']:.4f} "
        f"raw_test_loss={final_metrics['raw_test']['loss']:.4f}",
        flush=True,
    )
    for key, gen in generation.items():
        print(
            f"{key}: EM={gen['exact_match']:.4f} F1={gen['token_f1']:.4f}",
            flush=True,
        )
    print(f"saved {out / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
