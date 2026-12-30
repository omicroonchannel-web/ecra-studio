"""Train the stronger ECRA variant from scratch on ALL QA + non-QA data.

Architecture improvements over RetirBas 3.7.5:
    * wider multi-scale conv: kernels 3/5/9/15, dilations 1/2/4/8;
    * SwiGLU gated pointwise MLP instead of SiLU MLP;
    * LayerScale: learnable conv/GRU residual scales, initialized to one.
    Student = ECRA_MTP_RMSNormLayerScale(d=384, layers=4, heads=4, swiglu=True).

Initialization: from scratch (a fresh seed), not warm-started from 3.7.5.

Data (all available task datasets):
    * QA v1 train (556 pairs, short answers, optional contexts)
    * QA v2 train (4664 pairs, short answers, optional contexts)
    * QA v3 detailed train (1002 pairs, a context on every item, 3-4 sentence answers)
    * QA v4 simple train (1346 pairs, short conversational, no contexts)
    * raw non-QA: the original RetirBas 2.0 train token windows plus all available
      simple non-QA corpora (synthetic v1/v4, Datasetum v3, ULL, dictionary lines,
      word-form lexicons); see SIMPLE_NONQA below.
    * additionally the train splits of ungvar_text_ull_128kb (prose) and
      ungvar_dialogues_v1_54kb (multi-turn dialogue), see EXTRA_NONQA_JSONL.

Every optimizer step: one mixed-QA batch (answer-only multi-horizon loss, all 4
heads) + one raw batch (4-head MTP LM loss).  Validation uses answer-only NLL
(main +1 head) for QA and standard main-head LM loss for raw; selection is the
sum of the token-weighted QA mean and raw loss.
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
from ecra.variants import ECRA_MTP_RMSNormLayerScale
from ecra.highe import ECRA_HighE
from experiments.arch_mtp_rmsnorm import mtp_loss
from experiments.ungvar_qa_mtp4_all import atomic_torch_save, evaluate_tasks, masked_mtp_loss, save_json
from experiments.ungvar_qa_sft import build_items, collate, evaluate_answer_loss, evaluate_generation, load_records, load_tokenizer

ROOT = Path(__file__).resolve().parent.parent
QA1 = ROOT / "ungvar_qa" / "ungvar_qa_v1.jsonl"
QA2 = ROOT / "ungvar_qa_v2" / "ungvar_qa_v2.jsonl"
QA3 = ROOT / "ungvar_qa_v3_detailed" / "ungvar_qa_v3_detailed.jsonl"
QA4 = ROOT / "ungvar_qa_v4_simple" / "ungvar_qa_v4_simple.jsonl"
TOKENIZER = ROOT / "saved_models" / "RetirBas-2.0" / "tokenizer.json"
RAW_IDS = ROOT / "saved_models" / "RetirBas-2.0" / "tokenized_ids.json"
MTP_WEIGHTS = (1.0, 0.5, 0.25, 0.125)
SEQ_LEN = 192

SIMPLE_NONQA = {
    "datasetum_synthetic_v1": ROOT / "ungvar_synthetic" / "datasetum_synthetic_v1.txt",
    "datasetum_v4_mixed": ROOT / "ungvar_synthetic" / "datasetum_v4_mixed.txt",
    "datasetum_v3_decoded": ROOT / "ungvar_reference" / "datasetum_v3_decoded.txt",
    "ull": ROOT / "ungvar_reference" / "ull.txt",
    "slovar_ungvar": ROOT / "ungvar_reference" / "slovar_ungvar.txt",
    "lexicon_words": ROOT / "ungvar_tools" / "lexicon_words.txt",
    "lexicon_case_forms": ROOT / "ungvar_tools" / "lexicon_case_forms.txt",
}

EXTRA_NONQA_JSONL = {
    "ungvar_text_ull_128kb": ROOT / "ungvar_text_ull_128kb" / "ungvar_text_ull_128kb.jsonl",
    "ungvar_dialogues_v1_54kb": ROOT / "ungvar_dialogues_v1_54kb" / "ungvar_dialogues_v1_54kb.jsonl",
}


def encode_simple_nonqa(path: Path, tokenizer: Any, heldout_lines: set[str]) -> tuple[list[int], dict[str, int]]:
    """Encode usable Ungvar lines of a simple non-QA text with the existing BPE.

    Lines containing reference-table Cyrillic/IPA or already present verbatim in
    the original raw validation/test stream are skipped.  The dictionary is a
    multilingual reference file, so only its directly encodable entries survive.
    """
    supported = set(tokenizer.vocab)
    kept: list[str] = []
    skipped_unsupported = 0
    skipped_heldout = 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        text = line.strip()
        if not text:
            continue
        if text in heldout_lines:
            skipped_heldout += 1
            continue
        if any(char not in supported for char in text):
            skipped_unsupported += 1
            continue
        kept.append(text)
    encoded = tokenizer.encode("\n".join(kept)) if kept else []
    return encoded, {
        "lines_kept": len(kept),
        "lines_skipped_unsupported": skipped_unsupported,
        "lines_skipped_heldout": skipped_heldout,
    }


def encode_extra_nonqa_jsonl(path: Path, tokenizer: Any, heldout_lines: set[str]) -> tuple[list[int], dict[str, int]]:
    """Encode only the train split of a dialogue/prose JSONL non-QA dataset."""
    supported = set(tokenizer.vocab)
    documents: list[str] = []
    stats = {"records_total": 0, "records_train": 0, "records_non_train_skipped": 0,
             "records_kept": 0, "lines_skipped_unsupported": 0, "lines_skipped_heldout": 0}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        stats["records_total"] += 1
        if record.get("split") != "train":
            stats["records_non_train_skipped"] += 1
            continue
        stats["records_train"] += 1
        if isinstance(record.get("turns"), list):
            text = "\n".join(
                f"{turn.get('speaker', '?')}: {turn.get('text', '')}"
                for turn in record["turns"] if isinstance(turn, dict)
            )
        else:
            text = str(record.get("text", ""))
        kept_lines: list[str] = []
        for raw_line in text.splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            if raw_line in heldout_lines:
                stats["lines_skipped_heldout"] += 1
                continue
            if any(char not in supported for char in raw_line):
                stats["lines_skipped_unsupported"] += 1
                continue
            kept_lines.append(raw_line)
        if kept_lines:
            documents.append("\n".join(kept_lines))
            stats["records_kept"] += 1
    encoded = tokenizer.encode("\n\n".join(documents)) if documents else []
    return encoded, stats


def length_bucketed_batches(
    lengths: Sequence[int], batch_size: int, rng: random.Random, bucket_width: int = 16
) -> list[list[int]]:
    """Shuffle within short length buckets, then form low-padding batches.

    The same dataset indices are visited exactly once per epoch, but instead of
    padding every random batch to a possibly very long v3 example, batches mix
    only nearby lengths.  Batch order is shuffled each epoch so the optimizer
    does not see a fixed short-to-long curriculum.
    """
    if batch_size < 1 or bucket_width < 1:
        raise ValueError("batch_size and bucket_width must be positive")
    buckets: dict[int, list[int]] = {}
    for index, length in enumerate(lengths):
        buckets.setdefault(int(length) // bucket_width, []).append(index)
    ordered: list[int] = []
    for key in sorted(buckets):
        bucket = buckets[key]
        rng.shuffle(bucket)
        ordered.extend(bucket)
    batches = [ordered[start : start + batch_size] for start in range(0, len(ordered), batch_size)]
    rng.shuffle(batches)
    return batches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path, default=None, help="optional checkpoint for a continuation run")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--arch", choices=["strong", "highe"], default="strong",
                        help="strong = SwiGLU/conv15/LayerScale ECRA; highe = pure two-stage Extreme Conv")
    parser.add_argument("--qa-batch-size", type=int, default=32)
    parser.add_argument("--raw-batch-size", type=int, default=8)
    parser.add_argument("--length-bucketed", action="store_true", help="group QA examples of similar length to reduce padding")
    parser.add_argument("--bucket-width", type=int, default=16)
    parser.add_argument("--d", type=int, default=384)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kernels", type=int, nargs="+", default=[3, 5, 9, 15])
    parser.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--swiglu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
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
    items_by_set = {
        "qa_v1": build_items(load_records(QA1), tokenizer),
        "qa_v2": build_items(load_records(QA2), tokenizer),
        "qa_v3_detailed": build_items(load_records(QA3), tokenizer),
        "qa_v4_simple": build_items(load_records(QA4), tokenizer),
    }
    splits = {
        name: {split: [item for item in items if item["split"] == split] for split in ("train", "validation", "test")}
        for name, items in items_by_set.items()
    }
    qa_train = (splits["qa_v1"]["train"] + splits["qa_v2"]["train"] + splits["qa_v3_detailed"]["train"]
                + splits["qa_v4_simple"]["train"])
    qa_val = {name: splits[name]["validation"] for name in splits}
    qa_test = {name: splits[name]["test"] for name in splits}
    max_len = max(len(item["input_ids"]) for name in splits for split in ("train", "validation", "test") for item in splits[name][split])
    max_prompt = max(len(item["prompt_ids"]) for name in splits for split in ("train", "validation", "test") for item in splits[name][split])
    max_answer = max(len(item["answer_ids"]) for name in splits for split in ("train", "validation", "test") for item in splits[name][split])
    if max_len > SEQ_LEN or max_prompt > SEQ_LEN:
        raise ValueError(f"QA does not fit seq_len={SEQ_LEN}: max full={max_len}, max prompt={max_prompt}")

    raw_ids = json.loads(RAW_IDS.read_text(encoding="utf-8"))
    raw_train_ids, raw_val_ids, raw_test_ids = split_contiguous(raw_ids, (0.8, 0.1, 0.1))
    raw_train = [list(x) for x in make_windows(raw_train_ids, 128)]
    raw_val = make_windows(raw_val_ids, 128)
    raw_test = make_windows(raw_test_ids, 128)
    original_raw_train_windows = len(raw_train)
    heldout_lines: set[str] = set()
    for part in (raw_val_ids, raw_test_ids):
        for line in tokenizer.decode(part).splitlines():
            text = line.strip()
            if text:
                heldout_lines.add(text)
    simple_nonqa_stats: dict[str, Any] = {}
    extra_nonqa_windows: list[list[int]] = []
    for name, path in SIMPLE_NONQA.items():
        tokens, stats = encode_simple_nonqa(path, tokenizer, heldout_lines)
        windows = [list(x) for x in make_windows(tokens, 128)] if tokens else []
        extra_nonqa_windows.extend(windows)
        stats.update(tokens=len(tokens), windows=len(windows), path=str(path.relative_to(ROOT)))
        simple_nonqa_stats[name] = stats
    additional_nonqa_stats: dict[str, Any] = {}
    for name, path in EXTRA_NONQA_JSONL.items():
        tokens, stats = encode_extra_nonqa_jsonl(path, tokenizer, heldout_lines)
        windows = [list(x) for x in make_windows(tokens, 128)] if tokens else []
        extra_nonqa_windows.extend(windows)
        stats.update(tokens=len(tokens), windows=len(windows), path=str(path.relative_to(ROOT)))
        additional_nonqa_stats[name] = stats
    raw_train = raw_train + extra_nonqa_windows

    if args.arch == "highe" and args.init is not None:
        raise ValueError("--init is not implemented for --arch highe; HighE is trained from scratch")
    if args.init is not None:
        base_model, init_checkpoint = load_model_from_checkpoint(args.init, map_location="cpu")
        if (base_model.config.d != args.d or base_model.config.n_layers != args.layers
                or base_model.config.vocab_size != len(tokenizer.vocab)
                or base_model.config.dropout != args.dropout
                or tuple(base_model.config.kernel_sizes) != tuple(args.kernels)
                or tuple(base_model.config.dilations) != tuple(args.dilations)
                or base_model.config.swiglu != bool(args.swiglu)
                or getattr(base_model, "n_heads", None) != args.heads):
            raise ValueError("--init checkpoint architecture does not match requested d/layers/dropout/vocab/kernels/dilations/swiglu/heads")
        model = ECRA_MTP_RMSNormLayerScale(
            vocab_size=len(tokenizer.vocab), d=args.d, n_layers=args.layers,
            dropout=args.dropout, seq_len=SEQ_LEN, mtp_heads=args.heads,
            kernel_sizes=tuple(args.kernels), dilations=tuple(args.dilations),
            swiglu=bool(args.swiglu),
        )
        missing, unexpected = model.load_state_dict(base_model.state_dict(), strict=False)
        if unexpected:
            raise ValueError(f"unexpected checkpoint keys: {unexpected[:5]}")
        allowed_missing = {
            f"blocks.{index}.{name}"
            for index in range(args.layers)
            for name in ("conv_scale", "gru_scale")
        }
        if not set(missing) <= allowed_missing:
            raise ValueError(f"missing non-scale checkpoint keys: {sorted(set(missing) - allowed_missing)[:5]}")
        print(
            f"warm-started from {args.init}; new LayerScale params: {len(missing)}; "
            f"sequence window extended to {SEQ_LEN}",
            flush=True,
        )
    elif args.arch == "highe":
        model = ECRA_HighE(
            vocab_size=len(tokenizer.vocab),
            d=args.d,
            n_layers=args.layers,
            dropout=args.dropout,
            seq_len=SEQ_LEN,
            pw_hidden_mult=2,
            swiglu=True,
            mtp_heads=args.heads,
        )
    else:
        model = ECRA_MTP_RMSNormLayerScale(
            vocab_size=len(tokenizer.vocab),
            d=args.d,
            n_layers=args.layers,
            dropout=args.dropout,
            seq_len=SEQ_LEN,
            mtp_heads=args.heads,
            kernel_sizes=tuple(args.kernels),
            dilations=tuple(args.dilations),
            swiglu=bool(args.swiglu),
        )
    print(
        f"model d={args.d} layers={args.layers} heads={args.heads} dropout={args.dropout} params={model.num_parameters()}; "
        f"kernels={tuple(args.kernels)} dilations={tuple(args.dilations)} swiglu={bool(args.swiglu)}; "
        f"QA train={len(qa_train)} (v1={len(splits['qa_v1']['train'])}, v2={len(splits['qa_v2']['train'])}, "
        f"v3={len(splits['qa_v3_detailed']['train'])}, v4={len(splits['qa_v4_simple']['train'])}); "
        f"raw windows={len(raw_train)}/{len(raw_val)}/{len(raw_test)} "
        f"(original train {original_raw_train_windows} + simple-nonQA {len(extra_nonqa_windows)}); "
        f"maxQA={max_len} maxPrompt={max_prompt} maxAnswer={max_answer} seqLen={SEQ_LEN}",
        flush=True,
    )
    print("simple non-QA datasets:", json.dumps(simple_nonqa_stats, ensure_ascii=False), flush=True)
    print("additional non-QA datasets:", json.dumps(additional_nonqa_stats, ensure_ascii=False), flush=True)
    save_json(
        out / "data_summary.json",
        {
            "datasets": ["ungvar_qa v1", "ungvar_qa v2", "ungvar_qa v3 detailed",
                         "ungvar_qa v4 simple", "raw non-QA RetirBas 2.0 replay",
                         *[f"simple non-QA: {name}" for name in SIMPLE_NONQA],
                         *[f"non-QA train split: {name}" for name in EXTRA_NONQA_JSONL]],
            "qa_splits": {name: {s: len(splits[name][s]) for s in ("train", "validation", "test")} for name in splits},
            "raw_windows_train/val/test": [len(raw_train), len(raw_val), len(raw_test)],
            "original_raw_train_windows": original_raw_train_windows,
            "extra_nonqa_train_windows": len(extra_nonqa_windows),
            "simple_nonqa_sources": simple_nonqa_stats,
            "additional_nonqa_sources": additional_nonqa_stats,
            "tokenizer": str(TOKENIZER.relative_to(ROOT)),
            "raw_tokenized_ids": str(RAW_IDS.relative_to(ROOT)),
            "mtp_weights": list(MTP_WEIGHTS),
            "model_config": {"vocab_size": len(tokenizer.vocab), "d": args.d, "n_layers": args.layers,
                             "dropout": args.dropout, "seq_len": SEQ_LEN, "mtp_heads": args.heads,
                             "kernel_sizes": list(args.kernels), "dilations": list(args.dilations),
                             "pw_hidden_mult": 2, "swiglu": bool(args.swiglu)},
            "parameters": model.num_parameters(),
            "max_qa_tokens": max_len, "max_prompt_tokens": max_prompt, "max_answer_tokens": max_answer,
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
    train_qa = 0.0
    train_qa_tokens = 0
    train_raw = 0.0
    train_raw_batches = 0

    def run_eval(epoch: int) -> bool:
        nonlocal best_selection, best_step, best_epoch, best_state, best_eval, bad
        nonlocal train_qa, train_qa_tokens, train_raw, train_raw_batches
        metrics = evaluate_tasks(model, qa_val, raw_val, args.qa_batch_size, args.raw_batch_size)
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
                "arch_variant": "highe" if args.arch == "highe" else "mtp_rmsnorm_layerscale",
                "model_name": "HighE Extreme Conv ECRA" if args.arch == "highe" else "Ungvar QA Strong ECRA (SwiGLU + LayerScale + conv15)",
                "model_version": "highe-preview" if args.arch == "highe" else "strong-ecra-preview",
                "model_config": model.config.__dict__,
                "model_state": best_state,
                "mtp_n_heads": model.n_heads,
                "mtp_loss_weights": list(MTP_WEIGHTS),
                "val_loss": metrics["qa_mean_loss"],
                "val_qa_v1_loss": metrics["qa"]["qa_v1"]["loss"],
                "val_qa_v2_loss": metrics["qa"]["qa_v2"]["loss"],
                "val_qa_v3_detailed_loss": metrics["qa"]["qa_v3_detailed"]["loss"],
                "val_qa_v4_simple_loss": metrics["qa"]["qa_v4_simple"]["loss"],
                "val_raw_loss": metrics["raw"]["loss"],
                "val_selection_loss": metrics["selection_loss"],
                "epoch": epoch,
                "step": step,
                "tokenizer": tokenizer.to_dict(),
                "train_config": config_dict,
                "description": (
                    "HighE: pure two-stage Extreme Conv, kernels 3/5/9/17/33 dilated + 65/129/193 full context, SwiGLU, RMSNorm; all QA v1-v4 + raw + non-QA; seq=192"
                    if args.arch == "highe" else
                    "ECRA from scratch: SwiGLU MLP + conv kernels 3/5/9/15 dilations 1/2/4/8 + LayerScale; all QA v1-v4 + raw + simple non-QA; d=384, 4 layers, 4 MTP heads, seq=192"
                ),
            }
            if args.arch == "highe":
                payload["highe"] = getattr(model, "highe", None)
            atomic_torch_save(payload, out / "best.pt")
        else:
            bad += 1
        record = {
            "epoch": epoch,
            "step": step,
            "train_qa_loss": train_qa / max(train_qa_tokens, 1),
            "train_raw_loss": train_raw / max(train_raw_batches, 1),
            "qa_v1_val_loss": metrics["qa"]["qa_v1"]["loss"],
            "qa_v2_val_loss": metrics["qa"]["qa_v2"]["loss"],
            "qa_v3_detailed_val_loss": metrics["qa"]["qa_v3_detailed"]["loss"],
            "qa_v4_simple_val_loss": metrics["qa"]["qa_v4_simple"]["loss"],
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
            f"qa_v2={record['qa_v2_val_loss']:.4f} qa_v3={record['qa_v3_detailed_val_loss']:.4f} "
            f"qa_v4={record['qa_v4_simple_val_loss']:.4f} "
            f"raw_val={record['raw_val_loss']:.4f} sel={record['selection_loss']:.4f} "
            f"lr={record['lr']:.2e} improved={improved}",
            flush=True,
        )
        train_qa = 0.0
        train_qa_tokens = 0
        train_raw = 0.0
        train_raw_batches = 0
        return bad >= args.patience

    started = time.time()
    initial_eval = evaluate_tasks(model, qa_val, raw_val, args.qa_batch_size, args.raw_batch_size)
    print(
        f"initial: qa_v1={initial_eval['qa']['qa_v1']['loss']:.4f} qa_v2={initial_eval['qa']['qa_v2']['loss']:.4f} "
        f"qa_v3={initial_eval['qa']['qa_v3_detailed']['loss']:.4f} qa_v4={initial_eval['qa']['qa_v4_simple']['loss']:.4f} "
        f"raw={initial_eval['raw']['loss']:.4f} "
        f"sel={initial_eval['selection_loss']:.4f}",
        flush=True,
    )
    if args.init is not None:
        best_selection = initial_eval["selection_loss"]
        best_step = 0
        best_epoch = 0
        best_eval = initial_eval
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        import shutil
        shutil.copyfile(args.init, out / "best.pt")

    for epoch in range(args.epochs):
        epochs_run = epoch + 1
        model.train()
        if args.length_bucketed:
            qa_batches = length_bucketed_batches(
                [len(item["input_ids"]) for item in qa_train], args.qa_batch_size, rng, args.bucket_width
            )
        else:
            order = list(range(len(qa_train)))
            rng.shuffle(order)
            qa_batches = [
                order[start : start + args.qa_batch_size]
                for start in range(0, len(order), args.qa_batch_size)
            ]
        for qa_indices in qa_batches:
            qa_batch = [qa_train[i] for i in qa_indices]
            qa_inputs, qa_targets = collate(qa_batch, device)
            qa_logits, _ = model.forward_all_heads(qa_inputs)
            qa_loss, _qa_heads = masked_mtp_loss(qa_logits, qa_targets, MTP_WEIGHTS)
            qa_valid_tokens = int((qa_targets != -100).sum().item())

            raw_batch = rng.sample(raw_train, k=min(args.raw_batch_size, len(raw_train)))
            raw_tokens, raw_lengths = pad_batch(raw_batch)
            raw_tokens = raw_tokens.to(device)
            raw_lengths = raw_lengths.to(device)
            raw_logits, _ = model.forward_all_heads(raw_tokens)
            raw_loss, _raw_heads = mtp_loss(raw_logits, raw_tokens, raw_lengths, MTP_WEIGHTS)
            loss = qa_loss + raw_loss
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

            train_qa += qa_loss.item() * qa_valid_tokens
            train_qa_tokens += qa_valid_tokens
            train_raw += raw_loss.item()
            train_raw_batches += 1
            step += 1
            if step in (10, 100, 500, 1000, 2000, 3000):
                print(f"progress step={step}/{total_steps} elapsed={time.time()-started:.1f}s", flush=True)
            if args.eval_every is not None and step % args.eval_every == 0:
                if run_eval(epoch):
                    stopped_early = True
                    break
                model.train()
        if stopped_early:
            break
        if run_eval(epoch):
            stopped_early = True
            break

    if best_state is None:
        raise RuntimeError("no checkpoint was saved")
    model.load_state_dict(best_state)
    model.eval()
    if args.arch == "highe":
        scale_summary = {
            f"block_{index}_stage_{stage_index}": {
                "conv_mean": float(stage.conv_scale.mean()),
                "conv_min": float(stage.conv_scale.min()),
                "conv_max": float(stage.conv_scale.max()),
            }
            for index, block in enumerate(model.blocks)
            for stage_index, stage in enumerate(block.stages)
        }
    else:
        scale_summary = {
            f"block_{index}": {
                "conv_mean": float(block.conv_scale.mean()),
                "conv_min": float(block.conv_scale.min()),
                "conv_max": float(block.conv_scale.max()),
                "gru_mean": float(block.gru_scale.mean()),
                "gru_min": float(block.gru_scale.min()),
                "gru_max": float(block.gru_scale.max()),
            }
            for index, block in enumerate(model.blocks)
        }
    print("residual scale summary:", json.dumps(scale_summary, ensure_ascii=False), flush=True)
    print("training done; computing final losses and generations...", flush=True)
    final_metrics = {
        "qa_val": {name: evaluate_answer_loss(model, items, args.qa_batch_size, torch.device("cpu")) for name, items in qa_val.items()},
        "qa_test": {name: evaluate_answer_loss(model, items, args.qa_batch_size, torch.device("cpu")) for name, items in qa_test.items()},
        "raw_val": evaluate(model, raw_val, batch_size=args.raw_batch_size, device="cpu").to_dict(),
        "raw_test": evaluate(model, raw_test, batch_size=args.raw_batch_size, device="cpu").to_dict(),
    }
    generation: dict[str, Any] = {}
    if not args.skip_generation:
        # v3 detailed answers are much longer; use a bigger generation budget only there.
        for split_name, groups in (("val", qa_val), ("test", qa_test)):
            for name, items in groups.items():
                budget = 80 if name == "qa_v3_detailed" else 24
                print(f"generation {name} {split_name} ({len(items)}), max_new={budget}...", flush=True)
                gen = evaluate_generation(model, items, tokenizer, budget)
                generation[f"{name}_{split_name}"] = gen
    results = {
        "experiment": "ungvar_qa_strong_ecra_all_data",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_config": model.config.__dict__,
        "mtp_n_heads": model.n_heads,
        "mtp_loss_weights": list(MTP_WEIGHTS),
        "parameter_count": model.num_parameters(),
        "residual_scale_summary": scale_summary,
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
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for key, gen in generation.items():
            for row in gen.get("_predictions", []):
                handle.write(json.dumps({**row, "set": key}, ensure_ascii=False) + "\n")
            gen.pop("_predictions", None)
    save_json(out / "results.json", results)
    (out / "tokenizer.json").write_text(json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("QA STRONG DONE", flush=True)
    print(
        f"best_epoch={best_epoch} best_step={best_step} selection={best_selection:.4f} "
        f"qa_v1_test_loss={final_metrics['qa_test']['qa_v1']['loss']:.4f} "
        f"qa_v2_test_loss={final_metrics['qa_test']['qa_v2']['loss']:.4f} "
        f"qa_v3_test_loss={final_metrics['qa_test']['qa_v3_detailed']['loss']:.4f} "
        f"qa_v4_test_loss={final_metrics['qa_test']['qa_v4_simple']['loss']:.4f} "
        f"raw_test_loss={final_metrics['raw_test']['loss']:.4f}",
        flush=True,
    )
    for key, gen in generation.items():
        print(f"{key}: EM={gen['exact_match']:.4f} F1={gen['token_f1']:.4f} n={gen['n']}", flush=True)
    print(f"saved {out / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
