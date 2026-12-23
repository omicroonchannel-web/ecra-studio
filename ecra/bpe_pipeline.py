"""Standalone «tokenize any .txt, then train ECRA» program.

Run either as::

    python train_bpe.py --input corpus.txt --out runs/bpe
    python -m ecra.bpe_pipeline --input corpus.txt --out runs/bpe

Pipeline:
1. read the text (UTF-8 by default);
2. train the custom :class:`~ecra.bpe.BPETokenizer`: char-level initial
   vocabulary, then a merge pass with ``min_freq=60, min_len=2``, then a pass
   with ``min_freq=35, min_len=3`` (configurable flags);
3. encode the whole corpus into token ids and save ``tokenizer.json`` and
   ``tokenized_ids.json``;
4. split the token stream contiguously 80/10/10, cut windows and train ECRA;
5. save ``best.pt`` and ``metrics.json``.  The checkpoint embeds the BPE
   tokenizer, so ``python -m ecra generate --checkpoint runs/bpe/best.pt ...``
   works directly.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from .bpe import BPEStage, BPETokenizer
from .cli import _add_model_args, _add_training_args
from .data import make_windows, split_contiguous
from .model import ECRA, ECRAConfig, expected_parameter_count
from .training import TrainConfig, evaluate, train_ecra


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python train_bpe.py",
        description=(
            "Собственный BPE (char-level → min_freq=60/min_len=2 → "
            "min_freq=35/min_len=3), токенизация корпуса и обучение ECRA."
        ),
    )
    parser.add_argument("--input", required=True, help="путь к любому текстовому файлу")
    parser.add_argument("--out", default="runs/bpe", help="каталог артефактов (runs/bpe)")
    parser.add_argument("--encoding", default="utf-8", help="кодировка входного файла (utf-8)")
    parser.add_argument("--val-frac", type=float, default=0.1, help="доля валидации (0.1)")
    parser.add_argument("--test-frac", type=float, default=0.1, help="доля теста (0.1)")
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="шаг нарезки train-окон; по умолчанию seq_len (без перекрытия)",
    )
    parser.add_argument("--device", default="cpu", help="cpu или cuda (по умолчанию cpu)")

    bpe = parser.add_argument_group("собственный BPE")
    bpe.add_argument("--stage1-min-freq", type=int, default=60, help="проход 1: min_freq (60)")
    bpe.add_argument("--stage1-min-len", type=int, default=2, help="проход 1: min_len (2)")
    bpe.add_argument("--stage2-min-freq", type=int, default=35, help="проход 2: min_freq (35)")
    bpe.add_argument("--stage2-min-len", type=int, default=3, help="проход 2: min_len (3)")
    bpe.add_argument(
        "--no-save-ids",
        action="store_true",
        help="не сохранять tokenized_ids.json (сам BPE и обучение выполняются как обычно)",
    )

    _add_model_args(parser)
    _add_training_args(parser)
    return parser


def run_bpe_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute tokenization + training described by parsed CLI arguments."""

    text = Path(args.input).read_text(encoding=args.encoding)
    if not text:
        raise ValueError("входной файл пуст")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out_dir / "tokenizer.json"
    tokenized_ids_path = out_dir / "tokenized_ids.json"
    checkpoint_path = out_dir / "best.pt"
    metrics_path = out_dir / "metrics.json"

    stages = (
        BPEStage(args.stage1_min_freq, args.stage1_min_len),
        BPEStage(args.stage2_min_freq, args.stage2_min_len),
    )

    print(
        f"BPE: старт с char-level, символов в алфавите: {len(set(text))}; "
        f"символов в тексте: {len(text)}",
        flush=True,
    )

    def on_event(event: str, payload: dict[str, Any]) -> None:
        if event == "stage_start":
            print(
                f"BPE: проход {payload['stage']} — min_freq={payload['min_freq']}, "
                f"min_len={payload['min_len']}; vocabulary до: {payload['vocab']}",
                flush=True,
            )
        elif event == "stage_end":
            print(
                f"BPE: проход {payload['stage']} завершён — merges={payload['merges']}, "
                f"добавлено токенов={payload['added_tokens']}, "
                f"vocabulary: {payload['vocab_before']} → {payload['vocab_after']}",
                flush=True,
            )

    tokenizer = BPETokenizer.train(text, stages=stages, on_event=on_event)
    tokenizer_path.write_text(
        json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ids = tokenizer.encode(text)
    if tokenizer.decode(ids) != text:
        raise RuntimeError("BPE round-trip failed: decode(encode(text)) != text")
    if not args.no_save_ids:
        tokenized_ids_path.write_text(
            json.dumps(ids, separators=(",", ":")), encoding="utf-8"
        )

    chars_per_token = len(text) / max(1, len(ids))
    print(
        f"BPE: vocabulary={tokenizer.vocab_size}, merges={len(tokenizer.merges)}; "
        f"токенов={len(ids)} (сжатие {chars_per_token:.2f} симв./токен)",
        flush=True,
    )

    train_frac = 1.0 - args.val_frac - args.test_frac
    if train_frac <= 0.0:
        raise ValueError("сумма val-frac и test-frac должна быть меньше 1")
    train_ids, val_ids, test_ids = split_contiguous(
        ids, (train_frac, args.val_frac, args.test_frac)
    )
    train_windows = make_windows(train_ids, args.seq_len, stride=args.stride)
    val_windows = make_windows(val_ids, args.seq_len)
    test_windows = make_windows(test_ids, args.seq_len)
    if not train_windows:
        raise ValueError(
            f"в train недостаточно BPE-токенов: {len(train_ids)} при seq_len={args.seq_len}"
        )
    if not val_windows:
        raise ValueError(
            f"в validation недостаточно BPE-токенов: {len(val_ids)} при seq_len={args.seq_len}; "
            "уменьшите --seq-len или увеличьте корпус"
        )

    model_config = ECRAConfig(
        vocab_size=tokenizer.vocab_size,
        d=args.d,
        n_layers=args.layers,
        dropout=args.dropout,
        seq_len=args.seq_len,
        kernel_sizes=tuple(args.kernels),
        dilations=tuple(args.dilations),
        pw_hidden_mult=args.pw_hidden_mult,
    )
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model = ECRA(**asdict(model_config))
    expected = expected_parameter_count(model.config)
    if model.num_parameters() != expected:
        raise RuntimeError(
            f"parameter-count mismatch: actual {model.num_parameters()}, expected {expected}"
        )

    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_steps=args.warmup_steps,
        label_smoothing=args.label_smoothing,
        eval_every=args.eval_every if args.eval_every != 0 else None,
        patience=args.patience,
        min_delta=args.min_delta,
        seed=args.seed,
    )

    print(
        f"ECRA: {model.num_parameters():,} параметров; vocab={tokenizer.vocab_size}; "
        f"d={args.d}; layers={args.layers}; seq_len={args.seq_len}",
        flush=True,
    )
    print(
        f"окон: train={len(train_windows)}, val={len(val_windows)}, test={len(test_windows)}; "
        f"токенов: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}",
        flush=True,
    )

    def on_eval(record: dict[str, Any]) -> None:
        train_part = record["train_loss"]
        train_text = f"{train_part:.4f}" if train_part is not None else "n/a"
        print(
            f"[eval] epoch={record['epoch'] + 1} step={record['step']} "
            f"train_loss={train_text} val_loss={record['val_loss']:.4f} "
            f"ppl={record['val_perplexity']:.2f} lr={record['lr']:.3e}",
            flush=True,
        )

    started = time.perf_counter()
    history = train_ecra(
        model,
        train_windows,
        val_windows,
        train_config,
        checkpoint_path=checkpoint_path,
        checkpoint_extra={
            "tokenizer": tokenizer.to_dict(),
            "train_config": asdict(train_config),
        },
        on_eval=on_eval,
        device=args.device,
    )
    elapsed = time.perf_counter() - started

    test_metrics: dict[str, Any] = {}
    if test_windows:
        metrics = evaluate(
            model, test_windows, batch_size=args.batch_size, device=args.device
        )
        test_metrics = metrics.to_dict()

    summary: dict[str, Any] = {
        "input": str(args.input),
        "checkpoint": str(checkpoint_path),
        "parameters": model.num_parameters(),
        "tokenization": {
            "type": "bpe",
            "characters": len(text),
            "tokens": len(ids),
            "vocab_size": tokenizer.vocab_size,
            "char_alphabet": tokenizer.initial_vocab_size,
            "merges": len(tokenizer.merges),
            "chars_per_token": chars_per_token,
            "stages": [
                {"min_freq": stage.min_freq, "min_len": stage.min_len}
                for stage in tokenizer.stages
            ],
            "stage_stats": tokenizer.stage_stats,
            "tokenizer_path": str(tokenizer_path),
            "tokenized_ids_path": None if args.no_save_ids else str(tokenized_ids_path),
        },
        "model_config": asdict(model.config),
        "train_config": asdict(train_config),
        "windows": {
            "train": len(train_windows),
            "val": len(val_windows),
            "test": len(test_windows),
        },
        "tokens": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "elapsed_seconds": elapsed,
        "best_val_loss": history.best_val_loss,
        "best_step": history.best_step,
        "steps": history.steps,
        "epochs_run": history.epochs_run,
        "stopped_early": history.stopped_early,
        "test": test_metrics,
        "history": history.history,
    }
    metrics_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"лучшая val loss: {history.best_val_loss:.4f} "
        f"(ppl {math.exp(min(history.best_val_loss, 700.0)):.2f}), шаг {history.best_step}; "
        f"прошло эпох: {history.epochs_run}; early_stop={history.stopped_early}; "
        f"время обучения {elapsed:.1f} с",
        flush=True,
    )
    if test_metrics:
        print(
            f"test loss: {test_metrics['loss']:.4f}; "
            f"bits/token: {test_metrics['bits_per_token']:.4f}; "
            f"токенов: {test_metrics['tokens']}",
            flush=True,
        )
    print(f"токенизатор: {tokenizer_path}", flush=True)
    if not args.no_save_ids:
        print(f"id корпуса: {tokenized_ids_path}", flush=True)
    print(f"checkpoint: {checkpoint_path}", flush=True)
    print(f"метрики: {metrics_path}", flush=True)
    print(
        "генерация: python -m ecra generate --checkpoint "
        f'"{checkpoint_path}" --prompt "..."',
        flush=True,
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_bpe_pipeline(args)
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"train_bpe: ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
