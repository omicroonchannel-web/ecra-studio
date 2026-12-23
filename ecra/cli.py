"""Command line interface: ``python -m ecra train|generate ...``."""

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

from .data import make_windows, split_contiguous
from .generate import generate
from .model import ECRA, ECRAConfig, expected_parameter_count
from .tokenizers import ByteTokenizer, CharTokenizer, tokenizer_from_dict
from .training import TrainConfig, evaluate, load_model_from_checkpoint, train_ecra


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("модель")
    group.add_argument("--d", type=int, default=64, help="размерность эмбеддингов (по умолчанию 64)")
    group.add_argument("--layers", type=int, default=2, help="число блоков ECRA (по умолчанию 2)")
    group.add_argument("--dropout", type=float, default=0.15, help="dropout (по умолчанию 0.15)")
    group.add_argument("--seq-len", type=int, default=128, help="длина окна (по умолчанию 128)")
    group.add_argument(
        "--kernels",
        type=int,
        nargs="+",
        default=[3, 5, 9],
        help="размеры depthwise-ядер (по умолчанию 3 5 9)",
    )
    group.add_argument(
        "--dilations",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="дилатации, столько же, сколько ядер (по умолчанию 1 2 4)",
    )
    group.add_argument(
        "--pw-hidden-mult",
        type=int,
        default=2,
        help="множитель скрытого слоя pointwise-MLP (по умолчанию 2)",
    )


def _add_training_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("обучение")
    group.add_argument("--epochs", type=int, default=200, help="максимум эпох (по умолчанию 200)")
    group.add_argument("--batch-size", type=int, default=32, help="размер батча (по умолчанию 32)")
    group.add_argument("--lr", type=float, default=3e-4, help="базовый learning rate (3e-4)")
    group.add_argument("--weight-decay", type=float, default=0.01, help="weight decay AdamW (0.01)")
    group.add_argument("--warmup-steps", type=int, default=100, help="шагов линейного warmup (100)")
    group.add_argument("--grad-clip", type=float, default=1.0, help="max-norm обрезки градиентов (1.0)")
    group.add_argument("--label-smoothing", type=float, default=0.0, help="label smoothing (0.0)")
    group.add_argument(
        "--eval-every",
        type=int,
        default=100,
        help="промежуточная валидация каждые N шагов; 0 — только в конце эпохи (по умолчанию 100)",
    )
    group.add_argument("--patience", type=int, default=15, help="ранняя остановка: событий валидации без улучшения (15)")
    group.add_argument("--min-delta", type=float, default=1e-4, help="минимальное улучшение val loss (1e-4)")
    group.add_argument("--seed", type=int, default=42, help="seed (по умолчанию 42)")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ecra",
        description="ECRA — компактная авторегрессивная языковая модель (Conv + GRU).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="обучить ECRA на текстовом файле с нуля")
    train.add_argument("--input", required=True, help="путь к UTF-8 текстовому корпусу")
    train.add_argument("--out", default="runs/ecra", help="каталог для best.pt и metrics.json")
    train.add_argument("--tokenizer", choices=("byte", "char"), default="byte", help="токенизатор (byte по умолчанию)")
    train.add_argument("--encoding", default="utf-8", help="кодировка входного файла (utf-8)")
    train.add_argument("--val-frac", type=float, default=0.1, help="доля валидации (0.1)")
    train.add_argument("--test-frac", type=float, default=0.1, help="доля теста (0.1)")
    train.add_argument(
        "--stride",
        type=int,
        default=None,
        help="шаг нарезки train-окон; по умолчанию равен seq_len (без перекрытия)",
    )
    train.add_argument("--device", default="cpu", help="cpu или cuda (по умолчанию cpu)")
    _add_model_args(train)
    _add_training_args(train)
    train.set_defaults(func=_cmd_train)

    gen = subparsers.add_parser("generate", help="сгенерировать продолжение по checkpoint")
    gen.add_argument("--checkpoint", required=True, help="путь к best.pt, сохранённому командой train")
    gen.add_argument("--prompt", required=True, help="начальный текст")
    gen.add_argument("--max-new-tokens", type=int, default=128, help="сколько токенов сгенерировать (128)")
    gen.add_argument("--temperature", type=float, default=0.9, help="температура (0.9); 0 = greedy")
    gen.add_argument("--top-k", type=int, default=40, help="top-k (40); 0 отключает фильтр")
    gen.add_argument("--top-p", type=float, default=0.95, help="top-p (0.95)")
    gen.add_argument("--seq-len", type=int, default=None, help="окно sliding-window; по умолчанию из checkpoint")
    gen.add_argument("--repetition-penalty", type=float, default=1.0, help="штраф за повторы, >=1 (1.0 — выключен)")
    gen.add_argument("--seed", type=int, default=42, help="seed сэмплирования (по умолчанию 42)")
    gen.add_argument("--device", default="cpu", help="cpu или cuda (по умолчанию cpu)")
    gen.set_defaults(func=_cmd_generate)
    return parser


def _cmd_train(args: argparse.Namespace) -> int:
    text = Path(args.input).read_text(encoding=args.encoding)
    if not text:
        raise ValueError("входной файл пуст")

    tokenizer: ByteTokenizer | CharTokenizer
    if args.tokenizer == "byte":
        tokenizer = ByteTokenizer()
    else:
        tokenizer = CharTokenizer.from_text(text)

    ids = tokenizer.encode(text)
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
            f"в train недостаточно токенов: {len(train_ids)} при seq_len={args.seq_len}"
        )
    if not val_windows:
        raise ValueError(
            f"в validation недостаточно токенов: {len(val_ids)} при seq_len={args.seq_len}; "
            "уменьшите seq_len или увеличьте корпус"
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

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "best.pt"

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
        if args.tokenizer == "byte":
            test_metrics["bits_per_byte"] = metrics.bits_per_token

    summary: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "parameters": model.num_parameters(),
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
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"лучшая val loss: {history.best_val_loss:.4f} "
        f"(ppl {math.exp(min(history.best_val_loss, 700.0)):.2f}), шаг {history.best_step}; "
        f"прошло эпох: {history.epochs_run}; early_stop={history.stopped_early}; "
        f"время {elapsed:.1f} с",
        flush=True,
    )
    if test_metrics:
        print(
            f"test loss: {test_metrics['loss']:.4f}; "
            f"bits/token: {test_metrics['bits_per_token']:.4f}; "
            f"токенов: {test_metrics['tokens']}",
            flush=True,
        )
    print(f"checkpoint: {checkpoint_path}", flush=True)
    print(f"метрики: {out_dir / 'metrics.json'}", flush=True)
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    model, checkpoint = load_model_from_checkpoint(args.checkpoint, map_location="cpu")
    model = model.to(args.device)
    tokenizer_data = checkpoint.get("tokenizer")
    if not isinstance(tokenizer_data, dict):
        raise ValueError("в checkpoint нет описания токенизатора")
    tokenizer = tokenizer_from_dict(tokenizer_data)
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        raise ValueError("prompt не содержит токенов")

    if args.seed is not None:
        torch.manual_seed(args.seed)
    top_k: Optional[int] = None if args.top_k == 0 else args.top_k
    new_ids = generate(
        prompt_ids,
        model,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        top_p=args.top_p,
        seq_len=args.seq_len if args.seq_len is not None else model.config.seq_len,
        repetition_penalty=args.repetition_penalty,
        device=args.device,
    )
    assert isinstance(new_ids, list)
    print(tokenizer.decode(list(prompt_ids) + new_ids), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"ecra: ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
