"""Pre3Bench — how well a model (usually a QA model) retains pre-3.0 skills.

The benchmark uses the official held-out raw test stream of RetirBas 2.0 (the
tail 10% of its tokenized corpus; it is absent from QA models' raw replay
training).  Three task types are scored with bits per Unicode character, which
is tokenizer-independent (lower is better):

* ``raw_bpc``       — unconditional continuation of the whole held-out stream;
* ``next_line_bpc``  — conditional bits/char of a next line given the previous line;
* ``next_word_bpc``  — conditional bits/char of the next line's first word.

The two conditional tasks have a strict newline boundary.  Neither BPE 2.0/3.9
nor the 2.5 tokenizer merges across newlines, so prefix/target token
concatenation is exact and checkable.  The headline ``pre3_score`` is the
equal-weight mean of the three BPC values (lower better).  All models in the
main table use the same vocab798 tokenizer and same test text; models with
another tokenizer may be passed explicitly but are marked "different_vocab".

Example:
    python experiments/pre3bench.py --models RetirBas-2.0 RetirBas-3.9 \
        --out experiments/pre3bench_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ecra.bpe import BPETokenizer
from ecra.data import split_contiguous
from ecra.training import load_model_from_checkpoint

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "saved_models"
BASE = MODELS_DIR / "RetirBas-2.0"
DEFAULT_MODELS = ["RetirBas-2.0", "RetirBas-3.0", "RetirBas-3.1", "RetirBas-3.4", "RetirBas-3.7", "RetirBas-3.7.5", "RetirBas-3.9"]
LN2 = math.log(2.0)


def load_stream() -> tuple[list[int], str]:
    tokenizer = BPETokenizer.from_dict(json.loads((BASE / "tokenizer.json").read_text(encoding="utf-8")))
    ids = json.loads((BASE / "tokenized_ids.json").read_text(encoding="utf-8"))
    _, _, test_ids = split_contiguous(ids, (0.8, 0.1, 0.1))
    return test_ids, tokenizer.decode(test_ids)


def line_examples(text: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line_pairs: list[dict[str, str]] = []
    word_pairs: list[dict[str, str]] = []
    for previous, target in zip(lines, lines[1:]):
        if 10 <= len(target) <= 90 and len(previous) <= 160:
            line_pairs.append({"prefix": previous + "\n", "target": target})
        word = target.split()[0] if target.split() else ""
        if len(word) >= 2:
            word_pairs.append({"prefix": previous + "\n", "target": word})
    return line_pairs, word_pairs


@torch.no_grad()
def raw_stream_bpc(model, ids: list[int], char_count: int, *, window: int, batch_size: int = 8) -> float:
    """Sliding-window next-token NLL, normalized by Unicode characters."""
    windows = []
    start = 0
    while start < len(ids) - 1:
        chunk = ids[start : start + window]
        if len(chunk) >= 2:
            windows.append(torch.tensor(chunk, dtype=torch.long))
        start += window - 1
    total_nll = 0.0
    for begin in range(0, len(windows), batch_size):
        group = windows[begin : begin + batch_size]
        width = max(len(row) for row in group)
        inputs = torch.zeros((len(group), width), dtype=torch.long)
        targets = torch.full((len(group), width), -100, dtype=torch.long)
        for row, token_ids in enumerate(group):
            inputs[row, : len(token_ids)] = token_ids
            targets[row, : len(token_ids) - 1] = token_ids[1:]
        logits, _ = model(inputs)
        total_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum"))
    return total_nll / LN2 / char_count


@torch.no_grad()
def conditional_bpc(model, tokenizer: BPETokenizer, examples: list[dict[str, str]], *, window: int, batch_size: int = 16) -> tuple[float, int]:
    prepared = []
    skipped = 0
    for example in examples:
        prefix, target = example["prefix"], example["target"]
        prefix_ids = tokenizer.encode(prefix)
        target_ids = tokenizer.encode(target)
        if not target_ids:
            skipped += 1
            continue
        # The newline boundary must be exact for a meaningful conditional score.
        if tokenizer.encode(prefix + target) != prefix_ids + target_ids:
            skipped += 1
            continue
        max_context = window - len(target_ids)
        if max_context < 1:
            skipped += 1
            continue
        context = prefix_ids[-max_context:]
        prepared.append((context + target_ids, len(context), target_ids, len(target)))
    total_nll = 0.0
    total_chars = sum(instance[3] for instance in prepared)
    for begin in range(0, len(prepared), batch_size):
        group = prepared[begin : begin + batch_size]
        width = max(len(row[0]) for row in group)
        inputs = torch.zeros((len(group), width), dtype=torch.long)
        targets = torch.full((len(group), width), -100, dtype=torch.long)
        for row, (sequence, context_len, target_ids, _chars) in enumerate(group):
            inputs[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
            start = context_len - 1
            targets[row, start : start + len(target_ids)] = torch.tensor(target_ids, dtype=torch.long)
        logits, _ = model(inputs)
        total_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum"))
    return total_nll / LN2 / total_chars, skipped


def evaluate_model(name: str, ids: list[int], text: str, line_pairs, word_pairs, *, max_window: int, threads: int) -> dict:
    directory = MODELS_DIR / name
    tokenizer = BPETokenizer.from_dict(json.loads((directory / "tokenizer.json").read_text(encoding="utf-8")))
    model, _checkpoint = load_model_from_checkpoint(directory / "best.pt")
    model.eval()
    window = min(int(model.config.seq_len), int(max_window))
    token_ids = tokenizer.encode(text)
    raw_bpc = raw_stream_bpc(model, token_ids, len(text), window=window)
    line_bpc, line_skipped = conditional_bpc(model, tokenizer, line_pairs, window=window)
    word_bpc, word_skipped = conditional_bpc(model, tokenizer, word_pairs, window=window)
    return {
        "model": name,
        "tokenizer_vocab": len(tokenizer.vocab),
        "same_tokenizer_as_2_0": len(tokenizer.vocab) == 798,
        "window": window,
        "raw_bpc": raw_bpc,
        "next_line_bpc": line_bpc,
        "next_word_bpc": word_bpc,
        "pre3_score": (raw_bpc + line_bpc + word_bpc) / 3.0,
        "skipped_line": line_skipped,
        "skipped_word": word_skipped,
        "raw_token_count": len(token_ids),
        "raw_char_count": len(text),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "pre3bench_results.json")
    parser.add_argument("--max-window", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    test_ids, text = load_stream()
    line_pairs, word_pairs = line_examples(text)
    print(f"Pre3Bench: raw chars={len(text)}, lines={len(line_pairs)}, words={len(word_pairs)}", flush=True)
    results = []
    baseline = None
    for name in args.models:
        started = time.time()
        row = evaluate_model(name, test_ids, text, line_pairs, word_pairs, max_window=args.max_window, threads=args.threads)
        row["elapsed_seconds"] = time.time() - started
        if baseline is None and name == "RetirBas-2.0":
            baseline = row
        if baseline is not None and baseline.get("pre3_score"):
            row["retention_vs_2_0"] = baseline["pre3_score"] / row["pre3_score"]
        results.append(row)
        print(
            f"{name}: raw={row['raw_bpc']:.4f} nextline={row['next_line_bpc']:.4f} "
            f"nextword={row['next_word_bpc']:.4f} score={row['pre3_score']:.4f} ({row['elapsed_seconds']:.1f}s)",
            flush=True,
        )
    payload = {
        "benchmark": "Pre3Bench",
        "version": 1,
        "source": "RetirBas-2.0 tokenized_ids test split (10% tail, vocab798)",
        "task_counts": {"raw_characters": len(text), "next_line": len(line_pairs), "next_word": len(word_pairs)},
        "metrics": "bits per Unicode character (lower is better); pre3_score = mean(raw_bpc, next_line_bpc, next_word_bpc)",
        "max_window": args.max_window,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
