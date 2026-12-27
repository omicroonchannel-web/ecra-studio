#!/usr/bin/env python3
"""Prepare an arbitrary non-Ungvar dataset for ECRA's train_bpe.py.

Supported inputs: plain text, JSONL/NDJSON, JSON, CSV, TSV and (optionally)
Parquet.  The output is one UTF-8 plain-text corpus for
``python train_bpe.py --input corpus.txt``.

Examples:
    python tools/prepare_text_dataset.py --input data.jsonl --text-column text --out data/corpus.txt
    python tools/prepare_text_dataset.py --input chat.jsonl --messages-column messages --shuffle --out data/chat.txt
    python tools/prepare_text_dataset.py --input train.csv --text-columns title body --out data/corpus.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Sequence

TEXT_SUFFIXES = {".txt", ".text", ".md", ".rst", ".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".parquet"}
TEXT_KEYS = (
    "text", "content", "document", "article", "body", "passage", "sentence",
    "story", "review", "transcript", "code", "answer", "completion",
)
MESSAGE_KEYS = ("messages", "message", "conversation", "conversations", "chat")
QA_KEYS = (
    ("question", "answer"), ("prompt", "completion"), ("prompt", "response"),
    ("instruction", "output"), ("input", "output"),
)
ROLE_ALIASES = {"human": "user", "gpt": "assistant", "bot": "assistant", "ai": "assistant"}


def _as_text(value: Any) -> str:
    """Coerce common JSON field types to text without serializing metadata."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := _as_text(item)).strip())
    if isinstance(value, dict):
        for key in ("content", "text", "value", "message"):
            if key in value:
                return _as_text(value[key])
        return ""
    return ""


def _get_path(record: Any, path: str) -> Any:
    """Get a top-level key or a dotted key such as ``conversation.messages``."""
    if isinstance(record, dict) and path in record:
        return record[path]
    current = record
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _messages_to_text(messages: Any, field_separator: str) -> str:
    if isinstance(messages, str):
        return messages
    if not isinstance(messages, list):
        return _as_text(messages)
    lines: list[str] = []
    for message in messages:
        if isinstance(message, str):
            lines.append(message)
            continue
        if not isinstance(message, dict):
            lines.append(_as_text(message))
            continue
        role = message.get("role") or message.get("from") or message.get("speaker") or "user"
        role = ROLE_ALIASES.get(str(role).lower(), str(role))
        value = None
        for key in ("content", "value", "text", "message"):
            if key in message:
                value = message[key]
                break
        content = _as_text(value).strip()
        if content:
            lines.append(f"{role}: {content}")
    return field_separator.join(lines)


def _split_columns(values: Sequence[str] | None) -> list[str]:
    columns: list[str] = []
    for value in values or []:
        columns.extend(part.strip() for part in value.split(",") if part.strip())
    return columns


def extract_text(
    record: Any,
    *,
    text_columns: Sequence[str] = (),
    messages_column: str | None = None,
    question_column: str | None = None,
    answer_column: str | None = None,
    field_separator: str = "\n\n",
) -> str:
    """Extract training text from one JSON object / CSV row / JSON string."""
    if isinstance(record, str):
        return record
    if isinstance(record, list):
        return field_separator.join(part for item in record if (part := extract_text(
            item, text_columns=text_columns, messages_column=messages_column,
            question_column=question_column, answer_column=answer_column,
            field_separator=field_separator,
        )).strip())
    if not isinstance(record, dict):
        return _as_text(record)

    if text_columns:
        parts = [_as_text(_get_path(record, column)) for column in text_columns]
        return field_separator.join(part for part in parts if part.strip())

    if messages_column:
        return _messages_to_text(_get_path(record, messages_column), field_separator)

    if question_column or answer_column:
        if not question_column or not answer_column:
            raise ValueError("--question-column and --answer-column must be used together")
        question = _as_text(_get_path(record, question_column)).strip()
        answer = _as_text(_get_path(record, answer_column)).strip()
        if not question and not answer:
            return ""
        return f"Question: {question}{field_separator}Answer: {answer}".strip()

    for key in MESSAGE_KEYS:
        value = record.get(key)
        if isinstance(value, list):
            return _messages_to_text(value, field_separator)

    for question_key, answer_key in QA_KEYS:
        if question_key in record and answer_key in record:
            question_text = _as_text(record[question_key]).strip()
            answer_text = _as_text(record[answer_key]).strip()
            if question_text or answer_text:
                return f"Question: {question_text}{field_separator}Answer: {answer_text}".strip()

    for key in TEXT_KEYS:
        if key in record:
            text = _as_text(record[key])
            if text.strip():
                return text

    # Last-resort support for flat JSON dictionaries of strings.
    string_values = [value for value in record.values() if isinstance(value, str) and value.strip()]
    if string_values:
        return field_separator.join(string_values)
    raise ValueError(
        "Could not find a text field. Pass --text-columns field1 field2, "
        "--messages-column messages, or --question-column/--answer-column."
    )


def _iter_jsonl(path: Path, encoding: str) -> Iterator[Any]:
    with path.open("r", encoding=encoding) as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON line: {exc}") from exc


def _iter_json(path: Path, encoding: str) -> Iterator[Any]:
    text = path.read_text(encoding=encoding).lstrip("\ufeff")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Some files use the .json suffix but are actually JSON Lines.
        yield from _iter_jsonl(path, encoding)
        return
    if isinstance(data, list):
        yield from data
    elif isinstance(data, dict):
        for wrapper in ("data", "records", "rows", "items"):
            if isinstance(data.get(wrapper), list):
                yield from data[wrapper]
                return
        # A dict with equal-length list values is treated as columnar data.
        list_values = [value for value in data.values() if isinstance(value, list)]
        if data and list_values and len(list_values) == len(data):
            lengths = {len(value) for value in list_values}
            if len(lengths) == 1:
                keys = list(data)
                for index in range(next(iter(lengths))):
                    yield {key: data[key][index] for key in keys}
                return
        yield data
    else:
        yield data


def _iter_delimited(path: Path, encoding: str, delimiter: str) -> Iterator[dict[str, str]]:
    with path.open("r", encoding=encoding, newline="") as handle:
        yield from csv.DictReader(handle, delimiter=delimiter)


def _iter_parquet(path: Path) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Parquet input requires optional pyarrow: pip install pyarrow. "
            "Alternatively export the dataset as .jsonl/.csv first."
        ) from exc
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=4096):
        yield from batch.to_pylist()


def detect_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".text", ".md", ".rst"}:
        return "txt"
    if suffix in {".jsonl", ".ndjson"}:
        return "jsonl"
    if suffix == ".json":
        return "json"
    if suffix == ".csv":
        return "csv"
    if suffix == ".tsv":
        return "tsv"
    if suffix == ".parquet":
        return "parquet"
    raise ValueError(f"Unsupported input extension: {path.suffix or '<none>'} ({path})")


def iter_records(path: Path, fmt: str, encoding: str) -> Iterator[Any]:
    if fmt == "txt":
        text = path.read_text(encoding=encoding).lstrip("\ufeff")
        yield text
    elif fmt == "jsonl":
        yield from _iter_jsonl(path, encoding)
    elif fmt == "json":
        yield from _iter_json(path, encoding)
    elif fmt == "csv":
        yield from _iter_delimited(path, encoding, ",")
    elif fmt == "tsv":
        yield from _iter_delimited(path, encoding, "\t")
    elif fmt == "parquet":
        yield from _iter_parquet(path)
    else:
        raise ValueError(f"Unknown format: {fmt}")


def discover_files(inputs: Sequence[str], recursive: bool, extensions: Sequence[str] | None = None) -> list[Path]:
    allowed_suffixes = {ext if ext.startswith(".") else "." + ext for ext in extensions} if extensions else TEXT_SUFFIXES
    files: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_dir():
            candidate_iter = path.rglob("*") if recursive else path.iterdir()
            for candidate in sorted(candidate_iter):
                if candidate.is_file() and candidate.suffix.lower() in allowed_suffixes:
                    files.append(candidate)
        else:
            files.append(path)
    if not files:
        raise ValueError("No input files found. Check --input, --recursive and --extensions.")
    return files


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", required=True, help="files or directories with the source dataset")
    parser.add_argument("--out", type=Path, required=True, help="output plain-text corpus path")
    parser.add_argument("--format", choices=["auto", "txt", "jsonl", "json", "csv", "tsv", "parquet"], default="auto")
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--text-column", "--text-columns", dest="text_columns", nargs="+", default=None,
                        help="field(s) to join; comma-separated and/or space-separated")
    parser.add_argument("--messages-column", default=None, help="column containing a list of {role, content} messages")
    parser.add_argument("--question-column", default=None)
    parser.add_argument("--answer-column", default=None)
    parser.add_argument("--field-separator", default="\n\n", help="separator when joining text fields/messages")
    parser.add_argument("--separator", default="\n\n", help="separator between output documents")
    parser.add_argument("--min-chars", type=int, default=1)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--dedupe", action="store_true", help="drop exact duplicate documents")
    parser.add_argument("--shuffle", action="store_true", help="shuffle documents before writing (recommended before 80/10/10 split)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--extensions", nargs="+", default=None, help="extensions to include when reading directories")
    parser.add_argument("--stats-json", type=Path, default=None)
    args = parser.parse_args(argv)

    files = discover_files(args.input, args.recursive, args.extensions)
    columns = _split_columns(args.text_columns)
    texts: list[str] = []
    seen: set[str] = set()
    stats = Counter()
    for path in files:
        fmt = detect_format(path) if args.format == "auto" else args.format
        file_records = 0
        for record in iter_records(path, fmt, args.encoding):
            file_records += 1
            stats["records_in"] += 1
            try:
                text = extract_text(
                    record, text_columns=columns, messages_column=args.messages_column,
                    question_column=args.question_column, answer_column=args.answer_column,
                    field_separator=args.field_separator,
                )
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            if not normalized:
                stats["skipped_empty"] += 1
                continue
            if len(normalized) < args.min_chars:
                stats["skipped_short"] += 1
                continue
            if args.dedupe:
                if normalized in seen:
                    stats["skipped_duplicate"] += 1
                    continue
                seen.add(normalized)
            texts.append(normalized)
            if args.max_records is not None and len(texts) >= args.max_records:
                break
        print(f"{path}: {file_records} records", file=sys.stderr)
        if args.max_records is not None and len(texts) >= args.max_records:
            break
    if not texts:
        raise SystemExit("No usable text records found. Check the input columns/encoding.")
    if args.shuffle:
        random.Random(args.seed).shuffle(texts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    corpus = args.separator.join(texts) + "\n"
    args.out.write_text(corpus, encoding="utf-8", newline="\n")
    stats.update(
        records_out=len(texts), chars_out=len(corpus), bytes_out=len(corpus.encode("utf-8")),
        files=len(files), shuffled=int(args.shuffle), deduped=int(args.dedupe),
    )
    summary = {
        "output": str(args.out.resolve()), "files": [str(path) for path in files],
        "stats": dict(stats), "text_columns": columns, "messages_column": args.messages_column,
        "question_column": args.question_column, "answer_column": args.answer_column,
        "shuffle": bool(args.shuffle), "seed": args.seed if args.shuffle else None,
    }
    if args.stats_json:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Wrote {args.out}: {stats['records_out']} documents, {stats['chars_out']} characters, "
        f"{stats['bytes_out']} UTF-8 bytes; skipped duplicate={stats['skipped_duplicate']}, "
        f"empty={stats['skipped_empty']}, short={stats['skipped_short']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
