"""Ask the Ungvar QA v1 fine-tuned checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecra import generate, load_model_from_checkpoint
from ecra.bpe import BPETokenizer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = ROOT / "saved_models" / "RetirBas-3.0" / "best.pt"
DEFAULT_DATASET = ROOT / "ungvar_qa" / "ungvar_qa_v1.jsonl"
QA2_DATASET = ROOT / "ungvar_qa_v2" / "ungvar_qa_v2.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="*", help="question in Ungvar")
    parser.add_argument("--context", default="", help="optional context (K)")
    parser.add_argument("--id", help="take context/question/expected answer from dataset id, e.g. qa-0004")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=None, help="default: tokenizer.json next to checkpoint")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()

    context = args.context
    expected = None
    if args.id:
        dataset = DEFAULT_DATASET if args.id.startswith("qa-") else QA2_DATASET if args.id.startswith("qa2-") else DEFAULT_DATASET
        rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
        record = next((row for row in rows if row["id"] == args.id), None)
        if record is None:
            parser.error(f"dataset id not found: {args.id}")
        question = record["question"]
        context = record.get("context") or context
        expected = record["answer"]
    else:
        question = " ".join(args.question).strip()
        if not question:
            parser.error("give a question as positional arguments or use --id")

    prompt = (f"K: {context}\n" if context else "") + f"Q: {question}\nA: "
    tokenizer_path = args.tokenizer or args.checkpoint.with_name("tokenizer.json")
    tokenizer = BPETokenizer.from_dict(json.loads(tokenizer_path.read_text(encoding="utf-8")))
    model, _ = load_model_from_checkpoint(args.checkpoint, map_location="cpu")
    generated = generate(
        tokenizer.encode(prompt),
        model,
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
        top_k=None,
        top_p=None,
        repetition_penalty=1.0,
        device="cpu",
    )
    answer = tokenizer.decode(generated).split("\n", 1)[0].strip()
    print(f"Q: {question}")
    if context:
        print(f"K: {context}")
    print(f"A: {answer}")
    if expected is not None:
        print(f"Эталон: {expected}")
        print("EM:", "да" if answer.strip() == expected.strip() else "нет")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
