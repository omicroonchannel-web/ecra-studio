"""RetirBas Fusion 2.5 + 3.9 — task-routed union of two complementary models.

- plain text continuation -> RetirBas 2.5 (best raw-text checkpoint);
- contextual QA -> RetirBas 3.9 (best QA checkpoint).

This is a runtime/router-level union, not a weight merge: the models have
different tokenizers (969 vs 798), depths and capacities, so their logits cannot
be averaged directly.  Each branch keeps its native tokenizer and checkpoint.

Examples:
    python experiments/retirbas_fusion.py text "Lotatuna" --max-new-tokens 48
    python experiments/retirbas_fusion.py qa "Naenu - utts?"
    python experiments/retirbas_fusion.py qa "Lĺa rjers ta Alvar lumiol?" --context "Ta Alvar lĺa kret lumiol."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ecra.yttrium import load_model

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "saved_models"
TEXT_MODEL = "2.5"
QA_MODEL = "3.9"


def build_qa_prompt(question: str, context: str = "") -> str:
    """Serialize a QA example in the exact format used to train RetirBas 3.9."""
    prompt = (f"K: {context}\n" if context else "") + f"Q: {question}\nA: "
    return prompt


def generate_text(
    prompt: str,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.9,
    top_k: int | None = 40,
    top_p: float | None = 0.95,
    repetition_penalty: float = 1.0,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Route a plain-text continuation to RetirBas 2.5."""
    model = load_model(TEXT_MODEL, models_dir=MODELS_DIR)
    result = model.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        seed=seed,
    )
    return {"route": "text", "model": model.info.name, "text": result["text"], "new_text": result["new_text"]}


def answer_question(
    question: str,
    *,
    context: str = "",
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    """Route a contextual QA request to RetirBas 3.9 (greedy)."""
    model = load_model(QA_MODEL, models_dir=MODELS_DIR)
    prompt = build_qa_prompt(question, context)
    result = model.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_k=40,
        top_p=0.95,
        repetition_penalty=1.0,
        seed=42,
    )
    answer = result["new_text"].split("\n", 1)[0].strip()
    return {
        "route": "qa",
        "model": model.info.name,
        "question": question,
        "context": context,
        "answer": answer,
        "raw_new_text": result["new_text"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="route", required=True)

    text_parser = sub.add_parser("text", help="plain text continuation -> RetirBas 2.5")
    text_parser.add_argument("prompt", nargs="+")
    text_parser.add_argument("--max-new-tokens", type=int, default=64)
    text_parser.add_argument("--temperature", type=float, default=0.9)
    text_parser.add_argument("--top-k", type=int, default=40)
    text_parser.add_argument("--top-p", type=float, default=0.95)
    text_parser.add_argument("--repetition-penalty", type=float, default=1.0)
    text_parser.add_argument("--seed", type=int, default=42)
    text_parser.add_argument("--json", action="store_true", help="print machine-readable JSON")

    qa_parser = sub.add_parser("qa", help="question answering -> RetirBas 3.9")
    qa_parser.add_argument("question", nargs="+")
    qa_parser.add_argument("--context", default="")
    qa_parser.add_argument("--max-new-tokens", type=int, default=24)
    qa_parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.route == "qa":
        result = answer_question(" ".join(args.question).strip(), context=args.context, max_new_tokens=args.max_new_tokens)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"[Fusion {result['route']} -> {result['model']}]")
            if result["context"]:
                print(f"K: {result['context']}")
            print(f"Q: {result['question']}")
            print(f"A: {result['answer']}")
    else:
        result = generate_text(
            " ".join(args.prompt).strip(),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"[Fusion {result['route']} -> {result['model']}]")
            print(result["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
