# -*- coding: utf-8 -*-
"""Validate Ungvar QA v4 simple: 128 KiB, unique pairs, yes/no polarity."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "ungvar_qa_v4_simple"
sys.path.insert(0, str(HERE))
from check_ungvar import TOKEN_RE, classify  # noqa: E402


def render(r):
    return f"[Q] {r['question']}\n[A] {r['answer']}\n\n"


def main():
    records = [json.loads(l) for l in (OUT / "ungvar_qa_v4_simple.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    stats = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))
    raw = (OUT / "ungvar_qa_v4_simple.txt").read_bytes()
    txt = raw.decode("utf-8")
    errors = []

    if len(raw) != 131072:
        errors.append(f"txt bytes {len(raw)} != 131072")
    if len(records) != stats["records"] or len(raw) != stats["bytes_txt"]:
        errors.append("stats mismatch")
    if "".join(render(r) for r in records) != txt:
        errors.append("txt != render(jsonl)")
    if len({r["id"] for r in records}) != len(records):
        errors.append("duplicate ids")
    if len({r["question"].lower() for r in records}) != len(records):
        errors.append("duplicate questions")
    if "context" in records[0] or any("context" in r for r in records):
        errors.append("unexpected context")

    unknown = set()
    yesno_kinds = ("simple_yesno_you", "simple_yesno_you_past", "simple_yesno_you_future",
                   "simple_yesno_youpl", "simple_yesno_youpl_past", "simple_yesno_youpl_future",
                   "simple_poss_yesno", "simple_where_yesno", "simple_yesno_preference")
    yes = no = 0
    for r in records:
        if not r["question"] or not r["answer"]:
            errors.append("empty field " + r["id"])
        if "\n" in r["question"] or "\n" in r["answer"]:
            errors.append("newline in fields " + r["id"])
        if r["kind"] in yesno_kinds:
            if "truth_positive" not in r:
                errors.append("missing truth_positive " + r["id"]); continue
            if r["truth_positive"]:
                yes += 1
                if not r["answer"].startswith("Xie, "):
                    errors.append("expected Xie: " + r["id"])
                if not r["answer"].endswith("."):
                    errors.append("answer not . " + r["id"])
            else:
                no += 1
                if not r["answer"].startswith("Niel, "):
                    errors.append("expected Niel: " + r["id"])
                if " niel " not in r["answer"]:
                    errors.append("negative answer lacks niel: " + r["id"])
            if not r["question"].endswith("?"):
                errors.append("yesno question lacks ?: " + r["id"])
        for field in (r["question"], r["answer"]):
            for w in TOKEN_RE.findall(field):
                if classify(w) == "UNKNOWN":
                    unknown.add(w)

    nq = len(re.findall(r"^\[Q\] ", txt, re.M))
    na = len(re.findall(r"^\[A\] ", txt, re.M))
    if nq != len(records) or na != len(records):
        errors.append(f"marker counts Q={nq} A={na}")

    nonq = Counter(r["kind"] for r in records if not r["question"].endswith("?"))
    curated = sum(1 for r in records if r.get("origin") == "curated")
    if curated != stats.get("curated_records"):
        errors.append("curated count mismatch")

    print("records:", len(records), "bytes:", len(raw))
    print("kinds:", dict(Counter(r["kind"] for r in records)))
    print("splits:", dict(Counter(r["split"] for r in records)))
    print("yesno: Xie=%d Niel=%d; curated=%d; non-? prompts=%s" % (yes, no, curated, dict(nonq)))
    print("unknown:", sorted(unknown))
    print("errors:", len(errors))
    for e in errors[:20]:
        print(" -", e)
    return 1 if errors or unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
