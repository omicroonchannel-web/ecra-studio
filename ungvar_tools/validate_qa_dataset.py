# -*- coding: utf-8 -*-
"""Validate Ungvar QA v1: structure, orthography, answer consistency."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "ungvar_qa"
sys.path.insert(0, str(HERE))
from check_ungvar import TOKEN_RE, classify  # noqa: E402

PERSPECTIVE = {"Naenu": "aen", "Naenuinozj": "bul"}


def main():
    p = OUT / "ungvar_qa_v1.jsonl"
    records = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    errors = []
    qs = [r["question"] for r in records]
    if len(set(qs)) != len(qs):
        errors.append("duplicate questions")
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        errors.append("duplicate ids")

    unknown = set()
    for r in records:
        for field in ("question", "answer", "context"):
            if field not in r or not isinstance(r[field], str) or not r[field].strip():
                if field == "context":
                    continue
                errors.append("empty/missing field " + field + " in " + r.get("id", "?"))
        if not r["question"].endswith("?"):
            errors.append("bad question punctuation: " + r["id"])
        if not r["answer"].endswith((".", "!", "?")):
            errors.append("bad answer punctuation: " + r["id"])
        text = " ".join(str(r.get(k, "")) for k in ("question", "answer", "context"))
        for tok in TOKEN_RE.findall(text):
            if classify(tok) == "UNKNOWN":
                unknown.add(tok)

    # yes/no consistency with construction metadata
    for r in records:
        if r["kind"] != "yes_no_transitive":
            continue
        assert "truth_negative" in r and "answer_yes" in r
        prefix = "Niel, " if r["truth_negative"] else "Xie, "
        if not r["answer"].startswith(prefix):
            errors.append("yes/no prefix mismatch: " + r["id"])
            continue
        body = r["answer"][len(prefix):-1]
        qbody = r["question"][:-1]
        # perspective conversion: Naenu -> aen, Naenuinozj -> bul
        for k, v in PERSPECTIVE.items():
            if qbody.startswith(k + " "):
                qbody = v + qbody[len(k):]
                break
        else:
            qbody = qbody[0].lower() + qbody[1:]
        if qbody != body:
            errors.append("yes/no answer body mismatch: " + r["id"])

    # reading comprehension: answer must be a sentence from context
    rc = [r for r in records if r["kind"] == "reading_comprehension"]
    for r in rc:
        if "context" not in r:
            errors.append("no context: " + r["id"])
        elif r["answer"].lower() not in r["context"].lower():
            errors.append("answer not in context: " + r["id"])

    # group-wise split: questions sharing a context never span splits
    g2s = defaultdict(set)
    for r in records:
        g2s[r.get("context") or r["question"]].add(r["split"])
    leaked = [k for k, v in g2s.items() if len(v) > 1]
    if leaked:
        errors.append(f"split leakage across {len(leaked)} groups")

    # id/index sanity for the plain-text export
    txt = (OUT / "ungvar_qa_v1.txt").read_text(encoding="utf-8")
    n_q = len(re.findall(r"^\[Q\] ", txt, re.M))
    n_a = len(re.findall(r"^\[A\] ", txt, re.M))
    n_k = len(re.findall(r"^\[K\] ", txt, re.M))
    if n_q != len(records) or n_a != len(records):
        errors.append("plain text Q/A marker count mismatch")
    if n_k != len(rc) or n_k != len([r for r in records if r.get("context")]):
        errors.append("plain text context marker count mismatch")

    print("records:", len(records))
    print("kinds:", dict(Counter(r["kind"] for r in records)))
    print("splits:", dict(Counter(r["split"] for r in records)))
    print("contexts:", len({r["context"] for r in rc}))
    print("unknown word types:", sorted(unknown))
    print("txt markers: K=%d Q=%d A=%d" % (n_k, n_q, n_a))
    print("errors:", len(errors))
    for e in errors[:30]:
        print("  -", e)
    if unknown:
        print("UNKNOWN:", unknown)
    return 1 if errors or unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
