# -*- coding: utf-8 -*-
"""Validate Ungvar QA v2: byte size, structure, consistency, v1 disjointness."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "ungvar_qa_v2"
V1 = ROOT / "ungvar_qa" / "ungvar_qa_v1.jsonl"
sys.path.insert(0, str(HERE))
from check_ungvar import TOKEN_RE, classify  # noqa: E402

PERSPECTIVE = {"Naenu": "aen", "Naenuinozj": "bul"}
TIME = {"past": "yniz", "present": "lomlosis", "future": "erwhovenlos"}


def main():
    records = [json.loads(l) for l in (OUT / "ungvar_qa_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    stats = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))
    v1 = [json.loads(l) for l in V1.read_text(encoding="utf-8").splitlines() if l.strip()]
    v1q = {r["question"].lower() for r in v1}
    errors = []

    raw = (OUT / "ungvar_qa_v2.txt").read_bytes()
    if len(raw) != 512000:
        errors.append(f"txt is {len(raw)} bytes, expected 512000")
    if len(raw) != stats["bytes_txt"]:
        errors.append("stats bytes_txt differs")
    if len(records) != stats["records"]:
        errors.append("stats records differs")
    if stats.get("v1_question_overlap") != 0:
        errors.append("stats v1 overlap is not zero")

    qs = [r["question"] for r in records]
    if len(set(q.lower() for q in qs)) != len(qs):
        errors.append("duplicate questions")
    if {q.lower() for q in qs} & v1q:
        errors.append("question overlap with v1: " + str(len({q.lower() for q in qs} & v1q)))
    v1ctx = {r["context"] for r in v1 if r.get("context")}
    ctxs = {r["context"] for r in records if r.get("context")}
    if ctxs & v1ctx:
        errors.append("context overlap with v1")

    unknown = set()
    for r in records:
        for f in ("question", "answer"):
            if not r.get(f):
                errors.append("empty %s: %s" % (f, r.get("id")))
        if not r["question"].endswith("?"):
            errors.append("question not ?: " + r["id"])
        if not r["answer"].endswith((".", "!", "?")):
            errors.append("answer end: " + r["id"])
        for k in ("question", "answer", "context"):
            for w in TOKEN_RE.findall(str(r.get(k, ""))):
                if classify(w) == "UNKNOWN":
                    unknown.add(w)

    for r in records:
        if r["kind"] == "yes_no_transitive":
            prefix = "Niel, " if r["truth_negative"] else "Xie, "
            if not r["answer"].startswith(prefix):
                errors.append("yes/no prefix: " + r["id"]); continue
            body = r["answer"][len(prefix):-1]
            qbody = r["question"][:-1]
            for k, v in PERSPECTIVE.items():
                if qbody.startswith(k + " "):
                    qbody = v + qbody[len(k):]
                    break
            else:
                qbody = qbody[0].lower() + qbody[1:]
            if qbody != body:
                errors.append("yes/no body: " + r["id"])

    for r in records:
        if r["kind"] == "reading_comprehension":
            if not r.get("context") or r["answer"].lower() not in r["context"].lower():
                errors.append("rc answer not in context: " + r["id"])
        if r["kind"] == "time_when":
            tense = r.get("tense")
            if tense and not r["answer"].startswith(TIME[tense].capitalize() + ", "):
                errors.append("time_when time word: " + r["id"])

    g2s = defaultdict(set)
    for r in records:
        g2s[r.get("context") or r["question"]].add(r["split"])
    if any(len(v) > 1 for v in g2s.values()):
        errors.append("context split leakage")

    txt = raw.decode("utf-8")
    nq = len(re.findall(r"^\[Q\] ", txt, re.M))
    na = len(re.findall(r"^\[A\] ", txt, re.M))
    nk = len(re.findall(r"^\[K\] ", txt, re.M))
    if nq != len(records) or na != len(records):
        errors.append(f"marker count Q={nq} A={na} records={len(records)}")
    if nk != sum(1 for r in records if r.get("context")):
        errors.append(f"marker count K={nk}")

    print("records:", len(records), "bytes:", len(raw))
    print("kinds:", dict(Counter(r["kind"] for r in records)))
    print("splits:", dict(Counter(r["split"] for r in records)))
    print("contexts:", len(ctxs))
    print("v1 overlap:", len({q.lower() for q in qs} & v1q), "v1 context overlap:", len(ctxs & v1ctx))
    print("unknown:", sorted(unknown))
    print("errors:", len(errors))
    for e in errors[:20]:
        print(" -", e)
    return 1 if errors or unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
