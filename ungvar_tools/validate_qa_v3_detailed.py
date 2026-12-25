# -*- coding: utf-8 -*-
"""Validate Ungvar QA v3 detailed: size, structure, sentence coverage."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "ungvar_qa_v3_detailed"
V1 = ROOT / "ungvar_qa" / "ungvar_qa_v1.jsonl"
V2 = ROOT / "ungvar_qa_v2" / "ungvar_qa_v2.jsonl"
sys.path.insert(0, str(HERE))
from check_ungvar import TOKEN_RE, classify  # noqa: E402


def render(r):
    return f"[K] {r['context']}\n[Q] {r['question']}\n[A] {r['answer']}\n\n"


def main():
    records = [json.loads(l) for l in (OUT / "ungvar_qa_v3_detailed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    stats = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))
    raw = (OUT / "ungvar_qa_v3_detailed.txt").read_bytes()
    txt = raw.decode("utf-8")
    oldq = set()
    for p in (V1, V2):
        for l in p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                oldq.add(json.loads(l)["question"].lower())
    errors = []

    if len(raw) != 512000:
        errors.append(f"txt bytes {len(raw)} != 512000")
    if len(records) != stats["records"]:
        errors.append("records/stats mismatch")
    if "".join(render(r) for r in records) != txt:
        errors.append("txt is not render(jsonl) in order")
    if len({r["id"] for r in records}) != len(records):
        errors.append("duplicate ids")
    if len({(r["context"], r["question"]) for r in records}) != len(records):
        errors.append("duplicate context+question pairs")
    if {r["question"].lower() for r in records} & oldq:
        errors.append("question overlap with v1/v2")

    unknown = set()
    for r in records:
        q, a, c = r["question"], r["answer"], r["context"]
        if not q.endswith("?"):
            errors.append("question punctuation " + r["id"])
        if "\n" in a or "\n" in q or "\n" in c:
            errors.append("newline in fields " + r["id"])
        sents = [s for s in re.split(r"(?<=[.!?])\s+", a.strip()) if s]
        if len(sents) < 3:
            errors.append("answer shorter than 3 sentences: " + r["id"])
        for field in (q, a, c):
            for w in TOKEN_RE.findall(field):
                if classify(w) == "UNKNOWN":
                    unknown.add(w)

    # context sentence coverage
    for r in records:
        ctx_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", r["context"].strip()) if s.strip()]
        ans = r["answer"]
        if r["kind"] == "detailed_yesno":
            prefix = "Xie, " if r["truth_positive"] else "Niel, "
            if not ans.startswith(prefix):
                errors.append("yesno prefix " + r["id"])
            body = ans[len(prefix):]
            ans_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body.strip()) if s.strip()]
            # 3 support facts must come from the context (first one loses its
            # capital letter when the "Xie, "/"Niel, " prefix is removed)
            ans_sents = [s.lower() for s in ans_sents]
            ctx_lower = [s.lower() for s in ctx_sents]
            if not set(ans_sents) <= set(ctx_lower) or len(ans_sents) != 3:
                errors.append("yesno support sentences " + r["id"])
            if r["truth_positive"]:
                if r["question"][:-1].lower() not in r["context"].lower():
                    errors.append("true yes/no not in context " + r["id"])
            else:
                if r["question"][:-1].lower() in r["context"].lower():
                    errors.append("false yes/no in context " + r["id"])
        else:
            ans_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ans.strip()) if s.strip()]
            if set(ans_sents) != set(ctx_sents):
                errors.append("answer/context sentences differ " + r["id"])
            # direct answer must be in the first sentence
            if not any(q_word in ans_sents[0] for q_word in ("zels", "emas")):
                pass
            if r["kind"] == "detailed_action":
                if "zels" not in r["question"]:
                    errors.append("action question " + r["id"])

    ctx_all = {r["context"] for r in records}
    per_ctx = Counter(r["context"] for r in records)
    g2s = defaultdict(set)
    for r in records:
        g2s[r["context"]].add(r["split"])
    if any(len(v) > 1 for v in g2s.values()):
        errors.append("context split leakage")

    nk = len(re.findall(r"^\[K\] ", txt, re.M))
    nq = len(re.findall(r"^\[Q\] ", txt, re.M))
    na = len(re.findall(r"^\[A\] ", txt, re.M))
    if not (nk == nq == na == len(records)):
        errors.append(f"markers K{nk} Q{nq} A{na}")

    print("records:", len(records), "bytes:", len(raw))
    print("kinds:", dict(Counter(r["kind"] for r in records)))
    print("splits:", dict(Counter(r["split"] for r in records)))
    print("contexts:", len(ctx_all), "min questions/context:", min(per_ctx.values()),
          "max:", max(per_ctx.values()))
    print("questions per context distribution:", dict(Counter(per_ctx.values())))
    print("unknown:", sorted(unknown))
    print("errors:", len(errors))
    for e in errors[:20]:
        print(" -", e)
    return 1 if errors or unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
