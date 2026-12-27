# -*- coding: utf-8 -*-
"""Validate Ungvar Text ULL: 128 KiB, non-QA prose, vocabulary, block integrity."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "ungvar_text_ull_128kb"
ULL = ROOT / "ungvar_reference" / "ull.txt"
sys.path.insert(0, str(HERE))
from check_ungvar import TOKEN_RE, classify  # noqa: E402


def render(rec):
    return rec["text"] + "\n\n"


def main():
    records = [json.loads(l) for l in (OUT / "ungvar_text_ull_128kb.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    stats = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))
    raw = (OUT / "ungvar_text_ull_128kb.txt").read_bytes()
    txt = raw.decode("utf-8")
    errors = []

    if len(raw) != 131072:
        errors.append(f"bytes {len(raw)} != 131072")
    if len(records) != stats["blocks"]:
        errors.append("block count stats mismatch")
    joined = "\n\n".join(r["text"] for r in records) + "\n"
    if joined != txt:
        errors.append("txt != join(jsonl text)")
    if len({r["id"] for r in records}) != len(records):
        errors.append("duplicate ids")
    if len({r["text"] for r in records}) != len(records):
        errors.append("duplicate texts")

    unknown = set()
    all_sentences = []
    for r in records:
        if not r.get("text") or not r.get("title") or not r.get("genre"):
            errors.append("missing field " + r.get("id", "?"))
            continue
        if "\n" not in r["text"]:
            errors.append("missing title separator " + r["id"])
        title, body = r["text"].split("\n", 1)
        if title != r["title"]:
            errors.append("title mismatch " + r["id"])
        if "\n" in body:
            errors.append("body must be one paragraph " + r["id"])
        if "?" in r["text"]:
            errors.append("question mark in text " + r["id"])
        if "[" in r["text"] or "]" in r["text"]:
            errors.append("bracket/QA marker in text " + r["id"])
        if re.search(r"(?i)\b(?:question|answer|вопрос|ответ)\b", r["text"]):
            pass
        all_sentences.extend(re.split(r"(?<=[.!?])\s+", body.strip()))
        for w in TOKEN_RE.findall(r["text"]):
            if classify(w) == "UNKNOWN":
                unknown.add(w)

    if "?" in txt:
        errors.append("question mark in txt")
    if "[Q]" in txt or "[A]" in txt:
        errors.append("QA markers in txt")
    # ULL correction: a bare proper name in a nominal predicate is not
    # preceded by the article ta (Alvar - ...), unlike Ta ger anaphora.
    bad_nominal = re.findall(r"\bTa [A-ZÀ-Ž][A-Za-zÀ-ž’]+ -", txt)
    if bad_nominal:
        errors.append("article ta before proper name in nominal predicate: %r" % bad_nominal[:5])

    if dict(Counter(r["genre"] for r in records)) != stats["genres"]:
        errors.append("genre counts stats mismatch")
    if dict(Counter(r["split"] for r in records)) != stats["splits"]:
        errors.append("split stats mismatch")

    # Compare exact sentences to ULL: new synthetic text must not copy sentences.
    ull = ULL.read_text(encoding="utf-8-sig")
    ull_sents = {s.strip().lower() for s in re.split(r"(?<=[.!?])\s+|\n+", ull) if s.strip()}
    ours = {s.strip().lower() for s in all_sentences if s.strip()}
    overlap = ours & ull_sents
    if overlap:
        errors.append(f"exact sentence copies from ULL: {len(overlap)}")

    # ULL-style markers must be present.
    for key, needle in (("ta_ger", "Ta ger"), ("luns", "luns"), ("et", "Et "),
                        ("lja_guj", "Lĺa guj"), ("lja_place", " lĺa "),
                        ("veks", " veks "), ("sul", " sùl ")):
        if txt.count(needle) != stats["ull_style_markers"][key]:
            errors.append("marker stats mismatch: " + key)
    if any(stats["ull_style_markers"][k] == 0 for k in ("ta_ger", "luns", "et", "lja_guj", "sul")):
        errors.append("missing ULL-style marker")

    print("bytes:", len(raw), "chars:", len(txt))
    print("blocks:", len(records), "genres:", dict(Counter(r["genre"] for r in records)))
    print("splits:", dict(Counter(r["split"] for r in records)))
    print("questions marks:", txt.count("?"), "unknown:", sorted(unknown))
    print("exact ULL sentence overlap:", len(overlap))
    print("avg sentences/block:", round(len([s for s in all_sentences if s.strip()]) / len(records), 2))
    print("markers:", stats["ull_style_markers"])
    print("errors:", len(errors))
    for e in errors[:20]:
        print(" -", e)
    return 1 if errors or unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
