# -*- coding: utf-8 -*-
"""Validate Ungvar Dialogues v1: 54 KiB, alternation, markers, vocabulary."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "ungvar_dialogues_v1_54kb"
sys.path.insert(0, str(HERE))
from check_ungvar import TOKEN_RE, classify  # noqa: E402


def render(d):
    return "".join(f"[{t['speaker']}] {t['text']}\n" for t in d["turns"]) + "\n"


def main():
    dialogues = [json.loads(l) for l in (OUT / "ungvar_dialogues_v1_54kb.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    stats = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))
    raw = (OUT / "ungvar_dialogues_v1_54kb.txt").read_bytes()
    txt = raw.decode("utf-8")
    errors = []

    if len(raw) != 55296:
        errors.append(f"bytes {len(raw)} != 55296")
    if len(dialogues) != stats["dialogues"]:
        errors.append("dialogue count stats mismatch")
    if "".join(render(d) for d in dialogues) != txt:
        errors.append("txt != render(jsonl)")
    if len({d["id"] for d in dialogues}) != len(dialogues):
        errors.append("duplicate ids")
    keys = [tuple((t["speaker"], t["text"]) for t in d["turns"]) for d in dialogues]
    if len(set(keys)) != len(dialogues):
        errors.append("duplicate dialogues")

    total_turns = 0
    unknown = set()
    topics = Counter()
    splits = Counter()
    for d in dialogues:
        topics[d["topic"]] += 1
        splits[d["split"]] += 1
        if d["split"] not in ("train", "validation", "test"):
            errors.append("bad split " + d["id"])
        turns = d["turns"]
        if len(turns) < 4 or len(turns) % 2:
            errors.append("bad number of turns " + d["id"])
        for i, t in enumerate(turns):
            want = "U" if i % 2 == 0 else "A"
            if t["speaker"] != want:
                errors.append("speaker alternation " + d["id"]); break
            if not t["text"].strip() or "\n" in t["text"]:
                errors.append("empty/newline text " + d["id"])
            for w in TOKEN_RE.findall(t["text"]):
                if classify(w) == "UNKNOWN":
                    unknown.add(w)
        total_turns += len(turns)

    if dict(topics) != stats["topics"]:
        errors.append("topic counts stats mismatch")
    if total_turns != stats["turns_total"]:
        errors.append("turns total stats mismatch")
    counts = [len(d["turns"]) for d in dialogues]
    if (min(counts), max(counts)) != (stats["turns_per_dialogue"]["min"], stats["turns_per_dialogue"]["max"]):
        errors.append("turn range mismatch")

    nU = len(re.findall(r"^\[U\] ", txt, re.M))
    nA = len(re.findall(r"^\[A\] ", txt, re.M))
    if nU != nA or nU + nA != total_turns:
        errors.append(f"markers U={nU} A={nA} turns={total_turns}")

    # check that every dialogue ends with assistant
    if any(d["turns"][-1]["speaker"] != "A" for d in dialogues):
        errors.append("dialogue doesn't end with A")

    print("bytes:", len(raw))
    print("dialogues:", len(dialogues), "turns:", total_turns, "avg turns:", round(total_turns/len(dialogues), 2))
    print("topics:", dict(topics))
    print("splits:", dict(splits))
    print("U/A markers:", nU, nA)
    print("unknown:", sorted(unknown))
    print("errors:", len(errors))
    for e in errors[:20]:
        print(" -", e)
    return 1 if errors or unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
