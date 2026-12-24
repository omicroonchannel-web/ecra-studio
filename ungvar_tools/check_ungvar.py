# -*- coding: utf-8 -*-
"""Spell-check and light morphological check of Ungvar text.

Usage: python check_ungvar.py FILE [FILE ...]
A word is accepted if it is attested (case-insensitive) in the reference
materials, or if it is a regular plural/finite verb form of an attested root.
This is not a full parser; it is a guard against typos and invented words.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORDS = set((ROOT / "ungvar_tools/lexicon_words.txt").read_text(encoding="utf-8").splitlines())
TOKEN_RE = re.compile(r"[A-Za-zÀ-žĀ-ſ][A-Za-zÀ-žĀ-ſ'’]*")

VERB_SUFFIX_RE = re.compile(r"(iij|iol|nion)(loal|mojr|hiew|kip|lut)?$")


def base_candidates(word: str):
    w = word.lower()
    out = []
    if w.endswith("inozj"):
        out.append(w[:-5])
    m = VERB_SUFFIX_RE.search(w)
    if m:
        root = w[:m.start()]
        if root:
            out.append(root)
    # zyl- possessive
    if w.startswith("zyl"):
        out.append(w[3:])
    return out


def classify(word: str):
    w = word.lower()
    if w in WORDS:
        return "attested"
    for b in base_candidates(word):
        if b in WORDS:
            return "regular:" + b
    return "UNKNOWN"


def main(paths):
    bad_total = 0
    for path in paths:
        text = Path(path).read_text(encoding="utf-8-sig")
        toks = TOKEN_RE.findall(text)
        unknown = {}
        for t in toks:
            c = classify(t)
            if c == "UNKNOWN":
                unknown[t] = unknown.get(t, 0) + 1
        print(f"{path}: tokens={len(toks)} unique={len(set(toks))} unknown={len(unknown)}")
        for w, n in sorted(unknown.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  UNKNOWN {w!r} x{n}")
        bad_total += len(unknown)
    return 1 if bad_total else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
