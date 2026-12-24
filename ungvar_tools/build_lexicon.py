"""Build a working word list from the Ungvar reference materials.

The output is not a dictionary: it is the set of word forms attested in
the reference documents and the Datasetum v3 corpus.  It is used as a
spell-check dictionary for synthetic texts.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "ungvar_reference"
OUT = ROOT / "ungvar_tools"

TOKEN_RE = re.compile(r"[A-Za-zÀ-žĀ-ſ][A-Za-zÀ-žĀ-ſ'’]*")

files = [
    REF / "slovar_ungvar.txt",
    REF / "ungvar_table.csv",
    REF / "ull.txt",
    REF / "datasetum_v3_decoded.txt",
]

words = {}
chars = set()
for path in files:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    chars.update(text)
    for m in TOKEN_RE.finditer(text):
        w = m.group(0)
        words.setdefault(w.lower(), set()).add(path.name)

# Sort for stable diffs, preserve case variants separately too
case_forms = {}
for path in files:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    for m in TOKEN_RE.finditer(text):
        w = m.group(0)
        case_forms.setdefault(w, 0)
        case_forms[w] += 1

(OUT / "lexicon_words.txt").write_text("\n".join(sorted(words)), encoding="utf-8", newline="\n")
(OUT / "lexicon_case_forms.txt").write_text("\n".join(sorted(case_forms)), encoding="utf-8", newline="\n")
(OUT / "reference_charset.txt").write_text("".join(sorted(chars)), encoding="utf-8", newline="\n")

print("files:", ", ".join(f.name for f in files))
print("unique word forms (case-insensitive):", len(words))
print("unique case forms:", len(case_forms))
print("non-ASCII chars:", "".join(sorted(c for c in chars if ord(c) > 127)))
print("word count:", len(case_forms))
