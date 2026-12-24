import json, re, collections, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tok = json.loads((root / "saved_models/RetirBas-1.6/tokenizer.json").read_text(encoding="utf-8"))
vocab = tok["vocab"]
ids = json.loads((root / "saved_models/RetirBas-1.6/tokenized_ids.json").read_text(encoding="utf-8"))
txt = "".join(vocab[i] for i in ids)
out = root / "ungvar_reference/datasetum_v3_decoded.txt"
out.write_text(txt, encoding="utf-8", newline="")
chars = sorted(set(txt))
print("chars", len(chars))
print("non-ascii-chars", "".join(c for c in chars if ord(c) > 127))
print("word tokens", len(re.findall(r"[A-Za-zÀ-žĀ-ſ'’]+", txt)))
ull = (root / "ungvar_reference/ull.txt").read_text(encoding="utf-8-sig")
print("ull chars", len(ull), "datasetum chars", len(txt))
def norm(s): return s.replace("\r\n", "\n").strip().lstrip("\ufeff")
a, b = norm(ull), norm(txt)
print("normalized equal", a == b, len(a), len(b))
if a != b:
    # find prefix/suffix similarity
    import difflib
    sm = difflib.SequenceMatcher(None, a, b)
    print("ratio", sm.ratio())
    for tag,i1,i2,j1,j2 in sm.get_opcodes():
        if tag != "equal":
            print(tag, i1, i2, repr(a[i1:i2])[:200], "->", j1, j2, repr(b[j1:j2])[:200])
# frequency
words = re.findall(r"[A-Za-zÀ-žĀ-ſ'’]+", txt.lower())
cnt = collections.Counter(words)
print("top 40", cnt.most_common(40))
print("unique wordforms lower", len(cnt))
# sentence lengths
print("lines", txt.count("\n"), "paragraph-divider count", txt.count("————"))
# vocab token info
print("tokenizer vocab size", len(vocab))
print("sample chars missing from old corpus")
alpha = "A(a), C(kʰ), Ć(tʃ), Cj(tʃʒ), D(d), E(ɛ), È(ɛː), F(f), G(ɡ), Ĝ(dʒ), H(h), Hh(x), Hq(χ), I(i), J (j), Jh(ɣ), K(k), L(l), Ĺ(lːlʲ), M(m), N(n), O(o), Ò(ŏ), P(p), R(r), S(s), Q(ɢ), T(t), U(u), Ù(ø), V(β/v), W(w), X (t͡s), Y(ɨ), Z(z), Zj(ʒʲ)"
print("ASCII letters in corpus:", "".join(sorted(set(c for c in txt if c.isascii() and c.isalpha()))))
