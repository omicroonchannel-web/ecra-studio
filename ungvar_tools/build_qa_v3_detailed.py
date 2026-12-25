# -*- coding: utf-8 -*-
"""Build Ungvar QA v3 detailed — a fresh 500 KiB dataset with long answers.

Each record has a short profile context [K] (4 facts about one person) and a
question.  The answer is deliberately multi-sentence: it gives the direct
answer and repeats the other profile facts as supporting detail.

Five question kinds per profile:
  detailed_where      — where is X?
  detailed_action     — what does X read/want/love/...?
  detailed_possession — what does X have?
  detailed_quantity   — how many ... does X have?
  detailed_yesno      — is X at PLACE? (true or false, with explanation)

All subjects are unique "adjective + person noun" descriptions (e.g.
"ta xozes ofu" — a generous teacher), so questions are unique too and do not
repeat the exact question texts of QA v1/v2.

Run from project root:
    python ungvar_tools/build_qa_v3_detailed.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from build_qa_dataset import (  # noqa: E402
    QABuilder,
    NUMERALS,
    COUNT_NOUNS,
    COUNT_SINGULAR,
    cap_sentences,
    cap,
)
from synthetic_data import (  # noqa: E402
    TRANSITIVE,
    HUMAN_SUBJECTS,
    POSSESSED,
    finite,
)

OUT = ROOT / "ungvar_qa_v3_detailed"
SEED3 = 20261224 + 9001
TARGET_BYTES = 512000  # 500 KiB

# Adjectives that can precede a person noun.  Adjectives in Ungvar do not
# change for gender/number; combinations are semantically plausible enough.
PERSON_ADJS = [
    "xelosnj", "relet", "rvan", "tejer", "xozes", "napgip", "niesidat",
    "xeloris’", "reletis’", "basatos", "mmop",
]

# Places suitable for a person's location.  Water/outer-space places from
# the raw vocabulary are intentionally not used here.
DETAIL_PLACES = [
    "whnoh", "kajbas’", "ulawhnoh", "harat", "baskret", "tapkret", "kret", "hars",
    "zajre", "tapkretadis", "jemnawhnoh", "grezji", "nofonrjaro", "fexrjaro",
    "vargadis", "jemnif", "bores", "dut", "lo",
]

# Only inanimate, countable possessions are used in the detailed dataset
# (removing e.g. "children have one man" from the generic count nouns).
V3_COUNT_NOUNS = [
    "leminozj", "whnohinozj", "harsinozj", "jablokinozj", "tarmarinozj",
    "klosvojinozj", "sowinozj",
]


def render(r) -> str:
    parts = []
    if r.get("context"):
        parts.append("[K] " + r["context"])
    parts.append("[Q] " + r["question"])
    parts.append("[A] " + r["answer"])
    parts.append("")
    return "\n".join(parts) + "\n"


def build_subjects(rng):
    """Unique 'ta ADJ NOUN' descriptions (308 possible)."""
    bases = [h[len("ta "):] for h in HUMAN_SUBJECTS]
    combos = [f"ta {adj} {base}" for adj in PERSON_ADJS for base in bases]
    rng.shuffle(combos)
    return combos


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED3)
    b = QABuilder(seed=SEED3 + 1)

    # Question texts used in v1/v2, for overlap diagnostics only.
    old_q = set()
    for folder, fname in (("ungvar_qa", "ungvar_qa_v1.jsonl"), ("ungvar_qa_v2", "ungvar_qa_v2.jsonl")):
        p = ROOT / folder / fname
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    old_q.add(json.loads(line)["question"].lower())

    subjects = build_subjects(rng)
    verbs = [v for v in TRANSITIVE if v != "xelvoj"]  # "what do you thank?" is odd

    for s in subjects:
        tense = rng.choice(["present", "present", "present", "past", "future"])
        place = rng.choice(DETAIL_PLACES)
        verb = rng.choice(verbs)
        obj = rng.choice(TRANSITIVE[verb]["objects"])
        poss = rng.choice(POSSESSED)
        num = rng.choice(NUMERALS)
        count_noun = rng.choice(V3_COUNT_NOUNS)
        if num == "las":
            count_noun = COUNT_SINGULAR[count_noun]

        v_lum = finite("lum", tense)
        v_act = finite(verb, tense)
        v_have = finite("lumeje", tense)

        loc = f"{s} lĺa {place} {v_lum}."
        act = f"{s} unx {obj} {v_act}."
        pc = f"{s} unx {poss} {v_have}."
        qty = f"{s} unx {num} {count_noun} {v_have}."
        ctx = cap_sentences(" ".join([loc, act, pc, qty]))

        # All answers are deliberately 4-sentence detailed answers; sentence
        # order puts the direct answer first.
        answers = {
            "detailed_where": " ".join([loc, act, pc, qty]),
            "detailed_action": " ".join([act, loc, pc, qty]),
            "detailed_possession": " ".join([pc, qty, loc, act]),
            "detailed_quantity": " ".join([qty, pc, loc, act]),
        }
        questions = {
            "detailed_where": (rng.choice([
                f"Lĺa rjers {s} {v_lum}?",
                f"{s} lĺa rjers {v_lum}?",
            ])),
            "detailed_action": f"{s} unx zels {v_act}?",
            "detailed_possession": f"{s} unx zels {v_have}?",
            "detailed_quantity": f"{s} unx emas {count_noun} {v_have}?",
        }
        meta = {"verb": verb, "tense": tense, "subject": s,
                "answer_sentences": 4}
        for kind, q in questions.items():
            b.add(kind, cap(q), cap_sentences(answers[kind]),
                  context=ctx, **meta)

        # yes/no with an explanation; half true, half false.
        wrong = rng.choice([p for p in DETAIL_PLACES if p != place])
        if rng.random() < 0.5:
            qy = f"{s} lĺa {place} {v_lum}?"
            ay = f"Xie, {s} lĺa {place} {v_lum}. {s} unx {obj} {v_act}. {s} unx {poss} {v_have}."
            truth = True
        else:
            qy = f"{s} lĺa {wrong} {v_lum}?"
            ay = f"Niel, {s} lĺa {place} {v_lum}. {s} unx {obj} {v_act}. {s} unx {poss} {v_have}."
            truth = False
        b.add("detailed_yesno", cap(qy), cap_sentences(ay), context=ctx,
              verb=verb, tense=tense, subject=s, truth_positive=truth,
              answer_sentences=3)

    pool = b.records
    print("pool records:", len(pool))
    raw_pool = "".join(render(r) for r in pool).encode("utf-8")
    print("pool bytes:", len(raw_pool))
    print("kinds:", dict(Counter(r["kind"] for r in pool)))

    # Exact-size packing to TARGET_BYTES using deterministic shuffle attempts.
    sizes = [len(render(r).encode("utf-8")) for r in pool]
    best = None
    for att in range(200):
        order = list(range(len(pool)))
        random.Random(SEED3 + 100 + att).shuffle(order)
        sel = []
        cur = 0
        rem = []
        for i in order:
            if cur + sizes[i] <= TARGET_BYTES:
                sel.append(i); cur += sizes[i]
            else:
                rem.append(i)
        gap = TARGET_BYTES - cur
        # Fill small gap
        changed = True
        while gap and changed:
            changed = False
            for j, i in enumerate(rem):
                if sizes[i] <= gap:
                    sel.append(i); gap -= sizes[i]; rem.pop(j); changed = True
                    break
        if gap:
            dp = {0: []}
            for j, i in enumerate(rem):
                sz = sizes[i]
                if sz > gap:
                    continue
                for sm, idxs in list(dp.items()):
                    ns = sm + sz
                    if ns <= gap and ns not in dp:
                        dp[ns] = idxs + [j]
                if gap in dp:
                    break
            if gap in dp:
                for j in dp[gap]:
                    sel.append(rem[j])
                gap = 0
        if best is None or gap < best[0]:
            best = (gap, list(sel))
        if gap == 0:
            break
    gap, sel_idx = best
    selected = [pool[i] for i in sel_idx]
    print("selected:", len(selected), "gap:", gap, "attempt offset:", att)
    if gap:
        pad = gap
    else:
        pad = 0

    # IDs, splits; all records of one profile (shared context) stay together.
    contexts = sorted({r["context"] for r in selected})
    sr = random.Random(SEED3 + 99)
    sr.shuffle(contexts)
    n_val = max(1, len(contexts) // 10)
    n_test = max(2, len(contexts) // 5)
    ctx_split = {}
    for i, c in enumerate(contexts):
        ctx_split[c] = ("validation" if i < n_val else
                        "test" if i < n_test else "train")
    for i, r in enumerate(selected, 1):
        r["id"] = f"qa3-{i:05d}"
        r["split"] = ctx_split[r["context"]]

    txt = "".join(render(r) for r in selected) + "\n" * pad
    raw = txt.encode("utf-8")
    print("FINAL bytes", len(raw), "records", len(selected), "contexts", len(contexts),
          "padding", pad)
    assert len(raw) == TARGET_BYTES
    (OUT / "ungvar_qa_v3_detailed.txt").write_bytes(raw)

    with open(OUT / "ungvar_qa_v3_detailed.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # --- stats
    kinds = Counter(r["kind"] for r in selected)
    splits = Counter(r["split"] for r in selected)
    qset = {r["question"].lower() for r in selected}
    words = re.findall(r"[A-Za-zÀ-žĀ-ſ][A-Za-zÀ-žĀ-ſ'’]*", txt)
    from check_ungvar import classify
    unknown = sorted(set(w for w in words if classify(w) == "UNKNOWN"))
    answer_sents = Counter(len(re.findall(r"[.!?](?:\s|$)", r["answer"])) for r in selected)

    stats = {
        "version": "ungvar_qa_v3_detailed",
        "generated_on": "2026-12-24",
        "seed": SEED3,
        "records": len(selected),
        "contexts": len(contexts),
        "bytes_txt": len(raw),
        "characters_txt": len(txt),
        "target_bytes": TARGET_BYTES,
        "kinds": dict(kinds),
        "splits": dict(splits),
        "contexts_by_split": dict(Counter(ctx_split[c] for c in contexts)),
        "avg_answer_chars": round(sum(len(r["answer"]) for r in selected) / len(selected), 1),
        "min_answer_chars": min(len(r["answer"]) for r in selected),
        "max_answer_chars": max(len(r["answer"]) for r in selected),
        "answer_sentence_counts": dict(answer_sents),
        "duplicate_questions": len(selected) - len(qset),
        "overlap_v1_v2_questions": len(qset & old_q),
        "overlap_v1_v2_contexts": len({r["context"] for r in selected} & {
            json.loads(l)["context"] for p in [ROOT / "ungvar_qa" / "ungvar_qa_v1.jsonl", ROOT / "ungvar_qa_v2" / "ungvar_qa_v2.jsonl"]
            if p.exists() for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("context")}),
        "unknown_word_types": unknown,
        "notes": "Every answer is multi-sentence; each context is a 4-fact profile with a unique decorated subject. txt = 512000 bytes = 500 KiB.",
    }
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # --- preview
    from collections import defaultdict
    by = defaultdict(list)
    for r in selected:
        by[r["kind"]].append(r)
    pr = random.Random(11)
    prev = ["# Ungvar QA v3 detailed — превью\n",
            f"Всего пар: **{len(selected)}** · контекстов: **{len(contexts)}** · `ungvar_qa_v3_detailed.txt` = **{len(raw)} байт** (500 КиБ)\n",
            f"Средняя длина ответа: **{stats['avg_answer_chars']} символов**, минимум {stats['min_answer_chars']}, максимум {stats['max_answer_chars']}. Все ответы состоят из 3–4 предложений.\n",
            "Типы: " + ", ".join(f"`{k}` — {v}" for k, v in kinds.most_common()) + "\n"]
    for k in kinds:
        prev.append(f"\n## {k} ({kinds[k]})\n")
        for r in pr.sample(by[k], min(2, len(by[k]))):
            prev.append(f"- `{r['id']}` **K:** {r['context']}")
            prev.append(f"  **Q:** {r['question']}")
            prev.append(f"  **A:** {r['answer']}")
    (OUT / "preview.md").write_text("\n".join(prev) + "\n", encoding="utf-8")

    print("kinds", dict(kinds), "splits", dict(splits), "contexts_by_split", stats["contexts_by_split"])
    print("avg_answer_chars", stats["avg_answer_chars"], "min", stats["min_answer_chars"], "max", stats["max_answer_chars"])
    print("answer_sentence_counts", dict(answer_sents))
    print("overlap old q", stats["overlap_v1_v2_questions"], "old ctx", stats["overlap_v1_v2_contexts"])
    print("unknown", unknown[:20], len(unknown))


if __name__ == "__main__":
    main()
