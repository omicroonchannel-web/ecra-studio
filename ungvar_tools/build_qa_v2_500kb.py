# -*- coding: utf-8 -*-
"""Build Ungvar QA v2 — a fresh ~500 KiB question-answer corpus for ECRA.

Rules:
* all QA pairs are newly generated with a new seed;
* the question text of Ungvar QA v1 is excluded (no overlap with v1);
* the plain-text file ungvar_qa_v2.txt is exactly 512 000 bytes (500 KiB);
* every question has exactly one answer, answers of reading-comprehension
  pairs appear in their context.

Run from project root:
    python ungvar_tools/build_qa_v2_500kb.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from build_qa_dataset import (  # noqa: E402
    QABuilder,
    TENSES,
    MOTION_PLACES,
    NUMERALS,
    COUNT_NOUNS,
    COUNT_SINGULAR,
    SAFE_SUBJECTS,
    ANSWER_SUBJECT,
    answer_subject,
    cap_sentences,
    cap,
)

from synthetic_data import (  # noqa: E402
    TRANSITIVE,
    HUMAN_SUBJECTS,
    POSSESSED,
    PLACES,
    finite,
    plural,
)

OUT = ROOT / "ungvar_qa_v2"
V1 = ROOT / "ungvar_qa" / "ungvar_qa_v1.jsonl"
SEED2 = 20261224 + 4242
TARGET_BYTES = 512000  # 500 KiB


def render(r) -> str:
    """Render one record for the plain-text file (ends with a blank line)."""
    parts = []
    if r.get("context"):
        parts.append("[K] " + r["context"])
    parts.append("[Q] " + r["question"])
    parts.append("[A] " + r["answer"])
    parts.append("")
    return "\n".join(parts) + "\n"


def gen_time_when(b: QABuilder, n=600):
    """NEW in v2: 'Guj ...?' — 'When ...?' with yesterday/today/tomorrow."""
    got = 0
    attempts = 0
    time_word = {"past": "yniz", "present": "lomlosis", "future": "erwhovenlos"}
    verbs = list(TRANSITIVE)
    while got < n and attempts < n * 500:
        attempts += 1
        verb = b.rng.choice(verbs)
        cfg = TRANSITIVE[verb]
        obj = b.rng.choice(cfg["objects"])
        subj = b.rng.choice(SAFE_SUBJECTS)
        asubj = answer_subject(subj)
        tense = b.rng.choice(["past", "present", "future"])
        v = finite(verb, tense)
        q = f"Guj {subj} unx {obj} {v}?"
        a = f"{time_word[tense].capitalize()}, {asubj} unx {obj} {v}."
        if b.add("time_when", cap(q), a, verb=verb, tense=tense):
            got += 1


def gen_comprehension_v2(b: QABuilder, n=300):
    """NEW reading-comprehension contexts generated from random profiles.

    Profile template:
        S lĺa PLACE lum-.
        S unx OBJECT VERB-.
        S unx POSSESSED lumeje-.
    Questions: Where is S? What does S do with the object? What does S have?
    """
    got = 0
    attempts = 0
    seen_contexts = set()
    verb_names = list(TRANSITIVE)
    while got < n and attempts < 50000:
        attempts += 1
        subj = b.rng.choice(HUMAN_SUBJECTS)
        place = b.rng.choice(PLACES)
        verb = b.rng.choice(verb_names)
        cfg = TRANSITIVE[verb]
        obj = b.rng.choice(cfg["objects"])
        poss = b.rng.choice(POSSESSED)
        tense = b.rng.choice(["present", "present", "past", "past", "future"])
        v = finite(verb, tense)
        v_lum = finite("lum", tense)
        v_have = finite("lumeje", tense)
        ctx = (f"{subj} lĺa {place} {v_lum}. {subj} unx {obj} {v}. "
               f"{subj} unx {poss} {v_have}.")
        ctx = cap_sentences(ctx)
        if ctx in seen_contexts:
            continue
        # Alternative word order (subject first) was not used by QA v1,
        # so there are many fresh where-questions available for v2.
        q1 = f"{subj} lĺa rjers {v_lum}?"
        a1 = f"{subj} lĺa {place} {v_lum}."
        q2 = f"{subj} unx zels {v}?"
        a2 = f"{subj} unx {obj} {v}."
        q3 = f"{subj} unx zels {v_have}?"
        a3 = f"{subj} unx {poss} {v_have}."
        if any(q.lower() in b.seen_questions for q in (q1, q2, q3)):
            continue
        # If q2/q3 are already used, try alternative word order "Zels S ...?".
        if q2.lower() in b.seen_questions:
            continue
        added = 0
        added += int(b.add("reading_comprehension", cap(q1), cap(a1), context=ctx))
        added += int(b.add("reading_comprehension", cap(q2), cap(a2), context=ctx))
        added += int(b.add("reading_comprehension", cap(q3), cap(a3), context=ctx))
        seen_contexts.add(ctx)
        got += added
    print("comprehension_v2:", got, "contexts:", len(seen_contexts))


def gen_where_located_alt(b: QABuilder, n=130):
    """v2: where-questions with subject-first word order (not used by v1)."""
    got = 0
    attempts = 0
    while got < n and attempts < n * 500:
        attempts += 1
        subj = b.rng.choice(SAFE_SUBJECTS)
        place = b.rng.choice(PLACES)
        tense = b.rng.choice(["present", "past", "future"])
        v = finite("lum", tense)
        q = f"{subj} lĺa rjers {v}?"
        a = f"{subj} lĺa {place} {v}."
        if b.add("where_located", cap(q), cap(a), tense=tense, word_order="subject_first"):
            got += 1
    print("where_located_alt:", got)


def gen_extra_smalltalk(b: QABuilder):
    """A few new (not v1) conversational pairs for v2."""
    pairs = [
        ("Zels ta naenu lomlosis jemosiol?", "Aen unx sćipinat luns xerj jemosiol."),
        ("Zels ta naenu lomlosis morosiol?", "Aen unx mleno morosiol."),
        ("Zels ta naenu erwhovenlos sùl kùl gajatotasiol?", "Aen unx loum sùl vojlitis gajatotasiol."),
        ("Naenu unx emas leminozj lumejeiol?", "Aen unx bunt leminozj lumejeiol."),
        ("Naenu unx emas sindùn lumejeiol?", "Aen unx nint no sindùn lumejeiol."),
        ("Ta naenu unx amos lumejeiol?", "Xie, aen unx amos lumejeiol."),
        ("Ta naenu unx bafalj lumejeiol?", "Xie, aen unx bafalj lumejeiol."),
        ("Naenu unx vargar lumejeiol?", "Niel, aen unx vargar niel lumejeiol."),
        ("Naenu lĺa tapkret lumiol?", "Niel, aen lĺa kret lumiol."),
        ("Naenu unx zels sùl kùl gajatotasiol?", "Aen unx loum sùl vojlitis gajatotasiol."),
        ("Buffs ta naenu lumiol?", "Xelosnj lumiol, tanam."),
        ("Naenu lĺa rjers nofoniol?", "Aen lĺa kret nofoniol."),
    ]
    for q, a in pairs:
        b.add("smalltalk_v2", cap(q), cap(a), conversational=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v1_records = [json.loads(l) for l in V1.read_text(encoding="utf-8").splitlines() if l.strip()]
    v1_question_set = {r["question"].lower() for r in v1_records}
    v1_context_set = {r["context"] for r in v1_records if r.get("context")}

    b = QABuilder(seed=SEED2)
    # Pre-populated seen_questions makes all v1 question texts unavailable.
    b.seen_questions = {q: None for q in v1_question_set}

    # New context-based questions first: they need specific (subject, verb) pairs.
    gen_comprehension_v2(b, 330)
    gen_time_when(b, 600)
    gen_extra_smalltalk(b)
    b.gen_yesno(2500)
    b.gen_wh_object(1300)
    b.gen_wh_subject(600)
    b.gen_where_located(650)
    gen_where_located_alt(b, 110)
    b.gen_where_direction(400)
    b.gen_where_origin(300)
    b.gen_possession_what(750)
    b.gen_quantity(550)

    pool = b.records
    print("pool records:", len(pool), "pool bytes:", len("".join(render(r) for r in pool).encode("utf-8")))
    print("pool kinds:", dict(Counter(r["kind"] for r in pool)))

    # Deterministic packing to exactly TARGET_BYTES. Try several shuffle
    # seeds; the sizes are numerous and varied, so a greedy pass reaches the
    # target exactly for one of them. Fallback below is trailing whitespace.
    sizes = [len(render(r).encode("utf-8")) for r in pool]
    best = None
    for att in range(200):
        order = list(range(len(pool)))
        random.Random(SEED2 + 1 + att).shuffle(order)
        sel_idx = []
        cur = 0
        rem = []
        for i in order:
            if cur + sizes[i] <= TARGET_BYTES:
                sel_idx.append(i)
                cur += sizes[i]
            else:
                rem.append(i)
        gap = TARGET_BYTES - cur
        # Fill small residual with one/two unselected records if possible.
        changed = True
        while gap and changed:
            changed = False
            for j, i in enumerate(rem):
                if sizes[i] <= gap:
                    sel_idx.append(i)
                    gap -= sizes[i]
                    rem.pop(j)
                    changed = True
                    break
        # exact subset-sum for a small residual
        if gap:
            dp = {0: []}
            for j, i in enumerate(rem):
                sz = sizes[i]
                if sz > gap:
                    continue
                for s, idxs in list(dp.items()):
                    ns = s + sz
                    if ns <= gap and ns not in dp:
                        dp[ns] = idxs + [j]
                if gap in dp:
                    break
            if gap in dp:
                for j in dp[gap]:
                    sel_idx.append(rem[j])
                gap = 0
        if best is None or gap < best[0]:
            best = (gap, list(sel_idx))
        if gap == 0:
            break
    gap, sel_idx = best
    # Preserve the order in which records were selected, but deterministic.
    selected = [pool[i] for i in sel_idx]
    print("packed selected:", len(selected), "gap after greedy+subset:", gap,
          "attempts up to seed offset", att)
    if gap:
        # deterministic harmless whitespace at EOF if exact subset not found
        pad_newlines = gap  # all these bytes are ASCII newline = 1 byte each
    else:
        pad_newlines = 0

    # ids & splits
    contexts = sorted({r["context"] for r in selected if r.get("context")})
    sr = random.Random(SEED2 + 99)
    sr.shuffle(contexts)
    ctx_split = {c: ("validation" if i < max(1, len(contexts) // 10) else
                     "test" if i < max(2, len(contexts) // 5) else "train")
                 for i, c in enumerate(contexts)}
    for i, r in enumerate(selected, 1):
        r["id"] = f"qa2-{i:05d}"
        if r.get("context"):
            r["split"] = ctx_split[r["context"]]
        else:
            h = int(hashlib.md5(r["question"].encode("utf-8")).hexdigest()[:8], 16) % 100
            r["split"] = "train" if h < 80 else "validation" if h < 90 else "test"

    txt = "".join(render(r) for r in selected) + ("\n" * pad_newlines)
    raw = txt.encode("utf-8")
    print("FINAL bytes", len(raw), "chars", len(txt), "records", len(selected),
          "padding_newlines", pad_newlines)
    assert len(raw) == TARGET_BYTES
    (OUT / "ungvar_qa_v2.txt").write_bytes(raw)

    with open(OUT / "ungvar_qa_v2.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    kinds = Counter(r["kind"] for r in selected)
    splits = Counter(r["split"] for r in selected)
    ctx_cnt = len(contexts)
    words = re.findall(r"[A-Za-zÀ-žĀ-ſ][A-Za-zÀ-žĀ-ſ'’]*", txt)
    print("kinds", dict(kinds))
    print("splits", dict(splits), "contexts", ctx_cnt)

    # Validate via the same checker as v1 (write a temporary jsonl view? just inline below).
    from check_ungvar import classify
    unknown = sorted(set(w for w in words if classify(w) == "UNKNOWN"))

    stats = {
        "version": "ungvar_qa_v2",
        "generated_on": "2026-12-24",
        "seed": SEED2,
        "records": len(selected),
        "contexts": ctx_cnt,
        "bytes_txt": len(raw),
        "characters_txt": len(txt),
        "target_bytes": TARGET_BYTES,
        "kinds": dict(kinds),
        "splits": dict(splits),
        "contexts_by_split": dict(Counter(next(r["split"] for r in selected if r.get("context") == c) for c in contexts)),
        "v1_question_overlap": len({r["question"].lower() for r in selected} & v1_question_set),
        "v1_context_overlap": len({r["context"] for r in selected if r.get("context")} & v1_context_set),
        "duplicate_questions": len(selected) - len({r["question"].lower() for r in selected}),
        "unknown_word_types": unknown,
        "new_question_types": ["time_when"],
        "notes": "New v2 generator; v1 question texts excluded; txt is exactly 512000 UTF-8 bytes (500 KiB).",
    }
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # preview: 2 examples per kind
    by = defaultdict(list)
    for r in selected:
        by[r["kind"]].append(r)
    prng = random.Random(7)
    prev = ["# Ungvar QA v2 — превью\n",
            f"Всего пар: **{len(selected)}** · контекстов: **{ctx_cnt}** · `ungvar_qa_v2.txt` = **{len(raw)} байт** (500 КиБ)\n",
            "Типы: " + ", ".join(f"`{k}` — {v}" for k, v in kinds.most_common()) + "\n"]
    for k in kinds:
        prev.append(f"\n## {k} ({kinds[k]})\n")
        for r in prng.sample(by[k], min(3, len(by[k]))):
            if r.get("context"):
                prev.append(f"- `{r['id']}` **K:** {r['context']}")
                prev.append(f"  **Q:** {r['question']}")
            else:
                prev.append(f"- `{r['id']}` **Q:** {r['question']}")
            prev.append(f"  **A:** {r['answer']}")
    (OUT / "preview.md").write_text("\n".join(prev) + "\n", encoding="utf-8")
    print("unknown", unknown[:20], "len", len(unknown))


if __name__ == "__main__":
    main()
