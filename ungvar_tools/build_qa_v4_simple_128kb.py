# -*- coding: utf-8 -*-
"""Build Ungvar QA v4 simple — a 128 KiB dataset of simple, frequent Q/A.

The dataset is conversational and short-form:
* curated greetings / how-are-you / thanks / farewells / introductions
  (Lotatuna, Buffs lumiol?, Tanam, Ćunol, …);
* simple second-person yes/no questions (Naenu … → Aen …, Naenuinozj … → Bul …);
* simple wh-questions: what? where? how many? when?;
* simple possession and location questions.

No reading-comprehension contexts are used: every entry is a self-contained
short Q/A pair.  The plain text file is exactly 128 KiB = 131 072 bytes.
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

from synthetic_data import (  # noqa: E402
    TRANSITIVE,
    POSSESSED,
    PLACES,
    finite,
    cap,
)
from build_qa_dataset import COUNT_NOUNS, COUNT_SINGULAR, NUMERALS, answer_subject  # noqa: E402

OUT = ROOT / "ungvar_qa_v4_simple"
SEED4 = 20261225 + 5151
TARGET_BYTES = 131072  # 128 KiB

# Everyday countable things only (no "how many men/women do you have?").
SIMPLE_COUNT_NOUNS = [
    "leminozj", "naratinozj", "whnohinozj", "harsinozj", "jablokinozj",
    "tarmarinozj", "klosvojinozj", "sowinozj",
]


# --------------------------------------------------------------------------
# Curated conversational pairs.  (kind, prompt, reply)
# --------------------------------------------------------------------------
CURATED = [
    # greetings
    ("greeting", "Lotatuna!", "Lotatuna!"),
    ("greeting", "Lotatuna, zylaen amos!", "Lotatuna, zylaen amos!"),
    ("greeting", "Lotatuna, zylaen ofu!", "Lotatuna! Buffs lumiol?"),
    ("greeting", "Lotatuna, zylaen fars’ar!", "Lotatuna! Xelosnj lumiol, tanam."),
    ("greeting", "Lotatuna, zylaen bab!", "Lotatuna, zylaen narat! Xelosnj lumiol?"),
    ("greeting", "Lotatuna, zylaen bafata!", "Lotatuna, zylaen narat! Buffs lumiol?"),
    ("greeting", "Lotatuna, zylaen barata!", "Lotatuna! Xelosnj lumiol, tanam."),
    ("greeting", "Lotatuna, zylaen mmen!", "Lotatuna! Buffs lumiol?"),
    ("greeting", "Lotatuna, zylaen ging!", "Lotatuna, zylaen amos!"),
    ("greeting", "Lotatuna, zylaen narat!", "Lotatuna, zylaen bafata!"),
    ("greeting", "Lotatuna! Buffs lumiol?", "Lotatuna! Xelosnj lumiol, tanam."),
    ("greeting", "Lotatuna, zylaen amos! Buffs lumiol?", "Lotatuna, zylaen amos! Xelosnj lumiol, tanam."),
    ("greeting", "Lotatuna, zylaen ofu! Buffs lumiol?", "Lotatuna! Xelosnj lumiol, tanam."),
    ("greeting", "Ta lomino unx naenu tatuiolhiew.", "Tanam, tanam!"),
    ("greeting", "Ta lomino tatu naenu.", "Tanam!"),
    ("greeting", "Ta lomino unx naenu tatuiolhiew, zylaen amos!", "Tanam, zylaen amos!"),
    # how are you
    ("how_are_you", "Buffs lumiol?", "Xelosnj lumiol, tanam."),
    ("how_are_you", "Buffs lumiol, zylaen amos?", "Xelosnj lumiol, tanam."),
    ("how_are_you", "Buffs lumiol, zylaen ofu?", "Xelosnj lumiol, tanam."),
    ("how_are_you", "Buffs lumiol, zylaen fars’ar?", "Xelosnj lumiol, tanam."),
    ("how_are_you", "Buffs lumiol, zylaen bafata?", "Xelosnj lumiol, tanam."),
    ("how_are_you", "Buffs lumiol, zylaen barata?", "Xelosnj lumiol, tanam."),
    ("how_are_you", "Buffs lumiol, zylaen bab?", "Xelosnj lumiol, tanam."),
    ("how_are_you", "Xelosnj lumiol?", "Xie, xelosnj lumiol, tanam."),
    ("how_are_you", "Reletis’ lumiol?", "Niel, xelosnj lumiol, tanam."),
    ("how_are_you", "Xeloris’ lumiol?", "Xie, xeloris’ lumiol."),
    ("how_are_you", "Xie, xelosnj lumiol. Luns ta naenu?", "Xelosnj lumiol, tanam."),
    ("how_are_you", "Buffs lumiol? Luns ta naenu?", "Xelosnj lumiol, tanam."),
    ("how_are_you", "Naenu unx bafalj lumejeiol?", "Xie, aen unx bafalj lumejeiol."),
    ("how_are_you", "Naenu unx kje lumejeiol?", "Niel, aen unx kje niel lumejeiol."),
    ("how_are_you", "Naenu unx nopul lumejeiol?", "Niel, aen unx nopul niel lumejeiol."),
    ("how_are_you", "Naenu unx gajau lumejeiol?", "Xie, aen unx gajau lumejeiol."),
    # courtesy / farewell
    ("courtesy", "Tanam!", "Naenu - xozes."),
    ("courtesy", "Tanam veks naenu!", "Naenu - xozes, tanam."),
    ("courtesy", "Ta naenu molk setiiolhiow.", "Tanam!"),
    ("courtesy", "Ta naenu molk setiiolhiow, zylaen amos.", "Tanam, zylaen amos!"),
    ("courtesy", "Ćunol!", "Ćunol!"),
    ("courtesy", "Ćunol, zylaen amos!", "Ćunol, zylaen amos!"),
    ("courtesy", "Ćunol, zylaen ofu!", "Ćunol! Tanam!"),
    ("courtesy", "Ću naenu ju ta nol noliijhiew.", "Tanam! Ćunol!"),
    ("courtesy", "Egi ta ret niel daems lumiolkip.", "Tanam, zylaen amos!"),
    ("courtesy", "Frabu!", "Xie."),
    # introductions / personal
    ("intro", "Naenu - utts?", "Aen - Xaći."),
    ("intro", "Zels lumiol naenu ćećèvoj?", "Zylaen ćećèvoj - Xaći."),
    ("intro", "Naenu or rjers ifcutiolloal?", "Aen or Zena ifcutiolloal."),
    ("intro", "Naenu lĺa rjers lumiol?", "Aen lĺa whnoh lumiol."),
    ("intro", "Naenu veks rjers cutodiol?", "Aen veks kret cutodiol."),
    ("intro", "Naenu or rjers ifcutiol?", "Aen or kajbas’ ifcutiol."),
    ("intro", "Naenu lĺa rjers lumiolkip?", "Aen lĺa baskret lumiolkip."),
    ("intro", "Naenu veks rjers cutrictiol?", "Aen veks tapkret cutrictiol."),
    ("intro", "Naenu lĺa rjers nofoniol?", "Aen lĺa whnoh nofoniol."),
    ("intro", "Naenu unx emas rotinozj lumejeiol?", "Aen unx ljexy luns bunt rotinozj lumejeiol."),
    ("intro", "Naenu unx emas leminozj lumejeiol?", "Aen unx bunt leminozj lumejeiol."),
    ("intro", "Naenu unx emas sindùn lumejeiol?", "Aen unx nint no sindùn lumejeiol."),
    ("intro", "Naenu unx amos lumejeiol?", "Xie, aen unx amos lumejeiol."),
    # preferences / everyday
    ("preference", "Naenu unx zels gajatotasiol?", "Aen unx loum gajatotasiol."),
    ("preference", "Naenu unx zels jemosiol?", "Aen unx sćipinat jemosiol."),
    ("preference", "Naenu unx zels morosiol?", "Aen unx xerj morosiol."),
    ("preference", "Naenu unx zels vojlitisiol?", "Aen unx loum vojlitisiol."),
    ("preference", "Naenu unx zels lumbasiol?", "Aen unx zylaen amos lumbasiol."),
    ("preference", "Naenu unx zels novuriol?", "Aen unx whnoh novuriol."),
    ("preference", "Naenu unx zels novèbasiol?", "Aen unx mamok novèbasiol."),
    ("preference", "Naenu unx zels sùl kùl gajatotasiol?", "Aen unx loum sùl vojlitis gajatotasiol."),
    ("preference", "Naenu unx zels sùl jemos gajatotasiol?", "Aen unx sćipinat sùl jemos gajatotasiol."),
    ("preference", "Naenu unx zels sùl moros gajatotasiol?", "Aen unx xerj sùl moros gajatotasiol."),
    ("preference", "Naenu unx zels sùl vojlitis gajatotasiol?", "Aen unx loum sùl vojlitis gajatotasiol."),
    ("preference", "Naenu unx zels sùl nohou gajatotasiol?", "Aen lĺa kret sùl nohou gajatotasiol."),
    ("preference", "Naenu unx zels sùl nofon gajatotasiol?", "Aen lĺa whnoh sùl nofon gajatotasiol."),
    ("preference", "Naenu unx zels sùl cut gajatotasiol?", "Aen veks kret sùl cut gajatotasiol."),
    ("preference", "Naenu unx xerj lumejeiol?", "Niel, aen unx xerj niel lumejeiol."),
    ("preference", "Naenu lĺa tapkret lumiol?", "Niel, aen lĺa kret lumiol."),
    ("preference", "Naenu lĺa baskret lumiol?", "Xie, aen lĺa baskret lumiol."),
    ("preference", "Naenu unx vargar lumejeiol?", "Niel, aen unx vargar niel lumejeiol."),
    ("preference", "Naenu unx loum lumejeiol?", "Xie, aen unx loum lumejeiol."),
    ("preference", "Naenu unx tarmar lumejeiol?", "Xie, aen unx tarmar lumejeiol."),
    ("preference", "Naenu unx mleno lumejeiol?", "Xie, aen unx mleno lumejeiol."),
    ("preference", "Naenu unx xerjbać lumejeiol?", "Xie, aen unx xerjbać lumejeiol."),
    ("preference", "Naenu unx tia lumejeiol?", "Xie, aen unx tia lumejeiol."),
    ("preference", "Naenu unx biv lumejeiol?", "Niel, aen unx biv niel lumejeiol."),
    ("preference", "Naenu unx leminozj lumejeiol?", "Xie, aen unx nint leminozj lumejeiol."),
    ("preference", "Naenu unx tarmarinozj lumejeiol?", "Xie, aen unx bunt tarmarinozj lumejeiol."),
]


class Builder:
    def __init__(self, seed=SEED4):
        self.records = []
        self.seen = {}
        self.seed = seed
        self.rng = random.Random(seed)

    def add(self, kind, question, answer, **meta):
        q = question.strip()
        if not q:
            return False
        key = q.lower()
        if key in self.seen:
            return False
        self.seen[key] = answer
        rec = {"kind": kind, "question": q, "answer": answer.strip()}
        rec.update(meta)
        self.records.append(rec)
        return True


def render(r):
    return f"[Q] {r['question']}\n[A] {r['answer']}\n\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = Builder()

    # Curated conversational pairs first.
    for kind, q, a in CURATED:
        b.add(kind, q, a, origin="curated")

    # Simple objects: no possessive forms inside object phrases (perspective
    # from "you" to "I" would change their reference).
    trans_objs = []
    for verb, cfg in TRANSITIVE.items():
        for obj in cfg["objects"]:
            if "zyl" not in obj:
                trans_objs.append((verb, obj))

    # --- yes/no questions in the second person -----------------------------
    forms = [
        ("simple_yesno_you", "naenu", "aen"),
        ("simple_yesno_youpl", "naenuinozj", "bul"),
    ]
    for kind, qsubj, asubj in forms:
        for verb, obj in trans_objs:
            v = finite(verb, "present")
            q = f"{qsubj} unx {obj} {v}?"
            yes = b.rng.random() < 0.5
            a = (f"Xie, {asubj} unx {obj} {v}." if yes else
                 f"Niel, {asubj} unx {obj} niel {v}.")
            b.add(kind, cap(q), cap(a), verb=verb, tense="present", truth_positive=yes)
        for verb, obj in trans_objs:
            for suf, ten in [("_past", "past"), ("_future", "future")]:
                v = finite(verb, ten)
                q = f"{qsubj} unx {obj} {v}?"
                yes = b.rng.random() < 0.5
                a = (f"Xie, {asubj} unx {obj} {v}." if yes else
                     f"Niel, {asubj} unx {obj} niel {v}.")
                b.add(kind + suf, cap(q), cap(a), verb=verb, tense=ten,
                      truth_positive=yes)

    # --- wh-questions in the second person ---------------------------------
    for qsubj, asubj in [("naenu", "aen"), ("naenuinozj", "bul")]:
        for verb in TRANSITIVE:
            objs = [o for o in TRANSITIVE[verb]["objects"] if "zyl" not in o]
            if not objs:
                continue
            for tense in ["present", "past", "future"]:
                v = finite(verb, tense)
                q = f"{qsubj} unx zels {v}?"
                a = f"{asubj} unx {objs[0]} {v}."
                b.add("simple_wh_object", cap(q), cap(a), verb=verb, tense=tense)

    # --- possession: yes/no and how many -----------------------------------
    for qsubj, asubj in [("naenu", "aen"), ("naenuinozj", "bul")]:
        for obj in POSSESSED:
            v = finite("lumeje", "present")
            q = f"{qsubj} unx {obj} {v}?"
            yes = b.rng.random() < 0.5
            a = (f"Xie, {asubj} unx {obj} {v}." if yes else
                 f"Niel, {asubj} unx {obj} niel {v}.")
            b.add("simple_poss_yesno", cap(q), cap(a),
                  tense="present", truth_positive=yes)
        for noun in SIMPLE_COUNT_NOUNS:
            v = finite("lumeje", "present")
            num = b.rng.choice(["bunt", "nint", "messe", "lurnu", "giapso"])
            q = f"{qsubj} unx emas {noun} {v}?"
            a = f"{asubj} unx {num} {noun} {v}."
            b.add("simple_quantity", cap(q), cap(a), tense="present")

    # --- location: yes/no ---------------------------------------------------
    for qsubj, asubj in [("naenu", "aen"), ("naenuinozj", "bul")]:
        for place in PLACES:
            v = finite("lum", "present")
            q = f"{qsubj} lĺa {place} {v}?"
            yes = b.rng.random() < 0.5
            a = (f"Xie, {asubj} lĺa {place} {v}." if yes else
                 f"Niel, {asubj} lĺa {place} niel {v}.")
            b.add("simple_where_yesno", cap(q), cap(a),
                  tense="present", truth_positive=yes)

    # --- simple wh: where? when? -------------------------------------------
    for qsubj, asubj in [("naenu", "aen"), ("naenuinozj", "bul")]:
        for place in ["whnoh", "kret", "baskret", "tapkret", "ulawhnoh", "harat", "kajbas’"]:
            for tense in ["present", "past", "future"]:
                v = finite("lum", tense)
                q = f"{qsubj} lĺa rjers {v}?"
                a = f"{asubj} lĺa {place} {v}."
                b.add("simple_wh_where", cap(q), cap(a), tense=tense)

    # --- what are you doing / what do you want (present) --------------------
    for qsubj, asubj in [("naenu", "aen")]:
        for verb, obj in [
            ("gajatotas", "loum"), ("gajatotas", "tarmar"), ("gajatotas", "xerjbać"),
            ("jemos", "sćipinat"), ("jemos", "jablok"), ("moros", "xerj"),
            ("vojlitis", "loum"), ("notalitis", "vojlita"), ("novur", "whnoh"),
        ]:
            v = finite(verb, "present")
            q = f"{qsubj} unx {obj} {v}?"
            yes = b.rng.random() < 0.5
            a = (f"Xie, {asubj} unx {obj} {v}." if yes else
                 f"Niel, {asubj} unx {obj} niel {v}.")
            b.add("simple_yesno_preference", cap(q), cap(a), verb=verb, tense="present",
                  truth_positive=yes)

    # --- when? -------------------------------------------------------------
    time_word = {"past": "yniz", "present": "lomlosis", "future": "erwhovenlos"}
    for qsubj, asubj in [("naenu", "aen"), ("naenuinozj", "bul")]:
        for verb in ["vojlitis", "jemos", "moros", "novur", "gajatotas"]:
            objs = [o for o in TRANSITIVE[verb]["objects"] if "zyl" not in o]
            for tense in ["past", "present", "future"]:
                v = finite(verb, tense)
                q = f"Guj {qsubj} unx {objs[0]} {v}?"
                a = f"{time_word[tense].capitalize()}, {asubj} unx {objs[0]} {v}."
                b.add("simple_when", cap(q), a, verb=verb, tense=tense)

    pool = b.records
    print("pool:", len(pool), "bytes:", len("".join(render(r) for r in pool).encode("utf-8")))
    print("kind counts:", dict(Counter(r["kind"] for r in pool)))

    # Pack exactly to 131072 bytes: all curated records are mandatory.
    curated = [r for r in pool if r.get("origin") == "curated"]
    generated = [r for r in pool if r.get("origin") != "curated"]
    from_cur = sum(len(render(r).encode("utf-8")) for r in curated)
    print("curated:", len(curated), "bytes", from_cur)

    sizes = [len(render(r).encode("utf-8")) for r in generated]
    best = None
    for att in range(300):
        order = list(range(len(generated)))
        random.Random(SEED4 + 100 + att).shuffle(order)
        sel = []
        cur = from_cur
        rem = []
        for i in order:
            if cur + sizes[i] <= TARGET_BYTES:
                sel.append(i); cur += sizes[i]
            else:
                rem.append(i)
        gap = TARGET_BYTES - cur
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
    print("packed: curated", len(curated), "generated", len(sel_idx), "gap", gap,
          "attempt offset", att)
    generated_sel = [generated[i] for i in sel_idx]
    selected = curated + generated_sel
    random.Random(SEED4 + 7).shuffle(selected)
    pad = gap
    txt = "".join(render(r) for r in selected) + "\n" * pad
    raw = txt.encode("utf-8")
    assert len(raw) == TARGET_BYTES, (len(raw), gap)
    print("FINAL bytes", len(raw), "records", len(selected), "pad", pad)

    # IDs and splits
    for i, r in enumerate(selected, 1):
        r["id"] = f"qa4-{i:05d}"
        h = int(hashlib.md5(r["question"].encode("utf-8")).hexdigest()[:8], 16) % 100
        r["split"] = "train" if h < 80 else "validation" if h < 90 else "test"

    (OUT / "ungvar_qa_v4_simple.txt").write_bytes(raw)
    with open(OUT / "ungvar_qa_v4_simple.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    kinds = Counter(r["kind"] for r in selected)
    splits = Counter(r["split"] for r in selected)
    from check_ungvar import TOKEN_RE, classify
    words = re.findall(r"[A-Za-zÀ-žĀ-ſ][A-Za-zÀ-žĀ-ſ'’]*", txt)
    unknown = sorted(set(w for w in words if classify(w) == "UNKNOWN"))
    q_with_qmark = sum(1 for r in selected if r["question"].endswith("?"))
    print("kinds", dict(kinds))
    print("splits", dict(splits), "questions_with_?", q_with_qmark)
    print("unknown", unknown[:20], len(unknown))

    stats = {
        "version": "ungvar_qa_v4_simple_128kb",
        "generated_on": "2026-12-25",
        "seed": SEED4,
        "records": len(selected),
        "bytes_txt": len(raw),
        "characters_txt": len(txt),
        "target_bytes": TARGET_BYTES,
        "kinds": dict(kinds),
        "splits": dict(splits),
        "curated_records": len(curated),
        "questions_ending_with_question_mark": q_with_qmark,
        "unknown_word_types": unknown,
        "notes": "Simple conversational QA: curated greetings/courtesy/smalltalk + second-person yes/no and wh questions. txt = 131072 bytes = 128 KiB.",
    }
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # preview
    by = defaultdict(list)
    for r in selected:
        by[r["kind"]].append(r)
    prng = random.Random(21)
    prev = ["# Ungvar QA v4 simple — превью\n",
            f"Всего пар: **{len(selected)}** · `ungvar_qa_v4_simple.txt` = **{len(raw)} байт** (128 КиБ)\n",
            "Типы: " + ", ".join(f"`{k}` — {v}" for k, v in kinds.most_common()) + "\n"]
    for k in kinds:
        prev.append(f"\n## {k} ({kinds[k]})\n")
        for r in prng.sample(by[k], min(4, len(by[k]))):
            prev.append(f"- `{r['id']}` **Q:** {r['question']}")
            prev.append(f"  **A:** {r['answer']}")
    (OUT / "preview.md").write_text("\n".join(prev) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
