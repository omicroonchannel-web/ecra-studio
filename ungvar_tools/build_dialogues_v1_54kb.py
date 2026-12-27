# -*- coding: utf-8 -*-
"""Build Ungvar Dialogues v1 — simple everyday conversations, 54 KiB.

Output: a multi-turn conversational corpus (U = user, A = assistant), with
5 everyday topics:

  * wellbeing    — greeting / how-are-you / thanks / short follow-up
  * first_meeting — greeting, name, origin, home place, age, wish
  * food_chat     — what do you eat/drink/want? and shared preferences
  * travel_chat   — where are you from / where are you / where are you going?
  * school_chat   — at school: what do you read/write?

The plain text file is exactly 54 KiB = 55 296 bytes.  Every dialogue is a
whole block; splits are assigned per dialogue, never per turn.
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

from synthetic_data import TRANSITIVE  # noqa: E402
from build_qa_dataset import NUMERALS  # noqa: E402

OUT = ROOT / "ungvar_dialogues_v1_54kb"
SEED5 = 20261226 + 7777
TARGET_BYTES = 55296  # 54 KiB

NAMES = ["Xaći", "Lètavita", "Erita", "Alorùnghor", "Sajmanći", "Nielrjaro", "Behhken", "Tatrèjem"]
ORIGINS = ["Zena", "whnoh", "kajbas’", "Xerjwhnoh", "Sida", "Dutinozj", "tapkret", "baskret", "harat", "ulawhnoh"]
LIVE_PLACES = ["whnoh", "kajbas’", "baskret", "tapkret", "kret", "ulawhnoh", "harat", "zajre",
               "jemnawhnoh", "grezji", "nofonrjaro", "fexrjaro", "vargadis", "jemnif", "bores",
               "dut", "lo", "tapkretadis"]
AGES = NUMERALS[1:]
WANTS = list(TRANSITIVE["gajatotas"]["objects"])
FOODS = list(TRANSITIVE["jemos"]["objects"])
DRINKS = list(TRANSITIVE["moros"]["objects"])
READ_OBJS = list(TRANSITIVE["vojlitis"]["objects"])
WRITE_OBJS = list(TRANSITIVE["notalitis"]["objects"])

# Greeting pair: user's greeting, assistant reply ending in "Buffs lumiol?" so
# that the next user line can answer how they are.
GREET_PAIRS = [
    ("Lotatuna!", "Lotatuna! Buffs lumiol?"),
    ("Lotatuna, zylaen amos!", "Lotatuna, zylaen amos! Buffs lumiol?"),
    ("Lotatuna, zylaen ofu!", "Lotatuna! Buffs lumiol?"),
    ("Lotatuna, zylaen fars’ar!", "Lotatuna! Buffs lumiol?"),
    ("Lotatuna, zylaen bab!", "Lotatuna! Buffs lumiol?"),
    ("Lotatuna, zylaen bafata!", "Lotatuna! Buffs lumiol?"),
    ("Lotatuna, zylaen barata!", "Lotatuna! Buffs lumiol?"),
    ("Lotatuna, zylaen mmen!", "Lotatuna! Buffs lumiol?"),
    ("Lotatuna, zylaen ging!", "Lotatuna, zylaen amos! Buffs lumiol?"),
    ("Lotatuna, zylaen narat!", "Lotatuna, zylaen bafata! Buffs lumiol?"),
    ("Ta lomino unx naenu tatuiolhiew.", "Tanam! Buffs lumiol?"),
    ("Ta lomino tatu naenu.", "Tanam! Buffs lumiol?"),
]

GOOD_ANSWERS = [
    "Xelosnj lumiol, tanam.",
    "Xelosnj lumiol.",
    "Xie, xelosnj lumiol, tanam.",
    "Xelosnj lumiol, tanam. Aen xeloris’ lumiol.",
]
GOOD_REPLIES = [
    "Aen xeloris’ lumiol. Tanam!",
    "Aen xeloris’ lumiol.",
    "Xelosnj! Tanam!",
    "Xie, xelosnj lumiol.",
]

TAILS = [
    [],
    ["Tanam! Ćunol!", "Ćunol!"],
    ["Tanam!", "Naenu - xozes."],
    ["Naenu unx bafalj lumejeiol?", "Xie, aen unx bafalj lumejeiol.", "Tanam! Ćunol!", "Ćunol!"],
    ["Naenu unx xerj lumejeiol?", "Xie, aen unx xerj lumejeiol.", "Tanam! Ćunol!", "Ćunol!"],
    ["Naenu unx amos lumejeiol?", "Xie, aen unx amos lumejeiol.", "Tanam! Ćunol!", "Ćunol!"],
    ["Naenu lĺa whnoh lumiol?", "Xie, aen lĺa whnoh lumiol.", "Tanam! Ćunol!", "Ćunol!"],
    ["Naenu unx emas rotinozj lumejeiol?", "Aen unx ljexy luns bunt rotinozj lumejeiol.", "Tanam! Ćunol!", "Ćunol!"],
    ["Naenu unx emas leminozj lumejeiol?", "Aen unx bunt leminozj lumejeiol.", "Tanam! Ćunol!", "Ćunol!"],
    ["Naenu unx zels gajatotasiol?", "Aen unx loum gajatotasiol.", "Tanam! Ćunol!", "Ćunol!"],
    ["Naenu unx zels jemosiol?", "Aen unx sćipinat jemosiol.", "Tanam! Ćunol!", "Ćunol!"],
    ["Naenu unx zels vojlitisiol?", "Aen unx loum vojlitisiol.", "Tanam! Ćunol!", "Ćunol!"],
]


class Builder:
    def __init__(self, seed=SEED5):
        self.rng = random.Random(seed)
        self.items = []
        self.seen = set()

    def add(self, topic, turns):
        turns = [t.strip() for t in turns]
        if len(turns) < 4 or len(turns) % 2 or any(not t or "\n" in t for t in turns):
            return False
        key = tuple(turns)
        if key in self.seen:
            return False
        self.seen.add(key)
        self.items.append({
            "topic": topic,
            "turns": [{"speaker": "U" if i % 2 == 0 else "A", "text": t}
                      for i, t in enumerate(turns)],
        })
        return True


def render(d):
    return "".join(f"[{t['speaker']}] {t['text']}\n" for t in d["turns"]) + "\n"


def gen_wellbeing(b, target=70):
    got = 0
    while got < target:
        gu, ga = b.rng.choice(GREET_PAIRS)
        ans = b.rng.choice(GOOD_ANSWERS)
        rep = b.rng.choice(GOOD_REPLIES)
        tail = list(b.rng.choice(TAILS))
        turns = [gu, ga, ans, rep] + tail
        if b.add("wellbeing", turns):
            got += 1


def gen_first_meeting(b, target=75):
    got = 0
    while got < target:
        gu, ga = b.rng.choice(GREET_PAIRS)
        ans = b.rng.choice(GOOD_ANSWERS)
        rep = b.rng.choice(GOOD_REPLIES)
        name_u, name_a = b.rng.sample(NAMES, 2)
        origin_u, origin_a = b.rng.sample(ORIGINS, 2)
        place_u, place_a = b.rng.sample(LIVE_PLACES, 2)
        age_u, age_a = b.rng.sample(AGES, 2)
        want_u, want_a = b.rng.sample(WANTS, 2)
        turns = [
            gu, ga, ans,
            rep + " Naenu - utts?",
            f"Aen - {name_u}.",
            f"Tanam, {name_u}. Aen - {name_a}. Naenu or rjers ifcutiolloal?",
            f"Aen or {origin_u} ifcutiolloal.",
            f"Aen or {origin_a} ifcutiolloal. Naenu lĺa rjers lumiol?",
            f"Aen lĺa {place_u} lumiol.",
            f"Aen lĺa {place_a} lumiol. Naenu unx emas rotinozj lumejeiol?",
            f"Aen unx {age_u} rotinozj lumejeiol.",
            f"Aen unx {age_a} rotinozj lumejeiol. Naenu unx zels gajatotasiol?",
            f"Aen unx {want_u} gajatotasiol.",
            f"Aen unx {want_a} gajatotasiol.",
            "Tanam! Ćunol!",
            "Ćunol!",
        ]
        if b.add("first_meeting", turns):
            got += 1


def gen_food_chat(b, target=55):
    got = 0
    while got < target:
        gu, ga = b.rng.choice(GREET_PAIRS)
        ans = b.rng.choice(GOOD_ANSWERS)
        rep = b.rng.choice(GOOD_REPLIES)
        food_u, food_a = b.rng.sample(FOODS, 2)
        drink_u, drink_a = b.rng.sample(DRINKS, 2)
        want_u, want_a = b.rng.sample(WANTS, 2)
        turns = [
            gu, ga, ans,
            rep + " Naenu unx zels jemosiol?",
            f"Aen unx {food_u} jemosiol.",
            f"Aen unx {food_a} jemosiol. Naenu unx zels morosiol?",
            f"Aen unx {drink_u} morosiol.",
            f"Aen unx {drink_a} morosiol. Naenu unx zels gajatotasiol?",
            f"Aen unx {want_u} gajatotasiol.",
            f"Aen unx {want_a} gajatotasiol.",
            "Tanam! Ćunol!",
            "Ćunol!",
        ]
        if b.add("food_chat", turns):
            got += 1


def gen_travel_chat(b, target=45):
    got = 0
    while got < target:
        gu, ga = b.rng.choice(GREET_PAIRS)
        ans = b.rng.choice(GOOD_ANSWERS)
        rep = b.rng.choice(GOOD_REPLIES)
        origins = b.rng.sample(ORIGINS, 2)
        places = b.rng.sample(LIVE_PLACES, 2)
        dests = b.rng.sample(LIVE_PLACES, 2)
        turns = [
            gu, ga, ans,
            rep + " Naenu or rjers ifcutiolloal?",
            f"Aen or {origins[0]} ifcutiolloal.",
            f"Aen or {origins[1]} ifcutiolloal. Naenu lĺa rjers lumiol?",
            f"Aen lĺa {places[0]} lumiol.",
            f"Aen lĺa {places[1]} lumiol. Naenu veks rjers cutodiol?",
            f"Aen veks {dests[0]} cutodiol.",
            f"Aen veks {dests[1]} cutodiol.",
            "Tanam! Ćunol!",
            "Ćunol!",
        ]
        if b.add("travel_chat", turns):
            got += 1


def gen_school_chat(b, target=32):
    got = 0
    while got < target:
        gu, ga = b.rng.choice(GREET_PAIRS)
        ans = b.rng.choice(GOOD_ANSWERS)
        rep = b.rng.choice(GOOD_REPLIES)
        read_u, read_a = b.rng.sample(READ_OBJS, 2)
        write_u, write_a = b.rng.sample(WRITE_OBJS, 2)
        turns = [
            gu, ga, ans,
            rep + " Naenu lĺa baskret lumiol?",
            "Xie, aen lĺa baskret lumiol.",
            "Xelosnj! Naenu unx zels vojlitisiol?",
            f"Aen unx {read_u} vojlitisiol.",
            f"Aen unx {read_a} vojlitisiol. Naenu unx zels notalitisiol?",
            f"Aen unx {write_u} notalitisiol.",
            f"Aen unx {write_a} notalitisiol.",
            "Tanam! Ćunol!",
            "Ćunol!",
        ]
        if b.add("school_chat", turns):
            got += 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = Builder()
    gen_wellbeing(b, 70)
    gen_first_meeting(b, 75)
    gen_food_chat(b, 55)
    gen_travel_chat(b, 45)
    gen_school_chat(b, 32)

    pool = b.items
    # Shuffle before subset-sum so the early-stop DP sees all five topics
    # evenly (without this, it would only use the first topic groups).
    random.Random(SEED5 + 33).shuffle(pool)
    print("pool:", len(pool), "dialogues,", sum(len(render(d).encode()) for d in pool), "bytes")
    print("topics:", dict(Counter(d["topic"] for d in pool)))

    # Subset-sum over whole dialogues: exact target, no dialogue is split.
    sizes = [len(render(d).encode("utf-8")) for d in pool]
    target = TARGET_BYTES
    parent = {0: None}
    for i, sz in enumerate(sizes):
        for total in list(parent.keys()):
            nt = total + sz
            if nt <= target and nt not in parent:
                parent[nt] = (total, i)
        if target in parent:
            break
    if target not in parent:
        raise SystemExit("subset-sum target not reached")
    chosen = []
    cur = target
    while cur:
        prev, idx = parent[cur]
        chosen.append(idx)
        cur = prev
    chosen.reverse()
    selected = [pool[i] for i in chosen]
    print("selected:", len(selected), "topics:", dict(Counter(d["topic"] for d in selected)))

    # deterministic order, ids and split per whole dialogue
    random.Random(SEED5 + 7).shuffle(selected)
    for i, d in enumerate(selected, 1):
        d["id"] = f"dlg1-{i:04d}"
        key = json.dumps(d["turns"], ensure_ascii=False, sort_keys=True)
        h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % 100
        d["split"] = "train" if h < 80 else "validation" if h < 90 else "test"

    txt = "".join(render(d) for d in selected)
    raw = txt.encode("utf-8")
    assert len(raw) == TARGET_BYTES, len(raw)
    (OUT / "ungvar_dialogues_v1_54kb.txt").write_bytes(raw)
    with open(OUT / "ungvar_dialogues_v1_54kb.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for d in selected:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    from check_ungvar import TOKEN_RE, classify
    tokens = TOKEN_RE.findall(txt)
    unknown = sorted(set(t for t in tokens if classify(t) == "UNKNOWN"))
    kinds = Counter(d["topic"] for d in selected)
    splits = Counter(d["split"] for d in selected)
    turns_total = sum(len(d["turns"]) for d in selected)
    sizes_sel = [len(d["turns"]) for d in selected]
    print("FINAL bytes", len(raw), "dialogues", len(selected), "turns", turns_total)
    print("topics", dict(kinds))
    print("splits", dict(splits))
    print("turns/dialogue min/avg/max", min(sizes_sel),
          round(sum(sizes_sel) / len(sizes_sel), 1), max(sizes_sel))
    print("unknown", unknown[:30], len(unknown))

    stats = {
        "version": "ungvar_dialogues_v1_54kb",
        "generated_on": "2026-12-26",
        "seed": SEED5,
        "bytes_txt": len(raw),
        "characters_txt": len(txt),
        "target_bytes": TARGET_BYTES,
        "dialogues": len(selected),
        "topics": dict(kinds),
        "splits": dict(splits),
        "turns_total": turns_total,
        "turns_per_dialogue": {"min": min(sizes_sel), "avg": round(sum(sizes_sel)/len(sizes_sel), 2),
                               "max": max(sizes_sel)},
        "unknown_word_types": unknown,
        "notes": "Simple multi-turn conversations; whole dialogues are assigned to one split. txt = 55296 bytes = 54 KiB.",
    }
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # preview
    from collections import defaultdict
    by = defaultdict(list)
    for d in selected:
        by[d["topic"]].append(d)
    pr = random.Random(17)
    prev = ["# Ungvar Dialogues v1 — превью\n",
            f"Диалогов: **{len(selected)}** · реплик: **{turns_total}** · `ungvar_dialogues_v1_54kb.txt` = **{len(raw)} байт** (54 КиБ)\n",
            "Темы: " + ", ".join(f"`{k}` — {v}" for k, v in kinds.most_common()) + "\n"]
    for k in kinds:
        prev.append(f"\n## {k} ({kinds[k]})\n")
        for d in pr.sample(by[k], min(2, len(by[k]))):
            prev.append(f"`{d['id']}`\n")
            for turn in d["turns"]:
                prev.append(f"[{turn['speaker']}] {turn['text']}")
            prev.append("")
    (OUT / "preview.md").write_text("\n".join(prev) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
