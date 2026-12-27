# -*- coding: utf-8 -*-
"""Build Ungvar Text ULL — non-QA narrative prose modeled on ULL grammar.

Genres:
  portrait    — a person: description, home/work, love, possessions, plans
  town_note   — a short note about a city: size, inhabitants, work, action
  gift_story  — a small past-tense story: a gift and a thankful friend
  lost_story  — a small past-tense story: something lost and found
  journey_story — a past-tense story: a wish, a journey, a meeting

ULL-style features deliberately used:
  * nominal predicate with a bare proper name (no article before it):
    "Alvar - mmop skahqer.", as in ULL "Hhatasember — klos atagalar";
  * anaphoric Ta ger after the introduction: "Ta ger unx ...";
  * chain "luns ta ger ..." / "Et ..." / sentence-initial "Luns ...";
  * past narrative with -iolloal and present descriptions with -iol;
  * lĺa PLACE, veks PLACE, or PLACE, unx OBJ, sùl INF;
  * direct speech introduced by veletiolloal: "...".
There are no questions, no QA markers, no answer fields.

Main file: exactly 128 KiB = 131 072 bytes.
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

from synthetic_data import TRANSITIVE, HUMAN_SUBJECTS, POSSESSED, finite, cap  # noqa: E402
from build_qa_dataset import NUMERALS  # noqa: E402

OUT = ROOT / "ungvar_text_ull_128kb"
SEED6 = 20261227 + 3303
TARGET_BYTES = 131072  # 128 KiB

NAMES = ["Xaći", "Alorùnghor", "Sajmanći", "Nielrjaro", "Tatrèjem", "Hhatasember",
         "Alvar", "Akesćet", "Tnyba", "Basykćak"]
ROLES = ["ofu", "vargar", "estin", "nofon", "italjer", "atagalar", "amos",
         "gerlutam", "skahqer", "ĝeral", "fars’ar", "narat"]
PERSON_ADJS = ["xelosnj", "relet", "tejer", "rvan", "xozes", "napgip", "niesidat",
               "xeloris’", "reletis’", "basatos", "mmop"]
HOMES = ["whnoh", "kajbas’", "ulawhnoh", "harat", "dut", "bores", "lo", "zerman",
         "kilj", "drisalde", "as’isèdut", "tapkret", "baskret"]
WORKS = ["whnoh", "kajbas’", "tapkret", "baskret", "nofonrjaro", "harat", "hars",
         "kret", "jemnawhnoh", "vargadis", "grezji", "fexrjaro", "bores", "dut"]
DESTS = ["whnoh", "ulawhnoh", "harat", "baskret", "tapkret", "kret", "hars", "zajre",
         "tapkretadis", "agan", "cutxerj", "bores", "lo"]
CITIES = ["Zena", "Xerjwhnoh", "Sida", "Eftanum", "Torantinenn", "Pentrija",
          "Kretwh", "Seters", "U Pentra", "Lasĝeralwhnoh"]
COUNTABLES = ["leminozj", "naratinozj", "harsinozj", "whnohinozj", "jablokinozj",
              "tarmarinozj", "klosvojinozj", "sowinozj"]
GIFTS = ["loum", "tarmar", "klosvoj", "jablok", "xerjbać", "bafalj", "luvum",
         "nobo loum", "klos loum", "nota"]
LOSTS = ["loum", "nota", "klosvoj", "sindùn", "luvum", "klos loum", "xilok"]
QUOTES = ["Naenu - zylaen amos!", "Lomlosis - klos losar!", "Ta loum - xelosnj!",
          "Aen xeloris’ lumiol!", "Ta tarmar - xelosnj!"]

LOVE_OBJS = [o for o in TRANSITIVE["gajausis"]["objects"] if "zyl" not in o]
READ_OBJS = [o for o in TRANSITIVE["vojlitis"]["objects"] if "zyl" not in o]
WRITE_OBJS = [o for o in TRANSITIVE["notalitis"]["objects"] if "zyl" not in o]
WANT_FRAMES = [("loum", "vojlitis"), ("tarmar", "jemos"), ("xerj", "moros"),
               ("whnoh", "novur"), ("klosvoj", "notalitis"), ("sow", "novur"),
               ("nota", "notalitis"), ("jemna", "jemos")]
POSSESSIONS = [o for o in POSSESSED if "zyl" not in o]
PLURAL_PEOPLE = [h for h in HUMAN_SUBJECTS if h.endswith("inozj")]


class Builder:
    def __init__(self, seed=SEED6):
        self.rng = random.Random(seed)
        self.records = []
        self.seen = set()

    def add(self, genre, title, sentences):
        body = re.sub(r"\s+", " ", " ".join(sentences)).strip()
        if not body or "?" in body or "\n" in body or "?" in title:
            return False
        text = title.strip() + "\n" + body
        key = text.lower()
        if key in self.seen:
            return False
        self.seen.add(key)
        self.records.append({"genre": genre, "title": title.strip(), "text": text})
        return True


def gen_portrait(b, target=120):
    rng = b.rng
    got = 0
    while got < target:
        name = rng.choice(NAMES)
        adj = rng.choice(PERSON_ADJS)
        role = rng.choice(ROLES)
        home = rng.choice(HOMES)
        work = rng.choice(WORKS)
        while work == home:
            work = rng.choice(WORKS)
        love1, love2 = rng.sample(LOVE_OBJS, 2)
        shape = rng.randrange(3)
        if shape == 0:
            sents = [f"{name} - {adj} {role}.",
                     f"Ta ger lĺa {home} luminiol luns ta ger lĺa {work} nofoniol."]
        elif shape == 1:
            sents = [f"{name} - {adj} {role}.",
                     f"Ta ger lĺa {home} luminiol.",
                     f"Ta ger lĺa {work} nofoniol."]
        else:
            sents = [f"{name} - {adj} {role} lĺa {home}.",
                     f"Ta ger lĺa {work} nofoniol."]
        sents.append(f"Ta ger unx {love1} luns unx {love2} gajausisiol.")

        options = []
        options.append(f"Ta ger unx {rng.choice(POSSESSIONS)} lumejeiol.")
        num = rng.choice(NUMERALS[1:])
        options.append(f"Ta ger unx {num} {rng.choice(COUNTABLES)} lumejeiol.")
        options.append(f"Lomlos ta ger unx {rng.choice(READ_OBJS)} vojlitisiol luns ta ger unx {rng.choice(WRITE_OBJS)} notalitisiol.")
        wo, wv = rng.choice(WANT_FRAMES)
        options.append(f"Ta ger unx {wo} sùl {wv} gajatotasiol.")
        options.append(f"Ta ger veks {rng.choice(DESTS)} sùl cutrict gajatotasiol.")
        k = rng.choices([2, 3, 4, 5], weights=[1, 3, 3, 1])[0]
        chosen = rng.sample(options, k)
        sents.extend(chosen)
        if rng.random() < 0.28:
            negative_love = rng.choice([o for o in LOVE_OBJS if o not in (love1, love2)])
            sents.append(f"Et ta ger unx {negative_love} niel gajausisiol.")
        if b.add("portrait", name, sents):
            got += 1


def gen_town_note(b, target=55):
    rng = b.rng
    got = 0
    while got < target:
        city = rng.choice(CITIES)
        adj = rng.choice(["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "varg", "xeroma", "bojus"])
        num = rng.choice(NUMERALS[1:])
        count = rng.choice(["harsinozj", "naratinozj", "curetinozj", "leminozj", "jablokinozj", "klosvojinozj"])
        pop1, pop2, pop3 = rng.sample(PLURAL_PEOPLE, 3)
        verb = rng.choice([v for v in TRANSITIVE if v not in ("gajatotas", "xelvoj")])
        obj = rng.choice([o for o in TRANSITIVE[verb]["objects"] if "zyl" not in o])
        sents = [
            f"{city} - {adj} whnoh.",
            f"Ta {city} lĺa Ùngwhar dut lumiol.",
            f"Ta whnoh unx {num} {count} lumejeiol.",
            f"Lĺa {city} ta {pop1[3:]} luns ta {pop2[3:]} luminiol.",
            f"Lĺa {city} ta {pop3[3:]} nofoniol.",
            f"Lomlos ta {pop3[3:]} unx {obj} {finite(verb, 'present')}.",
        ]
        if rng.random() < 0.55:
            thing = rng.choice(["hars", "klosvoj", "luvum", "masać", "vals", "onćita", "loum"])
            sents.append(f"Ta {city} unx {thing} lumejeiol.")
        if b.add("town_note", city, sents):
            got += 1


def gen_gift_story(b, target=60):
    rng = b.rng
    got = 0
    while got < target:
        hero = rng.choice(NAMES)
        friend = rng.choice([n for n in NAMES if n != hero])
        home = rng.choice(HOMES)
        dest = rng.choice([d for d in DESTS if d != home])
        gift = rng.choice(GIFTS)
        v_past = lambda root: finite(root, "past")
        sents = [
            f"Lĺa guj, ta {hero} lĺa {home} {v_past('lumin')}.",
            f"Ta ger unx {gift} {v_past('lumeje')}.",
            f"Lomlos ta ger veks {dest} {v_past('cutrict')}.",
            f"Lĺa {dest} ta ger unx {friend} {v_past('novur')}.",
            f"Ta ger veks {friend} unx {gift} {v_past('sataqu')}.",
            f"Ta {friend} {v_past('velet')}: \"Tanam, {hero}!\"",
            f"Luns ta bul veks {home} {v_past('ifcut')}.",
        ]
        if b.add("gift_story", f"{hero} luns ta {gift}", sents):
            got += 1


def gen_lost_story(b, target=50):
    rng = b.rng
    got = 0
    while got < target:
        hero = rng.choice(NAMES)
        lost = rng.choice(LOSTS)
        home = rng.choice(HOMES)
        place = rng.choice([d for d in DESTS if d != home])
        sents = [
            f"Lĺa guj, ta {hero} lĺa {home} {finite('lumin', 'past')}.",
            f"Ta ger unx {lost} {finite('lumeje', 'past')}.",
            f"Lomlos ta ger unx {lost} niel {finite('novur', 'past')}.",
            f"Ta ger veks {place} {finite('cutrict', 'past')} luns ta ger lĺa {place} unx {lost} {finite('novur', 'past')}.",
            f"Ta ger unx {lost} {finite('lumeje', 'past')} luns ta ger xeloris’ {finite('lum', 'past')}.",
        ]
        if b.add("lost_story", f"{hero} luns ta {lost}", sents):
            got += 1


def gen_journey_story(b, target=55):
    rng = b.rng
    got = 0
    while got < target:
        hero = rng.choice(NAMES)
        friend = rng.choice([n for n in NAMES if n != hero])
        home = rng.choice(HOMES)
        dest = rng.choice([d for d in DESTS if d != home])
        gift, want_verb = rng.choice(WANT_FRAMES)
        want_obj = gift
        food = rng.choice([o for o in TRANSITIVE["jemos"]["objects"] if "zyl" not in o and "inozj" not in o])
        quote = rng.choice(QUOTES)
        sents = [
            f"Lĺa guj, ta {hero} lĺa {home} {finite('lumin', 'past')}.",
            f"Ta ger unx {want_obj} sùl {want_verb} {finite('gajatotas', 'past')}.",
            f"Ta ger unx {gift} {finite('lumeje', 'past')} luns ta ger veks {dest} {finite('cutrict', 'past')}.",
            f"Lĺa {dest} ta ger unx {friend} {finite('novur', 'past')}.",
            f"Ta bul unx {food} {finite('jemos', 'past')}.",
            f"Luns ta {friend} {finite('velet', 'past')}: \"{quote}\"",
        ]
        if b.add("journey_story", f"{hero} veks {dest}", sents):
            got += 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = Builder()
    gen_portrait(b, 160)
    gen_town_note(b, 70)
    gen_gift_story(b, 80)
    gen_lost_story(b, 68)
    gen_journey_story(b, 70)

    pool = b.records
    print("pool:", len(pool), "blocks,", sum(len((r["text"] + "\n\n").encode()) for r in pool), "bytes")
    print("genres:", dict(Counter(r["genre"] for r in pool)))

    # Shuffle and subset-sum whole blocks to reach exactly TARGET_BYTES.
    random.Random(SEED6 + 33).shuffle(pool)
    sizes = [len((r["text"] + "\n\n").encode("utf-8")) for r in pool]
    # Each block is measured with a trailing blank line; the final block in
    # the file has only one trailing newline, hence target + 1.
    target = TARGET_BYTES + 1
    parent = {0: None}
    for i, sz in enumerate(sizes):
        for total in list(parent.keys()):
            nt = total + sz
            if nt <= target and nt not in parent:
                parent[nt] = (total, i)
        if target in parent:
            break
    if target not in parent:
        raise SystemExit("subset sum not reached")
    chosen = []
    cur = target
    while cur:
        prev, idx = parent[cur]
        chosen.append(idx)
        cur = prev
    chosen.reverse()
    selected = [pool[i] for i in chosen]
    print("selected:", len(selected), "genres:", dict(Counter(r["genre"] for r in selected)))

    random.Random(SEED6 + 7).shuffle(selected)
    for i, r in enumerate(selected, 1):
        r["id"] = f"ulltext-{i:04d}"
        h = int(hashlib.md5(r["text"].encode("utf-8")).hexdigest()[:8], 16) % 100
        r["split"] = "train" if h < 80 else "validation" if h < 90 else "test"

    txt = "\n\n".join(r["text"] for r in selected) + "\n"
    raw = txt.encode("utf-8")
    assert len(raw) == TARGET_BYTES, len(raw)
    (OUT / "ungvar_text_ull_128kb.txt").write_bytes(raw)
    with open(OUT / "ungvar_text_ull_128kb.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    from check_ungvar import TOKEN_RE, classify
    words = TOKEN_RE.findall(txt)
    unknown = sorted(set(w for w in words if classify(w) == "UNKNOWN"))
    genres = Counter(r["genre"] for r in selected)
    splits = Counter(r["split"] for r in selected)
    body_text = "\n\n".join(r["text"] for r in selected)
    stats = {
        "version": "ungvar_text_ull_128kb",
        "generated_on": "2026-12-27",
        "seed": SEED6,
        "bytes_txt": len(raw),
        "characters_txt": len(txt),
        "target_bytes": TARGET_BYTES,
        "blocks": len(selected),
        "genres": dict(genres),
        "splits": dict(splits),
        "avg_block_chars": round(sum(len(r["text"]) for r in selected) / len(selected), 1),
        "unknown_word_types": unknown,
        "question_marks": txt.count("?"),
        "ull_style_markers": {
            "ta_ger": txt.count("Ta ger"),
            "luns": txt.count("luns"),
            "et": txt.count("Et "),
            "lja_guj": txt.count("Lĺa guj"),
            "lja_place": txt.count(" lĺa "),
            "veks": txt.count(" veks "),
            "sul": txt.count(" sùl "),
            "past_iolloal": txt.count("iolloal"),
        },
        "notes": "Non-QA Ungvar narrative prose modeled on ULL syntax; txt = 131072 bytes = 128 KiB; no question marks.",
    }
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    from collections import defaultdict
    by = defaultdict(list)
    for r in selected:
        by[r["genre"]].append(r)
    pr = random.Random(31)
    prev = ["# Ungvar Text ULL — не-QA проза в стиле ULL\n",
            f"Блоков: **{len(selected)}** · `ungvar_text_ull_128kb.txt` = **{len(raw)} байт** (128 КиБ)\n",
            "Жанры: " + ", ".join(f"`{k}` — {v}" for k, v in genres.most_common()) + "\n"]
    for k in genres:
        prev.append(f"\n## {k} ({genres[k]})\n")
        for r in pr.sample(by[k], min(3, len(by[k]))):
            prev.append(f"### {r['id']} · {r['title']}\n")
            prev.append(r["text"])
            prev.append("")
    (OUT / "preview.md").write_text("\n".join(prev) + "\n", encoding="utf-8")
    print("FINAL bytes", len(raw), "blocks", len(selected), "chars", len(txt))
    print("genres", dict(genres), "splits", dict(splits))
    print("unknown", unknown[:30], len(unknown), "questions", txt.count("?"))
    print("ULL markers", stats["ull_style_markers"])


if __name__ == "__main__":
    main()
