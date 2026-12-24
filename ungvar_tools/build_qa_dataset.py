# -*- coding: utf-8 -*-
"""Build Ungvar QA v1 — a question-answer dataset for ECRA.

The questions and answers are constructed together from controlled
templates, so the answer is known by construction.  The file also contains
short reading-comprehension contexts and a small set of conversational
question-answer pairs.

Types (``kind`` field):
  yes_no_transitive   — yes/no question about an SOV transitive statement
  wh_object           — "what does X read/want/...?" (zels)
  wh_subject          — "who reads ...?" (utts)
  where_located       — "where is X?" (lĺa rjers)
  where_direction     — "where is X going?" (veks rjers)
  where_origin        — "where is X coming from?" (or rjers)
  possession_what     — "what does X have?" (zels ... lumeje-)
  quantity            — "how many books ...?" (emas)
  reading_comprehension — question about a supplied 2–4 sentence context
  smalltalk           — short conversational pairs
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
    ALL_SUBJECTS,
    HUMAN_SUBJECTS,
    PRONOUN_SUBJECTS,
    POSSESSIVE_SUBJECTS,
    POSSESSED,
    PLACES,
    finite,
    cap,
)

OUT = ROOT / "ungvar_qa"
SEED = 20261224 + 777

TENSES = ["present", "present", "present", "past", "past", "future"]
MOTION_PLACES = [
    "whnoh", "kajbas’", "ulawhnoh", "harat", "baskret", "tapkret", "kret", "hars",
    "zajre", "tapkretadis", "drisalde", "bores", "dut", "lo", "kloxerj", "sapes",
    "zerman", "kilj", "as’isèdut",
]
NUMERALS = ["las", "bunt", "nint", "nintlunslas", "messe", "lurnu",
            "lurnulunslas", "giapso", "dys", "vorx", "qarat", "unus",
            "apsar", "opesia", "gesas", "ineds", "ljexy"]
COUNT_NOUNS = ["leminozj", "naratinozj", "gerlutaminozj", "curetinozj",
               "whnohinozj", "atagalarinozj", "sowinozj", "harsinozj",
               "jablokinozj", "tarmarinozj", "klosvojinozj"]
COUNT_SINGULAR = {
    "leminozj": "loum", "naratinozj": "narat", "gerlutaminozj": "gerlutam",
    "curetinozj": "curet", "whnohinozj": "whnoh", "atagalarinozj": "atagalar",
    "sowinozj": "sow", "harsinozj": "hars", "jablokinozj": "jablok",
    "tarmarinozj": "tarmar", "klosvojinozj": "klosvoj",
}

# Subjects usable in the question of a two-turn QA pair. First person "aen"
# is deliberately excluded: it is used in answers. 2nd person is rewritten
# to 1st person in the answer (naenu -> aen, naenuinozj -> bul).
SAFE_SUBJECTS = [s for s in PRONOUN_SUBJECTS if s != "aen"] + HUMAN_SUBJECTS
ANSWER_SUBJECT = {"naenu": "aen", "naenuinozj": "bul"}


def answer_subject(subj: str) -> str:
    return ANSWER_SUBJECT.get(subj, subj)


def cap_sentences(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(cap(p) for p in parts)


def drop_final_period(text: str) -> str:
    return text[:-1] if text.endswith(".") else text


def tr_sentence(subj: str, verb: str, obj: str, tense: str, negative: bool = False) -> str:
    bits = [subj, "unx", obj]
    if negative:
        bits.append("niel")
    bits.append(finite(verb, tense))
    return " ".join(bits)


class QABuilder:
    def __init__(self, seed: int = SEED):
        self.rng = random.Random(seed)
        self.records = []
        self.seen_questions = {}

    def add(self, kind: str, question: str, answer: str, context: str | None = None,
            **meta) -> bool:
        q = question.strip()
        if not q.endswith("?"):
            raise ValueError("question must end in ?: " + repr(q))
        key = q.lower()
        if key in self.seen_questions:
            return False
        self.seen_questions[key] = answer
        rec = {"kind": kind, "question": q, "answer": answer.strip()}
        if context is not None:
            rec["context"] = context.strip()
        rec.update(meta)
        self.records.append(rec)
        return True

    # ------------------------------------------------------------------ yes/no
    def gen_yesno(self, n=150):
        got = 0
        attempts = 0
        verbs = list(TRANSITIVE)
        while got < n and attempts < n * 500:
            attempts += 1
            verb = self.rng.choice(verbs)
            cfg = TRANSITIVE[verb]
            obj = self.rng.choice(cfg["objects"])
            subj = self.rng.choice(SAFE_SUBJECTS)
            asubj = answer_subject(subj)
            tense = self.rng.choice(TENSES)
            # Truth is defined by construction: a positive or negated statement.
            # The question has positive form; a negative fact gets "Niel, <negated>".
            truth_negative = self.rng.random() < 0.5
            truth_q = tr_sentence(subj, verb, obj, tense, negative=truth_negative)
            truth_a = tr_sentence(asubj, verb, obj, tense, negative=truth_negative)
            answer = ("Niel, " if truth_negative else "Xie, ") + truth_a + "."
            if self.add("yes_no_transitive", cap(truth_q) + "?", cap(answer),
                        verb=verb, verb_ru=cfg["ru"], tense=tense,
                        truth_negative=truth_negative, answer_yes=not truth_negative):
                got += 1

    # ------------------------------------------------------------- wh: object
    def gen_wh_object(self, n=110):
        got = 0
        attempts = 0
        verbs = [v for v in TRANSITIVE if v != "xelvoj"]
        while got < n and attempts < n * 500:
            attempts += 1
            verb = self.rng.choice(verbs)
            cfg = TRANSITIVE[verb]
            obj = self.rng.choice(cfg["objects"])
            tense = self.rng.choice(["present", "past", "future"])
            qsubj = self.rng.choice(SAFE_SUBJECTS)
            asubj = answer_subject(qsubj)
            q = f"{qsubj} unx zels {finite(verb, tense)}?"
            a = f"{asubj} unx {obj} {finite(verb, tense)}."
            if self.add("wh_object", cap(q), cap(a), verb=verb, tense=tense):
                got += 1

    # ------------------------------------------------------------ wh: subject
    def gen_wh_subject(self, n=60):
        got = 0
        attempts = 0
        while got < n and attempts < n * 500:
            attempts += 1
            verb = self.rng.choice(list(TRANSITIVE))
            cfg = TRANSITIVE[verb]
            obj = self.rng.choice(cfg["objects"])
            tense = self.rng.choice(["present", "past", "future"])
            subj = self.rng.choice(HUMAN_SUBJECTS)
            q = f"utts unx {obj} {finite(verb, tense)}?"
            a = f"{subj} unx {obj} {finite(verb, tense)}."
            if self.add("wh_subject", cap(q), cap(a), verb=verb, tense=tense):
                got += 1

    # --------------------------------------------------------------- where ...
    def gen_where_located(self, n=80):
        got = 0
        attempts = 0
        while got < n and attempts < n * 500:
            attempts += 1
            subj = self.rng.choice(SAFE_SUBJECTS)
            asubj = answer_subject(subj)
            place = self.rng.choice(PLACES)
            tense = self.rng.choice(["present", "present", "past", "future"])
            v = finite("lum", tense)
            stmt_q = f"{subj} lĺa {place} {v}."
            stmt_a = f"{asubj} lĺa {place} {v}."
            q = f"lĺa rjers {subj} {v}?"
            if self.rng.random() < 0.22:
                a = f"lĺa {place}."
            else:
                a = stmt_a
            if self.add("where_located", cap(q), cap(a), tense=tense):
                got += 1

    def gen_where_direction(self, n=50):
        got = 0
        attempts = 0
        while got < n and attempts < n * 500:
            attempts += 1
            subj = self.rng.choice(SAFE_SUBJECTS)
            asubj = answer_subject(subj)
            place = self.rng.choice(MOTION_PLACES)
            tense = self.rng.choice(["present", "past", "future"])
            v = finite("cutrict", tense)
            stmt_a = f"{asubj} veks {place} {v}."
            q = f"{subj} veks rjers {v}?"
            if self.rng.random() < 0.15:
                a = f"veks {place}."
            else:
                a = stmt_a
            if self.add("where_direction", cap(q), cap(a), tense=tense):
                got += 1

    def gen_where_origin(self, n=30):
        got = 0
        attempts = 0
        while got < n and attempts < n * 500:
            attempts += 1
            subj = self.rng.choice(SAFE_SUBJECTS)
            asubj = answer_subject(subj)
            place = self.rng.choice(MOTION_PLACES)
            tense = self.rng.choice(["present", "past", "future"])
            v = finite("ifcut", tense)
            stmt_a = f"{asubj} or {place} {v}."
            q = f"{subj} or rjers {v}?"
            if self.rng.random() < 0.15:
                a = f"or {place}."
            else:
                a = stmt_a
            if self.add("where_origin", cap(q), cap(a), tense=tense):
                got += 1

    # ------------------------------------------------------------ possession
    def gen_possession_what(self, n=70):
        got = 0
        attempts = 0
        while got < n and attempts < n * 500:
            attempts += 1
            obj = self.rng.choice(POSSESSED)
            tense = self.rng.choice(["present", "present", "past", "future"])
            qsubj = self.rng.choice(SAFE_SUBJECTS)
            asubj = answer_subject(qsubj)
            v = finite("lumeje", tense)
            q = f"{qsubj} unx zels {v}?"
            a = f"{asubj} unx {obj} {v}."
            if self.add("possession_what", cap(q), cap(a), tense=tense):
                got += 1

    # --------------------------------------------------------------- quantity
    def gen_quantity(self, n=60):
        got = 0
        attempts = 0
        while got < n and attempts < n * 500:
            attempts += 1
            num = self.rng.choice(NUMERALS)
            noun = self.rng.choice(COUNT_NOUNS)
            tense = self.rng.choice(["present", "present", "past", "future"])
            qsubj = self.rng.choice(SAFE_SUBJECTS)
            asubj = answer_subject(qsubj)
            v = finite("lumeje", tense)
            q = f"{qsubj} unx emas {noun} {v}?"
            answer_noun = COUNT_SINGULAR[noun] if num == "las" else noun
            a = f"{asubj} unx {num} {answer_noun} {v}."
            if self.add("quantity", cap(q), cap(a), tense=tense):
                got += 1

    # ---------------------------------------------------------- comprehension
    def _add_context(self, context: str, pairs):
        for q, a in pairs:
            self.add("reading_comprehension", cap(q), cap(a), context=cap_sentences(context))

    def gen_comprehension(self):
        # --- School contexts. 3 questions per subject, one shared "who teaches?" question.
        school_subjects = ["ta narat", "ta mosrar", "ta moslan", "ta fars’ar", "ta amos"]
        for i, s in enumerate(school_subjects):
            ctx = (f"{s} lĺa baskret lumiol. {s} unx loum vojlitisiol. "
                   f"{s} unx ofu gajausisiol. Ta ofu unx nakaèprj sataqubasiol.")
            pairs = [
                (f"lĺa rjers {s} lumiol?", f"{s} lĺa baskret lumiol."),
                (f"{s} unx zels vojlitisiol?", f"{s} unx loum vojlitisiol."),
                (f"{s} unx zels gajausisiol?", f"{s} unx ofu gajausisiol."),
            ]
            if i == 0:
                pairs.append(("utts unx nakaèprj sataqubasiol?",
                              "ta ofu unx nakaèprj sataqubasiol."))
            self._add_context(ctx, pairs)

        # --- Market contexts.
        market_subjects = ["ta curet", "ta gerlutam", "ta bafata", "ta barata", "ta estin"]
        for i, s in enumerate(market_subjects):
            num = NUMERALS[(3 + i * 2) % len(NUMERALS)]
            ctx = (f"{s} lĺa tapkret lumiol. {s} unx sćipinat luns jablokinozj sindètotasiol. "
                   f"{s} unx {num} leminozj lumejeiol.")
            pairs = [
                (f"lĺa rjers {s} lumiol?", f"{s} lĺa tapkret lumiol."),
                (f"{s} unx zels sindètotasiol?", f"{s} unx sćipinat luns jablokinozj sindètotasiol."),
                (f"{s} unx emas leminozj lumejeiol?", f"{s} unx {num} leminozj lumejeiol."),
            ]
            self._add_context(ctx, pairs)

        # --- Healer contexts.
        for i, s in enumerate(["ta vargar", "ta vargarinozj", "ta italjer"]):
            ctx = (f"{s} lĺa vargadis nofoniol. {s} unx nigwas’inozj lumejeiol. "
                   f"{s} unx naratinozj kajhaniol.")
            pairs = [
                (f"lĺa rjers {s} nofoniol?", f"{s} lĺa vargadis nofoniol."),
                (f"{s} unx zels lumejeiol?", f"{s} unx nigwas’inozj lumejeiol."),
            ]
            if i == 0:
                pairs.append(("utts unx naratinozj kajhaniol?",
                              f"{s} unx naratinozj kajhaniol."))
            self._add_context(ctx, pairs)

        # --- Kitchen contexts.
        for i, s in enumerate(["ta bafata", "ta barata"]):
            ctx = (f"{s} lĺa jemnif ylymiol. {s} unx oqu luns tarmar ylymiol. "
                   f"ta narat unx oqu jemosiol.")
            pairs = [
                (f"lĺa rjers {s} ylymiol?", f"{s} lĺa jemnif ylymiol."),
                (f"{s} unx zels ylymiol?", f"{s} unx oqu luns tarmar ylymiol."),
            ]
            if i == 0:
                pairs.append(("utts unx oqu jemosiol?", "ta narat unx oqu jemosiol."))
            self._add_context(ctx, pairs)

        # --- Home contexts.
        home_subjects = ["ta mmen", "ta ging", "ta amos", "ta italjer", "ta nofon"]
        for s in home_subjects:
            ctx = (f"{s} lĺa kret lumiol. {s} unx hars lumejeiol. "
                   f"{s} unx loum vojlitisiol.")
            pairs = [
                (f"lĺa rjers {s} lumiol?", f"{s} lĺa kret lumiol."),
                (f"{s} unx zels lumejeiol?", f"{s} unx hars lumejeiol."),
                (f"{s} unx zels vojlitisiol?", f"{s} unx loum vojlitisiol."),
            ]
            self._add_context(ctx, pairs)

        # --- Nature context.
        ctx = ("ta naratinozj lĺa ulawhnoh lumiol. ta pilas lĺa tewefa frùksiol. "
               "ta xaks lĺa reun xasiol.")
        self._add_context(ctx, [
            ("lĺa rjers ta naratinozj lumiol?", "ta naratinozj lĺa ulawhnoh lumiol."),
            ("lĺa rjers ta pilas frùksiol?", "ta pilas lĺa tewefa frùksiol."),
            ("lĺa rjers ta xaks xasiol?", "ta xaks lĺa reun xasiol."),
        ])

        # --- Travel context.
        ctx = ("yniz ta amos veks whnoh cutrictiolloal. lĺa whnoh ta ger unx xerj luns "
               "sćipinat lumejeiolloal. lomlosis ta ger lĺa kret lumiol.")
        self._add_context(ctx, [
            ("ta amos veks rjers cutrictiolloal?", "ta amos veks whnoh cutrictiolloal."),
            ("ta ger unx zels lumejeiolloal?", "ta ger unx xerj luns sćipinat lumejeiolloal."),
            ("lĺa rjers ta ger lumiol?", "ta ger lĺa kret lumiol."),
        ])

        # --- City festival context.
        ctx = ("ta ćeaćo no Zena unx noborot wacasiol. lĺa tapkret ta birr ćećèinozj gaafiol. "
               "ta naratinozj unx klosvoj frùksiol.")
        self._add_context(ctx, [
            ("ta ćeaćo no Zena unx zels wacasiol?", "ta ćeaćo no Zena unx noborot wacasiol."),
            ("lĺa rjers ta birr ćećèinozj gaafiol?", "lĺa tapkret ta birr ćećèinozj gaafiol."),
            ("ta naratinozj unx zels frùksiol?", "ta naratinozj unx klosvoj frùksiol."),
        ])

    # --------------------------------------------------------------- smalltalk
    def gen_smalltalk(self):
        pairs = [
            ("buffs lumiol?", "xelosnj lumiol, tanam."),
            ("naenu - utts?", "aen - Xaći."),
            ("naenu or rjers ifcutiolloal?", "aen or Zena ifcutiolloal."),
            ("naenu lĺa rjers lumiol?", "aen lĺa whnoh lumiol."),
            ("naenu veks rjers cutodiol?", "aen veks kret cutodiol."),
            ("naenu unx zels gajatotasiol?", "aen unx loum gajatotasiol."),
            ("naenu unx zels jemosiol?", "aen unx sćipinat jemosiol."),
            ("naenu unx zels morosiol?", "aen unx xerj morosiol."),
            ("naenu unx zels vojlitisiol?", "aen unx loum vojlitisiol."),
            ("naenu unx zels novèbasiol?", "aen unx mamok novèbasiol."),
            ("naenu unx zels lumbasiol?", "aen unx zylaen amos lumbasiol."),
            ("naenu unx zels novuriol?", "aen unx whnoh novuriol."),
            ("ta naenu unx bafalj lumejeiol?", "xie, aen unx bafalj lumejeiol."),
            ("ta naenu unx loum lumejeiol?", "xie, aen unx loum lumejeiol."),
            ("ta naenu lĺa kret lumiol?", "xie, aen lĺa kret lumiol."),
            ("naenu unx xerj lumejeiol?", "niel, aen unx xerj niel lumejeiol."),
            ("naenu unx vargar lumejeiol?", "niel, aen unx vargar niel lumejeiol."),
            ("naenu lĺa baskret lumiol?", "xie, aen lĺa baskret lumiol."),
        ]
        for q, a in pairs:
            self.add("smalltalk", cap(q), cap(a), conversational=True)

    def build(self):
        # Context pairs and smalltalk go first so that their question wording
        # is kept together with its context / conversational answer.
        self.gen_smalltalk()
        self.gen_comprehension()
        self.gen_yesno()
        self.gen_wh_object()
        self.gen_wh_subject()
        self.gen_where_located()
        self.gen_where_direction()
        self.gen_where_origin()
        self.gen_possession_what()
        self.gen_quantity()

        # Deterministic group-aware 80/10/10 split. For reading comprehension
        # all questions that share a context stay in one split. Contexts are
        # split explicitly so each evaluation split has a few contexts.
        contexts = sorted({r["context"] for r in self.records if r.get("context")})
        split_rng = random.Random(SEED + 99)
        split_rng.shuffle(contexts)
        ctx_split = {}
        for i, c in enumerate(contexts):
            ctx_split[c] = "validation" if i < 3 else "test" if i < 6 else "train"
        for i, rec in enumerate(self.records, 1):
            rec["id"] = f"qa-{i:04d}"
            if rec.get("context"):
                rec["split"] = ctx_split[rec["context"]]
            else:
                h = int(hashlib.md5(rec["question"].encode("utf-8")).hexdigest()[:8], 16) % 100
                rec["split"] = "train" if h < 80 else "validation" if h < 90 else "test"
        return self.records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = QABuilder()
    records = b.build()

    jsonl_path = OUT / "ungvar_qa_v1.jsonl"
    with open(jsonl_path, "w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ECRA-friendly plain-text rendering; markers are technical, not Ungvar.
    lines = []
    for r in records:
        if r.get("context"):
            lines.append("[K] " + " ".join(r["context"].split()))
        lines.append("[Q] " + r["question"])
        lines.append("[A] " + r["answer"])
        lines.append("")
    txt = "\n".join(lines).rstrip() + "\n"
    txt_path = OUT / "ungvar_qa_v1.txt"
    with open(txt_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)

    kinds = Counter(r["kind"] for r in records)
    splits = Counter(r["split"] for r in records)
    split_kind = Counter((r["kind"], r["split"]) for r in records)
    contexts = {r["context"] for r in records if r.get("context")}
    chars_all = sum(len(r["question"]) + len(r["answer"]) + len(r.get("context", "")) for r in records)

    # Reuse the text-level spellchecker.
    from check_ungvar import TOKEN_RE, classify
    body = "\n".join((r.get("context", "") + " " + r["question"] + " " + r["answer"]) for r in records)
    words = [w.lower() for w in TOKEN_RE.findall(body)]
    unknown = sorted(set(w for w in TOKEN_RE.findall(body) if classify(w) == "UNKNOWN"))

    stats = {
        "version": "ungvar_qa_v1",
        "generated_on": "2026-12-24",
        "seed": SEED,
        "records": len(records),
        "contexts": len(contexts),
        "characters": chars_all,
        "word_tokens": len(words),
        "unique_word_types_lower": len(set(words)),
        "kinds": dict(kinds),
        "splits": dict(splits),
        "contexts_by_split": dict(Counter(
            (next(rec["split"] for rec in records if rec.get("context") == ctx))
            for ctx in contexts)),
        "unknown_word_types": unknown,
        "duplicate_questions": len(records) - len(b.seen_questions),
        "files": {"jsonl": jsonl_path.name, "txt": txt_path.name},
        "notes": "QA pairs were constructed together; truth is defined by construction.",
    }
    with open(OUT / "stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    # Preview: 3 examples per kind, with readable spacing.
    preview = ["# Ungvar QA v1 — превью\n"]
    preview.append(f"Всего пар: **{len(records)}** · контекстов: **{len(contexts)}** · символов: **{chars_all}**\n")
    preview.append("Типы: " + ", ".join(f"`{k}` — {v}" for k, v in kinds.most_common()) + "\n")
    by = defaultdict(list)
    for r in records:
        by[r["kind"]].append(r)
    prng = random.Random(13)
    for kind in kinds:
        preview.append(f"\n## {kind} ({kinds[kind]})\n")
        for r in prng.sample(by[kind], min(3, len(by[kind]))):
            if r.get("context"):
                preview.append(f"- `{r['id']}` **K:** {r['context']}")
                preview.append(f"  **Q:** {r['question']}")
                preview.append(f"  **A:** {r['answer']}")
            else:
                preview.append(f"- `{r['id']}` **Q:** {r['question']}")
                preview.append(f"  **A:** {r['answer']}")
    with open(OUT / "preview.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(preview) + "\n")

    print("records", len(records))
    print("kinds", dict(kinds))
    print("splits", dict(splits))
    print("contexts", len(contexts), "chars", chars_all, "unknown", unknown)


if __name__ == "__main__":
    main()
