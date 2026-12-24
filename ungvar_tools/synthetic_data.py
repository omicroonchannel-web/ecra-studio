# -*- coding: utf-8 -*-
"""Grammar-controlled generator of synthetic Ungvar sentences.

The generator deliberately uses a small closed set of attested lexemes and
only productive morphology documented in the Ungvar dictionary:

    verb root + mood + tense
    iol / nion / iij          (indicative / conditional / imperative)
    loal, mojr, hiew, kip     (past, remote past, eternal, future)
    -inozj                    (plural)
    zyl-                      (possessive)
    sùl + infinitive + finite auxiliary

Every generated sentence is checked against the reference lexicon by
``validate_synthetic.py``.  The output is deterministic (SEED).
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from literary_texts import LITERARY_TEXTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ungvar_synthetic"
SEED = 20261224

# --------------------------------------------------------------------------
# Morphology helpers
# --------------------------------------------------------------------------

PLURAL_EXCEPTIONS = {
    "loum": "leminozj",
    "sinda": "sindùn",
    "mamok": "mameti",
    "mosakes": "mosakes",
}

TENSE_SUFFIX = {
    "present": "",
    "past": "loal",
    "future": "kip",
    "ancient": "mojr",
    "eternal": "hiew",
}

MOOD_SUFFIX = {"indicative": "iol", "conditional": "nion", "imperative": "iij"}


def plural(noun: str) -> str:
    return PLURAL_EXCEPTIONS.get(noun, noun + "inozj")


def finite(root: str, tense="present", mood="indicative") -> str:
    """Finite verb: root + mood + tense."""
    if mood == "imperative":
        if tense != "future":
            raise ValueError("the attested imperative is always with future tense")
        return root + "iij" + "kip"
    return root + MOOD_SUFFIX[mood] + TENSE_SUFFIX[tense]


def cap(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


# --------------------------------------------------------------------------
# Lexicon for templates
# --------------------------------------------------------------------------

PRONOUN_SUBJECTS = [
    "aen", "naenu", "ger", "an", "bul", "naenuinozj", "geraldo", "ando", "bededo",
]

HUMAN_SUBJECTS = [
    "ta gerlutam", "ta curet", "ta narat", "ta bafata", "ta barata", "ta mmen",
    "ta ging", "ta amos", "ta ofu", "ta fars’ar", "ta vargar", "ta estin",
    "ta nofon", "ta italjer", "ta ĝeral", "ta skahqer", "ta atagalar", "ta ćećè",
    "ta ćećèinozj", "ta naratinozj", "ta ofuinozj", "ta atagalarinozj",
    "ta gerlutaminozj", "ta curetinozj", "ta fars’arinozj", "ta italjerinozj",
    "ta estininozj", "ta vargarinozj",
]

POSSESSIVE_SUBJECTS = [
    "zylaen amos", "zylaen ofu", "zylnaenu amos", "zylnaenu ofu", "zylger amos",
    "zylger barata", "zylan bafata", "zylan ging", "zylbul amos", "zylbul onćita",
    "zylbededo amos",
]

BARE_PEOPLE = PRONOUN_SUBJECTS + [
    "bafata", "barata", "amos", "narat", "ofu", "fars’ar", "vargar", "estin",
    "nofon", "italjer", "gerlutam", "curet", "ćećè", "ćećèinozj", "naratinozj",
    "onćita", "valte",
]

ALL_SUBJECTS = PRONOUN_SUBJECTS + HUMAN_SUBJECTS + POSSESSIVE_SUBJECTS

# ---------------------------------------------------------------- transitive

# Each verb frame lists plausible direct objects (without the case marker unx).
TRANSITIVE = {
    "vojlitis": {  # читать
        "ru": "читать",
        "count": 150,
        "objects": [
            "loum", "nobo loum", "olod loum", "xelosnj loum", "relet loum", "klos loum",
            "nota", "nobo nota", "vojlita", "nobo vojlita", "nakaèprj", "olod nakaèprj",
            "lita", "klosvoj", "nobo klosvoj", "vojvoj", "vojvojinozj",
            "leminozj", "bunt leminozj", "nint leminozj", "nobo leminozj",
        ],
    },
    "notalitis": {  # писать
        "ru": "писать",
        "count": 100,
        "objects": [
            "vojlita", "nobo vojlita", "nota", "nobo nota", "loum", "nobo loum",
            "klosvoj", "nobo klosvoj", "vojvoj", "vojvojinozj", "lita",
        ],
    },
    "novur": {  # видеть
        "ru": "видеть",
        "count": 150,
        "objects": [
            "whnoh", "nobo whnoh", "olod whnoh", "mmop whnoh", "ulawhnoh", "harat",
            "xerj", "agan", "narat", "amos", "bafata", "barata", "ofu", "fars’ar",
            "vargar", "estin", "nofon", "italjer", "ĝeral", "skahqer", "atagalar",
            "sow", "pilas", "tewefa", "tatradis", "kas", "tùkas", "oteninozj", "xaks",
            "naratinozj", "ćećèinozj", "leminozj", "hars", "klos hars", "mmop hars",
            "nobo sieć", "tarmar", "xerjbać", "jablok",
        ],
    },
    "gajausis": {  # любить
        "ru": "любить",
        "count": 120,
        "objects": [
            "bafata", "barata", "amos", "narat", "ging", "mmen", "ofu", "fars’ar",
            "naratinozj", "ćećèinozj", "vals", "onćita", "dut", "whnoh", "kret",
            "hars", "bores", "luvum", "jemna", "loum", "klosvoj", "mamok", "bas",
            "sćipinat", "begene", "tarmar", "xerjbać", "zylaen amos", "zylaen whnoh",
            "zylaen dut", "zylbul dut", "zylbul whnoh", "zylnaenu amos",
        ],
    },
    "novèbas": {  # знать
        "ru": "знать",
        "count": 90,
        "objects": [
            "mamok", "mameti", "vojvoj", "klosvoj", "loum", "lomval", "bas",
            "nakaèprj", "olalo", "pota", "nobo bas", "olod lomval", "nobo klosvoj",
            "xelosnj vojvoj",
        ],
    },
    "jemos": {  # есть
        "ru": "есть",
        "count": 150,
        "objects": [
            "jemna", "sćipinat", "begene", "jablok", "vurasebać", "peranu", "ajac",
            "nasol", "sow", "adent", "oqu", "ridza", "ridzisa", "s’i", "bors’",
            "tarmar", "bregmar", "felseĺter", "jarmad", "tika", "saha",
            "jablokinozj", "tarmarinozj", "nobo tarmar", "xelosnj tarmar",
            "klos tarmar",
        ],
    },
    "moros": {  # пить
        "ru": "пить",
        "count": 100,
        "objects": ["xerj", "mleno", "xerjbać", "tia", "biv", "xerjbać no vurasebać"],
    },
    "totas": {  # брать
        "ru": "брать",
        "count": 100,
        "objects": [
            "loum", "nobo loum", "nota", "vojlita", "xilok", "sindùn", "jablok",
            "tarmar", "aljan", "wazak", "bunt leminozj", "nint leminozj",
        ],
    },
    "tatu": {  # хранить
        "ru": "хранить",
        "count": 100,
        "objects": [
            "loum", "klosvoj", "lomval", "mamok", "olalo", "pota", "onćita", "vals",
            "xilok", "sindùn", "vulta", "luvum", "zylaen onćita", "zylbul dut",
            "zylaen hars", "zylaen loum", "zylnaenu klosvoj",
        ],
    },
    "brajun": {  # строить
        "ru": "строить",
        "count": 90,
        "objects": [
            "hars", "klos hars", "nobo hars", "whnoh", "nobo whnoh", "sieć",
            "nobo sieć", "taega", "nobo taega", "mokoja", "nobo mokoja", "nofolit",
            "ecer", "baskret",
        ],
    },
    "orcet": {  # защищать
        "ru": "защищать",
        "count": 120,
        "objects": [
            "dut", "whnoh", "onćita", "vals", "narat", "bafata", "barata", "valte",
            "bores", "luvum", "kret", "hars", "zylaen dut", "zylbul whnoh",
            "zylaen hars", "naratinozj", "ćećèinozj",
        ],
    },
    "litoj": {  # разрушать
        "ru": "разрушать",
        "count": 70,
        "objects": [
            "hars", "olod hars", "whnoh", "olod whnoh", "sieć", "taega", "relet hars",
            "klos hars", "baskret",
        ],
    },
    "xeruse": {  # мыть
        "ru": "мыть",
        "count": 60,
        "objects": [
            "ceteje", "boćex", "lewak", "anuj", "boć", "jablok", "nasol", "peranu",
            "vurasebać", "sow", "zylaen ceteje", "zylaen boćex", "zylaen lewak",
        ],
    },
    "ylym": {  # готовить еду
        "ru": "готовить",
        "count": 90,
        "objects": [
            "jemna", "oqu", "ridza", "ridzisa", "sow", "peranu", "ajac", "bors’",
            "tarmar", "jablok", "vurasebać", "sćipinat",
        ],
    },
    "xelvoj": {  # благодарить
        "ru": "благодарить",
        "count": 70,
        "objects": [
            "bafata", "barata", "amos", "ofu", "vargar", "narat", "ćećè",
            "zylaen amos", "zylaen ofu", "zylnaenu amos",
        ],
    },
    "gajatotas": {  # хотеть (чего-то)
        "ru": "хотеть",
        "count": 80,
        "objects": [
            "loum", "tarmar", "xerjbać", "jablok", "sćipinat", "bafalj", "gajau",
            "luvum", "sak", "tika", "xerj", "mleno", "biv", "tia",
        ],
    },
}

# Frame for the dative (veks) + accusative (unx) ditransitive verb sataqu.
GIVE_OBJECTS = [
    "jemna", "sćipinat", "begene", "xerj", "mleno", "jablok", "tarmar", "loum",
    "vojlita", "sindùn", "xilok", "saha", "tika", "xerjbać", "klosvoj", "nobo loum",
]
GIVE_RECIPIENTS = [
    "aen", "naenu", "ger", "an", "bul", "bafata", "barata", "amos", "narat",
    "ofu", "vargar", "estin", "ćećè", "ćećèinozj", "naratinozj", "onćita",
    "valte", "whnoh",
]

# ------------------------------------------------------------------- places

PLACES = [
    "whnoh", "kajbas’", "ulawhnoh", "harat", "baskret", "tapkret", "kret", "hars",
    "xerj", "agan", "cutxerj", "drisalde", "zajre", "tapkretadis", "bores", "dut",
    "lo", "jemnawhnoh", "jemnif", "nofonrjaro", "grezji", "fexrjaro", "vargadis",
    "as’isèdut", "zerman", "kilj", "kloxerj", "sapes",
]

LOCATIVE_VERBS = [
    "lum", "nofon", "nohou", "wozir", "gaaf", "bogo", "lumin", "ofirènovur",
]

# ---------------------------------------------------------------- possessive

POSSESSED = [
    "loum", "nobo loum", "olod loum", "nota", "vojlita", "klosvoj", "luvum",
    "bafalj", "gajau", "bas", "pota", "vals", "onćita", "whnoh", "hars", "kret",
    "dut", "xerj", "mleno", "xerjbać", "sćipinat", "begene", "jemna", "tarmar",
    "jablok", "vurasebać", "peranu", "sow", "adent", "saha", "tika", "tia", "biv",
    "sindùn", "xilok", "aljan", "masać", "wazak", "leminozj", "bunt leminozj",
    "nint leminozj", "sak", "xieljos", "kiljtaer", "bòdzu",
]

# ------------------------------------------------------------------ adjectival

NP_FOR_DESCRIPTION = [
    "ta whnoh", "ta hars", "ta loum", "ta narat", "ta curet", "ta gerlutam",
    "ta amos", "ta jemna", "ta xerj", "ta ulawhnoh", "ta harat", "ta dut",
    "ta luvum", "ta bas", "ta mamok", "ta klosvoj", "ta kret", "ta jemnawhnoh",
    "ta tapkret", "ta skahqer", "ta ofu", "ta fars’ar", "ta vargar", "ta estin",
    "ta nofon", "ta italjer", "ta sow", "ta pilas", "ta narat",
]

ADJS_FOR_DESCRIPTION = [
    "xelosnj", "relet", "klos", "mos", "nobo", "olod", "mmop", "varg",
    "xeroma", "bojus", "jezy", "xerjum", "xozes", "napgip", "niesidat",
    "xeloris’", "reletis’", "basatos",
]

PERSON_NOUNS_FOR_DESCRIPTION = [
    "ofu", "vargar", "estin", "nofon", "italjer", "atagalar", "amos", "curet",
    "gerlutam", "skahqer", "ĝeral", "fars’ar", "narat",
]
ADJS_FOR_PERSON = [
    "xelosnj", "relet", "tejer", "rvan", "xozes", "napgip", "niesidat",
    "xeloris’", "reletis’", "basatos",
]

PERSON_SUBJECT_CHOICES = (
    PRONOUN_SUBJECTS + HUMAN_SUBJECTS + POSSESSIVE_SUBJECTS
)

# ---------------------------------------------------- selected short clause pairs

IMPERATIVE_TARGETS = {
    "vojlitis": ["loum", "nobo loum", "nota", "vojlita", "klosvoj", "leminozj"],
    "notalitis": ["vojlita", "nota", "loum", "klosvoj", "vojvoj"],
    "jemos": ["jemna", "sćipinat", "begene", "jablok", "tarmar", "oqu", "ridzisa"],
    "moros": ["xerj", "mleno", "xerjbać", "tia"],
    "totas": ["loum", "nota", "vojlita", "xilok", "sindùn", "jablok"],
    "tatu": ["loum", "klosvoj", "lomval", "mamok", "olalo", "onćita", "vals"],
    "brajun": ["hars", "whnoh", "sieć", "taega", "mokoja"],
    "orcet": ["dut", "whnoh", "onćita", "vals", "narat", "bafata", "barata"],
    "xeruse": ["ceteje", "boćex", "lewak", "anuj", "jablok"],
    "ylym": ["jemna", "oqu", "ridzisa", "sow", "tarmar"],
    "xelvoj": ["bafata", "barata", "amos", "ofu", "vargar"],
    "gajausis": ["bafata", "barata", "amos", "vals", "onćita", "dut", "whnoh"],
}

# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

_TENSE_WEIGHTS = {
    "present": 0.45,
    "past": 0.28,
    "future": 0.15,
    "ancient": 0.06,
    "eternal": 0.06,
}

TIME_BY_TENSE = {
    "present": ["lomlosis", "lomlos", "lĺa but", "lĺa jwhret", "lĺa ret", "setek", "hetas", "ratek"],
    "past": ["yniz", "lĺa guj", "lĺa òlj xalos", "lĺa but", "lĺa jwhret", "lĺa ret", "lĺa olod losar"],
    "future": ["erwhovenlos", "erwh"],
    "ancient": ["lĺa olod losar"],
    "eternal": ["bahqlos"],
}


class Builder:
    def __init__(self, seed=SEED):
        self.rng = random.Random(seed)
        self.seen = set()
        self.records = []
        self._id = 0

    def add(self, text: str, section: str, **meta):
        norm = " ".join(text.split())
        key = norm.lower()
        if key in self.seen:
            return False
        self.seen.add(key)
        self._id += 1
        rec = {"id": f"syn-{self._id:04d}", "section": section, "text": text}
        rec.update(meta)
        self.records.append(rec)
        return True

    def add_literary(self):
        for t in LITERARY_TEXTS:
            self._id += 1
            self.records.append({
                "id": t["id"],
                "section": "literary",
                "genre": t["genre"],
                "title": t["title"],
                "ru_title": t["ru_title"],
                "text": t["title"] + "\n\n" + t["body"],
                "ru": t["ru"],
                "kind": "curated_original",
            })

    # ---- utilities
    def subject(self, pool=ALL_SUBJECTS):
        return self.rng.choice(pool)

    def maybe_time(self, tense, prob=0.25):
        if self.rng.random() >= prob:
            return ""
        return self.rng.choice(TIME_BY_TENSE[tense])

    def tense_choice(self):
        names = list(_TENSE_WEIGHTS)
        return self.rng.choices(names, weights=[_TENSE_WEIGHTS[n] for n in names])[0]

    # ---- transitive sentence
    def transitive_sentence(self, verb, obj, tense, negative=False, question=False, prefix=""):
        subj = self.subject()
        # avoid "mother loves mother"
        if not obj.startswith("zyl"):
            core = obj.split()[-1] if " " in obj else obj
            if subj.endswith(" " + core) and subj in HUMAN_SUBJECTS:
                subj = self.subject(PRONOUN_SUBJECTS)
        v = finite(verb, tense)
        bits = [subj, "unx", obj]
        if negative:
            bits.append("niel")
        bits.append(v)
        s = " ".join(bits)
        if prefix:
            s = prefix + ", " + s
        s = cap(s) + ("?" if question else ".")
        return s

    def gen_transitive(self):
        for verb, cfg in TRANSITIVE.items():
            got = 0
            attempts = 0
            while got < cfg["count"] and attempts < cfg["count"] * 100:
                attempts += 1
                tense = self.tense_choice()
                negative = (not tense == "eternal") and (self.rng.random() < 0.22)
                question = self.rng.random() < 0.14
                prefix = self.maybe_time(tense, 0.22)
                obj = self.rng.choice(cfg["objects"])
                # occasionally coordinate two direct objects (one unx, as in rule 14)
                if (not question and len(cfg["objects"]) > 1 and self.rng.random() < 0.12):
                    obj2 = self.rng.choice(cfg["objects"])
                    if obj2 != obj:
                        obj = f"{obj} luns {obj2}"
                s = self.transitive_sentence(verb, obj, tense, negative, question, prefix)
                if self.add(s, "transitive", verb=verb, verb_ru=cfg["ru"], tense=tense,
                             negative=negative, question=question):
                    got += 1
        # ditransitive sataqu
        got = 0
        while got < 210:
            tense = self.tense_choice()
            negative = (tense != "eternal") and self.rng.random() < 0.18
            question = self.rng.random() < 0.12
            prefix = self.maybe_time(tense, 0.22)
            subj = self.subject()
            recipient = self.rng.choice(GIVE_RECIPIENTS)
            obj = self.rng.choice(GIVE_OBJECTS)
            v = finite("sataqu", tense)
            bits = [subj, "veks", recipient, "unx", obj]
            if negative:
                bits.append("niel")
            bits.append(v)
            s = " ".join(bits)
            if prefix:
                s = prefix + ", " + s
            s = cap(s) + ("?" if question else ".")
            if self.add(s, "ditransitive", verb="sataqu", verb_ru="давать", tense=tense,
                         negative=negative, question=question):
                got += 1

    def gen_imperative(self):
        for verb, objs in IMPERATIVE_TARGETS.items():
            got = 0
            attempts = 0
            while got < 14 and attempts < 500:
                attempts += 1
                subj = self.rng.choice(["naenu", "naenu", "naenuinozj"])
                obj = self.rng.choice(objs)
                v = finite(verb, "future", "imperative")
                bits = ["ću", subj, "unx", obj, v]
                s = " ".join(bits)
                if self.rng.random() < 0.18:
                    s = "Frabu, " + s
                s = cap(s) + "!"
                if self.add(s, "imperative", verb=verb, mood="imperative", tense="future"):
                    got += 1
        # intransitive / directional imperatives
        intrans = [
            "cutrict", "ifcut", "cutculj", "pilasos", "sowos", "nohou", "wozir", "gaaf",
            "frùks", "lumin", "ofaen", "gasfar", "kirs’",
        ]
        places = ["whnoh", "ulawhnoh", "harat", "baskret", "tapkret", "kret", "hars",
                  "zajre", "tapkretadis", "agan", "cutxerj", "bores", "lo"]
        got = 0
        while got < 60:
            v = self.rng.choice(intrans)
            subj = self.rng.choice(["naenu", "naenu", "naenuinozj"])
            if v in ("cutrict", "ifcut", "cutculj"):
                bits = ["ću", subj, "veks", self.rng.choice(places), finite(v, "future", "imperative")]
            else:
                bits = ["ću", subj, finite(v, "future", "imperative")]
            s = cap(" ".join(bits)) + "!"
            if self.add(s, "imperative", verb=v, mood="imperative", tense="future"):
                got += 1
        # negative imperatives, as in the corpus' ARIKAD
        negverbs = ["nanjaas", "nohou", "cutod", "cutvez", "lilih", "frùks", "gasfar", "cutculj"]
        for v in negverbs:
            for _ in range(3):
                s = f"Niel {finite(v, 'future', 'imperative')}!"
                self.add(s, "imperative_negative", verb=v, mood="imperative", tense="future")

    def gen_locative(self):
        # Not every place is plausible with every verb, so use restricted
        # place pools for the more specific activities.
        sleep_places = ["kret", "hars", "jemnawhnoh", "ulawhnoh", "harat"]
        work_places = ["whnoh", "kajbas’", "tapkret", "baskret", "nofonrjaro", "harat",
                       "hars", "kret", "jemnawhnoh", "vargadis", "grezji", "fexrjaro",
                       "bores", "dut"]
        sit_places = ["whnoh", "kajbas’", "kret", "hars", "harat", "baskret", "tapkret",
                      "tapkretadis", "zajre", "jemnawhnoh", "ulawhnoh", "lo", "dut"]
        stand_places = ["whnoh", "kajbas’", "tapkret", "zajre", "tapkretadis", "baskret",
                        "harat", "hars", "kret", "ulawhnoh", "lo", "dut", "bores"]
        live_places = ["whnoh", "kajbas’", "ulawhnoh", "harat", "dut", "bores", "lo",
                       "zerman", "kilj", "drisalde", "as’isèdut"]
        study_places = ["baskret", "fexrjaro", "grezji", "vojfadis", "kret", "hars"]
        places_by_kind = {
            "sleep": sleep_places, "work": work_places, "sit": sit_places,
            "stand": stand_places, "live": live_places, "study": study_places,
        }

        # explicit patterns are written out so ending and case are visible
        got = 0
        attempts = 0
        while got < 380 and attempts < 5000:
            attempts += 1
            kind = self.rng.choices(
                ["be", "notbe", "go", "go", "come", "from", "sleep", "work", "sit", "stand", "live", "study"],
                weights=[0.18, 0.06, 0.18, 0.10, 0.10, 0.08, 0.06, 0.07, 0.05, 0.05, 0.05, 0.02],
            )[0]
            place = self.rng.choice(places_by_kind.get(kind, PLACES))
            subj = self.subject(PERSON_SUBJECT_CHOICES)
            tense = self.rng.choices(
                ["present", "past", "future", "ancient", "eternal"],
                weights=[0.45, 0.28, 0.15, 0.06, 0.06],
            )[0]
            if kind == "be":
                v = finite("lum", tense)
                s = f"{subj} lĺa {place} {v}"
            elif kind == "notbe":
                v = finite("lum", tense)
                s = f"{subj} lĺa {place} niel {v}"
            elif kind == "go":
                v = finite("cutrict", tense)
                s = f"{subj} veks {place} {v}"
            elif kind == "come":
                v = finite("ifcut", tense)
                s = f"{subj} veks {place} {v}"
            elif kind == "from":
                v = finite("ifcut", tense)
                s = f"{subj} or {place} {v}"
            elif kind == "sleep":
                v = finite("nohou", tense)
                s = f"{subj} lĺa {place} {v}"
            elif kind == "work":
                v = finite("nofon", tense)
                s = f"{subj} lĺa {place} {v}"
            elif kind == "sit":
                v = finite("wozir", tense)
                s = f"{subj} lĺa {place} {v}"
            elif kind == "stand":
                v = finite("gaaf", tense)
                s = f"{subj} lĺa {place} {v}"
            elif kind == "live":
                v = finite("lumin", tense)
                s = f"{subj} lĺa {place} {v}"
            elif kind == "study":
                v = finite("ofirènovur", tense)
                s = f"{subj} lĺa {place} {v}"
            if self.rng.random() < 0.20:
                t = self.maybe_time(tense, 1.0)
                if t:
                    s = t + ", " + s
            if self.rng.random() < 0.10:
                s = s + "?"
            else:
                s = s + "."
            if self.add(cap(s), "locative", kind=kind, tense=tense):
                got += 1

        # simple natural-history observations
        nature = [
            "Ta sow lĺa xerj lumiol.",
            "Ta sow lĺa xerj sowosiol.",
            "Ta pilas lĺa reun pilasosiol.",
            "Ta iwa lĺa reun pilasosiol.",
            "Ta vewypilas lĺa reun pilasosiol.",
            "Ta monuwh lĺa tewefa gaafiol.",
            "Ta mlenar lĺa lujh jemosiol.",
            "Ta wazak lĺa as’isèdut cutculjiol.",
            "Ta akesćet lĺa ulawhnoh lumiol.",
            "Ta ubora lĺa ulawhnoh lumiol.",
            "Ta tatrèjem lĺa ulawhnoh lumiol.",
            "Ta tnyba lĺa ulawhnoh lumiol.",
            "Ta ljexy lĺa tewefa woziriol.",
            "Ta mosakes lĺa hars nohouiol.",
            "Ta ćexel lĺa kret gaafiol.",
            "Ta behhlan lĺa harat jemosiol.",
            "Ta sowinozj lĺa agan sowosiol.",
            "Ta pilasinozj lĺa reun pilasosiol.",
            "Ta tewefa lĺa ulawhnoh klos lumiol.",
            "Ta xerj lĺa cutxerj cutrictiol.",
            "Ta xaks lĺa reun xasiol.",
            "Ta ret or poĺa ifcutiol.",
            "Ta naratinozj lĺa baskret ofirènovuriol.",
            "Ta ćećèinozj lĺa tapkret gaafiol.",
            "Ta estininozj lĺa tapkret lumiolloal.",
            "Ta ofu lĺa baskret sataqubasiol.",
            "Ta bafata lĺa kret jemna ylymiol.",
            "Ta barata lĺa nofonrjaro nofoniol.",
        ]
        for s in nature:
            self.add(s, "nature_observation", kind="nature")

        # prepositional/adverbial examples
        advs = [
            "Ta ger lĺa whnoh luns lĺa kajbas’ lumiol.",
            "Ta aen lĺa vèv no baskret ifcutiolloal.",
            "Ta aen lĺa enom no nofon veks kret cutrictiol.",
            "Lĺa epix no hars ta xerj lumiol.",
            "Ta loum lĺa baqa no jit lumiol.",
            "Ta narat lĺa if no bafata gaafiol.",
            "Ta ger lĺa finus no whnoh luns ulawhnoh lumiol.",
            "Ta bul veks enom no lomlos cutrictiolkip.",
        ]
        for s in advs:
            self.add(s, "adverbial", kind="adverbial")

    def gen_possession(self):
        got = 0
        attempts = 0
        while got < 200 and attempts < 5000:
            attempts += 1
            subj = self.subject()
            obj = self.rng.choice(POSSESSED)
            tense = self.rng.choices(
                ["present", "past", "future", "ancient", "eternal"],
                weights=[0.48, 0.26, 0.15, 0.05, 0.06],
            )[0]
            neg = self.rng.random() < 0.20
            q = self.rng.random() < 0.12
            v = finite("lumeje", tense)
            bits = [subj, "unx", obj]
            if neg:
                bits.append("niel")
            bits.append(v)
            s = " ".join(bits)
            t = self.maybe_time(tense, 0.25)
            if t:
                s = t + ", " + s
            s = cap(s) + ("?" if q else ".")
            if self.add(s, "possession", verb="lumeje", tense=tense, negative=neg, question=q):
                got += 1

    def gen_nominal(self):
        # Adjective compatibility is curated: avoid "dry juice", "ancient food"
        # and similar semantically absurd pairs.
        THING_DESC = {
            "ta whnoh": ["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "varg", "xeroma", "bojus"],
            "ta hars": ["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "varg", "xeroma", "bojus", "jezy", "xerjum"],
            "ta loum": ["klos", "mos", "nobo", "olod", "xelosnj", "relet", "mmop", "varg"],
            "ta jemna": ["xelosnj", "relet", "nobo", "klos", "mos", "mmop"],
            "ta xerj": ["xeroma", "bojus", "xelosnj", "relet", "klos", "mos"],
            "ta ulawhnoh": ["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "xeroma", "bojus"],
            "ta harat": ["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "xeroma", "bojus"],
            "ta dut": ["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "varg", "xeroma", "bojus"],
            "ta luvum": ["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "varg", "xeroma", "bojus"],
            "ta bas": ["klos", "mos", "nobo", "olod", "xelosnj", "relet", "varg", "mmop"],
            "ta mamok": ["klos", "nobo", "olod", "xelosnj", "varg", "mmop"],
            "ta klosvoj": ["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "varg"],
            "ta kret": ["nobo", "olod", "klos", "mos", "xelosnj", "relet", "mmop", "xeroma", "bojus"],
            "ta jemnawhnoh": ["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "xeroma", "bojus"],
            "ta tapkret": ["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "xeroma", "bojus"],
            "ta sow": ["klos", "mos", "xelosnj", "relet", "mmop"],
            "ta pilas": ["klos", "mos", "nobo", "xelosnj", "relet", "mmop", "varg"],
            "ta tarmar": ["xelosnj", "relet", "nobo", "klos", "mos", "mmop"],
            "ta xerjbać": ["xelosnj", "relet", "nobo", "klos", "mos", "mmop"],
            "ta mokoja": ["klos", "mos", "nobo", "olod", "xelosnj", "relet", "xeroma", "bojus"],
            "ta sieć": ["klos", "mos", "nobo", "olod", "mmop", "xelosnj", "relet", "varg"],
            "ta zerman": ["klos", "olod", "mmop", "varg"],
            "ta kilj": ["klos", "olod", "mmop"],
            "ta as’isèdut": ["klos", "olod", "mmop"],
        }
        thing_nps = list(THING_DESC)

        person_nps = PRONOUN_SUBJECTS + [
            "ta narat", "ta curet", "ta gerlutam", "ta amos", "ta skahqer", "ta ofu",
            "ta fars’ar", "ta vargar", "ta estin", "ta nofon", "ta italjer",
            "ta atagalar", "ta bafata", "ta barata", "ta mmen", "ta ging",
        ]
        person_adjs_default = [
            "xelosnj", "relet", "rvan", "tejer", "xozes", "napgip", "niesidat",
            "xeloris’", "reletis’", "basatos", "mmop",
        ]
        person_adj_child = [
            "xelosnj", "relet", "rvan", "xozes", "napgip", "niesidat",
            "xeloris’", "reletis’", "basatos", "mmop",
        ]
        got = 0
        attempts = 0
        while got < 120 and attempts < 5000:
            attempts += 1
            if self.rng.random() < 0.55:
                np = self.rng.choice(thing_nps)
                adj = self.rng.choice(THING_DESC[np])
            else:
                np = self.rng.choice(person_nps)
                adj = self.rng.choice(person_adj_child if np == "ta narat" else person_adjs_default)
            s = cap(f"{np} - {adj}.")
            if self.add(s, "nominal", kind="description"):
                got += 1

        # Demonstrative nominal sentences: Òlj / Inj / Jòrò + Adj + thing noun.
        dem_ok = {
            "loum": THING_DESC["ta loum"], "whnoh": THING_DESC["ta whnoh"],
            "hars": THING_DESC["ta hars"], "klosvoj": THING_DESC["ta klosvoj"],
            "tarmar": THING_DESC["ta tarmar"], "xerj": THING_DESC["ta xerj"],
            "dut": THING_DESC["ta dut"], "kret": THING_DESC["ta kret"],
            "sieć": THING_DESC["ta sieć"], "tapkret": THING_DESC["ta tapkret"],
        }
        got = 0
        attempts = 0
        while got < 24 and attempts < 1000:
            attempts += 1
            np = self.rng.choice(["òlj", "inj", "jòrò"])
            noun = self.rng.choice(list(dem_ok))
            adj = self.rng.choice(dem_ok[noun])
            s = cap(f"{np} - {adj} {noun}.")
            if self.add(s, "nominal", kind="demonstrative"):
                got += 1

        # Hand-checked subject-predicate descriptions with correct number/gender.
        curated = [
            "Ger - xelosnj ofu.", "Ger - napgip atagalar.", "Ger - xozes amos.",
            "Ger - tejer italjer.", "Ger - xeloris’ fars’ar.", "Ger - rvan atagalar.",
            "An - xeloris’ curet.", "An - xozes vargar.", "An - mmop curet.",
            "An - napgip ofu.", "Ta gerlutam - tejer italjer.", "Ta curet - mmop vargar.",
            "Ta narat - xeloris’ fars’ar.", "Ta bafata - xozes curet.",
            "Ta barata - napgip gerlutam.", "Ta amos - xeloris’ amos.",
            "Ta ofu - tejer ofu.", "Ta skahqer - klos skahqer.",
            "Ta atagalar - xozes atagalar.", "Ta italjer - xelosnj italjer.",
            "Ta gerlutaminozj - rvan atagalarinozj.", "Ta curetinozj - mmop curetinozj.",
            "Ta naratinozj - xeloris’ naratinozj.", "Ta ofuinozj - tejer ofuinozj.",
            "Ta atagalarinozj - napgip atagalarinozj.",
            "Geraldo - xeloris’ atagalarinozj.", "Ando - mmop curetinozj.",
            "Bul - xozes amosinozj.", "Naenu - napgip fars’ar.", "Aen - xelosnj italjer.",
        ]
        for s in curated:
            self.add(s, "nominal", kind="curated_description")

        # "X is Y" with inanimate subject
        copulas = [
            "Ta loum - zylbul bas.", "Ta luvum - gajau.", "Ta dut - zylbul kret.",
            "Ta onćita - zylbul vals.", "Ta xerj - zylbul luvum.", "Ta bas - niq.",
            "Ta mamok - galehh klos valan.", "Ta gajau - galehh klos valan.",
            "Ta bafalj - zels ju ta bul uhharsiol.", "Ta bores - zylbul kret.",
            "Ta whnoh - zylbul dut.", "Ta ćećè - zylbul mmen.",
        ]
        for s in copulas:
            self.add(s, "nominal", kind="copular")

    def gen_questions(self):
        # wh-object questions
        wh_verbs = {
            "vojlitis": ["loum", "nota", "vojlita", "klosvoj"],
            "novur": ["whnoh", "hars", "narat", "amos", "sow", "pilas"],
            "jemos": ["jemna", "sćipinat", "begene", "tarmar", "sow"],
            "moros": ["xerj", "mleno", "xerjbać", "tia"],
            "gajausis": ["bafata", "barata", "amos", "dut", "whnoh", "loum"],
            "novèbas": ["mamok", "bas", "lomval", "klosvoj", "loum"],
            "gajatotas": ["loum", "tarmar", "xerjbać", "bafalj", "luvum"],
        }
        for verb, objs in wh_verbs.items():
            for _ in range(4):
                s = f"Naenu unx zels {finite(verb)}?"
                self.add(s, "question", kind="wh-object", verb=verb)
            for _ in range(2):
                obj = self.rng.choice(objs)
                s = f"Utts unx {obj} {finite(verb)}?"
                self.add(s, "question", kind="wh-subject", verb=verb)
        # locative / temporal questions
        qloc = [
            "Naenu lĺa rjers lumiol?",
            "Ta ger lĺa rjers lumiol?",
            "Ta aen lĺa rjers lumiol?",
            "Naenu veks rjers cutrictiol?",
            "Naenu veks rjers cutrictiolkip?",
            "Naenu or rjers ifcutiol?",
            "Guj ta naenu veks whnoh cutrictiolkip?",
            "Guj ta ger veks tapkret cutrictiol?",
            "Guj ta naenu lĺa kret lumiolloal?",
            "Naenu veks whnoh ĝo cutrictiolkip?",
            "Ta naenu ĝo lĺa baskret lumiol?",
            "Ta naenu ĝo unx loum vojlitisiol?",
            "Ta naenu ĝo unx xerj morosiol?",
            "Ta naenu ĝo unx mamok novèbasiol?",
            "Ta ger ĝo unx whnoh novuriolloal?",
            "Ta naenu ĝo veks kret cutrictiolkip?",
            "Lĺa grenbò ta naenu lĺa whnoh gaafiol?",
            "Lĺa grenbò ta naenu unx loum niel vojlitisiol?",
            "Lĺa grenbò ta ger lĺa kret niel lumiol?",
            "Buffs lumiol?",
            "Naenu unx emas leminozj lumejeiol?",
            "Ta ger unx emas leminozj lumejeiol?",
            "Ta naenu unx emas no sindùn lumejeiol?",
        ]
        for s in qloc:
            self.add(s, "question", kind="other")

        # yes/no questions derived from short selected frames
        pairs = [
            ("naenu", "loum", "vojlitis"),
            ("naenu", "jemna", "jemos"),
            ("naenu", "xerj", "moros"),
            ("ger", "whnoh", "novur"),
            ("an", "loum", "vojlitis"),
            ("bul", "dut", "gajausis"),
            ("naenu", "narat", "novur"),
            ("ger", "tarmar", "jemos"),
            ("naenu", "klosvoj", "frùks"),
            ("naenu", "nofon", "kùl"),
        ]
        for subj, obj, verb in pairs:
            for tense in ["present", "past", "future"]:
                self.add(cap(f"{subj} unx {obj} {finite(verb, tense)}?"), "question", kind="yes-no")

    def gen_conditional(self):
        pairs = [
            ("vojlitis", "loum", "novèbas", "mamok"),
            ("vojlitis", "loum", "novur", "whnoh"),
            ("jemos", "sćipinat", "gajausis", "luvum"),
            ("moros", "xerj", "gajausis", "luvum"),
            ("novur", "whnoh", "gajausis", "dut"),
            ("gajausis", "dut", "orcet", "dut"),
            ("tatu", "loum", "novèbas", "bas"),
            ("brajun", "hars", "orcet", "hars"),
            ("novèbas", "mamok", "gajausis", "mamok"),
            ("gajatotas", "loum", "vojlitis", "loum"),
        ]
        for _ in range(75):
            v1, o1, v2, o2 = self.rng.choice(pairs)
            subj = self.rng.choice(PRONOUN_SUBJECTS + HUMAN_SUBJECTS)
            subj2 = self.rng.choice(PRONOUN_SUBJECTS + HUMAN_SUBJECTS)
            negations = ("niel ", "") if self.rng.random() < 0.45 else ("", "niel ")
            s = (f"Hatan {subj} unx {o1} {negations[0]}{finite(v1)}, "
                 f"{subj2} unx {o2} {negations[1]}{finite(v2, 'present', 'conditional')}.")
            self.add(cap(s), "conditional", kind="hatan", verb=v1, verb2=v2, mood="conditional")

        simple = [
            "Hatan ta naenu unx loum vojlitisiol, ta naenu unx mamok novèbasnion.",
            "Hatan ta naenu unx xerj morosiol, ta naenu luvum lumejenion.",
            "Hatan ta naenu unx amos gajausisiol, ta naenu bafalj lumejenion.",
            "Hatan ta ger unx whnoh novuriol, ta ger unx dut gajausisnion.",
            "Hatan ta an unx loum tatuiol, ta an unx bas novèbasnion.",
            "Hatan ta bul unx onćita orcetiol, ta bul unx luvum lumejenion.",
            "Hatan ta naenu unx jemna niel jemosiol, ta naenu abej lumejenion.",
            "Hatan ta naenu veks whnoh cutrictiol, ta naenu unx whnoh novurnion.",
            "Hatan ta naenu veks ulawhnoh cutrictiol, ta naenu unx pilas novurnion.",
        ]
        for s in simple:
            self.add(cap(s), "conditional", kind="hatan", mood="conditional")

    def gen_sul(self):
        # want + infinitive
        got = 0
        attempts = 0
        auxiliaries = [("gajatotas", 0.65), ("ferstas", 0.35)]
        tenses = ["present", "past", "future", "ancient", "eternal"]
        weights = [0.5, 0.25, 0.15, 0.04, 0.06]
        verbs = [v for v in TRANSITIVE if v != "gajatotas"]
        while got < 140 and attempts < 5000:
            attempts += 1
            verb = self.rng.choice(verbs)
            cfg = TRANSITIVE[verb]
            obj = self.rng.choice(cfg["objects"])
            subj = self.subject()
            aux = self.rng.choices([a for a, _ in auxiliaries], weights=[w for _, w in auxiliaries])[0]
            tense = self.rng.choices(tenses, weights=weights)[0]
            v = finite(aux, tense)
            s = f"{subj} unx {obj} sùl {verb} {v}"
            if self.rng.random() < 0.18:
                t = self.maybe_time(tense, 1.0)
                if t:
                    s = t + ", " + s
            s = cap(s) + "."
            if self.add(s, "sul_infinitive", verb=verb, aux=aux, tense=tense):
                got += 1

        # can / want with motion and location; mratos' with dative
        i = 0
        while i < 100:
            i += 1
            place = self.rng.choice(PLACES)
            subj = self.subject()
            aux = self.rng.choice(["gajatotas", "ferstas"])
            tense = self.rng.choices(tenses, weights=weights)[0]
            if self.rng.random() < 0.6:
                s = f"{subj} veks {place} sùl cutrict {finite(aux, tense)}."
            else:
                s = f"{subj} lĺa {place} sùl lum {finite(aux, tense)}."
            if self.add(cap(s), "sul_infinitive", aux=aux, tense=tense):
                pass

    def gen_numbers(self):
        nums = ["las", "bunt", "nint", "nintlunslas", "messe", "lurnu",
                "lurnulunslas", "giapso", "dys", "vorx", "qarat", "unus",
                "apsar", "opesia", "gesas", "ineds", "ljexy"]
        countable = ["leminozj", "naratinozj", "gerlutaminozj", "curetinozj",
                     "whnohinozj", "atagalarinozj", "sowinozj", "harsinozj",
                     "jablokinozj", "tarmarinozj", "klosvojinozj", "leminozj"]
        got = 0
        attempts = 0
        while got < 90 and attempts < 5000:
            attempts += 1
            num = self.rng.choice(nums)
            noun = self.rng.choice(countable)
            subj = self.rng.choice(PRONOUN_SUBJECTS + HUMAN_SUBJECTS)
            tense = self.rng.choices(["present", "past", "future", "eternal"], weights=[0.5, 0.25, 0.15, 0.1])[0]
            q = self.rng.random() < 0.15
            s = f"{subj} unx {num} {noun} {finite('lumeje', tense)}"
            s = cap(s) + ("?" if q else ".")
            if self.add(s, "numbers", kind="counting", tense=tense):
                got += 1

    def gen_pronoun_objects(self):
        # Aen unx naenu novuriol. / Naenu unx aen gajausisiol. etc.
        for verb in ["novur", "gajausis", "xelvoj"]:
            got = 0
            tries = 0
            while got < 24 and tries < 500:
                tries += 1
                subj = self.rng.choice(PRONOUN_SUBJECTS)
                obj = self.rng.choice(PRONOUN_SUBJECTS)
                if obj == subj:
                    continue
                tense = self.rng.choice(["present", "past", "future"])
                neg = self.rng.random() < 0.15
                v = finite(verb, tense)
                s = f"{subj} unx {obj} " + ("niel " if neg else "") + v
                s = cap(s) + ("?" if self.rng.random() < 0.15 else ".")
                if self.add(s, "pronoun_object", verb=verb, tense=tense):
                    got += 1
        # mratos' + dative pronoun / noun
        for _ in range(30):
            subj = self.rng.choice(PRONOUN_SUBJECTS + HUMAN_SUBJECTS)
            who = self.rng.choice(BARE_PEOPLE)
            tense = self.rng.choice(["present", "past", "future"])
            s = f"{subj} veks {who} {finite('mratos’', tense)}."
            self.add(cap(s), "pronoun_object", verb="mratos’", tense=tense)

    # ------------------------------------------------------------------ build
    def build(self):
        self.add_literary()
        self.gen_transitive()
        self.gen_imperative()
        self.gen_locative()
        self.gen_possession()
        self.gen_nominal()
        self.gen_questions()
        self.gen_conditional()
        self.gen_sul()
        self.gen_numbers()
        self.gen_pronoun_objects()
        return self.records


if __name__ == "__main__":
    b = Builder()
    recs = b.build()
    print("records", len(recs))
    print(Counter(r["section"] for r in recs))
    print("chars", sum(len(r["text"]) for r in recs))
