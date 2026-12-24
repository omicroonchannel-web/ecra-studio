# -*- coding: utf-8 -*-
"""Assemble the final synthetic dataset files for ECRA."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REF = ROOT / "ungvar_reference"
OUT = ROOT / "ungvar_synthetic"
sys.path.insert(0, str(HERE))

from synthetic_data import Builder, SEED, finite, plural  # noqa: E402
from check_ungvar import TOKEN_RE, classify  # noqa: E402
from literary_texts import LITERARY_TEXTS  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
RECORDS_PATH = OUT / "datasetum_synthetic_v1.jsonl"
CORPUS_PATH = OUT / "datasetum_synthetic_v1.txt"
COMBINED_PATH = OUT / "datasetum_v4_mixed.txt"
STATS_PATH = OUT / "stats.json"
PREVIEW_PATH = OUT / "preview.md"
README_PATH = OUT / "README.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_sentences(text: str) -> int:
    # Rough count: a sentence ends with ., ?, ! or … and is followed by
    # whitespace/end.  Dialogue dashes are internal to a sentence.
    return len(re.findall(r"[.!?…](?=\s|$)", text))


def load_bpe():
    spec = importlib.util.spec_from_file_location("ecra_bpe_standalone", ROOT / "ecra" / "bpe.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.BPETokenizer.from_dict(json.loads((ROOT / "saved_models/RetirBas-1.6/tokenizer.json").read_text(encoding="utf-8")))


def main():
    b = Builder()
    records = b.build()

    # JSONL keeps generation order, record identifiers, section and tags.
    with open(RECORDS_PATH, "w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # The train/val/test split in ECRA is contiguous over the token stream.
    # Shuffle whole records so every 10% slice contains a mix of all genres.
    rng = random.Random(SEED + 101)
    shuffled = list(records)
    rng.shuffle(shuffled)
    corpus_text = "\n\n".join(r["text"].strip("\n") for r in shuffled) + "\n"
    with open(CORPUS_PATH, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(corpus_text)

    # Optional mixed corpus: Datasetum v3 works + synthetic records, shuffled.
    old_raw = (REF / "datasetum_v3_decoded.txt").read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    old_units = [u.strip() for u in re.split(r"(?m)^\s*—{2,}\s*$", old_raw) if u.strip()]
    mixed_units = [("old", u) for u in old_units] + [("syn", r["text"]) for r in records]
    rng2 = random.Random(SEED + 202)
    rng2.shuffle(mixed_units)
    mixed_text = "\n\n".join(u for _, u in mixed_units) + "\n"
    with open(COMBINED_PATH, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(mixed_text)

    # ----------------------------- statistics & validation
    chars = sorted(set(corpus_text))
    old_chars = set(old_raw)
    chars_new = "".join(chars_ for chars_ in chars if chars_ not in old_chars)

    toks = TOKEN_RE.findall(corpus_text)
    words_low = [w.lower() for w in toks]
    unknown = {}
    for w in toks:
        if classify(w) == "UNKNOWN":
            unknown[w] = unknown.get(w, 0) + 1

    norm_texts = [re.sub(r"\s+", " ", r["text"]).strip() for r in records]
    dup_records = len(norm_texts) - len(set(norm_texts))
    sections = Counter(r["section"] for r in records)
    # metadata counters
    tenses = Counter(r.get("tense") for r in records if r.get("tense"))
    verbs = Counter(r.get("verb") for r in records if r.get("verb"))
    moods = Counter("imperative" if "imperative" in r["section"] else r.get("mood", "indicative") for r in records)
    word_counts = Counter(words_low)
    case_marker_counts = {m: word_counts.get(m, 0) for m in
                          ["ta", "unx", "veks", "lĺa", "or", "no", "ću", "sùl", "niel", "luns"]}
    pronoun_counts = {p: word_counts.get(p, 0) for p in
                      ["aen", "naenu", "ger", "an", "bede", "bul", "naenuinozj",
                       "geraldo", "ando", "bededo", "utts", "zels", "rjers", "guj"]}

    # word bigrams overlap with the reference corpus
    def ngrams(words, n):
        return set(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    old_words = [w.lower() for w in TOKEN_RE.findall(old_raw)]
    overlap = {}
    for n in (4, 5, 6, 8):
        a = ngrams(words_low, n)
        bb = ngrams(old_words, n)
        overlap[str(n)] = {"unique": len(a & bb), "share_of_new_ngrams": round(len(a & bb) / max(1, len(a)), 5)}

    bpe = load_bpe()
    ids = bpe.encode(corpus_text)
    roundtrip = bpe.decode(ids) == corpus_text
    old_ids_len = len(bpe.encode(old_raw))
    # data split summary using ECRA's 80/10/10 token blocks
    n = len(ids)
    n_train, n_val = int(n * 0.8), int(n * 0.1)
    n_test = n - n_train - n_val

    stats = {
        "version": "datasetum_synthetic_v1",
        "generated_on": "2026-12-24",
        "seed": SEED,
        "base_reference": "Datasetum v3 (datasetum_v3_decoded.txt, 64 713 chars)",
        "records_total": len(records),
        "synthetic_records": sum(1 for r in records if r.get("kind") != "curated_original"),
        "curated_original_texts": len(LITERARY_TEXTS),
        "characters": len(corpus_text),
        "characters_without_trailing_newline": len(corpus_text.rstrip("\n")),
        "word_tokens": len(toks),
        "unique_word_types_lower": len(set(words_low)),
        "sections": dict(sections),
        "tenses": dict(tenses),
        "moods": dict(moods),
        "verbs_named": len(verbs),
        "case_marker_counts": case_marker_counts,
        "pronoun_counts": pronoun_counts,
        "characters_not_in_datasetum_v3": chars_new,
        "unknown_word_types": unknown,
        "duplicate_records": dup_records,
        "source_word_ngram_overlap": overlap,
        "bpe_old_tokenizer": {
            "vocab_size": len(bpe.vocab),
            "tokens": len(ids),
            "roundtrip_ok": roundtrip,
            "chars_per_token": round(len(corpus_text) / len(ids), 4),
        },
        "bpe_split_80_10_10_tokens": {"train": n_train, "val": n_val, "test": n_test},
        "old_datasetum_v3_tokens": old_ids_len,
        "files": {
            "corpus": CORPUS_PATH.name,
            "records": RECORDS_PATH.name,
            "combined": COMBINED_PATH.name,
            "preview": PREVIEW_PATH.name,
        },
        "sha256": {
            CORPUS_PATH.name: sha256(CORPUS_PATH),
            RECORDS_PATH.name: sha256(RECORDS_PATH),
            COMBINED_PATH.name: sha256(COMBINED_PATH),
        },
        "combined": {
            "characters": len(mixed_text),
            "old_works": len(old_units),
            "synthetic_records": len(records),
        },
    }
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ----------------------------- preview
    by = defaultdict(list)
    for r in records:
        by[r["section"]].append(r)
    sample_rng = random.Random(42)
    lines = []
    lines.append("# Ungvar Synthetic v1 — превью\n")
    lines.append(f"Записей: **{len(records)}** · символов: **{len(corpus_text):,}** · слов: **{len(toks):,}**\n")
    lines.append("Образцы по разделам (детерминированная выборка):\n")
    for sec in ["literary", "transitive", "ditransitive", "imperative", "locative",
                "possession", "nominal", "question", "conditional", "sul_infinitive",
                "numbers", "pronoun_object"]:
        if sec not in by:
            continue
        lines.append(f"\n## {sec} ({len(by[sec])})\n")
        for r in sample_rng.sample(by[sec], min(4, len(by[sec]))):
            txt = r["text"].replace("\n", " ").strip()
            if len(txt) > 500:
                txt = txt[:500].rstrip() + "…"
            lines.append(f"- `{r['id']}` {txt}")
    lines.append("\n## Авторские тексты\n")
    for t in LITERARY_TEXTS:
        lines.append(f"- **{t['title']}** — {t['ru_title']} (`{t['genre']}`)")
    PREVIEW_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ----------------------------- README
    readme = f"""# Ungvar Synthetic v1 — синтетический корпус для ECRA

Датасет создан 2026-12-24 по материалам:

* `ungvar_reference/slovar_ungvar.txt` — словарь Ùngwhar Voj;
* `ungvar_reference/ungvar_table.csv` — таблица «Язык Унгвар» (грамматика,
  числительные, примеры);
* `ungvar_reference/ull.txt` — «Унгварские произведения» (ÙLL);
* `ungvar_reference/datasetum_v3_decoded.txt` — Datasetum v3, декодированный
  из `saved_models/RetirBas-1.6/tokenized_ids.json` (совпадает с исходным
  `Datasetum (1).txt` по SHA-256).

## Файлы

| Файл | Что это |
|---|---|
| `datasetum_synthetic_v1.txt` | основной готовый корпус для ECRA: {len(corpus_text):,} символов, UTF-8, без BOM, записи перемешаны (см. ниже) |
| `datasetum_synthetic_v1.jsonl` | {len(records)} записей с `id`, `section`, `text` и метаданными; у 8 авторских текстов есть русский перевод |
| `datasetum_v4_mixed.txt` | *необязательный* вариант: Datasetum v3 (115 произведений) + synthetic v1, перемешано целыми произведениями/записями; {len(mixed_text):,} символов |
| `stats.json` | статистика, проверки, хеши |
| `preview.md` | образцы по разделам |

## Состав

* **8 авторских оригинальных текстов** (`literary`): диалог на рынке, басня
  «Akesćet luns Tnyba», предание «Lomvo lĺa Ĩwa», стихотворение «Xa luns Ret»,
  письмо другу, диалог учителя и ученика, городская заметка, свод «ARIKAD NO ONĆITA».
* **Шаблонно-грамматические данные** (около {len(records)-len(LITERARY_TEXTS)} записей):
  * `transitive` — переходные предложения (16 глаголов: `vojlitis`, `notalitis`,
    `novur`, `gajausis`, `novèbas`, `jemos`, `moros`, `totas`, `tatu`, `brajun`,
    `orcet`, `litoj`, `xeruse`, `ylym`, `xelvoj`, `gajatotas`);
  * `ditransitive` — `sataqu` с дативом `veks` и аккузативом `unx`;
  * `imperative` / `imperative_negative` — `ću … -iijkip`, `Niel … -iijkip`;
  * `locative` — `lĺa` (место), `veks` (направление), `or` (источник);
  * `possession` — `unx … lumeje-`;
  * `nominal` — именные предложения с тире;
  * `question` — общие вопросы и вопросы с `zels`, `utts`, `rjers`, `guj`, `ĝo`;
  * `conditional` — `Hatan … -nion`;
  * `sul_infinitive` — `sùl` + инфинитив + `gajatotas` / `ferstas`;
  * `numbers` — числительные {", ".join(["las","bunt","nint","nintlunslas","messe","lurnu","lurnulunslas","giapso","dys","vorx","qarat","unus","apsar","opesia","gesas","ineds","ljexy"])} с исчисляемыми существительными;
  * `pronoun_object` — личные местоимения в роли дополнения и `veks … mratos’`.

## Грамматика, которую покрывает генератор

* SOV: `ta SUBJ … unx OBJ … veks RECIPIENT … V`.
* Падежные ганглы: `ta`, `unx`, `veks`, `lĺa`, `or`, `no` (в рукописных текстах),
  `ću`, `sùl`.
* Порядок аффиксов глагола: корень + наклонение (`iol`, `nion`, `iij`) + время
  (`loal`, `mojr`, `hiew`, `kip`; настоящее — нулевой суффикс).
* Множественное число `-inozj` и исключения `loum → leminozj`, `mamok → mameti`.
* Притяжательные `zyl-` + местоимение (`zylaen`, `zylnaenu`, `zylger`, `zylan`,
  `zylbul`, `zylbededo`).
* Отрицание `niel` перед финитным глаголом; вопросы оформляются знаком `?`
  и/или словами `zels`, `utts`, `rjers`, `guj`, `ĝo`.

## Почему записи перемешаны

ECRA (`ecra/training.py`, `split_contiguous`) режет поток токенов на
непрерывные блоки 80/10/10. Если сгруппировать данные по разделам, val/test
получатся нерепрезентативными. Поэтому основной `datasetum_synthetic_v1.txt`
состоит из тех же {len(records)} записей, но в детерминированно перемешанном
порядке (seed {SEED + 101}). JSONL сохраняет исходный порядок и разделы.

## Проверки

* орфография: **{sum(unknown.values())} неизвестных словоформ** по словарю
  из словаря, таблицы, ÙLL и Datasetum v3 (с учётом регулярных форм множественного
  числа и финитных глаголов);
* дубликатов записей: **{dup_records}**;
* символов вне алфавита Datasetum v3: **{len(chars_new)}**;
* BPE RetirBas 1.6 кодирует новый корпус без ошибок: {len(ids):,} токенов,
  обратимость `decode(encode(text)) == text`: **{roundtrip}**;
* токенов в старом Datasetum v3 — {old_ids_len:,}; при 80/10/10 из
  synthetic v1 выходит ≈ {n_train:,} / {n_val:,} / {n_test:,} токенов.

Подробности и перекрытие n-грамм с исходным корпусом — в `stats.json`.

## Как использовать в ECRA

```powershell
# только синтетика (BPE обучится заново на этом файле)
python train_bpe.py --input ungvar_synthetic/datasetum_synthetic_v1.txt --out runs/ungvar_synth_v1

# либо расширенный корпус v3 + synthetic v1
python train_bpe.py --input ungvar_synthetic/datasetum_v4_mixed.txt --out runs/ungvar_v4
```

Или загрузить `datasetum_synthetic_v1.txt` в ECRA Studio как `.txt`.

## Ограничения

* Шаблонные блоки — это учебные предложения, а не связные литературные
  произведения; главная ценность — вариативность лексики, морфологии и падежных
  моделей. 8 авторских текстов дают связную речь и диалоги.
* Источники содержат варианты написания и опечатки; генератор нормализован
  к формам словаря/таблицы, апострофы в корпусе — типографские `’` (как в
  словаре для `fars’ar`, `mratos’`, `s’i`, `bors’`).
* Это не переводческий корпус: русских переводов для шаблонных предложений нет
  (они понятны из соответствующих разделов и словаря). В JSONL переведены только
  8 авторских текстов.
"""
    README_PATH.write_text(readme, encoding="utf-8")

    # console report
    print("WROTE", CORPUS_PATH, len(corpus_text), "chars")
    print("WROTE", RECORDS_PATH, len(records), "records")
    print("WROTE", COMBINED_PATH, len(mixed_text), "chars")
    print("unknown", sum(unknown.values()), "dups", dup_records, "chars_new", repr(chars_new))
    print("tokens", len(ids), "roundtrip", roundtrip, "train/val/test", n_train, n_val, n_test)
    print("sections", dict(sections))


if __name__ == "__main__":
    main()
