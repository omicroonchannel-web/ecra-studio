# Ungvar QA v4 simple — 128 КиБ простых частых QA

Небольшой разговорный QA-датасет на унгваре: **простые частые вопросы,
приветствия, вежливые формулы и короткие ответы**. Без контекстов и без
сложных рассуждений — каждая пара самодостаточна.

Основной файл [ungvar_qa_v4_simple.txt](<ungvar_qa_v4_simple.txt>) —
**ровно 131 072 байт = 128 КиБ**.

| Файл | Размер | Что это |
|---|---:|---|
| `ungvar_qa_v4_simple.txt` | **131 072 байт** | плоский корпус для ECRA: `[Q]` / `[A]`, без контекста |
| `ungvar_qa_v4_simple.jsonl` | 375 877 байт | 1686 записей с `id`, `kind`, `question`, `answer`, `split` и метаданными |
| `preview.md` | — | примеры по всем типам |
| `stats.json` | — | состав, размеры, проверки |

Генератор: `ungvar_tools/build_qa_v4_simple_128kb.py`.
Валидатор: `ungvar_tools/validate_qa_v4_simple_128kb.py`.

## Состав

**Всего 1686 пар.** 81 запись — курируемые разговорные формулы, 1605 —
простые однотипные вопросы.

### Курируемые частые фразы (81)

| kind | пар | примеры |
|---|---:|---|
| `greeting` | 16 | `Lotatuna!` → `Lotatuna!`; `Lotatuna, zylaen ofu!` → `Lotatuna! Buffs lumiol?`; `Ta lomino unx naenu tatuiolhiew.` → `Tanam, tanam!` |
| `how_are_you` | 16 | `Buffs lumiol?` → `Xelosnj lumiol, tanam.`; `Buffs lumiol, zylaen amos?`; `Naenu unx bafalj lumejeiol?` → `Xie, aen unx bafalj lumejeiol.` |
| `courtesy` | 10 | `Tanam!` → `Naenu - xozes.`; `Ćunol!` → `Ćunol!`; `Ću naenu ju ta nol noliijhiew.` → `Tanam! Ćunol!` |
| `intro` | 13 | `Naenu - utts?` → `Aen - Xaći.`; `Naenu or rjers ifcutiolloal?` → `Aen or Zena ifcutiolloal.`; `Naenu unx emas rotinozj lumejeiol?` → `Aen unx ljexy luns bunt rotinozj lumejeiol.` |
| `preference` | 26 | `Naenu unx zels jemosiol?` → `Aen unx sćipinat jemosiol.`; `Naenu unx zels sùl kùl gajatotasiol?` → `Aen unx loum sùl vojlitis gajatotasiol.` |

### Сгенерированные простые вопросы (1605)

| kind | пар | что это |
|---|---:|---|
| `simple_yesno_you` | 232 | `Naenu unx …?` → `Xie, aen unx …` / `Niel, aen unx … niel …` (наст. вр.) |
| `simple_yesno_you_past` | 231 | то же в прошедшем |
| `simple_yesno_you_future` | 225 | то же в будущем |
| `simple_yesno_youpl` | 226 | `Naenuinozj unx …?` → `Bul …` (наст. вр.) |
| `simple_yesno_youpl_past` | 215 | мн. ч., прошедшее |
| `simple_yesno_youpl_future` | 222 | мн. ч., будущее |
| `simple_wh_object` | 84 | `Naenu unx zels …?` → `Aen unx <объект> …` |
| `simple_when` | 26 | `Guj naenu unx …?` → `Yniz / Lomlosis / Erwhovenlos, …` |
| `simple_poss_yesno` | 75 | `Naenu unx … lumejeiol?` → `Xie, aen …` / `Niel, aen … niel …` |
| `simple_where_yesno` | 51 | `Naenu lĺa <место> lumiol?` → `Xie, aen lĺa …` / `Niel, …` |
| `simple_quantity` | 14 | `Naenu unx emas … lumejeiol?` → `Aen unx <число> …` |
| `simple_wh_where` | 4 | `Naenu lĺa rjers lumiol?` → `Aen lĺa whnoh lumiol.` и варианты |

Баланс yes/no: **740 `Xie`** и **737 `Niel`**.

## Формат

`ungvar_qa_v4_simple.txt`:

```
[Q] Buffs lumiol?
[A] Xelosnj lumiol, tanam.

[Q] Naenu unx loum vojlitisiol?
[A] Xie, aen unx loum vojlitisiol.
```

`ungvar_qa_v4_simple.jsonl` — одна JSON-запись на строку. Поля:
`id`, `kind`, `question`, `answer`, `split`; у сгенерированных yes/no —
`truth_positive`, `verb`, `tense`; у курируемых записей — `origin: "curated"`.

`question` — реплика-стимул: у 1663 записей это вопрос со знаком `?`,
у 23 курируемых приветствий/благодарностей — фраза без `?` (например,
`Lotatuna!`, `Tanam!`). Ответ всегда заканчивается `.`, `!` или `?`.

## Сплиты

* train — 1346, validation — 184, test — 156;
* split = первые 8 hex MD5 от `question` по модулю 100: <80 train, 80–89
  validation, 90–99 test.

## Проверки

`python ungvar_tools/validate_qa_v4_simple_128kb.py`:

* `ungvar_qa_v4_simple.txt` — ровно **131 072** байта;
* 1686 записей, 1686 уникальных вопросов, 0 дублей;
* 0 неизвестных словоформ по словарю/таблице/ÙLL/Datasetum v3;
* 1686 `[Q]` и 1686 `[A]`, текст совпадает с рендером JSONL;
* у всех yes/no-записей `truth_positive=True` → ответ начинается с `Xie, `,
  `False` → с `Niel, ` и содержит `niel`;
* 81 курируемая запись присутствует целиком;
* 740 `Xie` / 737 `Niel`.

Пересечение с предыдущими QA-датасетами (по тексту вопроса):
с QA v1 — 25, с QA v2 — 142, с QA v3 detailed — 0. Это нормально: в v4
намеренно собраны частые базовые вопросы и формулы, часть которых уже
встречалась в v1/v2. v4 можно использовать отдельно или как дополнение.

## Использование

```powershell
# пересобрать и проверить
python ungvar_tools/build_qa_v4_simple_128kb.py
python ungvar_tools/validate_qa_v4_simple_128kb.py

# обучение ECRA на простом разговорном QA
python train_bpe.py --input ungvar_qa_v4_simple/ungvar_qa_v4_simple.txt --out runs/ungvar_qa_v4_simple
```

Для SFT/eval используйте JSONL. Маркеры `[Q]` и `[A]` технические, не
часть языка. Русских переводов нет.

## Ограничения

* Это учебные простые пары, а не универсальный чат-бот датасет.
* Generated-вопросы комбинаторные: часть сочетаний (например, «Ты ешь
  камень?» / «Ты создаёшь книгу?») семантически странная, хотя грамматически
  корректна.
* В yes/no-примерах с прошедшим/будущим временем утверждение задано
  конструированием; мир синтетический.
* Курируемые фразы взяты из словаря/таблицы/корпуса; часть из них может
  иметь варианты написания в разных источниках.
