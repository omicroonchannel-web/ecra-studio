# Ungvar QA v2 — новый QA-датасет на 500 КиБ

**Ungvar QA v2** — новый синтетический question-answering датасет на унгваре,
собранный с нуля новым генератором (seed `20265466`). В него **не входит** ни
один вопрос или контекст из `ungvar_qa_v1`: пересечение по тексту вопроса — 0,
по контексту — 0 (проверено).

| Файл | Размер | Что это |
|---|---:|---|
| `ungvar_qa_v2.txt` | **512 000 байт = 500 КиБ** | основной плоский корпус для ECRA: 5 833 пары `[Q]`/`[A]`, 24 контекста `[K]` |
| `ungvar_qa_v2.jsonl` | 1 373 248 байт | те же 5 833 записи с `id`, `kind`, `split` и метаданными |
| `preview.md` | — | примеры по каждому типу |
| `stats.json` | — | состав, размеры, проверки |

Генератор: `ungvar_tools/build_qa_v2_500kb.py`.
Валидатор: `ungvar_tools/validate_qa_v2_500kb.py`.

## Состав

| kind | пар | пример/назначение |
|---|---:|---|
| `yes_no_transitive` | 2484 | `Ta estin unx biv morosiol?` → `Xie, ta estin unx biv morosiol.`; отрицательный факт: `Niel, … niel …` |
| `wh_object` | 1295 | `Ta barata unx zels gajausisiol?` → `Ta barata unx mmen gajausisiol.` |
| `time_when` | 598 | **новый тип v2**: `Guj ta fars’arinozj unx jablok totasiolkip?` → `Erwhovenlos, ta fars’arinozj unx jablok totasiolkip.` |
| `wh_subject` | 597 | `Utts unx bunt leminozj totasiolkip?` → `Ta narat unx bunt leminozj totasiolkip.` |
| `quantity` | 543 | `Ta fars’ar unx emas jablokinozj lumejeiolkip?` → `… gesas …` |
| `where_located` | 96 | в v2 добавлен порядок «подлежащее первым»: `Ta vargar lĺa rjers lumiol?` → `Ta vargar lĺa zajre lumiol.` |
| `where_origin` | 74 | `Ta italjer or rjers ifcutiolkip?` → `Ta italjer or tapkretadis ifcutiolkip.` |
| `reading_comprehension` | 72 | 24 новых контекста по 3 вопроса |
| `where_direction` | 57 | `An veks rjers cutrictiolloal?` → `An veks tapkretadis cutrictiolloal.` |
| `smalltalk_v2` | 10 | новые короткие реплики |
| `possession_what` | 7 | `Ger unx zels lumejeiol?` → `Ger unx tarmar lumejeiol.` |

Итог: **5 833 пары**, **24 контекста**, размер — 512 000 байт (переводы строк
и маркеры `[K]/[Q]/[A]` включены; лишних пробелов и искусственного добивания
размера нет). Последняя строка файла — обычный перевод строки.

Покрытие грамматики: SOV; `ta`, `unx`, `veks`, `lĺa`, `or`, `ću`; `zels`,
`utts`, `rjers`, `guj`, `emas`; `niel`; настоящее/прошедшее/будущее
(`-iol`, `-iolloal`, `-iolkip`); согласование лица в ответе (`Naenu → Aen`,
`Naenuinozj → Bul`). Новый тип `time_when` использует `Guj …?` и ответы с
`Yniz` (прошедшее), `Lomlosis` (настоящее), `Erwhovenlos` (будущее).

## Формат

`ungvar_qa_v2.txt`:

```
[K] <контекст, только у reading_comprehension>
[Q] <вопрос>
[A] <ответ>

```

`ungvar_qa_v2.jsonl` — одна JSON-запись на строку:

```json
{"kind": "time_when", "question": "Guj ta fars’arinozj unx jablok totasiolkip?",
 "answer": "Erwhovenlos, ta fars’arinozj unx jablok totasiolkip.",
 "verb": "totas", "tense": "future", "id": "qa2-00002", "split": "train"}
```

У `reading_comprehension` есть `context`; у `yes_no_transitive` — `truth_negative`
и `answer_yes`.

## Сплиты

* train — 4664, validation — 587, test — 582;
* контексты: 20 / 2 / 2; вопросы одного контекста не разрываются между сплитами;
* сплит записи — MD5 от текста вопроса (для контекстных — от контекста).

## Проверки

`python ungvar_tools/validate_qa_v2_500kb.py`:

* `ungvar_qa_v2.txt` — ровно **512 000** байт, UTF-8;
* 5833 записи, 5833 уникальных вопроса, 0 дублей;
* **0** общих вопросов с QA v1 и **0** общих контекстов;
* 0 неизвестных словоформ по словарю, таблице, ÙLL и Datasetum v3;
* все yes/no-ответы согласованы с вопросом и `truth_negative`;
* все ответы reading_comprehension входят в свой `context`;
* 72 `[K]`, 5833 `[Q]`, 5833 `[A]`; маркеры сходятся.

## Использование

```powershell
# пересобрать и проверить (генерация детерминирована)
python ungvar_tools/build_qa_v2_500kb.py
python ungvar_tools/validate_qa_v2_500kb.py

# обучение ECRA на плоском QA-корпусе
python train_bpe.py --input ungvar_qa_v2/ungvar_qa_v2.txt --out runs/ungvar_qa_v2
```

Для SFT/eval удобнее JSONL: `question` — prompt, `answer` — target, `split` —
разбиение. `[K]/[Q]/[A]` — технические маркеры, не часть языка.

## Ограничения

* Это шаблонно-синтетический учебный корпус, а не факты о реальном мире;
  истинность определена конструкцией.
* Распределение типов неравномерное: доминируют `yes_no_transitive`,
  `wh_object` и `time_when`; `possession_what`/`where_direction` малы, потому
  что многие соответствующие вопросы уже были в v1 и исключены.
* Встречаются семантически неожиданные, но грамматически правильные сочетания
  (например, «принц будет в воде»); это артефакт синтетической генерации.
* Русских переводов нет; в `preview.md` только примеры.
