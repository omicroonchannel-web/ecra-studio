# Ungvar QA v1 — question-answering dataset for ECRA

Синтетический QA-датасет на унгваре: **692 пары вопрос–ответ**, из них
**64 пары по 23 коротким контекстам** (reading comprehension), остальные —
короткие вопросы и ответы без контекста. Вопросы и ответы порождены
контролируемыми шаблонами грамматики унгвара; истинность ответа задаётся
по построению.

## Файлы

| Файл | Что это |
|---|---|
| `ungvar_qa_v1.jsonl` | основной формат: одна JSON-запись на строку |
| `ungvar_qa_v1.txt` | тот же набор в виде плоского текста для ECRA: `[K]` контекст (если есть), `[Q]` вопрос, `[A]` ответ |
| `preview.md` | по три примера каждого типа |
| `stats.json` | состав, разбиение, проверки |

Генератор и проверки лежат в `ungvar_tools/`:
`build_qa_dataset.py`, `validate_qa_dataset.py`, `check_ungvar.py`.

## Схема JSONL

```json
{
  "id": "qa-0009",
  "kind": "smalltalk",
  "question": "Naenu unx zels vojlitisiol?",
  "answer": "Aen unx loum vojlitisiol.",
  "split": "train"
}
```

У записей `reading_comprehension` есть дополнительное поле `context`.
Технические поля: `id`, `kind`, `split`; для `yes_no_transitive` также
`verb`, `verb_ru`, `tense`, `truth_negative`, `answer_yes`.

Маркеры `[K]`, `[Q]`, `[A]` в `ungvar_qa_v1.txt` — технические разделители,
не часть унгвара. Русских переводов в датасете нет (кроме примеров в `preview.md`).

## Состав

| kind | пар | что проверяет |
|---|---:|---|
| `yes_no_transitive` | 150 | утвердительный/отрицательный вопрос по переходному предложению: `Xie, …` / `Niel, …`; лицо в ответе согласовано (`Naenu → Aen`, `Naenuinozj → Bul`) |
| `wh_object` | 110 | «что …?» — `unx zels` + переходный глагол |
| `wh_subject` | 60 | «кто …?» — `utts` + переходный глагол |
| `where_located` | 80 | «где находится …?» — `lĺa rjers … lumiol` |
| `where_direction` | 50 | «куда идёт …?» — `veks rjers … cutrict-` |
| `where_origin` | 30 | «откуда приходит …?» — `or rjers … ifcut-` |
| `possession_what` | 70 | «что имеет …?» — `unx zels … lumeje-` |
| `quantity` | 60 | «сколько …?» — `unx emas` + число и исчисляемое существительное |
| `reading_comprehension` | 64 | вопрос по контексту из 2–3 предложений (23 контекста) |
| `smalltalk` | 18 | короткие реплики: приветствие, имя, откуда/где, что любишь/ешь/пьёшь/читаешь |

Покрытые формы: настоящее/прошедшее/будущее, `niel`, `veks`, `lĺa`, `or`,
`unx`, `zels`, `utts`, `rjers`, `emas`, `lumeje-`, `sùl` не входит (это
отдельная конструкция и в QA v1 не используется). Вопросы всех типов, кроме
цитат smalltalk, заканчиваются `?`.

Примеры:

```
[Q] Naenu unx zels vojlitisiol?
[A] Aen unx loum vojlitisiol.

[K] Ta curet lĺa tapkret lumiol. Ta curet unx sćipinat luns jablokinozj sindètotasiol. Ta curet unx nintlunslas leminozj lumejeiol.
[Q] Ta curet unx emas leminozj lumejeiol?
[A] Ta curet unx nintlunslas leminozj lumejeiol.
```

## Разбиение

Разбиение детерминированное (seed 20262001), 80/10/10:

    train — 556, validation — 70, test — 66.

Вопросы одного reading-comprehension контекста не разрываются между
сплитами. Контексты распределены: 17 train, 3 validation, 3 test. Для
остальных записей сплит получен хешем вопроса. Это учебное/отладочное
разбиение, а не независимый бенчмарк: шаблоны question/answer очень похожи
между сплитами.

## Проверки

`python ungvar_tools/validate_qa_dataset.py`:

* 692 записи, 692 уникальных вопроса, пустых полей нет;
* 0 незнакомых словоформ (словарь + таблица + ÙLL + Datasetum v3, с учётом
  регулярных форм);
* для всех 150 yes/no ответ согласован с вопросом и `truth_negative`;
* для всех 64 reading-comprehension ответ дословно (без учёта регистра)
  встречается в `context`;
* ни один контекст не разорван между сплитами;
* в плоском тексте: 64×`[K]`, 692×`[Q]`, 692×`[A]`.

## Как использовать

```powershell
# пересобрать и проверить
python ungvar_tools/build_qa_dataset.py
python ungvar_tools/validate_qa_dataset.py

# дообучение ECRA на QA-разметке (BPE обучится на этом файле заново)
python train_bpe.py --input ungvar_qa/ungvar_qa_v1.txt --out runs/ungvar_qa_v1
```

Для evaluation парсите JSONL по `split` и сравнивайте `answer` с ответом
модели; для SFT удобно брать `question` как prompt и `answer` как target.
Если нужен только унгвар без технических маркеров — используйте JSONL.

## Ограничения

* Это синтетические учебные пары, а не факты о реальном мире: ответы
  правильны относительно выбранной в контексте/предложении ситуации.
* Нет перевода всех пар на русский и нет альтернативных формулировок ответа.
* Вопросы шаблонны и покрывают ограниченный набор синтаксических моделей.
* В `yes_no_transitive` отрицательный факт задан отрицательным предложением;
  ответ на отрицательный вопрос начинается с `Niel` по образцу употребления
  `Xie`/`Niel` в корпусе.
