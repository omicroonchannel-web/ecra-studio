# Обучение ECRA на любом не-унгварском датасете

ECRA не привязана к унгвару: собственный BPE строит алфавит из вашего
текста, поэтому можно обучать модель на русском, английском, коде или
смешанном корпусе. Ниже — путь от произвольного датасета до готовой модели.

```text
ваш датасет → tools/prepare_text_dataset.py → один corpus.txt
            → train_bpe.py → runs/my_model/best.pt
            → python -m ecra generate ...
```

Скрипты не скачивают данные и не отправляют их наружу. Используйте только
датасеты, на которые у вас есть права; текст может содержать персональные
данные, поэтому проверьте его перед публикацией модели.

## 1. Что умеет подготовка датасетов

`tools/prepare_text_dataset.py` читает локальные файлы и превращает их в один
UTF-8 `.txt`, пригодный для `train_bpe.py`.

| Вход | Что делать |
|---|---|
| `.txt`, `.md`, `.rst` | можно передать как есть; скрипт соберёт файлы в один корпус |
| `.jsonl`, `.ndjson` | указать поля через `--text-column` или структуру сообщений |
| `.json` | список записей, `{"data": [...]}` или колоночный JSON |
| `.csv`, `.tsv` | указать `--text-column` / `--text-columns` |
| `.parquet` | работает при установленном `pyarrow` (`pip install pyarrow`) |

Поддерживаются:

- одно или несколько полей, в том числе вложенных: `--text-column meta.text`;
- чаты в JSON: `--messages-column messages` (понимает `role/content`,
  `from/value`, `speaker/text`);
- пары вопрос-ответ: `--question-column question --answer-column answer`;
- несколько файлов и папок: `--input file1.jsonl file2.jsonl`,
  `--input data/raw --recursive --extensions .jsonl .txt`;
- `--dedupe` — удалить точные дубликаты документов;
- `--shuffle --seed 42` — перемешать документы перед 80/10/10-сплитом;
- `--min-chars`, `--max-records`, `--stats-json`.

Полный список: `python tools/prepare_text_dataset.py --help`.

## 2. Быстрый путь для обычного текста

Если у вас уже есть `.txt` в UTF-8, конвертер можно не использовать:

```powershell
python train_bpe.py --input corpus.txt --out runs/my_model
```

Если файлов несколько, соберите их через конвертер:

```powershell
python tools/prepare_text_dataset.py --input data\txts --extensions .txt --out data\corpus.txt
```

`train_bpe.py` сам:
1. обучит BPE на всём тексте;
2. закодирует и проверит обратимость;
3. поделит поток токенов на 80% train / 10% validation / 10% test;
4. нарежет окна `--seq-len`;
5. обучит ECRA с early stopping и сохранит `best.pt`, `tokenizer.json`,
   `metrics.json`.

Изменить долю сплитов можно через `--val-frac` и `--test-frac`, длину окна
через `--seq-len`.

## 3. JSONL с текстовым полем

Например, файл `data/records.jsonl`:

```json
{"id": "1", "title": "Morning", "text": "At dawn the harbor wakes slowly..."}
{"id": "2", "title": "Rain", "text": "Rain tapped on the library windows..."}
```

```powershell
python tools/prepare_text_dataset.py `
  --input data\records.jsonl `
  --text-column text `
  --dedupe --shuffle --seed 42 `
  --out data\corpus.txt --stats-json data\stats.json
```

Если нужны несколько полей:

```powershell
python tools/prepare_text_dataset.py `
  --input data\articles.csv `
  --text-columns title body `
  --out data\corpus.txt
```

Поля объединяются в указанном порядке. Поле может быть вложенным:
`--text-column meta.text`. Если не указывать поле, скрипт попробует
автоматически распознать `text`, `content`, `document`, `article`, `body`,
`story`, пары `question`/`answer` или поля `messages`.

## 4. Чаты и ShareGPT-подобные JSONL

Для записей вида `{"messages": [{"role": "user", "content": "..."}, ...]}`:

```powershell
python tools/prepare_text_dataset.py `
  --input data\chat.jsonl `
  --messages-column messages `
  --out data\chat.txt
```

Каждый диалог превращается в текст вида:

```text
user: Как приготовить овсянку?
assistant: Залейте хлопья молоком и добавьте яблоко.
```

Поддерживаются также ключи `from`/`value` (`human` → `user`, `gpt` →
`assistant`). Это обучение языковой модели на тексте диалогов, а не
инструктивный чат-тюнинг: ECRA учится продолжать последовательность целиком.

## 5. Вопрос-ответ датасеты

```powershell
python tools/prepare_text_dataset.py `
  --input data\qa.jsonl `
  --question-column question --answer-column answer `
  --out data\qa_text.txt
```

Каждая пара станет текстом `Question: ...` / `Answer: ...`. Это обычный
next-token LM на сериализованных парах; специализированный answer-only loss
из QA-пайплайна Ungvar здесь не применяется.

## 6. CSV, TSV, Parquet и Hugging Face

CSV требует явного поля или набора полей:

```powershell
python tools/prepare_text_dataset.py --input data\table.csv --text-columns title body --out data\table.txt
```

Parquet: установите `pyarrow` (`pip install pyarrow`) и укажите поле так же,
как для JSONL:

```powershell
python tools/prepare_text_dataset.py --input data\train.parquet --text-column text --out data\corpus.txt
```

Hugging Face `datasets` — удобно сначала сохранить сплит в JSONL:

```python
from datasets import load_dataset

ds = load_dataset("namespace/dataset-name", split="train")
ds.to_json("data/raw.jsonl", lines=True, force_ascii=False)
```

Затем запустить конвертер на `data/raw.jsonl` с нужным `--text-column` или
`--messages-column`. Если библиотека `datasets` не установлена, используйте
любой локальный экспорт JSONL/CSV/Parquet.

Если в датасете `instruction` / `input` / `output` (Alpaca-подобный формат):

```powershell
python tools/prepare_text_dataset.py --input data\alpaca.jsonl --text-columns instruction input output --out data\alpaca.txt
```

## 7. Маленький проверочный пример из репозитория

В репозитории есть `examples/non_ungvar_demo/sample.jsonl` — 12 коротких
англо-/русскоязычных записей. Быстрый прогон (небольшая модель, чтобы
проверить всю цепочку):

```powershell
python tools/prepare_text_dataset.py `
  --input examples\non_ungvar_demo\sample.jsonl --text-column text `
  --dedupe --shuffle --seed 42 --out data\english_demo.txt

python train_bpe.py --input data\english_demo.txt --out runs\english_demo `
  --d 32 --layers 1 --seq-len 48 --epochs 2 --batch-size 8 `
  --stage1-min-freq 2 --stage2-min-freq 2 --eval-every 0 --patience 5 --seed 42

python -m ecra generate --checkpoint runs\english_demo\best.pt `
  --prompt "The" --max-new-tokens 24 --temperature 0
```

Это smoke test: он проверяет конвертер, BPE, обучение и генерацию. Качество
такой крошечной модели не показательно. Для нормального результата нужен
корпус больше и больше эпох.

## 8. Как выбрать размер модели

| Корпус | Разумный старт |
|---|---|
| < ~200 тыс. символов | demo: `--d 32 --layers 1 --seq-len 64`, для BPE уменьшить `--stage1-min-freq 2 --stage2-min-freq 2` |
| ~0.2–5 млн символов | `--d 64 --layers 2 --seq-len 128`, `--epochs 10–40` |
| ~5–100 млн символов | `--d 128 --layers 3 --seq-len 256`, `--epochs 5–20`, при наличии GPU `--device cuda` |
| > 100 млн символов | `--d 256 --layers 4 --seq-len 512` или больше, следите за скоростью и памятью |

Это отправные точки, а не гарантия. Увеличение `seq-len` обычно замедляет
CPU-обучение; при маленьком корпусе не требуется слишком длинное окно.
BPE по умолчанию требует `min_freq=60/35`; для маленьких корпусов эти
пороги надо уменьшить, иначе merges просто не появятся. Все параметры см. в
`python train_bpe.py --help`.

## 9. Дальше: генерация, оценка и продолжение

Готовый чекпоинт:

```powershell
python -m ecra generate --checkpoint runs\my_model\best.pt `
  --prompt "Начало текста" --max-new-tokens 128 `
  --temperature 0.9 --top-k 40 --top-p 0.95
```

- `metrics.json` содержит итоговые test loss, perplexity, bits/token,
  историю обучения и статистику BPE.
- `python serve_studio.py` (или `ecra-studio` после `pip install -e .`) поддерживает загрузку текста через
  веб-интерфейс и продолжение обучения кнопкой «Продолжить».
- Токенизатор обучается на всём переданном `.txt`, а 80/10/10-сплит идёт по
  потоку токенов. Для строгого сравнения с внешним бенчмарком держите
  отдельный held-out файл, не присоединяйте его к обучающему корпусу и
  оценивайте модель отдельно. `--shuffle` перед конвертацией помогает
  избежать смещённых непрерывных хвостов.
- `--dedupe` удаляет только точные дубликаты; почти одинаковые документы
  нужно чистить до конвертации, иначе возможна утечка между сплитами.

## 10. Типичные проблемы

| Ошибка/симптом | Решение |
|---|---|
| `UnicodeDecodeError` | указать `--encoding`, например `cp1251` для старого русского TXT |
| `Could not find a text field` | указать `--text-columns` / `--messages-column` / `--question-column` + `--answer-column` |
| `Parquet input requires optional pyarrow` | `pip install pyarrow` или экспортировать в JSONL |
| `character ... is not in the BPE initial alphabet` | не использовать готовый унгварский токенизатор; `train_bpe.py` обучает свой BPE на вашем корпусе |
| Мало merges/токенов, пустые окна | уменьшить `--stage1-min-freq`/`--stage2-min-freq` (например до 2) и `--seq-len` |
| Сообщения JSON имеют поля `from`/`value` | это поддерживается в `--messages-column` автоматически |
