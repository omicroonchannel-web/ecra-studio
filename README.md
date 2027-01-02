# ECRA — Extreme Conv-RNN Architecture

**GitHub-репозиторий:** <https://github.com/omicroonchannel-web/ecra-studio>

Компактная авторегрессивная языковая модель для обучения с нуля на небольших корпусах.
Реализация спецификации: многошкальные причинные depthwise-свёртки + обучаемый softmax-гейт + GRU, два residual-соединения на блок, pre-norm LayerNorm и weight tying головы с эмбеддингом.

В комплекте: модель, подготовка данных, обучение с warmup + cosine LR и early stopping, генерация, потоковый forward, CLI, собственный BPE, HTML-интерфейс ECRA Studio, движок запуска **Yttrium** с выбором модели, токенизаторы byte/char и тесты.

## Состав

| Файл | Назначение |
|---|---|
| `ecra/model.py` | `ECRA`, `ECRABlock`, `CausalDWConv1d`, `ECRAConfig`, `ECRAState`, `expected_parameter_count` |
| `ecra/variants.py` | варианты: `RMSNorm`, `ECRA_MTP_RMSNorm` (RMSNorm + MTP), `ECRA_MTP_RMSNormLayerScale` (обучаемые conv/GRU residual scales; опционально SwiGLU) |
| `ecra/data.py` | `split_contiguous`, `make_windows`, `pad_batch` |
| `ecra/losses.py` | `sequence_loss` — next-token cross-entropy с маскированием padding |
| `ecra/training.py` | `TrainConfig`, `train_ecra`, `evaluate`, `learning_rate_at_step`, загрузка checkpoint |
| `ecra/generate.py` | `sample`, `generate` (sliding window) |
| `ecra/tokenizers.py` | `ByteTokenizer` (V=256), `CharTokenizer` |
| `ecra/bpe.py` | собственный BPE: `BPETokenizer`, `BPEStage`, `DEFAULT_BPE_STAGES` (только stdlib) |
| `ecra/bpe_pipeline.py`, `train_bpe.py` | отдельная программа: любой `.txt` → BPE → id → обучение ECRA |
| `guides/TRAIN_ON_ANY_DATASET.md` | пошаговое руководство: любой не-унгварский датасет (TXT/JSONL/JSON/CSV/Parquet/чаты) → ECRA |
| `tools/prepare_text_dataset.py` | конвертер произвольных датасетов в один UTF-8 `.txt` (только stdlib; Parquet — опционально) |
| `examples/non_ungvar_demo/` | мини-примеры JSONL, чатов и CSV для быстрого smoke-прогона |
| `ecra/studio.py`, `serve_studio.py` | локальный веб-сервер ECRA Studio: загрузка txt, live-прогресс, отмена, принудительное продолжение из best.pt, скачивание, генерация |
| `studio.html` | страница ECRA Studio — самодостаточные HTML/CSS/JS без CDN и внешних ресурсов |
| `ecra/yttrium.py`, `yttrium.py` | **Yttrium** — отдельный inference-движок: выбор single-модели или seed-ансамбля, CLI и API |
| `ecra/yttrium_web.py`, `yttrium.html` | локальный веб-интерфейс Yttrium с выпадающим выбором модели и параметров генерации |
| `ecra/cli.py`, `ecra/__main__.py` | `python -m ecra train` / `python -m ecra generate` |
| `tests/` | 76 unittest-тестов, включая Pre3Bench, HighE extreme-conv, Progressive Graft 2.5+3.9, Spectral Graft 3.9→2.5, RetirBas Fusion router, length-bucketed QA-батчинг, конвертер произвольных датасетов, end-to-end прогоны CLI, BPE-программы, HTTP API Studio, Yttrium, загрузку вариантов, QA-маску/метрики, QA API и выравнивание горизонтов MTP |

## Установка

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

`pip install -e .` устанавливает сам пакет и зависимость `torch>=2.2`. Для CPU-версии torch удобнее сначала поставить wheel с CPU-индекса (команда выше), как в этом окружении.

## Быстрый старт: CLI

```powershell
python -m ecra train --input corpus.txt --out runs/demo --tokenizer byte

python -m ecra generate --checkpoint runs/demo/best.pt `
    --prompt "Начало текста" --max-new-tokens 128 `
    --temperature 0.9 --top-k 40 --top-p 0.95
```

`train`:

* читает UTF-8-текст и кодирует его (`--tokenizer byte` — 256 байт, `--tokenizer char` — словарь символов корпуса);
* делит **последовательность токенов** на непрерывные блоки 80% / 10% / 10% (`--val-frac`, `--test-frac`), затем нарезает окна `--seq-len` отдельно внутри каждого блока;
* обучает модель с дефолтами спецификации (`--d 64 --layers 2 --dropout 0.15 --seq-len 128 --kernels 3 5 9 --dilations 1 2 4 --pw-hidden-mult 2`, AdamW `lr=3e-4`, `weight_decay=0.01`, `betas=(0.9, 0.95)`, `grad_clip=1.0`, `warmup_steps=100`, `label_smoothing=0`, `batch_size=32`, `epochs=200`);
* сохраняет лучший по val loss `best.pt`, историю и итоговые метрики в `metrics.json`, печатает test loss / perplexity / bits per token (для byte-токенизатора также bits per byte);
* `--eval-every N` — дополнительная валидация каждые N шагов оптимизатора (по умолчанию 100); валидация в конце каждой эпохи выполняется всегда; `--eval-every 0` отключает промежуточную;
* `--patience` считается в **событиях валидации** без улучшения (по умолчанию 15), `--min-delta 1e-4` — минимальное улучшение val loss;
* `--seed` фиксирует инициализацию, порядок батчей и dropout; `--stride` задаёт шаг нарезки train-окон (по умолчанию `seq_len`, без перекрытия); `--device cpu|cuda`.

`generate` загружает `best.pt` (вместе с описанием токенизатора), использует только последние `seq_len` токенов на каждом шаге, поддерживает `temperature=0` (greedy), `--top-k 0` (отключить top-k), top-p и `--repetition-penalty` (по умолчанию `1.0` — выключен). Список всех параметров: `python -m ecra train --help`, `python -m ecra generate --help`.

## Собственный BPE и программа «txt → токенизация → обучение»

Реализация BPE — в `ecra/bpe.py` (только стандартная библиотека), отдельная программа — `train_bpe.py` (модуль `ecra.bpe_pipeline`). После `pip install -e .` доступна также команда `ecra-train-bpe`.

### Алгоритм

1. **Старт с char-level:** начальный словарь — отсортированные уникальные символы корпуса. Спецтокенов нет; нумерация id детерминирована. Текст перед обучением и кодированием бьётся на чанки `\S+|\s+` (серии непробельных/пробельных символов); слияния никогда не пересекают границу чанка, порядок и пробелы сохраняются.
2. **Проход 1:** `min_freq=60`, `min_len=2`. Пара соседних токенов — кандидат, если её взвешенная частота `>= min_freq` и длина строки нового merged-токена `>= min_len`. Внутри прохода выбирается самая частая допустимая пара (при равенстве — лексикографически меньший merged-токен), слияние применяется ко всем вхождениям пары, и так до отсутствия кандидатов.
3. **Проход 2:** `min_freq=35`, `min_len=3` — продолжает с уже полученных токенов; снова до отсутствия допустимых пар.

Частота пары считается по уникальным чанкам с весом, равным числу вхождений чанка в корпус. Пороги включительные (`>=`). `min_len` относится именно к длине **нового** токена: например, при `min_len=3` слияние двух символов в биграмму не создаётся, но токен длиной 2 можно слить с символом и получить токен длиной 3+.

`encode(text)` применяет выученные правила по порядку, `decode(ids)` конкатенирует строки токенов, поэтому `decode(encode(text)) == text`. Для символа, которого не было в обучающем тексте, `encode` выбрасывает `ValueError` — токенизатор обучается на всём переданном файле, поэтому его собственный текст кодируется без потерь. Результаты BPE полностью сериализуются в JSON (`tokenizer.to_dict()` ↔ `BPETokenizer.from_dict(...)`, а также `tokenizer_from_dict`).

```python
from ecra import BPEStage, BPETokenizer, DEFAULT_BPE_STAGES

assert DEFAULT_BPE_STAGES == (BPEStage(60, 2), BPEStage(35, 3))
tokenizer = BPETokenizer.train(text)              # char-level → (60, 2) → (35, 3)
ids = tokenizer.encode(text)
assert tokenizer.decode(ids) == text
vocab = tokenizer.to_dict()["vocab"]              # initial chars + merged tokens
stats = tokenizer.stage_stats                     # merges / added_tokens / vocab_before/after
```

### Запуск отдельной программы

```powershell
python train_bpe.py --input corpus.txt --out runs/bpe

# то же самое через модуль; после pip install -e . работает и команда ecra-train-bpe
python -m ecra.bpe_pipeline --input corpus.txt --out runs/bpe

python -m ecra generate --checkpoint runs/bpe/best.pt `
    --prompt "Начало текста" --max-new-tokens 128
```

Программа:

1. читает `--input` (UTF-8, можно переопределить `--encoding`);
2. обучает BPE на всём тексте с расписанием по умолчанию `stage1: min_freq=60, min_len=2`, затем `stage2: min_freq=35, min_len=3` (пороги можно переопределить: `--stage1-min-freq`, `--stage1-min-len`, `--stage2-min-freq`, `--stage2-min-len`);
3. кодирует корпус в `ids`, проверяет обратимость `decode(encode(text)) == text`, сохраняет `tokenized_ids.json` (отключается флагом `--no-save-ids`);
4. делит поток **BPE-токенов** на непрерывные 80% / 10% / 10% и нарезает окна `--seq-len` (для маленького файла может понадобиться уменьшить `--seq-len`), затем обучает ECRA обычным циклом (`--d`, `--layers`, `--epochs`, `--batch-size`, `--lr`, `--patience`, `--seed`, `--device` и т. д. — см. `python train_bpe.py --help`);
5. сохраняет в `--out`: `tokenizer.json` (словарь, правила слияний, статистика проходов), `tokenized_ids.json`, `best.pt` (с встроенным описанием BPE-токенизатора) и `metrics.json` (размер словаря, число merge-правил, статистика по проходам, сжатие `chars/token`, окна, история обучения, test loss / perplexity / bits per token).

После этого `python -m ecra generate --checkpoint runs/bpe/best.pt ...` работает без дополнительных флагов: `generate` восстанавливает BPE из checkpoint через `tokenizer_from_dict` и декодирует сгенерированные id обратно в текст. Токенизатор обучается на всём входном тексте (включая val/test-часть), а split для обучения модели делается уже по id — это стоит учитывать при строгой оценке на внешнем корпусе.

### Обучение на любом не-унгварском датасете

ECRA не требует унгварского алфавита: BPE строится из самого корпуса, поэтому
подходят русский, английский, код или смешанные данные. Полная инструкция —
[`guides/TRAIN_ON_ANY_DATASET.md`](guides/TRAIN_ON_ANY_DATASET.md).

Короткий путь для JSONL с полем `text`:

```powershell
python tools/prepare_text_dataset.py --input data\records.jsonl `
    --text-column text --dedupe --shuffle --seed 42 --out data\corpus.txt

python train_bpe.py --input data\corpus.txt --out runs\my_dataset `
    --d 128 --layers 3 --seq-len 256 --epochs 20 --device cpu
```

`tools/prepare_text_dataset.py` понимает JSONL/JSON/CSV/TSV/TXT и
опционально Parquet; поддерживает чаты `messages` (`role/content` или
`from/value`), пары `question`/`answer`, выбор `--text-columns`, папки,
`--dedupe`, `--shuffle`, `--max-records` и `--stats-json`. Готовые
примеры лежат в `examples/non_ungvar_demo/`.

## ECRA Studio — HTML-интерфейс: загрузка txt → BPE → живое обучение

`studio.html` — готовая страница с тёмной темой и собственной отрисовкой графика на `<canvas>`; внешних библиотек/CDN нет. Странице нужен локальный Python-сервер (в браузере нет PyTorch), он лежит в `ecra/studio.py`.

### Запуск

```powershell
python serve_studio.py
# сервер поднимется на http://127.0.0.1:8765/ и откроет браузер

# удобные варианты
python serve_studio.py --no-open
python serve_studio.py --port 8765 --artifacts-dir runs/web --max-upload-mb 25
python -m ecra.studio --help
```

В рабочем окружении этого проекта команда запускается из корня; при необходимости `PYTHONPATH=.deps;.` (как для тестов). Сервер слушает только `127.0.0.1` по умолчанию; в интерфейсе указано, что данные не покидают машину. После `pip install -e .` также доступна команда `ecra-studio`.

### Что умеет интерфейс

* **Загрузка файлов:** drag-and-drop или выбор **нескольких `.txt`** (кнопка выбора и dropzone с `multiple`). Файлы копятся в списке в порядке добавления, лишние можно убрать по одному кнопкой × или очистить все. Кодировка UTF-8 / Windows-1251 / UTF-16 применяется ко всем выбранным файлам; при отправке они декодируются, склеиваются через `\n\n` и уходят на сервер одним UTF-8 текстом под именем вида `a.txt + b.txt` (или первое имя + «ещё N»). Общий лимит — 25 МБ (`--max-upload-mb`); проверяется и итоговый объём после объединения. Один файл работает как раньше; локальный API по-прежнему принимает один объединённый текст.
* **Настройки:** пресеты «Демо» (быстрая маленькая модель) и «Спецификация» (`d=64, N=2, epochs=200, lr=3e-4, ...`); доступны `d`, слои, dropout, эпохи, batch size, lr, warmup, частота валидации, patience, seed, `seq_len` (число или `auto`), а также четыре порога BPE-проходов (по умолчанию 60/2 → 35/3). `seq_len=auto` выбирает максимальное окно ≤128, помещающееся в train/validation/test после сплита 80/10/10; если текст слишком короткий — подскажет уменьшить окно.
* **Видимая токенизация:** старт с char-level, карточки двух проходов BPE обновляются в реальном времени (`merges`, размер словаря до/после, добавленные токены, последний merge и его частота), видны итоговые символы/алфавит/словарь/токены/сжатие, первые 48 BPE-токенов и размеры train/val/test-окон.
* **Видимое обучение:** полоса прогресса по шагам; плитки «эпоха / шаг / train loss / val loss / best val / lr»; живой график `<canvas>`: train loss по каждому шагу оптимизатора и пунктир val loss по валидациям; таблица всех валидаций; журнал событий; test loss/perplexity/bits-per-token после завершения.
* **Управление:** кнопка «Остановить» (кооперативная отмена между шагами/эпохами), одновременно выполняется одна обучающая задача; после завершения можно скачать `tokenizer.json`, `tokenized_ids.json`, `best.pt` и `metrics.json`.
* **Принудительное продолжение:** для завершённой, отменённой или ошибочной задачи с `best.pt` появляется карточка «↻ Продолжить обучение». Новая задача стартует из лучших весов источника с тем же токенизатором, split и архитектурой, получает новый cosine-цикл (`warmup=0`) и по умолчанию **игнорирует early stopping** (галочка «принудительно»), проходя все указанные дополнительные эпохи. Можно задать число эпох и LR. Источник остаётся нетронутым; в снимке новой задачи сохраняются `parent_job_id`, исходный best и признак `improved_source_best`. Оптимизатор не переносится (он не сохранялся) — это новый цикл из `best.pt`, а не побитовое продолжение старого.
* **Проверка генерации:** после обучения — поле промпта и параметры `max_new_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`; результат декодируется BPE обратно в текст.
* **Возврат к задаче:** после F5 страница подхватывает последнюю задачу с сервера и продолжает показывать её состояние. По завершении задачи (готово / отменено / ошибка) её снимок сохраняется в `runs/web/<job_id>-snapshot.json`; после перезапуска сервера завершённые задачи и их модели восстанавливаются из снимков и артефактов. Файлы-артефакты лежат в `runs/web` с префиксом `job_id`.
* **Удаление задачи:** `DELETE /api/jobs/<id>` убирает завершённую или отменённую задачу из истории и удаляет все её файлы (включая снимок). Активную задачу сначала нужно остановить.

### API (используется страницей)

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/` | `studio.html` |
| `GET` | `/api/health` | версия torch, устройство, лимит загрузки |
| `POST` | `/api/jobs?filename=...&encoding=...&d=...&epochs=...` | тело запроса — сырые байты txt; запускает BPE + обучение |
| `GET` | `/api/jobs` | последние задачи (для восстановления после перезагрузки) |
| `GET` | `/api/jobs/<id>` | снимок прогресса: токенизация, обучение, история, логи, артефакты |
| `POST` | `/api/jobs/<id>/cancel` | остановить задачу |
| `POST` | `/api/jobs/<id>/continue` | JSON `{additional_epochs, lr, force}` — новая задача из `best.pt`; `force=true` отключает early stopping |
| `DELETE` | `/api/jobs/<id>` | удалить завершённую/отменённую задачу из истории и её файлы |
| `POST` | `/api/jobs/<id>/generate` | JSON `{prompt, max_new_tokens, temperature, top_k, top_p, repetition_penalty, seed}` |
| `GET` | `/api/jobs/<id>/files/<name>` | скачать готовый артефакт |

Один активный job на сервер; повторная загрузка во время обучения получит `409`. Тренировочные вызовы дополнены опциональными колбэками: `train_ecra(..., on_step=..., on_eval=...)` (шаг/loss/lr/grad_norm для графика) и `BPETokenizer.train(..., on_event=...)` (`stage_start`, `merge`, `stage_end` для live-статуса).

## Yttrium — отдельный движок запуска ECRA с выбором модели

Yttrium — второй, независимый от Studio движок: он **только запускает** уже сохранённые модели из `saved_models/`, без обучения. Он сам находит single-чекпоинты и seed-ансамбли (по `version.json` / `ensemble.json`), показывает их параметры и метрики, даёт выбрать модель по имени/номеру/короткому алиасу. Для ансамбля **RetirBas 0.8** усредняются softmax-вероятности пяти моделей: RetirBas 0.6 + A–D.

### CLI

```powershell
python yttrium.py list

python yttrium.py generate --model "RetirBas 0.8" --prompt "Lotatuna" `
  --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42

# короткие алиасы и отдельные участники тоже работают
python yttrium.py generate -m "0.6" -p "Lotatuna" --max-new-tokens 32
python yttrium.py generate -m "0.8 a" -p "Lotatuna" --temperature 0

# без --model/--prompt — интерактивный выбор модели и ввод промпта
python yttrium.py generate

# JSON с text, токенами, временем и настройками
python yttrium.py generate -m "RetirBas 0.8" -p "Lotatuna" --json
```

Алиасы: `"0.5"` → RetirBas 0.5, `"0.6"` → RetirBas 0.6, `"0.8"` → ансамбль RetirBas 0.8, `"0.8 a"`…`"0.8 d"` → участники, `"0.9"` → дистиллированная RetirBas 0.9, `"0.9.5"` → широкая однослойная RetirBas 0.9.5, `"1.0"` → RetirBas 1.0 (d=72), `"1.1"` → дистиллированная d=72 RetirBas 1.1, `"1.1.5"` → однослойная d=256 RetirBas 1.1.5, `"1.5"` → ансамбль RetirBas 1.5, `"1.6"` → RetirBas 1.6 (RMSNorm + 3 MTP-головы), `"1.7"` → лучшая одиночная RetirBas 1.7 на старом корпусе, `"2.0"` → RetirBas 2.0 на новом объединённом корпусе, `"2.5"` → RetirBas 2.5 на расширенном корпусе, `"3.0"`/`"3.1"`/`"3.4"`/`"3.7"`/`"3.7.5"`/`"3.9"` → QA-модели RetirBas 3.x, `"4.0"` → экспериментальная RetirBas 4.0 (Progressive Graft), `"4.1"` → HighE (предельный Extreme Conv), `"4.2"` → QA-дообученная студийная модель, `"4.3"` → HighE + QA Strong weighted ensemble. Доступны полные имена, id папок, номера из `list`, а также `--models-dir`.

### Веб-интерфейс Yttrium

```powershell
python yttrium.py serve --port 8767
# http://127.0.0.1:8767/ — откроется автоматически
python yttrium.py serve --no-open --port 8767
```

Страница `yttrium.html` (самодостаточные HTML/CSS/JS, без CDN): выпадающий список сохранённых моделей (31, включая QA-модели RetirBas 3.0/3.1/3.4/3.7/3.7.5/3.9/4.2/4.3 и HighE 4.1, экспериментальную 4.0) по умолчанию на **RetirBas 0.8**, карточка метрик выбранной модели, промпт, `max_new_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`, кнопка генерации, копирование результата. Для модели с `task="qa"` вместо обычного промпта показываются поля **Контекст** и **Вопрос**; они отправляются в `POST /api/qa` с JSON `{model, question, context}` и возвращают `answer`. Остальные API: `GET /api/models`, `GET /api/health`, `POST /api/generate`. После `pip install -e .` доступна команда `ecra-yttrium`.

Одиночная модель в Yttrium вызывает обычный sliding-window `generate`; для ансамбля на каждом шаге считаются вероятности каждого участника (с temperature и repetition penalty), затем усредняются, после чего применяются top-k/top-p.

## Python API

### Forward и loss

```python
import torch
from ecra import ECRA, sequence_loss

model = ECRA(vocab_size=256, d=64, n_layers=2, dropout=0.15, seq_len=128)
idx = torch.randint(0, 256, (32, 128))          # torch.long, фиксированные окна

logits, states = model(idx)                      # [32, 128, 256], list[ECRAState]
loss = sequence_loss(logits, idx)                # logits[:, :-1] против idx[:, 1:]
loss.backward()
```

`sequence_loss(logits, targets, lengths=None, label_smoothing=0.0, reduction="mean")` принимает `targets` той же формы `[B, T]`, что и `idx`, и внутри сравнивает `logits[:, :-1]` с `targets[:, 1:]`. С аргументом `lengths` позиции правого padding исключаются из loss. `reduction="sum"` даёт суммарную NLL по валидным токенам — именно так считается средняя loss в `evaluate` (токен-взвешенно, а не средним по батчам).

### Данные и обучение

```python
from ecra import (ECRA, TrainConfig, evaluate, load_model_from_checkpoint,
                  make_windows, split_contiguous, train_ecra)

ids = ...                                        # list[int]
train_ids, val_ids, test_ids = split_contiguous(ids)      # 0.8 / 0.1 / 0.1, подряд
seq_len = 128
train_windows = make_windows(train_ids, seq_len)
val_windows = make_windows(val_ids, seq_len)

model = ECRA(vocab_size=256, d=64, n_layers=2, seq_len=seq_len)
cfg = TrainConfig(epochs=200, batch_size=32, eval_every=100, patience=15, seed=42)
history = train_ecra(model, train_windows, val_windows, cfg,
                     checkpoint_path="best.pt",
                     checkpoint_extra={"tokenizer": {"type": "byte"}})
print(history.best_val_loss, history.best_step, history.epochs_run)
metrics = evaluate(model, make_windows(test_ids, seq_len))   # loss / perplexity / bits_per_token

restored, checkpoint = load_model_from_checkpoint("best.pt")
```

* `split_contiguous` режет **id-последовательность** на три непрерывных блока; окна не пересекают границы split'ов.
* `make_windows` не перемешивает токены и включает последнее полное окно; неполный хвост отбрасывается. `stride < seq_len` даёт перекрывающиеся окна.
* `train_ecra` перемешивает train-окна каждую эпоху, считает loss с учётом `lengths` (можно передавать окна разной длины), делает `clip_grad_norm_`, линейный warmup и cosine decay, сохраняет лучший val checkpoint и в конце загружает лучшие веса обратно в `model`. `history.history` — список словарей с `epoch`, `step`, `train_loss`, `val_loss`, `val_perplexity`, `val_bits_per_token`, `lr`, `improved`.
* `evaluate` возвращает `EvalMetrics(loss, perplexity, bits_per_token, tokens)`; внутри `model.eval()` и `torch.no_grad()`, режим `model.training` восстанавливается.
* `lengths` в `pad_batch` — реальные длины последовательностей до padding; padding всегда справа. Позиции padding не влияют на loss и не заглядывают вперёд.

### Генерация

```python
from ecra import generate, sample

new_ids = generate(prompt_ids, model, max_new_tokens=128,
                   temperature=0.9, top_k=40, top_p=0.95, seq_len=128,
                   repetition_penalty=1.0)
# prompt_ids — list[int] или 1-D Tensor → вернётся list[int] новых id.
# prompt_ids — 2-D Tensor [B, T] → вернётся Tensor [B, max_new_tokens].
```

`generate` временно переключает модель в `eval()` и восстанавливает режим. `sample(logits[B, V], temperature=..., top_k=..., top_p=..., generator=...)` не изменяет входные логиты; `temperature=0` — argmax. Для воспроизводимости передайте `torch.Generator().manual_seed(seed)`.

### Потоковый forward (stateful)

```python
model.eval()
state = None
with torch.no_grad():
    for chunk in chunks:             # каждая chunk: [B, T_i]
        logits_chunk, state = model(chunk, state)
```

`state` — список из `N` объектов `ECRAState`: у каждого `h` формы `[1, B, d]` (GRU) и `conv_caches` — по кэшу на каждое ядро, форма `[B, d, (kernel_size-1)*dilation]` (последние входы причинных свёрток). Передавайте назад **весь** `state`, а не только `h`: без хвостов свёрток потоковый forward не эквивалентен полному окну. С `state=None` начинается новая последовательность. Chunked forward численно совпадает с полным forward (проверено тестом). Батч при продолжении должен оставаться тем же по размеру; `generate` по умолчанию использует более простой sliding-window forward без state.

Sliding-window генерация при `T > seq_len` автоматически берёт последние `seq_len` токенов — отдельных действий не требуется.

## Архитектура и дефолты

```
idx [B,T] → Embedding(V×d) → ECRA Block × N → LayerNorm → Linear(d→V, tied) → logits [B,T,V]
```

Блок: `z = LayerNorm(x)` → три depthwise causal conv (`groups=d`, только левый padding; `k=3,dil=1`, `k=5,dil=2`, `k=9,dil=4`) → softmax-гейт `Linear(d→3)` → взвешенная сумма → `PWConv(d→2d) → SiLU → PWConv(2d→d)` → dropout → residual `x += conv` → GRU (`batch_first=True`) → dropout → residual `x += rnn`.

* `CausalDWConv1d(d, kernel_size, dilation)` работает с `[B, T, D]` и при необходимости возвращает `new_cache`; при `cache=None` слева подставляются нули.
* `head.weight is emb.weight` (один и тот же `Parameter`), head не переинициализируется. Embedding — `normal_(0, 0.02)`, Conv1d — Kaiming uniform (nonlinearity `relu`), gate-Linear — Xavier uniform, LayerNorm — 1/0, GRU — дефолтная инициализация PyTorch.
* Значения по умолчанию: `d=64`, `n_layers=2`, `dropout=0.15`, `seq_len=128`, `kernel_sizes=(3,5,9)`, `dilations=(1,2,4)`, `pw_hidden_mult=2`; `TrainConfig`: `epochs=200`, `batch_size=32`, `lr=3e-4`, `weight_decay=0.01`, `betas=(0.9,0.95)`, `grad_clip=1.0`, `warmup_steps=100`, `min_lr_ratio=0.05`, `label_smoothing=0.0`, `eval_every=100`, `patience=15`, `min_delta=1e-4`.
* Важно: `seq_len` (длина окна) — это ограничение на **окна данных**; сам `forward` тензорно принимает любую `T`, но `train_ecra` намеренно отклоняет окна длиннее `model.config.seq_len`, чтобы обучение шло в пределах заявленного окна. Для длинных последовательностей используйте sliding window/потоковый режим.

## Что исправлено и уточнено относительно исходной спецификации

1. **Формула параметров.** В исходной формуле потеряны bias-члены и неверен коэффициент при `d`. Точный подсчёт (для ядер по умолчанию, `h = pw_hidden_mult·d`):
   * на блок: `LN 2d + DW 17d + gate (3d+3) + PW (4d²+3d) + GRU (6d²+6d) = 10d² + 31d + 3`;
   * итого: `V·d + 2d + N·(10d² + 31d + 3)`.
   * Пример `d=64, N=2, V=256`: `16384 + 128 + 2·42947 = 102406` параметров (а не ~101k).
   * В общем виде для `M` ядер с суммой размеров `S = Σkᵢ`: блок `6d² + 2dh + (S + M + 9)d + h + M`, где `h = pw_hidden_mult·d`; `expected_parameter_count(config)` считает именно это и сверяется с `model.num_parameters()` тестами.

2. **`make_windows`.** В эталонном цикле `range(0, len(ids) - seq_len, seq_len)` теряет последнее полное окно (при `len == 2·seq_len` возвращается одно окно). Исправлено на `+1`; хвост короче `seq_len` отбрасывается. Сплит выполняется до нарезки окон.

3. **Валидация и learning rate.** Эталонный `train()` не применял warmup/cosine и делил val loss на число батчей, а не токенов. Теперь: токен-взвешенный `evaluate`, суммарная NLL по валидным токенам, `learning_rate_at_step` (линейный warmup до `lr`, затем cosine до `lr·min_lr_ratio`; по умолчанию `0.05`), early stopping по `patience` событий валидации с `min_delta`. Лучшие веса восстанавливаются в модель.

4. **Padding и loss.** `pad_batch` добавляет padding справа, `sequence_loss(..., lengths)` ставит `-100` в padded-цели и не учитывает их в знаменателе. Окна разной длины можно подавать в батч без утечки; causal-свёртки при этом не «видят» padding в валидных позициях.

5. **Сэмплирование.** Температура применяется ровно один раз (в эталонном примере она делилась и в `generate`, и в `sample`), входные логиты не мутируются, `top_k` зажимается к размеру словаря, `top_p` считается по отсортированным вероятностям. Добавлены `temperature=0` (greedy), опциональный repetition penalty и поддержка батчевого промпта.

6. **Состояние для потокового инференса.** В исходном контракте `states` содержал только GRU `h`; для точного стриминга этого мало. `ECRAState` хранит `h` и conv-кэши. `generate` остаётся базовым sliding-window без состояния; stateful forward — опциональный API для эффективного продолжения чанками.

7. **Чекпоинт.** Сохраняются `model_config`, `model_state`, `val_loss`, `step`, `epoch`; CLI добавляет `tokenizer` и `train_config`. `load_model_from_checkpoint` собирает модель и загружает веса. Сохранение атомарное (`.tmp` + `os.replace`).

8. **Токенизаторы.** В комплекте byte-level (V=256), char-level (словарь по корпусу) и собственный BPE (`ecra/bpe.py`, старт char-level → проходы `min_freq=60,min_len=2` и `min_freq=35,min_len=3`). Отдельная программа `train_bpe.py` / `ecra-train-bpe` токенизирует любой `.txt` и сразу обучает ECRA. Для собственного токенизатора достаточно передавать в модель id с `vocab_size`, равным размеру словаря.

## Сохранённые версии моделей

Сохранённые версии лежат независимо от истории Studio:

> Первые строки таблицы — внерейтинговые **RetirBas 2.5**, **RetirBas 2.0** и выращенная из 2.5 **RetirBas 4.0 (Progressive Graft)**; у них разные корпуса/архитектуры, поэтому сравнивать их с рейтингом и между собой напрямую нельзя. Остальные строки — рейтинг старого сопоставимого корпуса (36.5–36.8 тыс. токенов, vocab266). Подробности — в отдельных разделах ниже.

| Версия | Job | Архитектура | Параметров | Best val loss | Test loss | Test PPL | Папка / архив |
|---|---|---|---:|---:|---:|---:|---|
| **RetirBas 2.5** (расширенный корпус, вне рейтинга) | `aa8676d23bb2` | `d=96`, 1 слой | 188 355 | **1.2787** | **1.2699** | **3.561** | `saved_models/RetirBas-2.5/`, `saved_models/RetirBas-2.5.zip` |
| **RetirBas 4.0** (Progressive Graft, экспериментальная) | gate-training | 2.5: `d=96`, 1 блок + 4 блока 3.9 `d=384` через гейты | 7 637 975 | 1.3020 | 1.2936 | 3.646 | `saved_models/RetirBas-4.0/`, `saved_models/RetirBas-4.0.zip` |
| **RetirBas 4.1** (HighE — предельный Extreme Conv) | HighE training | 6 блоков × 2 conv-стадии, `d=384`, без GRU | 12 939 696 | 1.5379 | 1.5527 | 4.724 | `saved_models/RetirBas-4.1/`, `saved_models/RetirBas-4.1.zip` |
| **RetirBas 2.0** (новый корпус, вне рейтинга) | `fe3e68ea8d60` | `d=96`, 2 слоя | 267 078 | 1.4494 | 1.4691 | 4.345 | `saved_models/RetirBas-2.0/`, `saved_models/RetirBas-2.0.zip` |
| **RetirBas 1.5** (seed-ансамбль: RetirBas 1.1.5 + A–D) | seeds 42–46 | 5 × (`d=256`, 1 слой) | 3 658 255 суммарно | **2.9752** | **2.8355** | **17.039** | `saved_models/RetirBas-1.5/`, `saved_models/RetirBas-1.5.zip` |
| RetirBas 0.8 (seed-ансамбль: RetirBas 0.6 + A–D) | seeds 42–46 | 5 × (`d=64`, 1 слой) | 300 495 суммарно | 3.0289 | 2.8505 | 17.30 | `saved_models/RetirBas-0.8/`, `saved_models/RetirBas-0.8.zip` |
| **RetirBas 1.7** (одна модель: RMSNorm + 3 MTP-головы, KD seed 53) | distillation variant | `d=256`, 1 слой | 867 587 | **3.0626** | **2.8853** | **17.910** | `saved_models/RetirBas-1.7/`, `saved_models/RetirBas-1.7.zip` |
| RetirBas 1.6 (одна модель: RMSNorm + 3 MTP-головы, дистиллят 0.8) | distillation variant | `d=256`, 1 слой | 867 587 | 3.1243 | 2.9388 | 18.893 | `saved_models/RetirBas-1.6/`, `saved_models/RetirBas-1.6.zip` |
| RetirBas 0.9 (дистиллят 0.8, одна модель) | distillation | `d=64`, 1 слой | 60 099 | 3.1434 | 2.9506 | 19.12 | `saved_models/RetirBas-0.9/`, `saved_models/RetirBas-0.9.zip` |
| RetirBas 1.1 (дистиллят 0.8 из весов 1.0, vocab266) | distillation | `d=72`, 1 слой | 73 371 | 3.1693 | 2.9915 | 19.92 | `saved_models/RetirBas-1.1/`, `saved_models/RetirBas-1.1.zip` |
| RetirBas 1.1.5 (d=256, один слой) | `ae4951895199` | `d=256`, 1 слой | 731 651 | 3.1830 | 3.0319 | 20.74 | `saved_models/RetirBas-1.1.5/`, `saved_models/RetirBas-1.1.5.zip` |
| RetirBas 1.0 (d=72, один слой) | `921657ccfc5b` | `d=72`, 1 слой | 73 299 | 3.2888 | 3.1327 | 22.94 | `saved_models/RetirBas-1.0/`, `saved_models/RetirBas-1.0.zip` |
| RetirBas 0.9.5 (широкая однослойная) | `78a4a26a10e7` | `d=104`, 1 слой | 139 155 | 3.2940 | 3.1439 | 23.19 | `saved_models/RetirBas-0.9.5/`, `saved_models/RetirBas-0.9.5.zip` |
| RetirBas 0.6 | `26200e213618` | `d=64`, 1 слой | 60 099 | 3.3478 | 3.1513 | 23.37 | `saved_models/RetirBas-0.6/`, `saved_models/RetirBas-0.6.zip` |
| RetirBas 0.5 | `1359755aa3ab` | `d=64`, 3 слоя | 145 993 | 3.4325 | 3.1767 | 23.97 | `saved_models/RetirBas-0.5/`, `saved_models/RetirBas-0.5.zip` |

**RetirBas 1.7** — лучшая одиночная модель на старом корпусе: экспериментальная однослойная ECRA `d=256` с **RMSNorm** и **тремя головами multi-token prediction** (+1/+2/+3), `val=3.06256`, `test=2.88533`, `PPL=17.910`, **867 587 параметров**, vocab266. Получена из независимого hard-эксперимента seed 45, сконвертированного в vocab266, и дистилляции от RetirBas 0.8 (KD seed 53). В рейтинге старого корпуса она третья после ансамблей 1.5 и 0.8. Экспериментальный 8-модельный ансамбль из независимых seed (`test=2.78737`, PPL 16.238) пока не оформлен в `saved_models`. В папке 1.7 — `distillation_pipeline.json` и `distillation_result.json`.

**RetirBas 1.6** — однослойная ECRA `d=256` с **RMSNorm** и **тремя головами multi-token prediction** (+1/+2/+3), дистиллированная от ансамбля RetirBas 0.8; `val=3.1243`, `test=2.9388`, `PPL=18.893`, **867 587 параметров**, vocab266. До 1.7 была лучшей одиночной (лучше RetirBas 0.9); в рейтинге старого корпуса теперь четвёртая. `best.pt` загружается общим `load_model_from_checkpoint` по `arch_variant="mtp_rmsnorm"`; для генерации используются основная голова и `RMSNorm`, дополнительные MTP-головы остаются в весах. В папке также `distillation_pipeline.json`, `distillation_result.json`.

RetirBas 0.8 — **ансамбль из пяти моделей**: неизменённая RetirBas 0.6 (seed 42, «+1», старое имя) и четыре новых RetirBas 0.8 A–D (seeds 43–46). На инференсе усредняются их вероятности. В папках `A/`…`D/` лежат отдельные чекпоинты (`best.pt`), токенизатор, метрики, `version.json` и README; `ensemble.json` — манифест ансамбля. RetirBas 0.6 остаётся в `saved_models/RetirBas-0.6/` со старым названием. **RetirBas 0.9** — одна модель той же архитектуры, полученная дистилляцией ансамбля 0.8 (ученик инициализирован RetirBas 0.8 C / seed 45); лучшая одиночная модель до 1.6 (`test PPL 19.12`), но ансамбли сильнее. **RetirBas 0.9.5** — широкая однослойная ECRA `d=104` (139 155 параметров), обученная с нуля. **RetirBas 1.0** — однослойная ECRA `d=72` (73 299 параметров), обученная на своём BPE-словаре из 265 токенов. **RetirBas 1.1** — дистиллят ансамбля 0.8 из весов 1.0, сконвертированных в словарь 0.8 (266 токенов): `val=3.1693`, `test=2.9915`, `PPL=19.92`, 73 371 параметр. **RetirBas 1.1.5** — однослойная ECRA `d=256` (731 651 параметр, dropout 0.10): `val=3.1830`, `test=3.0319`, `PPL=20.74`; с ранним переобучением (early stop на 58-й эпохе). **RetirBas 1.5** — seed-ансамбль из пяти моделей d=256: неизменённая RetirBas 1.1.5 (seed 42, «+1») + четыре новых RetirBas 1.5 A–D (seeds 43–46), усреднение вероятностей; новый лучший ансамбль (`val=2.9752`, `test=2.8355`, `PPL=17.039`); в `A/`…`D/` лежат новые чекпоинты, `ensemble.json` — манифест, RetirBas 1.1.5 остаётся с прежним именем в `saved_models/RetirBas-1.1.5/`. У одиночных версий в папках есть токенизатор, метрики, `version.json` и README; у 0.9 и 1.1 также `distillation_pipeline.json` и `distillation_result.json`, у 0.9.5, 1.0 и 1.1.5 — снимок задачи Studio. Удаление задачи в Studio или очистка `runs/web` эти копии не затрагивают.

### RetirBas 2.0 — новый объединённый корпус

**RetirBas 2.0** — модель из Studio-задачи `fe3e68ea8d60`, обученная на трёх объединённых `.txt` (`вфефыуеь (1).txt + datasetum_synthetic_v1.txt + datasetum_v4_mixed.txt`): **d=96, 2 слоя**, `dropout=0.15`, **267 078 параметров**, BPE-словарь **798** (687 merges), 421 011 символов / 149 522 токена, окна 934/116/116. Обучение: 285 эпох, 8550 шагов, `batch_size=32`, `lr=3e-4`; early stopping не сработал; **val=1.44936**, **test=1.46905**, **test PPL=4.3451**; ~111.7 минуты CPU. Переобучения не видно: val снижался до последнего шага, `train_loss≈1.176`, разрыв train–val стабилен (~0.27), test выше val лишь на 0.0197. Из-за другого корпуса и словаря метрики 2.0 **несопоставимы** с рейтингом старых версий выше. Папка: `saved_models/RetirBas-2.0/`, архив: `saved_models/RetirBas-2.0.zip`; Yttrium теперь видит 21 модель.

### RetirBas 2.5 — модель на расширенном корпусе

**RetirBas 2.5** — модель из Studio-задачи `aa8676d23bb2`, обученная на пяти объединённых `.txt` (`вфефыуеь (1).txt + Datasetum (1).txt + ungvar_text_ull_128kb.txt + datasetum_synthetic_v1.txt + datasetum_v4_mixed.txt`): **d=96, 1 слой**, `dropout=0.15`, **188 355 параметров**, собственный BPE-словарь **969** (858 merges), 615 910 символов / 213 990 токенов, окна 1337/167/167. Обучение: 200 эпох, 16 800 шагов, `batch_size=16`, `lr=3e-4`; early stopping не сработал; **val=1.27870**, **test=1.26992**, **test PPL=3.5606**; ~6698 с (~111.6 мин) CPU. Это лучше 2.0 по val/test, но корпус, словарь и архитектура отличаются — прямое сравнение не строгое. Папка: `saved_models/RetirBas-2.5/`, архив: `saved_models/RetirBas-2.5.zip`.

### RetirBas 4.0 — Progressive Graft (экспериментальная)

**RetirBas 4.0** — выращенная из **2.5** модель: четыре полных блока `d=384` из **3.9** подключены к потоку 2.5 через обучаемые мосты `96↔384` и скалярные gate. Обучены только **4 скалярных gate** (287 шагов) на смешанной QA+raw цели, все 7.6 млн остальных параметров заморожены. **7 637 975 параметров**, `seq_len=192`, токенизатор 2.5 (vocab969), `arch_variant="progressive_graft"`.

Gate-only результат: QA val mean NLL `3.36087 → 3.29393`, raw val/test NLL `1.27870/1.26992 → 1.30203/1.29358`, selection `4.63957 → 4.59596`; QA test mean NLL `3.28271` (F1/EM не заявлялись как конкурентные). То есть QA улучшился на ~2%, raw ухудшился на ~1.8%, selection улучшился на 0.94%. Это первая экспериментальная веха, **не полноценная замена 3.9**: для настоящей двухрежимной 4.0 нужно учить мосты/часть весов на teacher-выходах 3.9. В Yttrium 4.0 доступна как language model (текстовый режим); для чистого QA выбирать **RetirBas 3.9**. Папка: `saved_models/RetirBas-4.0/`, архив: `saved_models/RetirBas-4.0.zip`.

### RetirBas 4.1 — HighE, предельный Extreme Conv

**RetirBas 4.1** — обученная с нуля HighE: **без GRU**, 6 блоков × 2 чисто свёрточные residual-стадии = 12 conv-стадий, **12 939 696 параметров**, d=384, 4 MTP-головы, `seq_len=192`, токенизатор vocab798. Local bank: kernels `3,5,9,17,33`, dilations `1,2,4,8,16`; global bank `65,129,193` — ядро **193** покрывает весь контекст окна192; RMSNorm → обучаемый softmax-гейт → SwiGLU → LayerScale. 12 эпох (2844 шага) с нуля на всех QA v1–v4 + raw/non-QA (2469 окон). **Test NLL:** QA v1 `0.45552`, v2 `0.15755`, v3 detailed `0.43960`, v4 simple `0.07776`, raw `1.55271` — лучше 3.9 по всем QA и raw NLL на test. Val NLL лучше по v2–v4 (v1 чуть хуже: `0.28534` vs `0.27869`). **QA-режим включён** (`task="qa"`, алиас `4.1-qa`), статус `qa_verified`. Генерационная точность test F1/EM: QA v1 `0.7862/0.2576`, QA v2 `0.8910/0.5206`, QA v3 detailed `0.7222/0`, QA v4 simple `0.8663/0.5128`. Token-weighted по всему test F1/EM **0.8564/0.4296** против `0.8478/0.4221` у 3.9 (400/931 против 393/931 точных ответов). Итог: HighE лучше 3.9 по agg F1/EM и всем NLL, но не покомпонентно — v1/v4 EM ниже. Папка: `saved_models/RetirBas-4.1/`, архив: `saved_models/RetirBas-4.1.zip`.


### RetirBas 4.2 — QA-дообученная студийная модель

**RetirBas 4.2** — это студийная задача `d7f91068ef1f` (ECRA d=120, 2 слоя, vocab1135, **431 886 параметров**), дообученная через SFT на всех QA v1–v4 (train 7568, val 966, test 931), 12 эпох / 2844 шага. Лучший val answer loss **0.90141** (до SFT 1.8290), test answer loss **0.92536**, test F1 **0.4639**, EM **0.0032** (3/931). По датасетам test F1/EM: v1 `0.4219/0`, v2 `0.4739/0.0034`, v3 `0.3795/0`, v4 `0.5133/0.0064`. QA-режим включён (`task="qa"`, алиас `4.2`). Это слабее QA-флагманов (4.1: 0.8564/0.4296) и просто исследовательская проба — не замена основной QA-модели. `saved_models/RetirBas-4.2/` и `.zip`.


### RetirBas 4.3 — HighE + QA Strong (взвешенный ансамбль)

**RetirBas 4.3** — вероятностный ансамбль **25% RetirBas 3.9 + 75% RetirBas 4.1 (HighE)**. Обе модели имеют одинаковый vocab798 и окно192, поэтому смешиваются напрямую: `p=0.25·p(3.9)+0.75·p(4.1)`. Сетка на QA NLL: α=0 (HighE) val/test `0.2594/0.2785`, α=0.25 **`0.2465/0.2649`**, α=0.5 `0.2476/0.2675`, α=0.75 `0.2562/0.2788`, α=1 (3.9) `0.2795/0.3124`. Это лучше обеих моделей по NLL на обеих выборках; F1/EM ансамбля ещё не считался. В Yttrium добавлена поддержка `model_weights` и QA-задачи у ансамблей. Манифест: `saved_models/RetirBas-4.3/ensemble.json` (ссылается на 4.1 и 3.9, суммарно 21 320 512 параметров), описание: [experiments/HIGHE_ENSEMBLE_4_3.md](experiments/HIGHE_ENSEMBLE_4_3.md).

### RetirBas 3.0–3.9 — QA-модели

Все QA-модели используют один формат входа — `K: <context>\nQ: <question>\nA: <answer>`.
В таблице — метрики на test-сплитах (F1 / exact match); NLL считается только по
токенам ответа. Прочерк означает, что модель на этом QA-датасете не обучалась и
не оценивалась; сравнивать QA v1 и QA v2 между собой нельзя.

| Модель | Обучение | Архитектура | Параметров | QA v1 test F1 / EM | QA v2 test F1 / EM | QA v3 detailed test F1 / EM | QA v4 simple test F1 / EM | QA test NLL (v1 / v2) | raw val / test loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **RetirBas 3.0** | QA v1 | d=96, 2 слоя | 267 078 | 0.4618 / 0 | — | — | — | 1.07352 / — | 3.11092 / 3.09569 |
| **RetirBas 3.1** | QA v1 + raw replay | d=96, 2 слоя | 267 078 | 0.4655 / 0 | — | — | — | 1.02568 / — | 1.49867 / 1.52530 |
| **RetirBas 3.4** | QA v2 + raw replay | d=96, 2 слоя | 267 078 | — | 0.6756 / 0.0378 | — | — | — / 0.48858 | **1.38436 / 1.41076** |
| **RetirBas 3.7** | QA v1 + QA v2 + raw replay | d=384, 4 слоя, 4 MTP-головы | **7 170 444** | **0.7153 / 0.1212** | **0.8544 / 0.3729** | — | — | 0.57511 / 0.23463 | 1.65029 / 1.70560 |
| **RetirBas 3.7.5** | QA v1–v4 + raw + simple non-QA | d=384, 4 слоя, 4 MTP-головы | **7 170 444** | **0.7425 / 0.1515** | **0.8736 / 0.4502** | **0.5719 / 0** | **0.8299 / 0.4359** | **0.53928 / 0.19810** | 1.64144 / 1.67892 |
| **RetirBas 3.9** | QA v1–v4 + raw + все текстовые non-QA | d=384, 4 слоя, 4 MTP-головы, SwiGLU, conv15, LayerScale | **8 380 816** | **0.7775 / 0.3030** | **0.8867 / 0.4948** | **0.6765 / 0** | **0.8716 / 0.5449** | **0.48987 / 0.17112** | 1.78044 / 1.80519 |
| **RetirBas 4.2** (QA-SFT студийной) | Studio `d7f91068ef1f` → QA v1–v4 SFT | d=120, 2 слоя, vocab1135 | 431 886 | 0.4219 / 0 | 0.4739 / 0.0034 | 0.3795 / 0 | 0.5133 / 0.0064 | — / — | — |

Папки моделей: `saved_models/RetirBas-3.0/`, `RetirBas-3.1/`, `RetirBas-3.4/`,
`RetirBas-3.7/`, `RetirBas-3.7.5/`, `RetirBas-3.9/`; рядом с каждой — `.zip`. Все шесть доступны в Yttrium в QA-режиме.
`RetirBas 3.9` — лучшая по QA (v2: **F1 0.8867, EM 49.48%**, 288 из 582; v3 detailed F1 0.6765;
v4 simple F1 0.8716), но `RetirBas 3.4` лучше по raw-тексту.

**RetirBas 3.0** — первый сохранённый QA-вариант в линейке RetirBas: `saved_models/RetirBas-3.0/`
(`best.pt`, `tokenizer.json`, `metrics.json`, `version.json`, `predictions.jsonl`, README).
Основа — RetirBas 2.0, SFT на `ungvar_qa_v1.jsonl` (556/70/66). Архитектура та же: `d=96`,
2 слоя, **267 078 параметров**; loss считался только по токенам ответа.
Метрики: **validation token F1 0.4740, test F1 0.4618**, EM **0.0000**; answer NLL
`0.92611 / 1.07352` (val/test, не сравнивать с NLL обычных LM).

В Yttrium просто выбери **RetirBas 3.0**: появятся поля «Контекст» (необязательно) и
«Вопрос», кнопка «Ответить»; ответ показывается отдельно до первого переноса строки.
CLI: `python experiments/ungvar_qa_ask.py --id qa-0004` или
`python experiments/ungvar_qa_ask.py "Naenu - utts?"`. Модель — ранний прототип:
она усвоила форму ответа, но часто путает имена/глаголы, поэтому EM на test пока 0.

**RetirBas 3.1** (`saved_models/RetirBas-3.1/`) — QA v1 + raw replay, инициализация из
2.0; `QA test F1 0.4655`, `EM 0`, answer NLL 1.02568, raw val/test loss
`1.49867 / 1.52530`. **RetirBas 3.4** (`saved_models/RetirBas-3.4/`) — QA v2 + raw
replay, инициализация из 3.1; **QA val F1 0.6774 / EM 0.0443, QA test F1 0.6756 /
EM 0.0378**, answer NLL `0.48087 / 0.48858`, raw val/test loss `1.38436 / 1.41076`.
Все шесть — полноценные QA-модели в Yttrium (режим «Контекст / Вопрос») и в архивах
`RetirBas-3.1.zip`, `RetirBas-3.4.zip`, `RetirBas-3.7.zip`, `RetirBas-3.7.5.zip`, `RetirBas-3.9.zip`. На том же QA v2 test RetirBas 3.0 даёт F1
0.4306 / EM 0; сравнивать F1 моделей на QA v1 и QA v2 между собой нельзя.

**RetirBas 3.7** (`saved_models/RetirBas-3.7/`) — большая QA-модель, обученная
**с нуля** на QA v1 + QA v2 + raw replay: `ECRA_MTP_RMSNorm`, **d=384, 4 слоя,
4 MTP-головы**, **7 170 444 параметра**, dropout 0.15. 20 эпох в два этапа
(12 + 8), 3280 шагов, ~12458 с CPU. QA v2 test: **F1 0.8544, EM 0.3729
(217/582)**, answer NLL 0.23463; QA v1 test: F1 0.7153, EM 0.1212.
Raw val/test loss `1.6503 / 1.7056` — лучше, чем после 12-эпохного этапа, но всё
ещё хуже 3.4 (`1.3844 / 1.4108`). Это QA-флагман, а не лучший генеральный LM.

**RetirBas 3.7.5** (`saved_models/RetirBas-3.7.5/`) — QA Next: warm-start от
**RetirBas 3.7**, окно `seq_len=128 → 192`, дообучение на **всех QA v1–v4**
(7568 train-пар) + original raw + **всех простых текстовых non-QA корпусах**
(+1079 окон; raw train 934 → 2013). 8 эпох, 1896 шагов. Test: **QA v1 F1
0.7425 / EM 0.1515; QA v2 F1 0.8736 / EM 0.4502 (262/582); QA v3 detailed
F1 0.5719 / EM 0; QA v4 simple F1 0.8299 / EM 0.4359**. Raw val/test loss
`1.64144 / 1.67892`. Лучшая QA-модель по всем измеренным test-метрикам.

**RetirBas 3.9** (`saved_models/RetirBas-3.9/`) — QA Strong, новая архитектура
**с нуля**: `ECRA_MTP_RMSNormLayerScale`, d=384, 4 слоя, 4 MTP-головы,
**8 380 816 параметров**; kernels `3,5,9,15`, dilations `1,2,4,8`, **SwiGLU**
и обучаемые conv/GRU LayerScale. Обучение 22 эпохи (12 + 10), 5214 шагов, на всех
QA v1–v4 (7568 train-пар) + original raw + всех simple non-QA (1079 окон) +
train-сплиты `ungvar_text_ull_128kb` (305 окон) и
`ungvar_dialogues_v1_54kb` (151 окно) = **2469 raw-окон**. Последние 9 эпох —
с length-bucketed батчингом. Test: **QA v1 F1 0.7775 / EM 0.3030; QA v2 F1
0.8867 / EM 0.4948 (288/582); QA v3 detailed F1 0.6765 / EM 0; QA v4 simple F1
0.8716 / EM 0.5449**. QA test NLL v1–v4 `0.48987 / 0.17112 / 0.49552 /
0.10788`; raw val/test `1.78044 / 1.80519` (хуже 3.7.5). **Лучшая QA-модель по
всем QA test-метрикам**, но raw-текст хуже. Архив: `saved_models/RetirBas-3.9.zip`.

### RetirBas Fusion 2.5 + 3.9

Практический **router-level** вариант объединения двух лучших комплементарных
моделей: обычное продолжение текста идёт в **RetirBas 2.5**, контекстный QA —
в **RetirBas 3.9**. Веса не смешиваются: у моделей разные токенизаторы
(vocab969 и 798), глубина и тип (LM и QA-MTP). Роутер:
`experiments/retirbas_fusion.py`, описание —
[experiments/RETIRBAS_FUSION_25_39.md](experiments/RETIRBAS_FUSION_25_39.md).

```powershell
python experiments\retirbas_fusion.py text "Lotatuna" --max-new-tokens 48
python experiments\retirbas_fusion.py qa "Naenu - utts?" --json
```

## Эксперименты

* **Spectral Graft 3.9 → 2.5**: собственный механизм встройки готовых весов старшей модели в архитектуру 2.5 без роутера. 704 общих токена → ridge-мост латентного пространства `384→96`; свёртки/GRU/MLP четырёх блоков 3.9 спектрально проецируются, SwiGLU-768 сжимается в SiLU-192 через SVD, четыре residual-блока складываются в один блок 2.5; результат — один `best.pt` на 188 355 параметров. Реализация: `ecra/graft.py`, CLI: `experiments/graft_39_into_25.py`, описание: [experiments/GRAFT_39_INTO_25.md](experiments/GRAFT_39_INTO_25.md), чекпоинт: `runs/graft/RetirBas39_to_25_alpha002/best.pt`. Прямой graft без дообучения чуть ухудшает raw val (`1.278704 → 1.279613` при α=0.002) — это первичная проекция для калибровки/дообучения, а не готовый рекорд.
* **RetirBas 4.3 — HighE-Fusion**: взвешенный вероятностный ансамбль 25% RetirBas3.9 + 75% HighE4.1 (одинаковый vocab798/192). QA NLL val/test `0.2465/0.2649` лучше HighE (`0.2594/0.2785`) и 3.9 (`0.2795/0.3124`); вес .25 выбран по validation сетке. В Yttrium добавлена поддержка `model_weights` и `task` у ансамблей. Манифест `saved_models/RetirBas-4.3/ensemble.json`, детали [experiments/HIGHE_ENSEMBLE_4_3.md](experiments/HIGHE_ENSEMBLE_4_3.md).
* **Pre3Bench — сохранила ли QA-модель pre-3.0 навыки**: новый бенчмарк (`experiments/pre3bench.py`, [описание](experiments/PRE3BENCH.md)) на официальном raw-test RetirBas 2.0 (40 257 символов, vocab798): `raw_bpc`, `next_line_bpc` (691 пар), `next_word_bpc` (763 примера); bits per Unicode character, pre3_score = среднее трёх (меньше лучше). Итог: лучше всех **RetirBas 3.7.5** — score **1.1493** (retention vs 2.0 1.025); база 2.0 — 1.1776; 3.9 — **1.2158** (retention 0.969, raw BPC 0.8000→0.9963); 3.0 катастрофически 1.8949; 3.4 лучший raw BPC 0.7787. Таблица: `experiments/pre3bench_results.json`.
* **HighE — предельный Extreme Conv (обучение завершено)**: `ECRA_HighE` без GRU, 6 блоков × 2 чисто свёрточные стадии = 12 стадий, **12 939 696 параметров**: local bank kernels `3,5,9,17,33` dilations `1,2,4,8,16`; global bank `65,129,193` (ядро 193 = весь контекст 192). 12 эпох, 2844 шага с нуля на всех QA v1–v4 + raw/non-QA; лучший — последний шаг. Test NLL: QA v1 `0.4555`, v2 `0.1576`, v3 `0.4396`, v4 `0.0778`, raw `1.5527` — **лучше 3.9 по всем QA и raw NLL на test**; QA v1 val чуть хуже (`0.2853` vs `0.2787`). Обучение закончилось, но post-training логгер упал после сохранения `best.pt`; метрики восстановлены `experiments/finalize_highe.py`, логгер исправлен. Generation F1/EM запущена отдельно. Проект: [experiments/HIGHE_PROJECT.md](experiments/HIGHE_PROJECT.md). **Сохранён как RetirBas 4.1**: `saved_models/RetirBas-4.1/` и `.zip` (QA-режим включён, статус `qa_verified`; test F1/EM 0.8564/0.4296 против 0.8478/0.4221 у 3.9).
* **Progressive Graft 2.5 + 3.9**: выращивание обученной 2.5 без потери исходного поведения. 3.9 разбирается на четыре полноценных блока d384; каждый подключается к потоку 2.5 через обучаемые мосты `96↔384` и скалярный gate, инициализированный нулём. Stage 1–4: 2 050 760 → 3 913 165 → 5 775 570 → 7 637 975 параметров, каждый добавляет +1 862 405. При gate=0 логиты бит-в-бит равны 2.5. **Гейты stage4 обучены** (`experiments/train_graft_gates.py`, 287 шагов, только 4 gate): QA mean val NLL `3.36087 → 3.29393`, raw `1.27870 → 1.30203`, selection `4.63957 → 4.59596`. Лучшее gates `[-0.00817,-0.02690,-0.00259,-0.00963]`, чекпоинт `runs/grow_graft/gates_v2/stage4/best.pt`. Это небольшой выигрыш, но QA всё ещё далёк от 3.9; RetirBas 4.0 пока не сохранён. Реализация: `ecra/grow.py`, сборка: `experiments/grow_graft_39.py`, описание: [experiments/GROW_GRAFT_39.md](experiments/GROW_GRAFT_39.md).
* [experiments/README.md](experiments/README.md) — попытка **EMA + SWA** на рецепте RetirBas 0.6. EMA (0.995/0.998/0.999) и SWA по последним 3–80 эпохам не улучшили результат: лучшим остался RetirBas 0.6. Скрипт: `experiments/ema_swa.py`, полные результаты: `experiments/ema_swa_retirbas06_result.json`.
* **Seed-ensemble 4 + 1**: RetirBas 0.6 (seed 42) + seeds 43–46, усреднение вероятностей. Ансамбль из 5 моделей: `val_loss=3.0289`, `test_loss=2.8505`, `test PPL=17.30` (у RetirBas 0.6: 3.3478 / 3.1513 / 23.37). Скрипт: `experiments/seed_ensemble.py`, результаты: `experiments/seed_ensemble_retirbas06_result.json`, чекпоинты: `runs/seed_ensemble/`.
* **Дистилляция 0.8 → RetirBas 0.9**: одна ECRA 60 099 параметров (учителя — пять моделей ансамбля, ученик стартует из RetirBas 0.8 C). `val_loss=3.1434`, `test_loss=2.9506`, `test PPL=19.12`; ансамбль 0.8 всё ещё лучше (`17.30`). Скрипт: `experiments/distill_ensemble.py`, результаты: `experiments/distill_ensemble_retirbas08_result.json`, этапы: `experiments/distill_ensemble_pipeline.json`.
* **Многосидовый ансамбль архитектуры 1.1.5** (`d=256`, 1 слой, dropout 0.10; 4+1 = seeds 42–46), сохранён как **RetirBas 1.5**: новый лучший ансамбль — `val_loss=2.9752`, `test_loss=2.8355`, `test PPL=17.04`; немного лучше прежнего RetirBas 0.8 по всем метрикам (PPL −1.5%). Seed 45 — второй среди одиночных (`test=2.9819`). Скрипт: `experiments/seed_ensemble_115.py`, результаты: `experiments/seed_ensemble_115_retirbas115_result.json`, сохранённая модель: `saved_models/RetirBas-1.5/`, рабочие чекпоинты: `runs/seed_ensemble_115/`.
* **Архитектурный вариант 1.1.5: RMSNorm + три MTP-головы** (`+1/+2/+3`, веса лосса `1.0/0.5/0.25`, 866 819 параметров): комбинированное изменение не улучшило результат — `val=3.2149`, `test=3.0348`, `PPL=20.80` против `3.1830 / 3.0319 / 20.74` у обычной 1.1.5. Скрипт: `experiments/arch_mtp_rmsnorm.py`, результат: `experiments/arch_mtp_rmsnorm_retirbas115_result.json`, чекпоинт: `runs/arch_mtp_rmsnorm/seed42/best.pt`. Нужны отдельные ablation RMSNorm-only и MTP-only.
* **Дистилляция RMSNorm+MTP3 от ансамблей 0.8 и 1.5**: у них разные токенизаторы (266 и 265), поэтому два независимых KD-прогона. От 1.5: `val=3.1606`, `test=2.9964`, `PPL=20.01`. От 0.8 (после конвертации весов варианта в vocab266): **новая лучшая одиночная модель** — `val=3.12425`, `test=2.93880`, `PPL=18.893`, 867 587 параметров; лучше RetirBas 0.9, но хуже ансамблей. Сохранено как **RetirBas 1.6**: `saved_models/RetirBas-1.6/`. Скрипты: `experiments/distill_variant_mtp.py`, `experiments/convert_variant_vocab.py`; результаты: `experiments/distill_variant_mtp_teacher08_result.json`, `experiments/distill_variant_mtp_teacher15_result.json`.
* **Ансамбль RetirBas 1.6 на 8 моделей** (seed 50 + 51–57, одна и та же инициализация и KD от 0.8): `val=3.123103`, `test=2.934955`, `PPL=18.821` — лишь на `0.0038` test loss лучше одиночной 1.6; прирост исчезает после 4–5 моделей из-за малого разнообразия. Скрипт: `experiments/seed_ensemble_16.py`, результаты: `experiments/seed_ensemble_16_result.json`, чекпоинты: `runs/seed_ensemble_16/`.
* **8-модельный ансамбль RetirBas 1.6 с независимыми инициализациями** (hard seeds 42–49 → KD seeds 50–57): **новый лучший ансамбль** — `val=2.941524`, `test=2.787369`, `PPL=16.238`, лучше RetirBas 1.5 на `0.0482` test loss / −4.7% PPL; лучший сингл KD53 — `val=3.062559`, `test=2.885332`, PPL17.910. Скрипт: `experiments/seed_ensemble_16_independent.py`, результаты: `experiments/seed_ensemble_16_independent_result.json`, чекпоинты: `runs/seed_ensemble_16_independent/`. KD53 сохранён как **RetirBas 1.7** (`saved_models/RetirBas-1.7/`), сам 8-модельный ансамбль пока не оформлен.
* **QA + не-QA (joint)**: `experiments/ungvar_qa_joint.py` на каждом шаге складывает answer-only QA loss и обычный LM loss на replay-окнах RetirBas 2.0. QA-only RetirBas 3.0 забыла raw-текст (`raw val/test 3.111/3.096`), а `joint_v1` (QA v1 + raw) восстановил его (`1.499/1.525`) при test F1 0.4655. Новый **`joint_v2_v1`** обучен на `ungvar_qa_v2` (5833 пары, 4664/587/582) + raw: **QA val F1 0.6774 / EM 0.0443, QA test F1 0.6756 / EM 0.0378**, test answer NLL 0.4886; raw val/test loss **1.3844/1.4108**. На том же QA v2 test RetirBas 3.0 (zero-shot) даёт F1 0.4306 / EM 0. 24 эпохи, 7008 шагов, 2324.7 с CPU. Сохранены как **RetirBas 3.1** (`joint_v1`) и **RetirBas 3.4** (`joint_v2_v1`), оба доступны в Yttrium. Подробности и таблица — в [experiments/README.md](experiments/README.md).
* **MTP4 d=384×4, все датасеты**: `experiments/ungvar_qa_mtp4_all.py` обучает с нуля `ECRA_MTP_RMSNorm` на **4 MTP-головы**, `d=384`, 4 слоя, **7 170 444 параметра**, одновременно на QA v1 + QA v2 + raw replay. Первый этап — 12 эпох, 1968 шагов, ~7030 с CPU: QA v2 test F1 0.7909 / EM 0.1649 (96/582); QA v1 F1 0.6609 / EM 0.0455. Затем **доп. обучение ещё 8 эпох** (1312 шагов, 5428 с) от `all_v2/best.pt`: **QA v2 test F1 0.8544 / EM 0.3729 (217/582)**, QA v1 F1 0.7153 / EM 0.1212; QA test NLL 0.57511 / 0.23463; raw val/test **1.6503/1.7056** (было 1.8057/1.8864, у 3.4 — 1.3844/1.4108). Val всё ещё улучшался на последней эпохе, early stopping не сработал. Сохранено как **RetirBas 3.7** (`saved_models/RetirBas-3.7/`); исходный рабочий чекпоинт — `runs/ungvar_mtp4/all_v2_cont1/best.pt`. Подробности — в [experiments/README.md](experiments/README.md).
* **QA Next — новый лучший QA-кандидат и сохранён как RetirBas 3.7.5 (W1/v2 завершён)**: план в [experiments/QA_NEXT_PROJECT.md](experiments/QA_NEXT_PROJECT.md). Warm-start от **RetirBas 3.7** (d=384, 4 слоя, 4 MTP-головы, 7 170 444 параметра), `seq_len=192`, 8 эпох, `lr=1e-4`. Обучение на всех QA v1–v4 (7568 train-пар) + original raw (934 окна) + все простые non-QA корпуса (+1079 окон: синтетика v1/v4, Datasetum v3, ULL, словарь, word-form лексиконы), итого raw train 2013 окон. **Test F1/EM: QA v1 0.7425 / 0.1515, QA v2 0.8736 / 0.4502, QA v3 detailed 0.5719 / 0, QA v4 simple 0.8299 / 0.4359**; raw val/test loss `1.6414 / 1.6789`. Все измеренные метрики лучше 3.7 (v1 0.7153/0.1212, v2 0.8544/0.3729, raw 1.6503/1.7056); v3 NLL 2.6617 → 0.57776. Сохранён как **RetirBas 3.7.5**: `saved_models/RetirBas-3.7.5/` и `.zip`, доступен в Yttrium. Рабочий чекпоинт: `runs/qa_next/v2/best.pt`; результат: `experiments/ungvar_qa_next_v2_result.json`. Скрипт: `experiments/ungvar_qa_next.py`.
* **QA Distill — компактный студент RetirBas 3.7.5**: `experiments/ungvar_qa_distill.py`, план и результаты в [experiments/QA_DISTILL_PROJECT.md](experiments/QA_DISTILL_PROJECT.md). Учитель — 3.7.5; студент с нуля — d=256, 3 слоя, 4 MTP-головы, **2 806 537 параметров** (в 2.56 раза меньше), все QA v1–v4 + raw/simple-nonQA (2013 окон). KD main-головы: `T=2`, `alpha=0.8` soft teacher CE + hard CE; aux-головы — hard MTP. 8 эпох, 1896 шагов. Test F1/EM: QA v1 `0.4495 / 0.0152`, QA v2 `0.5409 / 0.0052`, QA v3 detailed `0.4414 / 0`, QA v4 simple `0.5832 / 0.0192`; raw val/test `2.5099 / 2.5964`. Качество заметно ниже 3.7.5, студент недообучен. Чекпоинт: `runs/qa_distill/s256x3_v1/best.pt`; результат: `experiments/ungvar_qa_distill_v1_result.json`. В `saved_models` не сохранён.
* **QA Strong — обучение завершено за 22 эпохи (SwiGLU + conv15 + LayerScale)**: проект [experiments/QA_STRONG_PROJECT.md](experiments/QA_STRONG_PROJECT.md). Модель с нуля (`conv4_swiglu_v2`, 12 эпох) + 10 эпох дообучения с length-bucketed батчингом (`cont1` + `cont2_bucket`): `ECRA_MTP_RMSNormLayerScale`, d=384, 4 слоя, 4 MTP-головы, **8 380 816 параметров**; kernels `3,5,9,15`, dilations `1,2,4,8`; SwiGLU; conv/GRU LayerScale; `seq_len=192`. Все QA v1–v4 (7568 train-пар) + original raw + simple non-QA (1079 окон) + train-сплиты **ungvar_text_ull_128kb** (305 окон) и **ungvar_dialogues_v1_54kb** (151 окно) = **2469 raw-окон**. Итоговый test F1/EM: QA v1 `0.7775 / 0.3030`, QA v2 `0.8867 / 0.4948`, QA v3 detailed `0.6765 / 0`, QA v4 simple `0.8716 / 0.5449`; QA NLL `0.4899 / 0.1711 / 0.4955 / 0.1079`; raw val/test `1.7804 / 1.8052`. **Все QA-метрики лучше 3.7.5**, но raw хуже; общий selection `2.0599` против `1.9760`. Сохранён как **RetirBas 3.9** (`saved_models/RetirBas-3.9/` и `.zip`, доступен в Yttrium). Рабочий чекпоинт: `runs/qa_strong/conv4_swiglu_v2_cont2_bucket/best.pt`; результат: `experiments/ungvar_qa_strong_cont2_result.json`. Скрипт: `experiments/ungvar_qa_strong.py`.
* **MTP3 d=128×2 на QA v1–v4 + raw**: `experiments/ungvar_qa_mtp3_all.py` — с нуля, **3 MTP-головы**, `d=128`, 2 слоя, `seq_len=192`, **641 926 параметров**; QA v1+v2+v3 detailed+**v4 simple** (7568 train-пар) + raw replay (934 окна). 16 эпох, 3792 шага, ~109 минут CPU. Test F1/EM: QA v1 `0.4023 / 0`, QA v2 `0.4740 / 0.0034`, QA v3 detailed `0.4490 / 0`, **QA v4 simple `0.5149 / 0.0128`**; raw val/test `2.2226 / 2.3118`. Val ещё снижался — модель недообучена и слабее 3.4/3.7. Чекпоинт: `runs/ungvar_mtp3/all_v1/best.pt`; в `saved_models` пока не оформлен. Датасет: `ungvar_qa_v4_simple/`.
* **MTP5 d=144×3, все датасеты**: `experiments/ungvar_qa_mtp5_all.py` — с нуля, **5 MTP-голов**, `d=144`, 3 слоя, `seq_len=192`, **1 209 753 параметра**; обучение на QA v1+v2+**v3 detailed** (6222 train-пар) и raw replay (934 окна). 16 эпох, 3120 шагов, 6623.5 с CPU. Test F1/EM после первой части: QA v1 `0.4426 / 0`, QA v2 `0.4996 / 0.0017`, QA v3 `0.4718 / 0`; raw val/test `2.2734 / 2.3653`. Затем дополнительное обучение с перезапусками (`all_v1_cont1` → `cont2` → `cont3`): итог **QA v1 test F1 0.4739, QA v2 F1 0.5474 / EM 0.0052, QA v3 F1 0.5099**, QA NLL `0.9563 / 0.6661 / 0.7238`, raw val/test `2.1902 / 2.2643`. Модель всё ещё слабее 3.4/3.7 и недообучена. Чекпоинт: `runs/ungvar_mtp5/all_v1_cont3/best.pt`; в `saved_models` пока не оформлен. Датасет: `ungvar_qa_v3_detailed/`. 
* **Ungvar QA v1 — старт QA-модели**: `experiments/ungvar_qa_sft.py` делает генеративную QA-разметку `K:/Q:/A:` и считает loss только по токенам ответа. Zero-shot RetirBas 2.0: EM 0 / test F1 0.1305; SFT от 2.0: **val F1 0.4740, test F1 0.4618**, test answer NLL 2.75035 → 1.07352, но EM на test всё ещё 0 (модель путает имена/глаголы). SFT от 1.7 дал test F1 0.3610 (NLL в своей токенизации ниже — не сравнивать напрямую). Датасет: `ungvar_qa/ungvar_qa_v1.jsonl` (692 пары, 556/70/66), подробности и чекпоинты — в [experiments/README.md](experiments/README.md) и `runs/ungvar_qa/`. Лучший SFT-чекпоинт сохранён как **RetirBas 3.0** и доступен через Yttrium и `experiments/ungvar_qa_ask.py`.

## Тесты

```powershell
# из корня проекта; в обычном окружении достаточно этой команды
python -m unittest discover -s tests -t . -v
```

В текущем рабочем окружении torch установлен локально в `.deps` (это не исходники; каталог в `.gitignore`). Если запускаете здесь и Python не видит torch:

```powershell
$env:PYTHONPATH = "$PWD\.deps;$PWD"
python -m unittest discover -s tests -t . -v
```

Покрыто (76 тестов, все проходят):

* форма/тип `logits`, форма `h` и conv-кэшей, веса-связывание `head.weight is emb.weight` и после шага AdamW, round-trip `state_dict`;
* точное число параметров для нескольких конфигураций; начальный CE ≈ `ln(V)`; dropout не влияет в `eval()`;
* причинность: возмущение будущих токенов не меняет более ранние логиты, градиент из позиции `t` равен нулю по эмбеддингам позиций `> t`; causal conv совпадает с наивным левым padding;
* потоковый chunked-forward совпадает с полным forward по логитам, `h` и кэшам, включая продолжение после полного прохода;
* `split_contiguous`, `make_windows` (включая последнее полное окно), `pad_batch`; `sequence_loss` игнорирует padding, совпадает с ручным расчётом, `sum` масштабируется;
* warmup/cosine на ключевых шагах, валидация `TrainConfig`;
* обучение на синтетических данных: val loss падает, история валидации ведётся, чекпоинт загружается и даёт те же логиты, лучшие веса восстанавливаются в модель; early stopping при нулевом LR; отказ на окно длиннее `seq_len`;
* сэмплирование (top-k/top-p/greedy, воспроизводимость, отсутствие мутации логитов), `generate` (длина, режим модели, длинный промпт → последние `seq_len`, батч, пустой вывод);
* токенизаторы byte/char, round-trip Unicode/UTF-8, ошибки неизвестного символа;
* end-to-end `main(["train", ...])` на маленьком char-корпусе → `best.pt`, `metrics.json`, затем `main(["generate", ...])`.
* собственный BPE: старт char-level, два прохода по умолчанию, включительные `min_freq`/`min_len`, взвешенный подсчёт по чанкам, детерминированность, JSON round-trip, обратимость на Unicode, ошибки для неизвестного символа;
* конвертер произвольных не-унгварских датасетов: JSONL с выбором/дубликатами, CSV с несколькими полями, колоночный JSON и вложенные колонки, чаты `messages` и пары вопрос-ответ;
* QA length-bucketed батчинг: каждый пример посещается ровно один раз за эпоху, батчи перемешиваются, padding меньше случайных батчей;
* отдельная программа `train_bpe.py`: `.txt` → `tokenizer.json` + `tokenized_ids.json` → обучение → `best.pt` + `metrics.json`, а затем `ecra generate` из этого checkpoint.
* ECRA Studio: реальный HTTP-сервер на порту 0 → `GET /` содержит `studio.html` (включая `multiple` для `fileInput` и список `fileList`); `POST /api/jobs` с текстом → живой снимок → статус `done`; проверяются BPE-статистика, 6 шагов обучения, история и test-метрики, скачивание всех четырёх артефактов (включая `PK`-сигнатуру `best.pt`), генерация из checkpoint, `409` при второй активной задаче, отмена и запуск новой задачи после неё, auto `seq_len`, валидация параметров и ошибки API.
* ECRA Studio, принудительное продолжение: `POST /api/jobs/<id>/continue` создаёт дочернюю задачу из `best.pt` с `warmup=0`, новым LR и отключённым early stopping (`force=true`); проверены 2 дополнительные эпохи, `parent_job_id`, сохранение и неизменность исходной задачи, артефакты/снимок, `400` на неверные параметры.
* Вариант `RMSNorm + 3 MTP-головы`: форма логитов всех голов, эквивалентность main-головы и `forward`, существование 3 RMSNorm, tied-веса и round-trip через общий `load_model_from_checkpoint` с `arch_variant="mtp_rmsnorm"`.
* Yttrium: автообнаружение single-моделей и ансамбля RetirBas 0.8, выбор по имени/номеру/алиасу (`0.8 a`), генерация single и ensemble с усреднением вероятностей, воспроизводимость по seed, CLI `list`, HTTP `GET /`, `/api/models`, `POST /api/generate` и ошибки валидации.

## Ограничения

* Это реализация архитектуры и учебного цикла, а не заявление о достижении конкретного качества: гиперпараметры по умолчанию из спецификации рассчитаны на небольшие корпуса (единицы–сотни тысяч токенов), размер модели стоит подбирать по числу токенов и валидации.
* Sliding-window генерация пересчитывает окно на каждый токен (O(seq_len) на токен); для инкрементального инференса используйте stateful forward с `ECRAState`.
* GRU-ветка в пределах окна видит всю последовательность, свёрточная — ограничена receptive field (для ядер по умолчанию 32 токена на блок; с residual-путём — примерно `N·32`).
* Потоковый state привязан к размеру батча и устройству; для нового промпта начинайте с `state=None` (либо сбрасывайте state вручную).

