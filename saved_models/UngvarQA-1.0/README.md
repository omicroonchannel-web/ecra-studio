# UngvarQA 1.0 — QA-модель по Унгвару

**UngvarQA 1.0** — первая QA-модель, а не обычная языковая RetirBas. Она отвечает
на вопросы на унгваре по промпту `K:/Q:/A:`. База — **RetirBas 2.0**, дообученная
на `ungvar_qa_v1.jsonl` (556 train / 70 validation / 66 test).

## Как пользоваться

Открой **Yttrium** — http://127.0.0.1:8767/ — и выбери в списке **UngvarQA 1.0**.
Для QA-модели вместо поля обычного промпта появятся:

- **Контекст** — необязательно (для reading comprehension);
- **Вопрос** — обязателен.

Нажми «Ответить». Модель сама добавит `K: ...\nQ: ...\nA: ` и обрежет ответ по
первому переносу строки; используется greedy-декодирование.

CLI также доступен:

```powershell
python experiments/ungvar_qa_ask.py --id qa-0004
python experiments/ungvar_qa_ask.py "Naenu - utts?"
```

## Архитектура и метрики

- основа: ECRA `d=96`, 2 слоя, dropout 0.15, **267 078 параметров**,
  токенизатор RetirBas 2.0 (vocab 798);
- loss при обучении — **answer-only cross-entropy** (промпт замаскирован);
- `val answer NLL = 0.926106`;
- `test answer NLL = 1.073524`, `test answer PPL = 2.9257`;
- validation: EM **0.0000**, token F1 **0.4740**;
- test: EM **0.0000**, token F1 **0.4618**;
- best epoch 32, best step 1100, остановлен после 39 эпох;
- обучение заняло 198.5 с CPU.

Модель — **ранний прототип**. Она выучила форму ответа, но часто путает
имена и глаголы; exact match на test пока 0. NLL здесь считается только по
ответным токенам и не сопоставим с NLL обычных языковых моделей.

## Файлы

`best.pt`, `tokenizer.json`, `version.json`, `metrics.json`,
`training_result.json`, `predictions.jsonl`, README.
