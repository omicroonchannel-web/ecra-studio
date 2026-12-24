# RetirBas 3.1 — QA + non-QA

**RetirBas 3.1** — QA-модель в линейке RetirBas. QA v1 + raw, 73 эпохи (early stop).
Инициализирована из **RetirBas 2.0**; обучение шло одновременно на QA-датасете
**ungvar_qa v1** (ungvar_qa/ungvar_qa_v1.jsonl) и на обычном текстовом корпусе RetirBas 2.0
(replay-окна RetirBas 2.0, 934/116/116 train/val/test). На каждом шаге:

`loss = answer-only QA cross-entropy + 1.0 × next-token LM cross-entropy`.

## Метрики

| Задача | Метрика | Значение |
|---|---|---:|
| QA validation | answer NLL | 0.9078 |
| QA test | answer NLL | 1.0257 |
| QA validation | exact match / token F1 | 0.0000 / 0.4689 |
| QA test | exact match / token F1 | 0.0000 / 0.4655 |
| raw validation | LM loss | 1.4987 |
| raw test | LM loss | 1.5253 |

Проверочный QA-датасет: **ungvar_qa v1**. QA-метрики измерены на его
validation/test split. Raw-метрики — на оригинальном held-out split RetirBas 2.0.
QA и raw loss считаются по-разным токенам, поэтому их не нужно сравнивать между собой.

## Использование

В Yttrium выбери **RetirBas 3.1** — появится QA-режим с полями «Контекст» и «Вопрос».
Или CLI:

```powershell
python experiments/ungvar_qa_ask.py --checkpoint saved_models/RetirBas-3.1/best.pt --id qa-0004
```

## Обучение

- best step: 2275; best epoch: 65;
- пройдено эпох: 73; early stop: True;
- время: 1002.7 с CPU;
- архитектура: ECRA d=96, 2 слоя, dropout 0.15, 267 078 параметров;
- исходный эксперимент: `runs/ungvar_qa/joint_v1/`.

Файлы: `best.pt`, `tokenizer.json`, `version.json`, `metrics.json`,
`training_result.json`, `predictions.jsonl`, README.
