# RetirBas 3.4 — QA + non-QA

**RetirBas 3.4** — QA-модель в линейке RetirBas. QA v2 + raw, 24 эпохи.
Инициализирована из **RetirBas 3.1**; обучение шло одновременно на QA-датасете
**ungvar_qa v2** (ungvar_qa_v2/ungvar_qa_v2.jsonl) и на обычном текстовом корпусе RetirBas 2.0
(replay-окна RetirBas 2.0, 934/116/116 train/val/test). На каждом шаге:

`loss = answer-only QA cross-entropy + 1.0 × next-token LM cross-entropy`.

## Метрики

| Задача | Метрика | Значение |
|---|---|---:|
| QA validation | answer NLL | 0.4809 |
| QA test | answer NLL | 0.4886 |
| QA validation | exact match / token F1 | 0.0443 / 0.6774 |
| QA test | exact match / token F1 | 0.0378 / 0.6756 |
| raw validation | LM loss | 1.3844 |
| raw test | LM loss | 1.4108 |

Проверочный QA-датасет: **ungvar_qa v2**. QA-метрики измерены на его
validation/test split. Raw-метрики — на оригинальном held-out split RetirBas 2.0.
QA и raw loss считаются по-разным токенам, поэтому их не нужно сравнивать между собой.

## Использование

В Yttrium выбери **RetirBas 3.4** — появится QA-режим с полями «Контекст» и «Вопрос».
Или CLI:

```powershell
python experiments/ungvar_qa_ask.py --checkpoint saved_models/RetirBas-3.4/best.pt --id qa2-00002
```

## Обучение

- best step: 7000; best epoch: 24;
- пройдено эпох: 24; early stop: False;
- время: 2324.7 с CPU;
- архитектура: ECRA d=96, 2 слоя, dropout 0.15, 267 078 параметров;
- исходный эксперимент: `runs/ungvar_qa/joint_v2_v1/`.

Файлы: `best.pt`, `tokenizer.json`, `version.json`, `metrics.json`,
`training_result.json`, `predictions.jsonl`, README.
