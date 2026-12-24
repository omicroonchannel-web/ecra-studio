# RetirBas 3.7 — большая QA-модель с 4 MTP-головами

**RetirBas 3.7** — новая флагманская QA-модель проекта, обученная **с нуля** на всех
доступных датасетах. Это не дообучение RetirBas 3.4: другая архитектура и весь цикл
обучения с нуля.

## Архитектура

- `ECRA_MTP_RMSNorm`: **d=384, 4 слоя, 4 MTP-головы** (+1,+2,+3,+4);
- веса MTP-голов: `1.0 / 0.5 / 0.25 / 0.125`;
- `dropout=0.15`, `seq_len=128`, RetirBas 2.0 BPE-токенизатор (vocab 798);
- **7 170 444 параметра**;
- в QA-инференсе используется main-голова +1.

## Данные и обучение

Одновременно использованы:

- QA v1 train — 556 пар;
- QA v2 train — 4664 пары;
- raw non-QA (RetirBas 2.0 token ids, train split) — 934 окна.

На каждом шаге: QA-батч с answer-only multi-token loss по 4 головам + raw-батч
с MTP-loss по 4 головам. Два этапа: **12 эпох** (1968 шагов, lr 3e-4), затем
доп. **8 эпох** (1312 шагов, новый cosine-цикл, lr 1e-4). Всего **20 эпох,
3280 шагов, ~207.6 минут CPU**. Early stopping не срабатывал:
validation улучшался до последней эпохи.

## Метрики

| Задача / сплит | Метрика | Значение |
|---|---|---:|
| QA v1 validation | answer loss / F1 / EM | 0.3479 / 0.8079 / 0.2571 |
| QA v2 validation | answer loss / F1 / EM | 0.2293 / 0.8586 / 0.3680 |
| QA v1 test | answer loss / F1 / EM | 0.5751 / 0.7153 / 0.1212 |
| QA v2 test | answer loss / F1 / EM | **0.2346 / 0.8544 / 0.3729** |
| raw validation | LM loss | 1.6503 |
| raw test | LM loss | 1.7056 |

На QA v2 test: **F1 0.8544, EM 37.29% (217 из 582)** — лучше RetirBas 3.4
(F1 0.6756, EM 3.78%) и 3.1 (F1 0.4655). На QA v1 test: F1 0.7153, EM 12.12%.
Слабее 3.4 остаётся обычный raw-текст (1.7056 против 1.4108 на test): большая
модель — именно QA-флагман, а не лучший генеральный языковой вариант.

## Использование

В Yttrium выбери **RetirBas 3.7** — откроется QA-режим с полями «Контекст» и «Вопрос».
CLI:

```powershell
python experiments/ungvar_qa_ask.py --checkpoint saved_models/RetirBas-3.7/best.pt --id qa2-00002
```

Файлы: `best.pt`, `tokenizer.json`, `version.json`, `metrics.json`,
`training_result.json`, `stage1_result.json`, `predictions.jsonl`, README.
