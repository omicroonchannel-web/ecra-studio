# RetirBas 3.7.5 — QA Next

**RetirBas 3.7.5** — warm-start от RetirBas 3.7 на полном наборе QA- и текстовых
данных. Это новый лучший QA-кандидат проекта: все измеренные test-метрики
выросли относительно 3.7.

## Архитектура и инициализация

- архитектура RetirBas 3.7: `ECRA_MTP_RMSNorm`, **d=384, 4 слоя, 4 MTP-головы**
  (+1..+4), **7 170 444 параметра**, dropout 0.15, vocab 798;
- веса инициализированы из `saved_models/RetirBas-3.7/best.pt`;
- окно расширено 128 → **192** (у модели нет обучаемых абсолютных позиционных
  эмбеддингов; веса строго загружаются в seq_len=192);
- новая optimizer-сессия, cosine lr 1e-4 → 5e-6, 8 эпох, 1896 шагов.

## Данные

QA train (7568 пар): v1 556, v2 4664, v3 detailed 1002, v4 simple 1346.
Raw replay: original 934 окна + **1079 окон** из простых non-QA корпусов
(синтетика v1/v4, Datasetum v3, ULL, словарь, word-form лексиконы) = **2013 окон**.
Все QA-датасеты смешиваются на каждом шаге вместе с raw; ответ-only loss по 4
головам для QA и 4-head MTP loss для raw; выбор чекпоинта по сумме QA mean и raw
validation loss.

## Метрики

| Сплит | F1 | EM |
|---|---:|---:|
| QA v1 validation | 0.8223 | 0.3286 |
| QA v1 test | **0.7425** | **0.1515** |
| QA v2 validation | 0.8716 | 0.4378 |
| QA v2 test | **0.8736** | **0.4502** |
| QA v3 detailed validation | 0.5812 | 0.0000 |
| QA v3 detailed test | **0.5719** | 0.0000 |
| QA v4 simple validation | 0.8139 | 0.3967 |
| QA v4 simple test | **0.8299** | **0.4359** |

Answer-only NLL:

| Датасет | validation | test |
|---|---:|---:|
| QA v1 | 0.30976 | 0.53928 |
| QA v2 | 0.19695 | 0.19810 |
| QA v3 detailed | 0.54287 | 0.57776 |
| QA v4 simple | 0.16906 | 0.15822 |
| raw LM | 1.64144 | 1.67892 |

Test F1/EM против RetirBas 3.7: QA v1 0.7425/0.1515
против 0.7153/0.1212; QA v2 0.8736/0.4502
против 0.8544/0.3729; QA v3 detailed NLL 0.57776 против 2.6617;
QA v4 simple test F1 0.8299 / EM 0.4359 (новый датасет). Raw test loss
1.6789 против 1.7056. Новый лучший QA-чекпоинт.

## Использование

В Yttrium выбери **RetirBas 3.7.5** — откроется QA-режим с полями «Контекст» и
«Вопрос». CLI:

```powershell
python experiments/ungvar_qa_ask.py --checkpoint saved_models/RetirBas-3.7.5/best.pt --id qa2-00002
```

Файлы: `best.pt`, `tokenizer.json`, `version.json`, `metrics.json`,
`training_result.json`, `predictions.jsonl`, README.
